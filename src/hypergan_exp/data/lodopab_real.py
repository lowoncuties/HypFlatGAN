"""Verified in-memory loader for the frozen LoDoPaB development manifest."""

from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.data.lodopab_manifest import DATASET, MODEL_VIEW_POLICY
from hypergan_exp.data.real import BatchMetadata, HostBatch
from hypergan_exp.seeding import stable_digest

IMAGE_SHAPE = (362, 362)


def _rng(*parts: object) -> np.random.Generator:
    seed = int.from_bytes(stable_digest("hypergan-real-loader-v1", *parts)[:8], "big")
    return np.random.Generator(np.random.PCG64(seed))


def _derivation_array_sha256(array: np.ndarray) -> str:
    """Match the array-lineage digest emitted by lodopab_fbp.py exactly."""

    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _model_view(array: np.ndarray) -> tuple[np.ndarray, int, int]:
    below = int(np.count_nonzero(array < 0.0))
    above = int(np.count_nonzero(array > 1.0))
    clipped = np.clip(array, 0.0, 1.0)
    encoded = np.rint(clipped * np.float32(255.0)).astype(np.uint8)
    return encoded[..., None], below, above


class MemoryCachedLodopabDataset:
    """Verify real CT HDF5 once and cache a fixed deterministic model view."""

    def __init__(
        self,
        *,
        root: str | Path,
        manifest: str | Path,
        partition: str,
        decode_workers: int,
        allow_locked_test: bool = False,
    ) -> None:
        if partition == "test":
            if not allow_locked_test:
                raise PermissionError(
                    "locked LoDoPaB test records require the frozen-evaluation "
                    "entry point"
                )
        elif partition not in {"train", "validation"}:
            raise ValueError("partition must be train, validation, or locked test")
        elif allow_locked_test:
            raise ValueError(
                "locked-test authorization may only load the test partition"
            )
        if decode_workers <= 0:
            raise ValueError("decode_workers must be positive")
        self.root = Path(root).resolve()
        self.manifest_path = Path(manifest).resolve()
        frame = pd.read_parquet(self.manifest_path)
        required = {
            "dataset",
            "sample_id",
            "source_unit_id",
            "group_id",
            "patient_id",
            "source_relpath",
            "target_relpath",
            "source_shard_index",
            "target_shard_index",
            "source_array_sha256",
            "target_array_sha256",
            "source_shard_sha256",
            "target_shard_sha256",
            "width",
            "height",
            "channels",
            "partition",
            "model_view_policy",
        }
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"LoDoPaB manifest lacks columns: {missing}")
        frame = frame[
            (frame["dataset"] == DATASET) & (frame["partition"] == partition)
        ].sort_values("sample_id")
        if frame.empty:
            raise ValueError(f"manifest has no {DATASET}/{partition} records")
        if frame["source_unit_id"].duplicated().any():
            raise ValueError("LoDoPaB manifest repeats a nested source unit")
        if set(frame["model_view_policy"].astype(str)) != {MODEL_VIEW_POLICY}:
            raise ValueError("LoDoPaB model-view policy is not the frozen definition")
        if set(frame["width"].astype(int)) != {IMAGE_SHAPE[1]} or set(
            frame["height"].astype(int)
        ) != {IMAGE_SHAPE[0]}:
            raise ValueError("LoDoPaB manifest has an unexpected image shape")
        if set(frame["channels"].astype(int)) != {1}:
            raise ValueError("LoDoPaB manifest must be single-channel")
        self.frame = frame.reset_index(drop=True)
        self.source_ids = tuple(self.frame["source_unit_id"].astype(str))
        self.patient_ids = tuple(self.frame["patient_id"].astype(str))

        expected_by_path: dict[Path, str] = {}
        for relpath_column, digest_column in (
            ("source_relpath", "source_shard_sha256"),
            ("target_relpath", "target_shard_sha256"),
        ):
            for relpath, expected in zip(
                self.frame[relpath_column],
                self.frame[digest_column],
                strict=True,
            ):
                path = (self.root / str(relpath)).resolve()
                try:
                    path.relative_to(self.root)
                except ValueError as error:
                    raise ValueError(
                        f"manifest path escapes data root: {path}"
                    ) from error
                previous = expected_by_path.setdefault(path, str(expected))
                if previous != str(expected):
                    raise ValueError(f"manifest assigns conflicting hashes to {path}")
        missing_files = [str(path) for path in expected_by_path if not path.is_file()]
        if missing_files:
            raise FileNotFoundError(
                f"LoDoPaB manifest references missing files: {missing_files[:3]}"
            )

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=decode_workers) as executor:
            actual_hashes = dict(
                zip(
                    expected_by_path,
                    executor.map(sha256_file, expected_by_path),
                    strict=True,
                )
            )
        mismatched_files = [
            str(path)
            for path, actual in actual_hashes.items()
            if actual != expected_by_path[path]
        ]
        if mismatched_files:
            raise ValueError(f"LoDoPaB HDF5 checksum mismatch: {mismatched_files[:3]}")

        sample_count = len(self.frame)
        source_cache = np.empty((sample_count, *IMAGE_SHAPE, 1), dtype=np.uint8)
        target_cache = np.empty_like(source_cache)
        grouped: dict[tuple[Path, Path], list[tuple[int, dict[str, Any]]]] = {}
        for position, record in enumerate(self.frame.to_dict(orient="records")):
            paths = (
                (self.root / str(record["source_relpath"])).resolve(),
                (self.root / str(record["target_relpath"])).resolve(),
            )
            grouped.setdefault(paths, []).append((position, record))

        def load_shard_pair(
            item: tuple[tuple[Path, Path], list[tuple[int, dict[str, Any]]]],
        ) -> tuple[list[tuple[int, np.ndarray, np.ndarray]], tuple[int, int, int, int]]:
            import h5py

            (source_path, target_path), records = item
            loaded: list[tuple[int, np.ndarray, np.ndarray]] = []
            source_below = source_above = target_below = target_above = 0
            with (
                h5py.File(source_path, "r") as source_file,
                h5py.File(target_path, "r") as target_file,
            ):
                source_data = source_file["data"]
                target_data = target_file["data"]
                for position, record in records:
                    source_index = int(record["source_shard_index"])
                    target_index = int(record["target_shard_index"])
                    source = np.asarray(source_data[source_index], dtype=np.float32)
                    target = np.asarray(target_data[target_index], dtype=np.float32)
                    if source.shape != IMAGE_SHAPE or target.shape != IMAGE_SHAPE:
                        raise ValueError(
                            f"unexpected LoDoPaB array shape for {record['sample_id']}"
                        )
                    if not np.all(np.isfinite(source)) or not np.all(
                        np.isfinite(target)
                    ):
                        raise FloatingPointError(
                            f"non-finite LoDoPaB array for {record['sample_id']}"
                        )
                    if _derivation_array_sha256(source) != str(
                        record["source_array_sha256"]
                    ):
                        raise ValueError(
                            f"source array hash mismatch for {record['sample_id']}"
                        )
                    if _derivation_array_sha256(target) != str(
                        record["target_array_sha256"]
                    ):
                        raise ValueError(
                            f"target array hash mismatch for {record['sample_id']}"
                        )
                    source_u8, below, above = _model_view(source)
                    source_below += below
                    source_above += above
                    target_u8, below, above = _model_view(target)
                    target_below += below
                    target_above += above
                    loaded.append((position, source_u8, target_u8))
            return loaded, (
                source_below,
                source_above,
                target_below,
                target_above,
            )

        clipping = np.zeros(4, dtype=np.int64)
        with ThreadPoolExecutor(max_workers=decode_workers) as executor:
            futures = [
                executor.submit(load_shard_pair, item) for item in grouped.items()
            ]
            for future in as_completed(futures):
                loaded, counts = future.result()
                clipping += np.asarray(counts, dtype=np.int64)
                for position, source, target in loaded:
                    source_cache[position] = source
                    target_cache[position] = target
        self.decode_seconds = time.perf_counter() - started
        self.verified_file_count = len(expected_by_path)
        self.verified_file_bytes = sum(path.stat().st_size for path in expected_by_path)
        self._source_cache = source_cache
        self._target_cache = target_cache
        self.sources = tuple(source_cache[index] for index in range(sample_count))
        self.targets = tuple(target_cache[index] for index in range(sample_count))
        self._clipping = tuple(int(value) for value in clipping)

    @property
    def count(self) -> int:
        return len(self.source_ids)

    @property
    def decoded_bytes(self) -> int:
        return self._source_cache.nbytes + self._target_cache.nbytes

    @property
    def integrity_report(self) -> dict[str, Any]:
        pixels = self.count * IMAGE_SHAPE[0] * IMAGE_SHAPE[1]
        source_below, source_above, target_below, target_above = self._clipping
        return {
            "status": "PASSED",
            "partition": str(self.frame["partition"].iloc[0]),
            "nested_slice_count": self.count,
            "independent_patient_count": int(self.frame["patient_id"].nunique()),
            "unique_file_count": self.verified_file_count,
            "verified_file_bytes": self.verified_file_bytes,
            "decode_and_verification_seconds": self.decode_seconds,
            "decoded_model_view_bytes": self.decoded_bytes,
            "algorithm": "SHA256 for HDF5 containers and derivation array hashes",
            "model_view_policy": MODEL_VIEW_POLICY,
            "source_fraction_below_zero": source_below / pixels,
            "source_fraction_above_one": source_above / pixels,
            "target_fraction_below_zero": target_below / pixels,
            "target_fraction_above_one": target_above / pixels,
            "test_payload_accessed": False,
            "io_policy": "one verified read pass per unique development HDF5 shard",
        }

    def build_batch(
        self,
        *,
        step: int,
        batch_size: int,
        crop_size: int,
        data_order_seed: int,
        augmentation_seed: int,
    ) -> HostBatch:
        started = time.perf_counter()
        order_rng = _rng("data-order", data_order_seed, step)
        indices = order_rng.integers(0, self.count, size=batch_size)
        source_batch = np.empty((batch_size, crop_size, crop_size, 1), dtype=np.uint8)
        target_batch = np.empty_like(source_batch)
        ids: list[str] = []
        crop_yx: list[tuple[int, int]] = []
        transforms: list[tuple[bool, bool, int]] = []
        for position, raw_index in enumerate(indices):
            index = int(raw_index)
            source = self._source_cache[index]
            target = self._target_cache[index]
            height, width = source.shape[:2]
            if height < crop_size or width < crop_size:
                raise ValueError("LoDoPaB crop exceeds the reconstructed image")
            augment_rng = _rng(
                "augmentation",
                augmentation_seed,
                step,
                position,
                self.source_ids[index],
            )
            y = int(augment_rng.integers(0, height - crop_size + 1))
            x = int(augment_rng.integers(0, width - crop_size + 1))
            horizontal = bool(augment_rng.integers(0, 2))
            vertical = bool(augment_rng.integers(0, 2))
            quarter_turns = int(augment_rng.integers(0, 4))
            source_crop = source[y : y + crop_size, x : x + crop_size]
            target_crop = target[y : y + crop_size, x : x + crop_size]
            if horizontal:
                source_crop = source_crop[:, ::-1]
                target_crop = target_crop[:, ::-1]
            if vertical:
                source_crop = source_crop[::-1]
                target_crop = target_crop[::-1]
            if quarter_turns:
                source_crop = np.rot90(source_crop, quarter_turns)
                target_crop = np.rot90(target_crop, quarter_turns)
            source_batch[position] = source_crop
            target_batch[position] = target_crop
            ids.append(self.source_ids[index])
            crop_yx.append((y, x))
            transforms.append((horizontal, vertical, quarter_turns))
        return HostBatch(
            source_batch,
            target_batch,
            BatchMetadata(step, tuple(ids), tuple(crop_yx), tuple(transforms)),
            time.perf_counter() - started,
        )
