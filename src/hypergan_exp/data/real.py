"""Deterministic, in-memory, asynchronous loaders for real Phase 1 images."""

from __future__ import annotations

import hashlib
import io
import queue
import threading
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
from PIL import Image

from hypergan_exp.seeding import stable_digest


@dataclass(frozen=True)
class BatchMetadata:
    step: int
    source_unit_ids: tuple[str, ...]
    crop_yx: tuple[tuple[int, int], ...]
    transforms: tuple[tuple[bool, bool, int], ...]


@dataclass(frozen=True)
class HostBatch:
    source: np.ndarray
    target: np.ndarray
    metadata: BatchMetadata
    build_seconds: float


@dataclass(frozen=True)
class DeviceBatch:
    source: Any
    target: Any
    metadata: BatchMetadata
    build_seconds: float


def _rng(*parts: object) -> np.random.Generator:
    seed = int.from_bytes(stable_digest("hypergan-real-loader-v1", *parts)[:8], "big")
    return np.random.Generator(np.random.PCG64(seed))


def _decode_verified(path: Path, channels: int, expected_sha256: str) -> np.ndarray:
    payload = path.read_bytes()
    actual_sha256 = hashlib.sha256(payload).hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"image checksum mismatch for {path}: expected {expected_sha256}, "
            f"found {actual_sha256}"
        )
    with Image.open(io.BytesIO(payload)) as image:
        if channels == 1:
            raw = np.array(image, copy=True)
            if raw.dtype == np.uint16:
                # Pillow's I;16 -> L conversion clips every value above 255.
                # Map the complete PNG code range linearly and deterministically
                # so 0 -> 0 and 65535 -> 255 without per-image statistics.
                array = (
                    (raw.astype(np.uint32) + np.uint32(128)) // np.uint32(257)
                ).astype(np.uint8)
            else:
                array = np.array(image.convert("L"), dtype=np.uint8, copy=True)
        else:
            array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
    if channels == 1:
        array = array[..., None]
    if array.ndim != 3 or array.shape[-1] != channels:
        raise ValueError(f"decoded image has an invalid shape: {path}: {array.shape}")
    return array


class MemoryCachedRealDataset:
    """Decode each referenced real image once, then serve deterministic crops."""

    def __init__(
        self,
        *,
        root: str | Path,
        manifest: str | Path,
        dataset: str,
        partition: str,
        channels: int,
        decode_workers: int,
        allow_locked_test: bool = False,
    ) -> None:
        if partition == "test":
            if not allow_locked_test:
                raise PermissionError(
                    "locked test records require the frozen-evaluation entry point"
                )
        elif partition not in {"train", "validation"}:
            raise ValueError("partition must be train, validation, or locked test")
        elif allow_locked_test:
            raise ValueError(
                "locked-test authorization may only load the test partition"
            )
        self.root = Path(root).resolve()
        self.manifest_path = Path(manifest).resolve()
        frame = pd.read_parquet(self.manifest_path)
        required = {
            "dataset",
            "source_unit_id",
            "source_relpath",
            "target_relpath",
            "partition",
            "source_sha256",
            "target_sha256",
        }
        if not required.issubset(frame.columns):
            raise ValueError(
                f"real manifest lacks columns: {sorted(required - set(frame))}"
            )
        frame = frame[(frame["dataset"] == dataset) & (frame["partition"] == partition)]
        if frame.empty:
            raise ValueError(f"manifest has no {dataset}/{partition} records")
        if frame["source_unit_id"].duplicated().any():
            raise ValueError("real manifest repeats an independent source unit")
        self.frame = frame.sort_values("source_unit_id").reset_index(drop=True)
        self.channels = channels
        self.source_ids = tuple(str(value) for value in self.frame["source_unit_id"])
        source_paths = tuple(
            self.root / value for value in self.frame["source_relpath"]
        )
        target_paths = tuple(
            self.root / value for value in self.frame["target_relpath"]
        )
        expected_by_path: dict[Path, str] = {}
        for source_path, target_path, source_digest, target_digest in zip(
            source_paths,
            target_paths,
            self.frame["source_sha256"],
            self.frame["target_sha256"],
            strict=True,
        ):
            for path, digest in (
                (source_path, str(source_digest)),
                (target_path, str(target_digest)),
            ):
                previous = expected_by_path.setdefault(path, digest)
                if previous != digest:
                    raise ValueError(f"manifest assigns conflicting hashes to {path}")
        all_paths = tuple(expected_by_path)
        missing = [str(path) for path in all_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"real manifest references missing files: {missing[:3]}"
            )
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=decode_workers) as executor:
            arrays = tuple(
                executor.map(
                    lambda path: _decode_verified(
                        path, channels, expected_by_path[path]
                    ),
                    all_paths,
                )
            )
        self.decode_seconds = time.perf_counter() - started
        self.verified_file_count = len(all_paths)
        self.verified_file_bytes = sum(path.stat().st_size for path in all_paths)
        cache = dict(zip(all_paths, arrays, strict=True))
        self.sources = tuple(cache[path] for path in source_paths)
        self.targets = tuple(cache[path] for path in target_paths)
        for source_id, source, target in zip(
            self.source_ids, self.sources, self.targets, strict=True
        ):
            if source.shape != target.shape:
                raise ValueError(f"paired images differ in shape for {source_id}")

    @property
    def count(self) -> int:
        return len(self.source_ids)

    @property
    def decoded_bytes(self) -> int:
        unique = {id(value): value for value in self.sources + self.targets}
        return sum(value.nbytes for value in unique.values())

    @property
    def integrity_report(self) -> dict[str, Any]:
        return {
            "status": "PASSED",
            "partition": str(self.frame["partition"].iloc[0]),
            "independent_source_count": self.count,
            "unique_file_count": self.verified_file_count,
            "verified_file_bytes": self.verified_file_bytes,
            "decode_and_verification_seconds": self.decode_seconds,
            "algorithm": "sha256",
            "io_policy": "single threaded-read pass per unique encoded image",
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
        source_batch = np.empty(
            (batch_size, crop_size, crop_size, self.channels), dtype=np.uint8
        )
        target_batch = np.empty_like(source_batch)
        ids: list[str] = []
        crop_yx: list[tuple[int, int]] = []
        transforms: list[tuple[bool, bool, int]] = []
        for position, raw_index in enumerate(indices):
            index = int(raw_index)
            source = self.sources[index]
            target = self.targets[index]
            height, width = source.shape[:2]
            if height < crop_size or width < crop_size:
                raise ValueError(
                    f"source {self.source_ids[index]} is smaller than the crop size"
                )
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


class AsyncBatchStream:
    """Prepare deterministic cached-image batches ahead of the GPU consumer."""

    def __init__(
        self,
        dataset: MemoryCachedRealDataset,
        *,
        start_step: int,
        steps: int,
        batch_size: int,
        crop_size: int,
        data_order_seed: int,
        augmentation_seed: int,
        prefetch_batches: int,
    ) -> None:
        self.dataset = dataset
        self.start_step = start_step
        self.steps = steps
        self.batch_size = batch_size
        self.crop_size = crop_size
        self.data_order_seed = data_order_seed
        self.augmentation_seed = augmentation_seed
        self.queue: queue.Queue[HostBatch | BaseException | None] = queue.Queue(
            maxsize=prefetch_batches
        )
        self.thread = threading.Thread(target=self._produce, daemon=True)
        self.thread.start()

    def _produce(self) -> None:
        try:
            for step in range(self.start_step, self.start_step + self.steps):
                self.queue.put(
                    self.dataset.build_batch(
                        step=step,
                        batch_size=self.batch_size,
                        crop_size=self.crop_size,
                        data_order_seed=self.data_order_seed,
                        augmentation_seed=self.augmentation_seed,
                    )
                )
        except BaseException as error:
            self.queue.put(error)
        finally:
            self.queue.put(None)

    def __iter__(self) -> Iterator[HostBatch]:
        while True:
            item = self.queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item


def prefetch_to_device(
    batches: Iterator[HostBatch], *, depth: int, device: Any
) -> Iterator[DeviceBatch]:
    """Keep multiple uint8 real-image batches in asynchronous device transfer."""

    pending: deque[DeviceBatch] = deque()

    def transfer(batch: HostBatch) -> DeviceBatch:
        return DeviceBatch(
            jax.device_put(batch.source, device),
            jax.device_put(batch.target, device),
            batch.metadata,
            batch.build_seconds,
        )

    for _ in range(depth):
        try:
            pending.append(transfer(next(batches)))
        except StopIteration:
            break
    while pending:
        current = pending.popleft()
        try:
            pending.append(transfer(next(batches)))
        except StopIteration:
            pass
        yield current
