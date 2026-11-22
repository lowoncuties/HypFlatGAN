"""Materialize the prospectively frozen fastMRI knee development model view."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from hypergan_exp.data.checksums import canonical_pixel_sha256, sha256_file
from hypergan_exp.data.fastmri_knee import (
    ACCELERATION,
    ACQUISITION,
    CENTER_FRACTION,
    CROP_SHAPE,
    MASK_NAMESPACE,
    MASK_ROOT_SEED,
    NORMALIZATION_LOWER,
    NORMALIZATION_SAMPLE_STRIDE,
    NORMALIZATION_UPPER_PERCENTILE,
    SPLIT_NAMESPACE,
    assign_volume_partitions,
    center_crop,
    normalization_sample,
    normalization_upper,
    quantize_pair,
    zero_filled_input,
)

DATASET = "fastmri"
AMENDMENT = "0012-fastmri-train-only-preprocessing-freeze.md"
MANIFEST_COLUMNS = (
    "dataset",
    "sample_id",
    "source_unit_id",
    "group_id",
    "volume_id",
    "slice_index",
    "source_relpath",
    "target_relpath",
    "source_sha256",
    "target_sha256",
    "source_array_sha256",
    "target_array_sha256",
    "width",
    "height",
    "channels",
    "stratum",
    "partition",
    "fold",
    "is_original",
    "derivation_type",
)


def _load_extraction(input_root: Path) -> tuple[dict[str, Any], tuple[Path, ...]]:
    status_path = input_root / "extraction_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    required = {
        "schema": "hypergan-fastmri-train-extraction-v1",
        "status": "COMPLETED",
        "development_archive_only": True,
        "validation_archive_accessed": False,
        "test_archive_accessed": False,
        "required_acquisition": ACQUISITION,
    }
    mismatches = {
        key: {"expected": expected, "actual": status.get(key)}
        for key, expected in required.items()
        if status.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid fastMRI extraction status: {mismatches}")
    declared = {
        str(item["filename"]): str(item["volume_id"])
        for item in status.get("volumes", [])
    }
    volumes = tuple(sorted((input_root / "volumes").glob("*.h5")))
    actual = {path.name: path.stem for path in volumes}
    if not volumes or actual != declared:
        raise ValueError("extracted volume set differs from extraction status")
    return status, volumes


def _target_slice(dataset: Any, index: int) -> np.ndarray:
    target = center_crop(np.asarray(dataset[index], dtype=np.float32))
    if target.shape != CROP_SHAPE or not np.isfinite(target).all():
        raise FloatingPointError("fastMRI target slice is invalid")
    if np.any(target < 0.0):
        raise ValueError("fastMRI magnitude target contains negative values")
    return target


def _normalization_values(
    volumes: tuple[Path, ...], partitions: dict[str, str]
) -> np.ndarray:
    pieces: list[np.ndarray] = []
    for path in volumes:
        if partitions[path.stem] != "train":
            continue
        with h5py.File(path, "r") as handle:
            targets = handle["reconstruction_esc"]
            for slice_index in range(int(targets.shape[0])):
                pieces.append(
                    normalization_sample(_target_slice(targets, slice_index))
                )
    if not pieces:
        raise ValueError("training partition yielded no normalization samples")
    return np.concatenate(pieces).astype(np.float32, copy=False)


def _canonical_manifest_hash(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for row in frame.loc[:, MANIFEST_COLUMNS].to_dict(orient="records"):
        digest.update(
            (
                json.dumps(row, allow_nan=False, separators=(",", ":"), sort_keys=True)
                + "\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def _save_png(path: Path, array: np.ndarray) -> str:
    if array.dtype != np.uint8 or array.shape != CROP_SHAPE:
        raise ValueError("fastMRI PNG payload must be one 320-square uint8 image")
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, format="PNG", compress_level=1)
    return sha256_file(path)


def prepare_development_data(
    *, input_root: Path, output_root: Path
) -> dict[str, Any]:
    """Build all train/checkpoint-validation pairs without locked-data access."""

    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"preparation output already exists: {output_root}")
    extraction, volumes = _load_extraction(input_root)
    volume_ids = tuple(path.stem for path in volumes)
    partitions = assign_volume_partitions(volume_ids)
    if set(partitions.values()) != {"train", "validation"}:
        raise ValueError("volume split lacks a development partition")

    project_root = Path(__file__).resolve().parents[3]
    amendment_path = project_root / "protocols" / "amendments" / AMENDMENT
    if not amendment_path.is_file():
        raise FileNotFoundError(f"missing preprocessing amendment: {amendment_path}")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.pending.", dir=output_root.parent)
    )
    started = time.perf_counter()
    completed = False
    try:
        samples = _normalization_values(volumes, partitions)
        upper = normalization_upper(samples)
        normalization_report = {
            "schema": "hypergan-fastmri-training-normalization-v1",
            "status": "FROZEN",
            "source_partition": "train",
            "validation_pixels_accessed": False,
            "locked_official_validation_archive_accessed": False,
            "lower": NORMALIZATION_LOWER,
            "upper": upper,
            "upper_percentile": NORMALIZATION_UPPER_PERCENTILE,
            "quantile_method": "linear",
            "sample_stride_yx": [
                NORMALIZATION_SAMPLE_STRIDE,
                NORMALIZATION_SAMPLE_STRIDE,
            ],
            "samples_per_slice": int(
                (CROP_SHAPE[0] // NORMALIZATION_SAMPLE_STRIDE)
                * (CROP_SHAPE[1] // NORMALIZATION_SAMPLE_STRIDE)
            ),
            "sample_count": int(samples.size),
            "sample_array_sha256": canonical_pixel_sha256(samples),
            "volume_partitions": dict(sorted(partitions.items())),
            "split_namespace": SPLIT_NAMESPACE,
            "extraction_archive_sha256": extraction["archive_sha256"],
            "preprocessing_source_sha256": sha256_file(Path(__file__).resolve()),
            "primitive_source_sha256": sha256_file(
                project_root / "src/hypergan_exp/data/fastmri_knee.py"
            ),
            "amendment_sha256": sha256_file(amendment_path),
            "numpy_version": np.__version__,
        }
        normalization_path = temporary / "normalization.json"
        normalization_path.write_text(
            json.dumps(
                normalization_report, allow_nan=False, indent=2, sort_keys=True
            )
            + "\n",
            encoding="utf-8",
        )

        rows: list[dict[str, Any]] = []
        partition_slices: Counter[str] = Counter()
        for volume_number, path in enumerate(volumes, start=1):
            volume_id = path.stem
            partition = partitions[volume_id]
            with h5py.File(path, "r") as handle:
                acquisition = handle.attrs.get("acquisition")
                if isinstance(acquisition, bytes):
                    acquisition = acquisition.decode("utf-8")
                if str(acquisition) != ACQUISITION:
                    raise ValueError(f"acquisition changed after extraction: {path}")
                kspaces = handle["kspace"]
                targets = handle["reconstruction_esc"]
                if kspaces.shape[0] != targets.shape[0]:
                    raise ValueError(f"slice count mismatch in {path.name}")
                for slice_index in range(int(kspaces.shape[0])):
                    target = _target_slice(targets, slice_index)
                    source, _mask = zero_filled_input(
                        np.asarray(kspaces[slice_index]),
                        volume_id=volume_id,
                        slice_index=slice_index,
                    )
                    source_u8, target_u8 = quantize_pair(
                        source,
                        target,
                        lower=NORMALIZATION_LOWER,
                        upper=upper,
                    )
                    sample_id = f"{volume_id}-slice{slice_index:03d}"
                    source_relative = Path(
                        "images",
                        partition,
                        "source",
                        volume_id,
                        f"{slice_index:03d}.png",
                    )
                    target_relative = Path(
                        "images",
                        partition,
                        "target",
                        volume_id,
                        f"{slice_index:03d}.png",
                    )
                    source_sha256 = _save_png(temporary / source_relative, source_u8)
                    target_sha256 = _save_png(temporary / target_relative, target_u8)
                    rows.append(
                        {
                            "dataset": DATASET,
                            "sample_id": sample_id,
                            "source_unit_id": sample_id,
                            "group_id": volume_id,
                            "volume_id": volume_id,
                            "slice_index": slice_index,
                            "source_relpath": source_relative.as_posix(),
                            "target_relpath": target_relative.as_posix(),
                            "source_sha256": source_sha256,
                            "target_sha256": target_sha256,
                            "source_array_sha256": canonical_pixel_sha256(source_u8),
                            "target_array_sha256": canonical_pixel_sha256(target_u8),
                            "width": CROP_SHAPE[1],
                            "height": CROP_SHAPE[0],
                            "channels": 1,
                            "stratum": ACQUISITION,
                            "partition": partition,
                            "fold": -1,
                            "is_original": False,
                            "derivation_type": (
                                "mask4_cf0.08_seed271828_ifft2c_magnitude_crop320_"
                                "global_train_p99.5_u8"
                            ),
                        }
                    )
                    partition_slices[partition] += 1
            elapsed = time.perf_counter() - started
            print(
                f"fastMRI derivation: volume={volume_number}/{len(volumes)} "
                f"slices={len(rows)} rate={len(rows) / elapsed:.3f}/s",
                flush=True,
            )

        frame = pd.DataFrame(rows).sort_values("sample_id").reset_index(drop=True)
        if frame.empty or frame["sample_id"].duplicated().any():
            raise ValueError("derived fastMRI manifest has invalid sample identifiers")
        by_volume = frame.groupby("volume_id")["partition"].nunique()
        if int(by_volume.max()) != 1:
            raise ValueError("a fastMRI volume crosses development partitions")
        manifest_path = temporary / "development_manifest.parquet"
        frame.loc[:, MANIFEST_COLUMNS].to_parquet(manifest_path, index=False)
        frame.loc[:, MANIFEST_COLUMNS].to_csv(
            temporary / "development_manifest.csv", index=False
        )
        elapsed = time.perf_counter() - started
        report = {
            "schema": "hypergan-fastmri-development-preparation-v1",
            "status": "COMPLETED",
            "dataset": DATASET,
            "acquisition": ACQUISITION,
            "eligible_volumes": len(volumes),
            "partition_volumes": dict(Counter(partitions.values())),
            "partition_slices": dict(partition_slices),
            "total_slices": len(frame),
            "volume_disjoint": True,
            "patient_disjoint_claimed": False,
            "all_official_train_slices_included": True,
            "locked_official_validation_archive_accessed": False,
            "challenge_test_archive_accessed": False,
            "archive_sha256": extraction["archive_sha256"],
            "extraction_status_sha256": sha256_file(
                input_root / "extraction_status.json"
            ),
            "normalization_path": "normalization.json",
            "normalization_sha256": sha256_file(normalization_path),
            "manifest_path": "development_manifest.parquet",
            "manifest_sha256": sha256_file(manifest_path),
            "logical_manifest_sha256": _canonical_manifest_hash(frame),
            "mask": {
                "namespace": MASK_NAMESPACE,
                "root_seed": MASK_ROOT_SEED,
                "acceleration": ACCELERATION,
                "center_fraction": CENTER_FRACTION,
            },
            "crop_shape": list(CROP_SHAPE),
            "elapsed_seconds": elapsed,
            "slices_per_second": len(frame) / elapsed,
            "software": {
                "python_platform": platform.platform(),
                "h5py": h5py.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "preprocessing_source_sha256": sha256_file(Path(__file__).resolve()),
            "primitive_source_sha256": sha256_file(
                project_root / "src/hypergan_exp/data/fastmri_knee.py"
            ),
            "amendment_sha256": sha256_file(amendment_path),
        }
        (temporary / "preparation_status.json").write_text(
            json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output_root)
        completed = True
        return report
    finally:
        if not completed and temporary.exists():
            failure = temporary.with_name(
                temporary.name + time.strftime(".failed.%Y%m%dT%H%M%SZ", time.gmtime())
            )
            temporary.replace(failure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    result = prepare_development_data(
        input_root=args.input_root,
        output_root=args.output_root,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
