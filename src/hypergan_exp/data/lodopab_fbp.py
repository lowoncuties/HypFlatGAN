"""Derive immutable LoDoPaB development FBP images from real observations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import astra
import h5py
import numpy as np
import odl

from hypergan_exp.data.checksums import sha256_file

PARTITION_LENGTHS = {"train": 35820, "validation": 3522, "test": 3553}
PARTITION_PATIENTS = {"train": 632, "validation": 60, "test": 60}
FILTER_TYPE = "Hann"
FREQUENCY_SCALING = 0.641
IMAGE_SHAPE = (362, 362)
OBSERVATION_SHAPE = (1000, 513)
SAMPLES_PER_SHARD = 128
DOMAIN_MINIMUM = (-0.13, -0.13)
DOMAIN_MAXIMUM = (0.13, 0.13)


def _set_gpu_phase(phase: str) -> None:
    marker = os.environ.get("HYPERGAN_GPU_PHASE_FILE")
    if marker:
        target = Path(marker)
        pending = target.with_suffix(target.suffix + ".pending")
        pending.write_text(phase + "\n", encoding="utf-8")
        pending.replace(target)


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _read_status(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if len(row) != 2 or row[0] in result:
                raise ValueError(f"invalid extraction status row: {row}")
            result[row[0]] = row[1]
    return result


def _patient_ids(path: Path, partition: str) -> list[int]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    if any(len(row) != 1 or not row[0].isdigit() for row in rows):
        raise ValueError(f"invalid patient-ID row in {path}")
    values = [int(row[0]) for row in rows]
    if len(values) != PARTITION_LENGTHS[partition]:
        raise ValueError(f"patient-ID sample count mismatch for {partition}")
    if len(set(values)) != PARTITION_PATIENTS[partition]:
        raise ValueError(f"patient count mismatch for {partition}")
    return values


def _build_fbp(backend: str) -> Any:
    domain = odl.uniform_discr(
        DOMAIN_MINIMUM,
        DOMAIN_MAXIMUM,
        IMAGE_SHAPE,
        dtype=np.float32,
    )
    geometry = odl.tomo.parallel_beam_geometry(
        domain,
        num_angles=OBSERVATION_SHAPE[0],
        det_shape=(OBSERVATION_SHAPE[1],),
    )
    ray_transform = odl.tomo.RayTransform(domain, geometry, impl=backend)
    return odl.tomo.fbp_op(
        ray_transform,
        padding=True,
        filter_type=FILTER_TYPE,
        frequency_scaling=FREQUENCY_SCALING,
    )


def _validate_cuda_backend(backend: str) -> None:
    if backend != "astra_cuda":
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise RuntimeError(
            "astra_cuda preparation requires exactly one explicit visible GPU"
        )
    import astra

    if not astra.use_cuda():
        raise RuntimeError("ASTRA reports that CUDA is unavailable")


def _safe_psnr(prediction: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((prediction - target) ** 2, dtype=np.float64))
    return math.inf if mse == 0.0 else 10.0 * math.log10(1.0 / mse)


def _software_report() -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[3]
    constraints = project_root / "constraints/lodopab-prep-py311.txt"
    if not constraints.is_file():
        raise FileNotFoundError(f"missing LoDoPaB runtime constraints: {constraints}")
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "constraints_path": str(constraints),
        "constraints_sha256": sha256_file(constraints),
        "derivation_source_sha256": sha256_file(Path(__file__).resolve()),
        "versions": {
            "astra-toolbox": astra.__version__,
            "h5py": h5py.__version__,
            "numpy": np.__version__,
            "odl": odl.__version__,
            "setuptools": importlib.metadata.version("setuptools"),
        },
    }


def derive_fbp(
    *,
    input_root: Path,
    output_root: Path,
    partition: str,
    backend: str,
    maximum_shards: int | None,
    locked_test_context: dict[str, str] | None = None,
) -> dict[str, Any]:
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if partition not in PARTITION_LENGTHS:
        raise ValueError("unknown LoDoPaB partition")
    is_locked_test = partition == "test"
    if is_locked_test and (
        not isinstance(locked_test_context, dict)
        or locked_test_context.get("status") != "AUTHORIZED_AND_STARTED"
        or not locked_test_context.get("training_freeze_sha256")
    ):
        raise PermissionError("test FBP requires a started frozen materialization")
    if not is_locked_test and locked_test_context is not None:
        raise ValueError("locked-test context may authorize only the test partition")
    if output_root.exists():
        raise FileExistsError(f"output already exists: {output_root}")
    status = _read_status(input_root / "extraction_status.tsv")
    if status.get("status") != "COMPLETED":
        raise ValueError("LoDoPaB extraction is not complete")
    if is_locked_test:
        if (
            status.get("partitions") != "test"
            or status.get("test_payload_extracted") != "true"
            or status.get("training_freeze_sha256")
            != locked_test_context["training_freeze_sha256"]
        ):
            raise ValueError("test extraction does not match its frozen authorization")
    elif status.get("test_payload_extracted") != "false":
        raise ValueError("test payload must not exist in development extraction")
    if maximum_shards is not None and maximum_shards <= 0:
        raise ValueError("maximum_shards must be positive")
    _validate_cuda_backend(backend)

    total_samples = PARTITION_LENGTHS[partition]
    total_shards = (total_samples + SAMPLES_PER_SHARD - 1) // SAMPLES_PER_SHARD
    shards_to_process = (
        total_shards if maximum_shards is None else min(maximum_shards, total_shards)
    )
    patient_ids = _patient_ids(
        input_root / f"patient_ids_rand_{partition}.csv", partition
    )
    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.pending.", dir=output_root.parent)
    )
    started = time.perf_counter()
    completed = False
    try:
        _set_gpu_phase("COMPILE")
        fbp_operator = _build_fbp(backend)
        _set_gpu_phase("TRAINING")
        manifest_path = temporary / "sample_manifest.csv"
        diagnostics_path = temporary / "sample_diagnostics.jsonl"
        manifest_fields = (
            "dataset",
            "partition",
            "sample_index",
            "sample_id",
            "patient_id",
            "source_shard",
            "source_shard_index",
            "target_shard",
            "target_shard_index",
            "observation_array_sha256",
            "fbp_array_sha256",
            "target_array_sha256",
        )
        processed_samples = 0
        finite = True
        below_zero = 0
        above_one = 0
        pixel_count = 0
        global_minimum = math.inf
        global_maximum = -math.inf
        psnr_raw_sum = 0.0
        psnr_clipped_sum = 0.0
        shard_reports: list[dict[str, Any]] = []
        with (
            manifest_path.open("x", newline="", encoding="utf-8") as manifest_stream,
            diagnostics_path.open("x", encoding="utf-8") as diagnostics_stream,
        ):
            writer = csv.DictWriter(manifest_stream, fieldnames=manifest_fields)
            writer.writeheader()
            for shard_index in range(shards_to_process):
                observation_name = f"observation_{partition}_{shard_index:03d}.hdf5"
                target_name = f"ground_truth_{partition}_{shard_index:03d}.hdf5"
                output_name = f"fbp_{partition}_{shard_index:03d}.hdf5"
                observation_path = input_root / observation_name
                target_path = input_root / target_name
                output_path = temporary / output_name
                valid = min(
                    SAMPLES_PER_SHARD,
                    total_samples - shard_index * SAMPLES_PER_SHARD,
                )
                with (
                    h5py.File(observation_path, "r") as observation_file,
                    h5py.File(target_path, "r") as target_file,
                    h5py.File(output_path, "x") as output_file,
                ):
                    observations = observation_file["data"]
                    targets = target_file["data"]
                    if observations.shape != (valid, *OBSERVATION_SHAPE):
                        raise ValueError(
                            f"unexpected observation shape in {observation_name}: "
                            f"{observations.shape}"
                        )
                    if targets.shape[0] < valid or targets.shape[1:] != IMAGE_SHAPE:
                        raise ValueError(
                            f"unexpected target shape in {target_name}: {targets.shape}"
                        )
                    if observations.dtype != np.float32 or targets.dtype != np.float32:
                        raise ValueError("LoDoPaB arrays must be float32")
                    output_data = output_file.create_dataset(
                        "data",
                        shape=(valid, *IMAGE_SHAPE),
                        dtype=np.float32,
                        chunks=(1, *IMAGE_SHAPE),
                    )
                    output_file.attrs["partition"] = partition
                    output_file.attrs["backend"] = backend
                    output_file.attrs["filter_type"] = FILTER_TYPE
                    output_file.attrs["frequency_scaling"] = FREQUENCY_SCALING
                    for local_index in range(valid):
                        sample_index = shard_index * SAMPLES_PER_SHARD + local_index
                        observation = np.asarray(
                            observations[local_index], dtype=np.float32
                        )
                        target = np.asarray(targets[local_index], dtype=np.float32)
                        reconstruction = np.asarray(
                            fbp_operator(observation), dtype=np.float32
                        )
                        sample_finite = bool(
                            np.all(np.isfinite(observation))
                            and np.all(np.isfinite(target))
                            and np.all(np.isfinite(reconstruction))
                        )
                        if not sample_finite:
                            raise FloatingPointError(
                                "non-finite CT derivation at "
                                f"{partition} {sample_index}"
                            )
                        clipped = np.clip(reconstruction, 0.0, 1.0)
                        output_data[local_index] = reconstruction
                        local_below = int(np.count_nonzero(reconstruction < 0.0))
                        local_above = int(np.count_nonzero(reconstruction > 1.0))
                        local_pixels = reconstruction.size
                        local_raw_psnr = (
                            0.0
                            if is_locked_test
                            else _safe_psnr(reconstruction, target)
                        )
                        local_clipped_psnr = (
                            0.0 if is_locked_test else _safe_psnr(clipped, target)
                        )
                        local_minimum = float(reconstruction.min())
                        local_maximum = float(reconstruction.max())
                        finite = finite and sample_finite
                        below_zero += local_below
                        above_one += local_above
                        pixel_count += local_pixels
                        global_minimum = min(global_minimum, local_minimum)
                        global_maximum = max(global_maximum, local_maximum)
                        psnr_raw_sum += local_raw_psnr
                        psnr_clipped_sum += local_clipped_psnr
                        sample_id = f"{partition}-{sample_index:05d}"
                        writer.writerow(
                            {
                                "dataset": "lodopab_ct_exploratory",
                                "partition": partition,
                                "sample_index": sample_index,
                                "sample_id": sample_id,
                                "patient_id": patient_ids[sample_index],
                                "source_shard": output_name,
                                "source_shard_index": local_index,
                                "target_shard": target_name,
                                "target_shard_index": local_index,
                                "observation_array_sha256": _array_sha256(observation),
                                "fbp_array_sha256": _array_sha256(reconstruction),
                                "target_array_sha256": _array_sha256(target),
                            }
                        )
                        diagnostic = {
                            "sample_id": sample_id,
                            "patient_id": patient_ids[sample_index],
                            "minimum": local_minimum,
                            "maximum": local_maximum,
                            "fraction_below_zero": local_below / local_pixels,
                            "fraction_above_one": local_above / local_pixels,
                            "all_finite": sample_finite,
                        }
                        if not is_locked_test:
                            diagnostic.update(
                                {
                                    "psnr_raw_db": local_raw_psnr,
                                    "psnr_clipped_db": local_clipped_psnr,
                                }
                            )
                        diagnostics_stream.write(
                            json.dumps(
                                diagnostic,
                                allow_nan=False,
                                separators=(",", ":"),
                                sort_keys=True,
                            )
                            + "\n"
                        )
                        processed_samples += 1
                shard_reports.append(
                    {
                        "shard": output_name,
                        "samples": valid,
                        "sha256": sha256_file(output_path),
                    }
                )
                elapsed = time.perf_counter() - started
                print(
                    f"FBP {partition}: shard {shard_index + 1}/{shards_to_process}, "
                    f"samples={processed_samples}, "
                    f"rate={processed_samples / elapsed:.3f}/s",
                    flush=True,
                )

        complete_partition = shards_to_process == total_shards
        elapsed = time.perf_counter() - started
        summary = {
            "schema": "hypergan-lodopab-fbp-derivation-v2",
            "status": "COMPLETED" if complete_partition else "COMPLETED_PROFILE",
            "dataset": "lodopab_ct_exploratory",
            "partition": partition,
            "complete_partition": complete_partition,
            "processed_shards": shards_to_process,
            "total_shards": total_shards,
            "processed_samples": processed_samples,
            "total_partition_samples": total_samples,
            "unique_processed_patients": len(set(patient_ids[:processed_samples])),
            "backend": backend,
            "software": _software_report(),
            "geometry": {
                "domain_minimum_m": list(DOMAIN_MINIMUM),
                "domain_maximum_m": list(DOMAIN_MAXIMUM),
                "image_shape": list(IMAGE_SHAPE),
                "observation_shape": list(OBSERVATION_SHAPE),
                "angles": 1000,
                "detector_bins": 513,
            },
            "fbp": {
                "filter_type": FILTER_TYPE,
                "frequency_scaling": FREQUENCY_SCALING,
                "padding": True,
                "raw_values_preserved": True,
            },
            "diagnostics": {
                "all_finite": finite,
                "minimum": global_minimum,
                "maximum": global_maximum,
                "fraction_below_zero": below_zero / pixel_count,
                "fraction_above_one": above_one / pixel_count,
                **(
                    {}
                    if is_locked_test
                    else {
                        "mean_psnr_raw_db": psnr_raw_sum / processed_samples,
                        "mean_psnr_clipped_db": psnr_clipped_sum / processed_samples,
                    }
                ),
            },
            "elapsed_seconds": elapsed,
            "samples_per_second": processed_samples / elapsed,
            "input_extraction_status_sha256": sha256_file(
                input_root / "extraction_status.tsv"
            ),
            "sample_manifest_sha256": sha256_file(manifest_path),
            "sample_diagnostics_sha256": sha256_file(diagnostics_path),
            "shards": shard_reports,
            "test_payload_accessed": is_locked_test,
            "model_inference_performed": False,
            "metrics_computed": not is_locked_test,
            "visualization_performed": False,
            "training_freeze_sha256": (
                locked_test_context["training_freeze_sha256"]
                if is_locked_test
                else None
            ),
        }
        (temporary / "derivation_status.json").write_text(
            json.dumps(summary, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        _set_gpu_phase("TEARDOWN")
        temporary.replace(output_root)
        completed = True
        return summary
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
    parser.add_argument("--partition", required=True, choices=("train", "validation"))
    parser.add_argument(
        "--backend",
        required=True,
        choices=("astra_cpu", "astra_cuda", "skimage"),
    )
    parser.add_argument("--maximum-shards", type=int)
    args = parser.parse_args()
    result = derive_fbp(
        input_root=args.input_root,
        output_root=args.output_root,
        partition=args.partition,
        backend=args.backend,
        maximum_shards=args.maximum_shards,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
