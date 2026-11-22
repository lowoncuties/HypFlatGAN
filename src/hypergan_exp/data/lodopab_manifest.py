"""Freeze a patient-grouped manifest for derived LoDoPaB development data."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_text_exclusive

DATASET = "lodopab_ct_exploratory"
PARTITION_COUNTS = {"train": 35820, "validation": 3522, "test": 3553}
PATIENT_COUNTS = {"train": 632, "validation": 60, "test": 60}
ARRAY_HASH = re.compile(r"^[0-9a-f]{64}$")
MODEL_VIEW_POLICY = (
    "clip float32 source and target independently to [0,1], multiply by 255, "
    "round to nearest integer, and cast to uint8; immutable raw HDF5 is retained"
)
MANIFEST_COLUMNS = (
    "dataset",
    "sample_id",
    "sample_index",
    "source_unit_id",
    "group_id",
    "patient_id",
    "source_relpath",
    "target_relpath",
    "source_shard_index",
    "target_shard_index",
    "observation_array_sha256",
    "source_array_sha256",
    "target_array_sha256",
    "source_shard_sha256",
    "target_shard_sha256",
    "width",
    "height",
    "channels",
    "partition",
    "fold",
    "is_original",
    "derivation_type",
    "model_view_policy",
)


def _read_status(
    root: Path, partition: str, training_freeze_sha256: str | None = None
) -> dict[str, Any]:
    path = root / "derivation_status.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing {partition} derivation status: {path}")
    status = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "schema": "hypergan-lodopab-fbp-derivation-v2",
        "status": "COMPLETED",
        "dataset": DATASET,
        "partition": partition,
        "complete_partition": True,
        "processed_samples": PARTITION_COUNTS[partition],
        "total_partition_samples": PARTITION_COUNTS[partition],
        "unique_processed_patients": PATIENT_COUNTS[partition],
        "test_payload_accessed": partition == "test",
    }
    mismatches = {
        key: {"expected": expected, "actual": status.get(key)}
        for key, expected in required.items()
        if status.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid {partition} derivation status: {mismatches}")
    if partition == "test" and (
        not training_freeze_sha256
        or status.get("training_freeze_sha256") != training_freeze_sha256
        or status.get("model_inference_performed") is not False
        or status.get("metrics_computed") is not False
        or status.get("visualization_performed") is not False
    ):
        raise ValueError("test derivation was not produced by the frozen data path")
    manifest = root / "sample_manifest.csv"
    if sha256_file(manifest) != status.get("sample_manifest_sha256"):
        raise ValueError(f"{partition} sample-manifest hash mismatch")
    return status


def _require_within(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"path is outside the declared data root: {path}") from error


def _validate_array_hashes(frame: pd.DataFrame, partition: str) -> None:
    for column in (
        "observation_array_sha256",
        "fbp_array_sha256",
        "target_array_sha256",
    ):
        invalid = [
            value
            for value in frame[column].astype(str)
            if not ARRAY_HASH.fullmatch(value)
        ]
        if invalid:
            raise ValueError(f"invalid {column} in {partition} manifest")


def _load_partition(
    *,
    data_root: Path,
    extraction_root: Path,
    derived_root: Path,
    partition: str,
    status: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    source_expected = {
        str(item["shard"]): str(item["sha256"]) for item in status["shards"]
    }
    expected_shards = (PARTITION_COUNTS[partition] + 127) // 128
    if len(source_expected) != expected_shards:
        raise ValueError(f"unexpected FBP shard count for {partition}")

    frame = pd.read_csv(derived_root / "sample_manifest.csv")
    required_columns = {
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
    }
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"{partition} sample manifest lacks columns: {missing}")
    if len(frame) != PARTITION_COUNTS[partition]:
        raise ValueError(f"unexpected sample count for {partition}")
    if set(frame["dataset"].astype(str)) != {DATASET} or set(
        frame["partition"].astype(str)
    ) != {partition}:
        raise ValueError(f"dataset or partition mismatch in {partition} manifest")
    indices = frame["sample_index"].astype(int).tolist()
    if indices != list(range(PARTITION_COUNTS[partition])):
        raise ValueError(f"sample indices are not contiguous for {partition}")
    expected_ids = [f"{partition}-{index:05d}" for index in indices]
    if frame["sample_id"].astype(str).tolist() != expected_ids:
        raise ValueError(f"sample identifiers are not canonical for {partition}")
    patients = {int(value) for value in frame["patient_id"]}
    if len(patients) != PATIENT_COUNTS[partition]:
        raise ValueError(f"unexpected patient count for {partition}")
    _validate_array_hashes(frame, partition)

    source_actual: dict[str, str] = {}
    for name, expected in sorted(source_expected.items()):
        path = derived_root / name
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"derived FBP shard hash mismatch: {path}")
        source_actual[name] = actual

    target_actual = {
        name: sha256_file(extraction_root / name)
        for name in sorted(set(frame["target_shard"].astype(str)))
    }
    rows: list[dict[str, Any]] = []
    for record in frame.to_dict(orient="records"):
        sample_id = str(record["sample_id"])
        patient_id = str(int(record["patient_id"]))
        source_name = str(record["source_shard"])
        target_name = str(record["target_shard"])
        rows.append(
            {
                "dataset": DATASET,
                "sample_id": sample_id,
                "sample_index": int(record["sample_index"]),
                "source_unit_id": sample_id,
                "group_id": f"patient-{int(patient_id):03d}",
                "patient_id": patient_id,
                "source_relpath": _require_within(
                    derived_root / source_name, data_root
                ),
                "target_relpath": _require_within(
                    extraction_root / target_name, data_root
                ),
                "source_shard_index": int(record["source_shard_index"]),
                "target_shard_index": int(record["target_shard_index"]),
                "observation_array_sha256": str(record["observation_array_sha256"]),
                "source_array_sha256": str(record["fbp_array_sha256"]),
                "target_array_sha256": str(record["target_array_sha256"]),
                "source_shard_sha256": source_actual[source_name],
                "target_shard_sha256": target_actual[target_name],
                "width": 362,
                "height": 362,
                "channels": 1,
                "partition": partition,
                "fold": -1,
                "is_original": False,
                "derivation_type": "fbp_hann_frequency_scaling_0.641_astra_cpu",
                "model_view_policy": MODEL_VIEW_POLICY,
            }
        )
    return rows, source_actual, target_actual


def _cross_partition_duplicates(
    frame: pd.DataFrame, column: str
) -> list[dict[str, Any]]:
    findings = []
    for digest, group in frame.groupby(column, sort=True):
        partitions = sorted(set(group["partition"].astype(str)))
        if len(partitions) > 1:
            findings.append(
                {
                    "sha256": str(digest),
                    "partitions": partitions,
                    "sample_ids": sorted(group["sample_id"].astype(str)),
                }
            )
    return findings


def _canonical_hash(rows: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(
            (
                json.dumps(row, allow_nan=False, separators=(",", ":"), sort_keys=True)
                + "\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def freeze_manifest(
    *,
    data_root: Path,
    extraction_root: Path,
    train_root: Path,
    validation_root: Path,
    output: Path,
    report: Path,
) -> dict[str, Any]:
    roots = {
        "data": data_root.resolve(),
        "extraction": extraction_root.resolve(),
        "train": train_root.resolve(),
        "validation": validation_root.resolve(),
    }
    output = output.resolve()
    report = report.resolve()
    csv_output = output.with_suffix(".csv")
    if output.suffix != ".parquet":
        raise ValueError("manifest output must have a .parquet suffix")
    if report.suffix != ".json" or report.parent != output.parent:
        raise ValueError("report must be JSON in the manifest output directory")
    if any(path.exists() for path in (output, csv_output, report)):
        raise FileExistsError("manifest outputs must be new paths")
    extraction_status = roots["extraction"] / "extraction_status.tsv"
    status_text = extraction_status.read_text(encoding="utf-8")
    extraction_is_complete = "status\tCOMPLETED\n" in status_text
    test_is_sealed = "test_payload_extracted\tfalse\n" in status_text
    if not extraction_is_complete or not test_is_sealed:
        raise ValueError("development extraction is incomplete or exposes test data")

    statuses = {
        partition: _read_status(roots[partition], partition)
        for partition in ("train", "validation")
    }
    if (
        statuses["train"]["geometry"] != statuses["validation"]["geometry"]
        or statuses["train"]["fbp"] != statuses["validation"]["fbp"]
    ):
        raise ValueError("train and validation use different reconstruction operators")

    rows: list[dict[str, Any]] = []
    shard_counts: dict[str, dict[str, int]] = {}
    for partition in ("train", "validation"):
        partition_rows, sources, targets = _load_partition(
            data_root=roots["data"],
            extraction_root=roots["extraction"],
            derived_root=roots[partition],
            partition=partition,
            status=statuses[partition],
        )
        rows.extend(partition_rows)
        shard_counts[partition] = {"source": len(sources), "target": len(targets)}

    frame = pd.DataFrame(rows).loc[:, MANIFEST_COLUMNS]
    patient_partitions = frame.groupby("patient_id")["partition"].nunique()
    crossing_patients = sorted(patient_partitions[patient_partitions > 1].index)
    duplicate_findings = {
        column: _cross_partition_duplicates(frame, column)
        for column in ("source_array_sha256", "target_array_sha256")
    }
    if crossing_patients:
        raise ValueError(f"patients cross partitions: {crossing_patients[:5]}")
    if any(duplicate_findings.values()):
        raise ValueError("exact CT arrays cross train and validation partitions")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.stem}.pending.", dir=output.parent)
    )
    completed = False
    try:
        pending_parquet = temporary / output.name
        pending_csv = temporary / csv_output.name
        pending_report = temporary / report.name
        frame.to_parquet(pending_parquet, index=False)
        frame.to_csv(pending_csv, index=False)
        result = {
            "schema": "hypergan-lodopab-development-manifest-freeze-v1",
            "status": "PASSED",
            "dataset": DATASET,
            "partitions": {
                key: int(value)
                for key, value in frame["partition"].value_counts().sort_index().items()
            },
            "nested_slice_count": len(frame),
            "independent_patient_count": int(frame["patient_id"].nunique()),
            "patient_counts": {
                key: int(value)
                for key, value in frame.groupby("partition")["patient_id"]
                .nunique()
                .sort_index()
                .items()
            },
            "inferential_unit": "patient_id",
            "nested_unit": "sample_id (axial slice)",
            "patient_cross_partition_count": 0,
            "cross_partition_exact_duplicates": duplicate_findings,
            "shard_counts": shard_counts,
            "geometry": statuses["train"]["geometry"],
            "fbp": statuses["train"]["fbp"],
            "model_view_policy": MODEL_VIEW_POLICY,
            "test_payload_included": False,
            "lineage": {
                "extraction_status_sha256": sha256_file(extraction_status),
                "train_derivation_status_sha256": sha256_file(
                    roots["train"] / "derivation_status.json"
                ),
                "validation_derivation_status_sha256": sha256_file(
                    roots["validation"] / "derivation_status.json"
                ),
            },
            "manifest_canonical_sha256": _canonical_hash(rows),
            "manifest_parquet_sha256": sha256_file(pending_parquet),
            "manifest_csv_sha256": sha256_file(pending_csv),
        }
        pending_report.write_text(
            json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        pending_parquet.replace(output)
        pending_csv.replace(csv_output)
        pending_report.replace(report)
        temporary.rmdir()
        completed = True
        return result
    finally:
        if not completed and temporary.exists():
            failed = temporary.with_name(
                temporary.name + time.strftime(".failed.%Y%m%dT%H%M%SZ", time.gmtime())
            )
            temporary.replace(failed)


def freeze_test_manifest(
    *,
    data_root: Path,
    extraction_root: Path,
    test_root: Path,
    training_manifest: Path,
    output: Path,
    leakage_report: Path,
    training_freeze_sha256: str,
) -> dict[str, Any]:
    """Bind the frozen test derivation without computing or exposing a metric."""

    data_root = data_root.resolve()
    extraction_root = extraction_root.resolve()
    test_root = test_root.resolve()
    training_manifest = training_manifest.resolve()
    output = output.resolve()
    leakage_report = leakage_report.resolve()
    csv_output = output.with_suffix(".csv")
    if output.suffix != ".parquet" or leakage_report.suffix != ".md":
        raise ValueError("test manifest must be Parquet and leakage report Markdown")
    if any(path.exists() for path in (output, csv_output, leakage_report)):
        raise FileExistsError("locked-test manifest outputs must be new paths")
    status = _read_status(test_root, "test", training_freeze_sha256)
    rows, source_hashes, target_hashes = _load_partition(
        data_root=data_root,
        extraction_root=extraction_root,
        derived_root=test_root,
        partition="test",
        status=status,
    )
    frame = pd.DataFrame(rows).loc[:, MANIFEST_COLUMNS]
    if len(frame) != PARTITION_COUNTS["test"]:
        raise ValueError("locked LoDoPaB test manifest has the wrong slice count")
    if frame["patient_id"].nunique() != PATIENT_COUNTS["test"]:
        raise ValueError("locked LoDoPaB test manifest has the wrong patient count")
    training = pd.read_parquet(training_manifest)
    required_training = {"patient_id", "source_array_sha256", "target_array_sha256"}
    if not required_training.issubset(training.columns):
        raise ValueError("LoDoPaB final-training manifest lacks lineage columns")
    if set(training["patient_id"].astype(str)) & set(frame["patient_id"].astype(str)):
        raise ValueError("LoDoPaB patient crosses final train and test")
    source_overlap = set(training["source_array_sha256"].astype(str)) & set(
        frame["source_array_sha256"].astype(str)
    )
    target_overlap = set(training["target_array_sha256"].astype(str)) & set(
        frame["target_array_sha256"].astype(str)
    )
    if source_overlap or target_overlap:
        raise ValueError("exact LoDoPaB array crosses final train and test")
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output, index=False)
    frame.to_csv(csv_output, index=False)
    write_text_exclusive(
        leakage_report,
        "# LoDoPaB locked-test leakage gate\n\n"
        "- Test patients: 60\n"
        "- Test slices: 3,553\n"
        "- Patients crossing final train/test: 0\n"
        "- Exact source arrays crossing final train/test: 0\n"
        "- Exact target arrays crossing final train/test: 0\n"
        "- Model inference or quality metrics: no\n"
        "- Visualization: no\n",
    )
    return {
        "schema": "hypergan-lodopab-locked-test-manifest-v1",
        "status": "COMPLETED",
        "dataset": DATASET,
        "training_freeze_sha256": training_freeze_sha256,
        "manifest_path": str(output),
        "manifest_sha256": sha256_file(output),
        "manifest_csv_sha256": sha256_file(csv_output),
        "leakage_report_path": str(leakage_report),
        "leakage_report_sha256": sha256_file(leakage_report),
        "test_slices": len(frame),
        "test_patients": int(frame["patient_id"].nunique()),
        "source_shards": len(source_hashes),
        "target_shards": len(target_hashes),
        "model_inference_performed": False,
        "metrics_computed": False,
        "visualization_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--extraction-root", required=True, type=Path)
    parser.add_argument("--train-root", required=True, type=Path)
    parser.add_argument("--validation-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    result = freeze_manifest(
        data_root=args.data_root,
        extraction_root=args.extraction_root,
        train_root=args.train_root,
        validation_root=args.validation_root,
        output=args.output,
        report=args.report,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
