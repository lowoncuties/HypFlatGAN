"""Build immutable pre-training and post-materialization dataset plans."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hypergan_exp.confirmatory_training_protocol import (
    DATASET_PLAN_SCHEMA as TRAINING_PLAN_SCHEMA,
)
from hypergan_exp.confirmatory_training_protocol import (
    DATASETS,
    INDEPENDENT_UNITS,
    SHARED_ROOT,
    verify_training_freeze,
)
from hypergan_exp.confirmatory_training_protocol import (
    _validate_dataset_plan as validate_training_plan,
)
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.frozen_protocol import (
    DATASET_PLAN_SCHEMA as MATERIALIZED_PLAN_SCHEMA,
)
from hypergan_exp.frozen_protocol import (
    _validate_dataset_plan as validate_materialized_plan,
)
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.tracking import utc_now

TRAINING_MANIFESTS = {
    "div2k": SHARED_ROOT / "manifests/div2k/confirmatory_train_all800_v1.parquet",
    "jsrt_bone": SHARED_ROOT
    / "manifests/jsrt_bone/confirmatory_outer_fold0_train_v1.parquet",
    "lodopab_ct_exploratory": SHARED_ROOT
    / "manifests/lodopab_ct_exploratory/confirmatory_train_v1.parquet",
}


def _layout(root: Path, dataset: str) -> dict[str, Path]:
    dataset_root = root / "locked_test" / dataset
    return {
        "lock": root / "test_locks" / f"{dataset}.json",
        "manifest": dataset_root / "manifest.parquet",
        "data": dataset_root / "data",
        "leakage": dataset_root / "leakage_report.md",
        "receipt": dataset_root / "materialization_receipt.json",
    }


def record_training_plan(
    *,
    confirmatory_root: Path,
    data_roots: dict[str, Path],
    output: Path,
) -> dict[str, Any]:
    """Bind train-only manifests, sealed locks, and future test output paths."""

    root = confirmatory_root.resolve()
    output = output.resolve()
    if not root.is_relative_to(SHARED_ROOT) or not output.is_relative_to(SHARED_ROOT):
        raise ValueError("confirmatory plan and output root must use shared storage")
    if set(data_roots) != set(DATASETS):
        raise ValueError("data roots must identify exactly the three focused datasets")
    entries: list[dict[str, Any]] = []
    for dataset in DATASETS:
        layout = _layout(root, dataset)
        entries.append(
            {
                "dataset": dataset,
                "independent_unit": INDEPENDENT_UNITS[dataset],
                "data_root": str(data_roots[dataset].resolve()),
                "training_manifest_path": str(TRAINING_MANIFESTS[dataset]),
                "test_lock_path": str(layout["lock"]),
                "expected_test_manifest_path": str(layout["manifest"]),
                "expected_test_data_root": str(layout["data"]),
                "expected_leakage_report_path": str(layout["leakage"]),
                "expected_materialization_receipt_path": str(layout["receipt"]),
            }
        )
    result = {
        "schema": TRAINING_PLAN_SCHEMA,
        "status": "FROZEN_INPUT",
        "created_at": utc_now(),
        "test_payload_accessed": False,
        "datasets": entries,
    }
    write_json_exclusive(output, result)
    validate_training_plan(output)
    return {**result, "sha256": sha256_file(output)}


def record_materialized_plan(*, training_freeze: Path, output: Path) -> dict[str, Any]:
    """Bind completed materialization receipts without evaluating a model."""

    verified = verify_training_freeze(training_freeze.resolve())
    entries: list[dict[str, Any]] = []
    for item in verified["datasets"]:
        dataset = str(item["dataset"])
        entries.append(
            {
                "dataset": dataset,
                "partition": "test",
                "independent_unit": INDEPENDENT_UNITS[dataset],
                "data_root": item["expected_test_data_root"],
                "manifest_path": item["expected_test_manifest_path"],
                "leakage_report_path": item["expected_leakage_report_path"],
                "materialization_receipt_path": item[
                    "expected_materialization_receipt_path"
                ],
            }
        )
    result = {
        "schema": MATERIALIZED_PLAN_SCHEMA,
        "status": "FROZEN_INPUT",
        "created_at": utc_now(),
        "test_payload_materialized": True,
        "test_evaluation_performed": False,
        "test_metrics_computed": False,
        "training_freeze_path": verified["path"],
        "training_freeze_sha256": verified["sha256"],
        "datasets": entries,
    }
    output = output.resolve()
    if not output.is_relative_to(SHARED_ROOT):
        raise ValueError("materialized dataset plan must use shared storage")
    write_json_exclusive(output, result)
    validate_materialized_plan(output)
    return {**result, "sha256": sha256_file(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    training = subparsers.add_parser("training")
    training.add_argument("--confirmatory-root", required=True, type=Path)
    training.add_argument("--div2k-data-root", required=True, type=Path)
    training.add_argument("--jsrt-data-root", required=True, type=Path)
    training.add_argument("--lodopab-data-root", required=True, type=Path)
    training.add_argument("--output", required=True, type=Path)
    materialized = subparsers.add_parser("materialized")
    materialized.add_argument("--training-freeze", required=True, type=Path)
    materialized.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "training":
        result = record_training_plan(
            confirmatory_root=args.confirmatory_root,
            data_roots={
                "div2k": args.div2k_data_root,
                "jsrt_bone": args.jsrt_data_root,
                "lodopab_ct_exploratory": args.lodopab_data_root,
            },
            output=args.output,
        )
    else:
        result = record_materialized_plan(
            training_freeze=args.training_freeze,
            output=args.output,
        )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
