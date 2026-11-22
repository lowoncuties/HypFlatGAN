"""Ledger one-shot core test materialization under the post-M4 final freeze."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.post_m4_final_protocol import (
    authorize_core_materialization,
    verify_final_freeze,
)
from hypergan_exp.tracking import utc_now

SCHEMA = "hypergan-post-m4-locked-test-materialization-v1"
LEDGER_SCHEMA = "hypergan-post-m4-locked-test-materialization-ledger-v1"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _binding(freeze: Path, dataset: str) -> tuple[dict[str, Any], dict[str, Any], Path]:
    verified = verify_final_freeze(freeze)
    matches = [
        item for item in verified["core_test_locks"] if item["dataset"] == dataset
    ]
    if len(matches) != 1:
        raise ValueError(f"post-M4 final freeze lacks one {dataset} lock")
    ledger_root = Path(str(verified["invocation_ledger_root"])) / "core_materialization"
    return verified, matches[0], ledger_root


def _ledger_paths(root: Path, dataset: str) -> dict[str, Path]:
    return {
        status: root / f"{dataset}.{status.lower()}.json"
        for status in ("STARTED", "COMPLETED", "FAILED")
    }


def begin_materialization(*, freeze: Path, dataset: str) -> dict[str, Any]:
    """Consume authorization before extracting or decoding a core test payload."""

    freeze = freeze.resolve()
    authorization = authorize_core_materialization(freeze=freeze, dataset=dataset)
    binding = authorization["binding"]
    ledger_root = Path(str(authorization["ledger_root"])).resolve()
    ledger_root.mkdir(parents=True, exist_ok=True)
    ledger = _ledger_paths(ledger_root, dataset)
    if any(path.exists() for path in ledger.values()):
        raise PermissionError("core materialization already has an attempt")
    started = {
        "schema": LEDGER_SCHEMA,
        "status": "STARTED",
        "dataset": dataset,
        "start_time": utc_now(),
        "final_freeze_path": str(freeze),
        "final_freeze_sha256": authorization["freeze_sha256"],
        "test_lock_path": binding["path"],
        "test_lock_sha256": binding["sha256"],
        "all_final_trainings_completed": True,
        "final_training_count": authorization["terminal_training_count"],
        "all_checkpoint_diagnostics_completed": True,
        "checkpoint_diagnostic_count": authorization["checkpoint_diagnostic_count"],
        "payload_access_started": True,
        "model_inference_performed": False,
        "metrics_computed": False,
        "visualization_performed": False,
    }
    write_json_exclusive(ledger["STARTED"], started)
    return {
        "status": "AUTHORIZED_AND_STARTED",
        "training_freeze_sha256": authorization["freeze_sha256"],
        "binding": binding,
        "started_ledger": str(ledger["STARTED"]),
    }


def _validate_manifest(
    path: Path, dataset: str, expected_units: int
) -> tuple[int, int]:
    frame = pd.read_parquet(path)
    required = {"dataset", "partition", "source_unit_id"}
    missing = sorted(required - set(frame.columns))
    if missing or frame.empty:
        raise ValueError(f"materialized test manifest is invalid: missing={missing}")
    if set(frame["dataset"].astype(str)) != {dataset}:
        raise ValueError("materialized test manifest has the wrong dataset")
    if set(frame["partition"].astype(str)) != {"test"}:
        raise ValueError("materialized test manifest contains a non-test row")
    unit = "patient_id" if dataset == "lodopab_ct_exploratory" else "source_unit_id"
    if unit not in frame.columns or frame[unit].isna().any():
        raise ValueError(f"materialized test manifest requires non-null {unit}")
    unit_count = int(frame[unit].astype(str).nunique())
    if unit_count != expected_units:
        raise ValueError(f"unexpected materialized test unit count: {unit_count}")
    return int(len(frame)), unit_count


def complete_materialization(*, freeze: Path, dataset: str) -> dict[str, Any]:
    """Bind deterministic materialization outputs without model inference."""

    freeze = freeze.resolve()
    verified, binding, ledger_root = _binding(freeze, dataset)
    ledger = _ledger_paths(ledger_root, dataset)
    if not ledger["STARTED"].is_file() or any(
        ledger[key].exists() for key in ("COMPLETED", "FAILED")
    ):
        raise PermissionError("core materialization has no unique open attempt")
    started = _load_json(ledger["STARTED"])
    if (
        started.get("final_freeze_sha256") != verified["sha256"]
        or started.get("test_lock_sha256") != binding["sha256"]
    ):
        raise ValueError("core materialization ledger differs from final freeze")
    manifest = Path(str(binding["manifest_path"])).resolve()
    data_root = Path(str(binding["data_root"])).resolve()
    leakage = Path(str(binding["leakage_report_path"])).resolve()
    receipt = Path(str(binding["receipt_path"])).resolve()
    if not manifest.is_file() or not data_root.is_dir() or not leakage.is_file():
        raise FileNotFoundError("core locked-test materialization is incomplete")
    rows, units = _validate_manifest(
        manifest,
        dataset,
        int(binding["expected_test_independent_unit_count"]),
    )
    result = {
        "schema": SCHEMA,
        "status": "COMPLETED",
        "dataset": dataset,
        "completed_at": utc_now(),
        "payload_materialized": True,
        "model_inference_performed": False,
        "metrics_computed": False,
        "visualization_performed": False,
        "final_freeze_path": str(freeze),
        "final_freeze_sha256": verified["sha256"],
        "test_lock_path": binding["path"],
        "test_lock_sha256": binding["sha256"],
        "test_manifest_path": str(manifest),
        "test_manifest_sha256": sha256_file(manifest),
        "test_data_root": str(data_root),
        "leakage_report_path": str(leakage),
        "leakage_report_sha256": sha256_file(leakage),
        "test_rows": rows,
        "test_independent_units": units,
        "started_ledger_path": str(ledger["STARTED"]),
        "started_ledger_sha256": sha256_file(ledger["STARTED"]),
    }
    write_json_exclusive(receipt, result)
    write_json_exclusive(
        ledger["COMPLETED"],
        {
            **result,
            "schema": LEDGER_SCHEMA,
            "receipt_sha256": sha256_file(receipt),
        },
    )
    return result


def fail_materialization(*, freeze: Path, dataset: str, reason: str) -> dict[str, Any]:
    freeze = freeze.resolve()
    verified, binding, ledger_root = _binding(freeze, dataset)
    ledger = _ledger_paths(ledger_root, dataset)
    if not ledger["STARTED"].is_file() or any(
        ledger[key].exists() for key in ("FAILED", "COMPLETED")
    ):
        raise PermissionError("core materialization has no unique attempt to fail")
    result = {
        **_load_json(ledger["STARTED"]),
        "status": "FAILED",
        "end_time": utc_now(),
        "reason": reason.strip() or "unspecified failure",
        "final_freeze_sha256": verified["sha256"],
        "test_lock_sha256": binding["sha256"],
    }
    write_json_exclusive(ledger["FAILED"], result)
    return result


__all__ = [
    "LEDGER_SCHEMA",
    "SCHEMA",
    "begin_materialization",
    "complete_materialization",
    "fail_materialization",
]
