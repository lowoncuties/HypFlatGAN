"""Authorize and ledger deterministic locked-test materialization exactly once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.checkpoint_diagnostic_evidence import bind_checkpoint_diagnostics
from hypergan_exp.confirmatory_training_protocol import (
    REQUIRED_TEST_SOURCE_NAMES,
    SHARED_ROOT,
    TEST_LOCK_SCHEMA,
    TEST_UNIT_COUNTS,
    _validate_test_lock,
    verify_training_freeze,
)
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.m4_queue import verify_training
from hypergan_exp.phase1_config import load_phase1_config
from hypergan_exp.tracking import utc_now

SCHEMA = "hypergan-locked-test-materialization-v1"
LEDGER_SCHEMA = "hypergan-locked-test-materialization-ledger-v1"
POST_M4_FINAL_FREEZE_SCHEMA = "hypergan-post-m4-generator-final-evaluation-freeze-v1"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _uses_post_m4_final_freeze(path: Path) -> bool:
    return _load_json(path.resolve()).get("schema") == POST_M4_FINAL_FREEZE_SCHEMA


def record_test_lock(
    *,
    dataset: str,
    sealed_sources: tuple[Path, ...],
    expected_test_manifest: Path,
    expected_test_data_root: Path,
    expected_leakage_report: Path,
    expected_receipt: Path,
    output: Path,
    sealed_attested: bool,
) -> dict[str, Any]:
    """Hash sealed files without extracting or decoding their payloads."""

    if dataset not in TEST_UNIT_COUNTS:
        raise ValueError(f"unsupported locked-test dataset: {dataset}")
    if not sealed_attested:
        raise ValueError("explicit sealed-payload attestation is required")
    if output.exists():
        raise FileExistsError(f"test lock already exists: {output}")
    sources: list[dict[str, Any]] = []
    for raw in sealed_sources:
        path = raw.resolve()
        if not path.is_file() or not path.is_relative_to(SHARED_ROOT):
            raise ValueError(
                f"sealed source is missing or outside shared storage: {path}"
            )
        sources.append(
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        )
    if not sources:
        raise ValueError("at least one sealed source is required")
    source_names = {Path(str(item["path"])).name for item in sources}
    required_names = REQUIRED_TEST_SOURCE_NAMES.get(dataset)
    if required_names is not None and not required_names.issubset(source_names):
        missing = sorted(required_names - source_names)
        raise ValueError(
            f"sealed test lock lacks required {dataset} sources: {missing}"
        )
    expected_paths = (
        expected_test_manifest.resolve(),
        expected_test_data_root.resolve(),
        expected_leakage_report.resolve(),
        expected_receipt.resolve(),
    )
    if any(not path.is_relative_to(SHARED_ROOT) for path in expected_paths):
        raise ValueError("all expected test artifacts must use shared storage")
    result = {
        "schema": TEST_LOCK_SCHEMA,
        "status": "SEALED",
        "dataset": dataset,
        "created_at": utc_now(),
        "payload_extracted": False,
        "payload_decoded": False,
        "metrics_computed": False,
        "visualization_performed": False,
        "expected_test_independent_units": TEST_UNIT_COUNTS[dataset],
        "sealed_sources": sources,
        "expected_test_manifest_path": str(expected_paths[0]),
        "expected_test_data_root": str(expected_paths[1]),
        "expected_leakage_report_path": str(expected_paths[2]),
        "expected_materialization_receipt_path": str(expected_paths[3]),
    }
    write_json_exclusive(output, result)
    return result


def _binding(freeze: Path, dataset: str) -> tuple[dict[str, Any], dict[str, Any]]:
    verified = verify_training_freeze(freeze, verify_sealed_source_bytes=False)
    matches = [item for item in verified["datasets"] if item["dataset"] == dataset]
    if len(matches) != 1:
        raise ValueError(f"pre-training freeze lacks one {dataset} binding")
    binding = matches[0]
    verified_lock = _validate_test_lock(
        Path(str(binding["test_lock_path"])), dataset, verify_source_bytes=True
    )
    if sha256_file(Path(str(binding["test_lock_path"]))) != binding["test_lock_sha256"]:
        raise ValueError("sealed test lock changed after the pre-training freeze")
    return verified, {**binding, "sealed_test_sources": verified_lock["sealed_sources"]}


def _ledger_paths(verified: dict[str, Any], dataset: str) -> dict[str, Path]:
    root = Path(str(verified["output_root"])) / "test_materialization_invocations"
    return {
        status: root / f"{dataset}.{status.lower()}.json"
        for status in ("STARTED", "COMPLETED", "FAILED")
    }


def _verify_final_trainings(verified: dict[str, Any]) -> dict[str, Any]:
    output_root = Path(str(verified["output_root"])).resolve()
    completion_times: list[str] = []
    status_hashes: list[str] = []
    training_bindings: list[dict[str, Any]] = []
    configs = verified["configs"]
    if len(configs) != 36:
        raise PermissionError("test materialization requires all 36 frozen trainings")
    for item in configs:
        config = load_phase1_config(Path(str(item["config_path"])))
        root = output_root / "training" / str(item["identity"])
        verify_training(config, root)
        status_path = root / "artifacts/run_status.json"
        status = _load_json(status_path)
        completion = str(status.get("end_time", ""))
        if not completion.endswith("Z"):
            raise ValueError(f"final training has no UTC completion time: {root}")
        completion_times.append(completion)
        status_hashes.append(sha256_file(status_path))
        training_bindings.append(
            {
                "dataset": config.experiment.dataset,
                "model_id": config.experiment.model_id,
                "seed": config.experiment.seed,
                "identity": config.experiment.id,
                "training_root": str(root),
                "config_hash": item["config_hash"],
            }
        )
    diagnostic_root = output_root / "checkpoint_diagnostics"
    diagnostics = bind_checkpoint_diagnostics(tuple(training_bindings), diagnostic_root)
    return {
        "count": len(configs),
        "latest_completion_time": max(completion_times),
        "status_set_sha256": _sha256_digest_set(status_hashes),
        "diagnostic_root": str(diagnostic_root),
        "diagnostic_count": len(diagnostics),
        "diagnostic_status_set_sha256": _sha256_digest_set(
            [str(item["audit_status_sha256"]) for item in diagnostics]
        ),
        "latest_diagnostic_completion_time": max(
            str(item["completed_at"]) for item in diagnostics
        ),
        "diagnostic_warning_count": sum(
            item["disposition"] == "COMPLETED_WITH_WARNING" for item in diagnostics
        ),
    }


def _sha256_digest_set(digests: list[str]) -> str:
    """Hash an order-independent set of already-computed file digests."""

    import hashlib

    digest = hashlib.sha256()
    for value in sorted(digests):
        digest.update(value.encode("ascii") + b"\n")
    return digest.hexdigest()


def begin_materialization(*, freeze: Path, dataset: str) -> dict[str, Any]:
    """Consume the one-shot materialization authorization before payload access."""

    freeze = freeze.resolve()
    if _uses_post_m4_final_freeze(freeze):
        from hypergan_exp.post_m4_locked_materialization import (
            begin_materialization as begin_post_m4_materialization,
        )

        return begin_post_m4_materialization(freeze=freeze, dataset=dataset)
    verified, binding = _binding(freeze, dataset)
    final_trainings = _verify_final_trainings(verified)
    ledger = _ledger_paths(verified, dataset)
    existing = [str(path) for path in ledger.values() if path.exists()]
    if existing:
        raise PermissionError(
            f"locked-test materialization already has an attempt: {existing}"
        )
    receipt = Path(str(binding["expected_materialization_receipt_path"]))
    manifest = Path(str(binding["expected_test_manifest_path"]))
    data_root = Path(str(binding["expected_test_data_root"]))
    leakage = Path(str(binding["expected_leakage_report_path"]))
    unexpected = [
        str(path) for path in (receipt, manifest, data_root, leakage) if path.exists()
    ]
    if unexpected:
        raise PermissionError(
            f"locked-test output exists before authorization: {unexpected}"
        )
    started = {
        "schema": LEDGER_SCHEMA,
        "status": "STARTED",
        "dataset": dataset,
        "start_time": utc_now(),
        "training_freeze_path": str(freeze),
        "training_freeze_sha256": verified["sha256"],
        "test_lock_path": binding["test_lock_path"],
        "test_lock_sha256": binding["test_lock_sha256"],
        "all_final_trainings_completed": True,
        "final_training_count": final_trainings["count"],
        "latest_final_training_completion_time": final_trainings[
            "latest_completion_time"
        ],
        "final_training_status_set_sha256": final_trainings["status_set_sha256"],
        "all_checkpoint_diagnostics_completed": True,
        "final_checkpoint_diagnostic_count": final_trainings["diagnostic_count"],
        "checkpoint_diagnostic_root": final_trainings["diagnostic_root"],
        "checkpoint_diagnostic_status_set_sha256": final_trainings[
            "diagnostic_status_set_sha256"
        ],
        "latest_checkpoint_diagnostic_completion_time": final_trainings[
            "latest_diagnostic_completion_time"
        ],
        "checkpoint_diagnostic_warning_count": final_trainings[
            "diagnostic_warning_count"
        ],
        "payload_access_started": True,
        "model_inference_performed": False,
        "metrics_computed": False,
        "visualization_performed": False,
    }
    write_json_exclusive(ledger["STARTED"], started)
    return {
        "status": "AUTHORIZED_AND_STARTED",
        "training_freeze_sha256": verified["sha256"],
        "binding": binding,
        "started_ledger": str(ledger["STARTED"]),
    }


def _validate_materialized_manifest(path: Path, dataset: str) -> tuple[int, int]:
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
    count = int(frame[unit].astype(str).nunique())
    if count != TEST_UNIT_COUNTS[dataset]:
        raise ValueError(f"unexpected materialized test unit count: {count}")
    return int(len(frame)), count


def complete_materialization(*, freeze: Path, dataset: str) -> dict[str, Any]:
    """Bind deterministic outputs; no model or metric input is accepted."""

    freeze = freeze.resolve()
    if _uses_post_m4_final_freeze(freeze):
        from hypergan_exp.post_m4_locked_materialization import (
            complete_materialization as complete_post_m4_materialization,
        )

        return complete_post_m4_materialization(freeze=freeze, dataset=dataset)
    verified, binding = _binding(freeze, dataset)
    ledger = _ledger_paths(verified, dataset)
    if not ledger["STARTED"].is_file() or any(
        ledger[key].exists() for key in ("COMPLETED", "FAILED")
    ):
        raise PermissionError("materialization has no unique open STARTED attempt")
    started = _load_json(ledger["STARTED"])
    if (
        started.get("training_freeze_sha256") != verified["sha256"]
        or started.get("test_lock_sha256") != binding["test_lock_sha256"]
    ):
        raise ValueError("materialization ledger differs from the active freeze")
    manifest = Path(str(binding["expected_test_manifest_path"])).resolve()
    data_root = Path(str(binding["expected_test_data_root"])).resolve()
    leakage = Path(str(binding["expected_leakage_report_path"])).resolve()
    receipt = Path(str(binding["expected_materialization_receipt_path"])).resolve()
    if not data_root.is_dir() or not leakage.is_file() or not manifest.is_file():
        raise FileNotFoundError("locked-test materialization outputs are incomplete")
    rows, units = _validate_materialized_manifest(manifest, dataset)
    result = {
        "schema": SCHEMA,
        "status": "COMPLETED",
        "dataset": dataset,
        "completed_at": utc_now(),
        "payload_materialized": True,
        "model_inference_performed": False,
        "metrics_computed": False,
        "visualization_performed": False,
        "training_freeze_path": str(freeze),
        "training_freeze_sha256": verified["sha256"],
        "test_lock_path": binding["test_lock_path"],
        "test_lock_sha256": binding["test_lock_sha256"],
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
    completed = {
        **result,
        "schema": LEDGER_SCHEMA,
        "receipt_sha256": sha256_file(receipt),
    }
    write_json_exclusive(ledger["COMPLETED"], completed)
    return result


def fail_materialization(*, freeze: Path, dataset: str, reason: str) -> dict[str, Any]:
    if _uses_post_m4_final_freeze(freeze):
        from hypergan_exp.post_m4_locked_materialization import (
            fail_materialization as fail_post_m4_materialization,
        )

        return fail_post_m4_materialization(
            freeze=freeze, dataset=dataset, reason=reason
        )
    verified, binding = _binding(freeze.resolve(), dataset)
    ledger = _ledger_paths(verified, dataset)
    if not ledger["STARTED"].is_file() or any(
        ledger[key].exists() for key in ("FAILED", "COMPLETED")
    ):
        raise PermissionError("materialization has no unique open attempt to fail")
    result = {
        **_load_json(ledger["STARTED"]),
        "status": "FAILED",
        "end_time": utc_now(),
        "reason": reason.strip() or "unspecified failure",
        "test_lock_sha256": binding["test_lock_sha256"],
    }
    write_json_exclusive(ledger["FAILED"], result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    lock = subparsers.add_parser("record-lock")
    lock.add_argument("--dataset", required=True, choices=tuple(TEST_UNIT_COUNTS))
    lock.add_argument("--sealed-source", required=True, action="append", type=Path)
    lock.add_argument("--expected-test-manifest", required=True, type=Path)
    lock.add_argument("--expected-test-data-root", required=True, type=Path)
    lock.add_argument("--expected-leakage-report", required=True, type=Path)
    lock.add_argument("--expected-receipt", required=True, type=Path)
    lock.add_argument("--output", required=True, type=Path)
    lock.add_argument("--attest-test-remains-sealed", action="store_true")
    begin = subparsers.add_parser("begin")
    begin.add_argument("--freeze", required=True, type=Path)
    begin.add_argument("--dataset", required=True, choices=tuple(TEST_UNIT_COUNTS))
    complete = subparsers.add_parser("complete")
    complete.add_argument("--freeze", required=True, type=Path)
    complete.add_argument("--dataset", required=True, choices=tuple(TEST_UNIT_COUNTS))
    failed = subparsers.add_parser("fail")
    failed.add_argument("--freeze", required=True, type=Path)
    failed.add_argument("--dataset", required=True, choices=tuple(TEST_UNIT_COUNTS))
    failed.add_argument("--reason", required=True)
    args = parser.parse_args()
    if args.command == "record-lock":
        result = record_test_lock(
            dataset=args.dataset,
            sealed_sources=tuple(args.sealed_source),
            expected_test_manifest=args.expected_test_manifest,
            expected_test_data_root=args.expected_test_data_root,
            expected_leakage_report=args.expected_leakage_report,
            expected_receipt=args.expected_receipt,
            output=args.output,
            sealed_attested=args.attest_test_remains_sealed,
        )
    elif args.command == "begin":
        result = begin_materialization(freeze=args.freeze, dataset=args.dataset)
    elif args.command == "complete":
        result = complete_materialization(freeze=args.freeze, dataset=args.dataset)
    else:
        result = fail_materialization(
            freeze=args.freeze, dataset=args.dataset, reason=args.reason
        )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
