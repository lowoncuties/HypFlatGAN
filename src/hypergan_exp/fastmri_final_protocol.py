"""Freeze fastMRI checkpoints and authorize locked validation access/evaluation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.fastmri_training_protocol import (
    SHARED_ROOT,
    verify_fastmri_training_freeze,
)
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.m4_queue import verify_registry_ingestion, verify_training
from hypergan_exp.phase1_config import load_phase1_config

SCHEMA = "hypergan-fastmri-locked-evaluation-freeze-v1"
ARCHIVE_NAME = "knee_singlecoil_val.tar.xz"
EXPECTED_LPIPS_STATE_SHA256 = (
    "4d344ce457211be4fee5cf6c6a932d1660a19f35f33c08017aabbe3b10c8c986"
)
EVALUATION_POLICY = {
    "partition": "test",
    "corruption_profile": "fastmri_rician",
    "stochastic_replicates": 5,
    "tile_size": 256,
    "tile_overlap": 128,
    "tile_batch_size": 4,
    "metric_workers": 8,
    "inference_pipeline_depth": 2,
    "save_predictions": True,
    "checkpoint_policy": "terminal_ema_at_100000_updates",
    "independent_unit": "volume",
    "lpips_device": "cpu",
    "lpips_state_sha256": EXPECTED_LPIPS_STATE_SHA256,
    "test_outcomes_may_not_change_any_training_or_evaluation_choice": True,
}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _require_utc(value: str) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("freeze timestamp must be timezone-aware UTC")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _read_receipt(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("\t")
        if not separator or not key or key in rows:
            raise ValueError(f"malformed fastMRI validation receipt: {path}")
        rows[key] = value
    required = {
        "schema": "hypergan-fastmri-download-receipt-v1",
        "label": "knee_singlecoil_val",
        "filename": ARCHIVE_NAME,
    }
    mismatches = {
        key: {"expected": expected, "actual": rows.get(key)}
        for key, expected in required.items()
        if rows.get(key) != expected
    }
    if mismatches or not rows.get("size_bytes", "").isdigit():
        raise ValueError(f"invalid fastMRI validation receipt: {mismatches}")
    digest = rows.get("sha256", "")
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("fastMRI validation receipt has an invalid SHA256")
    return rows


def _empty_or_absent(path: Path, label: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"{label} must be absent or empty at final freeze: {path}")


def record_fastmri_final_freeze(
    *,
    pretraining_freeze: Path,
    validation_archive: Path,
    validation_receipt: Path,
    registry: Path,
    locked_data_root: Path,
    evaluation_output_root: Path,
    invocation_ledger_root: Path,
    output: Path,
    reviewer_identity: str,
    reviewer_role: str,
    frozen_at_utc: str,
    human_freeze_attested: bool,
) -> dict[str, Any]:
    """Bind all terminal checkpoints before decoding official validation data."""

    if output.exists():
        raise FileExistsError(f"fastMRI final freeze already exists: {output}")
    if not human_freeze_attested:
        raise ValueError("explicit human fastMRI locked-evaluation freeze is required")
    reviewer_identity = reviewer_identity.strip()
    reviewer_role = reviewer_role.strip()
    if len(reviewer_identity) < 3 or len(reviewer_role) < 3:
        raise ValueError("reviewer identity and role must contain at least 3 chars")
    frozen_at_utc = _require_utc(frozen_at_utc)
    pretraining_freeze = pretraining_freeze.resolve()
    validation_archive = validation_archive.resolve()
    validation_receipt = validation_receipt.resolve()
    registry = registry.resolve()
    locked_data_root = locked_data_root.resolve()
    evaluation_output_root = evaluation_output_root.resolve()
    invocation_ledger_root = invocation_ledger_root.resolve()
    for path in (locked_data_root, evaluation_output_root, invocation_ledger_root):
        if not path.is_relative_to(SHARED_ROOT):
            raise ValueError("fastMRI final paths must use shared approved storage")
    _empty_or_absent(locked_data_root, "locked data root")
    _empty_or_absent(evaluation_output_root, "evaluation output root")
    _empty_or_absent(invocation_ledger_root, "invocation ledger")
    pretraining = verify_fastmri_training_freeze(pretraining_freeze)
    if not validation_archive.is_file() or not validation_receipt.is_file():
        raise FileNotFoundError("fastMRI validation archive and receipt are required")
    if validation_archive.name != ARCHIVE_NAME:
        raise ValueError(f"locked validation archive must be {ARCHIVE_NAME}")
    receipt = _read_receipt(validation_receipt)
    if validation_archive.stat().st_size != int(receipt["size_bytes"]):
        raise ValueError("validation archive size differs from its receipt")
    trainings: list[dict[str, Any]] = []
    for binding in pretraining["configs"]:
        config_path = Path(str(binding["config_path"]))
        config = load_phase1_config(config_path)
        training_root = (
            Path(str(pretraining["output_root"])) / "training" / config.experiment.id
        )
        training = verify_training(config, training_root)
        registry_binding = verify_registry_ingestion(config, training_root, registry)
        trainings.append(
            {
                **binding,
                "training_root": str(training_root.resolve()),
                "checkpoint_path": training["checkpoint"],
                "checkpoint_sha256": training["checkpoint_sha256"],
                "runner": training["runner"],
                "registry_run_id": registry_binding["run_id"],
            }
        )
    if len(trainings) != 10:
        raise ValueError("fastMRI final freeze requires ten terminal trainings")
    result = {
        "schema": SCHEMA,
        "status": "FROZEN_BEFORE_LOCKED_DATA_ACCESS",
        "protocol_version": "1.0.0",
        "scope": "fastmri_locked_official_validation",
        "human_freeze_attested": True,
        "frozen_at_utc": frozen_at_utc,
        "reviewer": {"identity": reviewer_identity, "role": reviewer_role},
        "selected_head": pretraining["selected_head"],
        "pretraining_freeze": {
            "path": str(pretraining_freeze),
            "sha256": sha256_file(pretraining_freeze),
        },
        "trainings": sorted(trainings, key=lambda item: item["identity"]),
        "registry": {"path": str(registry), "sha256": sha256_file(registry)},
        "validation_archive": {
            "path": str(validation_archive),
            "filename": ARCHIVE_NAME,
            "size_bytes": int(receipt["size_bytes"]),
            "declared_sha256": receipt["sha256"],
            "receipt_path": str(validation_receipt),
            "receipt_sha256": sha256_file(validation_receipt),
            "payload_opened_before_freeze": False,
        },
        "locked_data_root": str(locked_data_root),
        "evaluation_output_root": str(evaluation_output_root),
        "invocation_ledger_root": str(invocation_ledger_root),
        "evaluation_policy": dict(EVALUATION_POLICY),
        "test_payload_accessed_before_freeze": False,
    }
    write_json_exclusive(output, result)
    return result


def verify_fastmri_final_freeze(path: Path) -> dict[str, Any]:
    path = path.resolve()
    document = _load_json(path)
    required = {
        "schema": SCHEMA,
        "status": "FROZEN_BEFORE_LOCKED_DATA_ACCESS",
        "protocol_version": "1.0.0",
        "scope": "fastmri_locked_official_validation",
        "human_freeze_attested": True,
        "test_payload_accessed_before_freeze": False,
    }
    if any(document.get(key) != expected for key, expected in required.items()):
        raise ValueError("invalid fastMRI final freeze")
    pretraining_binding = document.get("pretraining_freeze")
    archive_binding = document.get("validation_archive")
    registry_binding = document.get("registry")
    if (
        not isinstance(pretraining_binding, dict)
        or not isinstance(archive_binding, dict)
        or not isinstance(registry_binding, dict)
    ):
        raise ValueError("fastMRI final freeze lacks required bindings")
    pretraining_path = Path(str(pretraining_binding["path"])).resolve()
    if not pretraining_path.is_file() or sha256_file(
        pretraining_path
    ) != pretraining_binding.get("sha256"):
        raise ValueError("fastMRI pretraining freeze changed")
    pretraining = verify_fastmri_training_freeze(pretraining_path)
    archive = Path(str(archive_binding["path"])).resolve()
    receipt_path = Path(str(archive_binding["receipt_path"])).resolve()
    if (
        not archive.is_file()
        or archive.stat().st_size != int(archive_binding["size_bytes"])
        or not receipt_path.is_file()
        or sha256_file(receipt_path) != archive_binding.get("receipt_sha256")
    ):
        raise ValueError("fastMRI validation archive/receipt binding changed")
    receipt = _read_receipt(receipt_path)
    if receipt["sha256"] != archive_binding.get("declared_sha256"):
        raise ValueError("fastMRI validation receipt digest claim changed")
    registry = Path(str(registry_binding["path"])).resolve()
    if not registry.is_file() or sha256_file(registry) != registry_binding.get(
        "sha256"
    ):
        raise ValueError("fastMRI terminal registry changed after final freeze")
    trainings = document.get("trainings")
    if not isinstance(trainings, list) or len(trainings) != 10:
        raise ValueError("fastMRI final freeze lacks ten training bindings")
    current: list[dict[str, Any]] = []
    for frozen in trainings:
        if not isinstance(frozen, dict):
            raise ValueError("malformed fastMRI training binding")
        config_path = Path(str(frozen["config_path"]))
        config = load_phase1_config(config_path)
        training_root = Path(str(frozen["training_root"]))
        training = verify_training(config, training_root)
        registry_result = verify_registry_ingestion(config, training_root, registry)
        if training["checkpoint_sha256"] != frozen.get(
            "checkpoint_sha256"
        ) or registry_result["run_id"] != frozen.get("registry_run_id"):
            raise ValueError("fastMRI terminal training changed after final freeze")
        current.append(frozen)
    if document.get("selected_head") != pretraining["selected_head"]:
        raise ValueError("fastMRI final and pretraining freezes disagree on head")
    policy = document.get("evaluation_policy")
    if policy != EVALUATION_POLICY:
        raise ValueError("fastMRI final evaluation policy changed")
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "selected_head": document["selected_head"],
        "pretraining": pretraining,
        "trainings": tuple(current),
        "registry": {"path": str(registry), "sha256": sha256_file(registry)},
        "archive": archive_binding,
        "locked_data_root": document["locked_data_root"],
        "evaluation_output_root": document["evaluation_output_root"],
        "invocation_ledger_root": document["invocation_ledger_root"],
        "evaluation_policy": policy,
        "test_payload_accessed": False,
    }


def authorize_locked_data_access(*, freeze: Path) -> dict[str, Any]:
    verified = verify_fastmri_final_freeze(freeze)
    locked_root = Path(str(verified["locked_data_root"])).resolve()
    if locked_root.exists():
        raise PermissionError("locked fastMRI data access already has an output root")
    ledger = Path(str(verified["invocation_ledger_root"])).resolve()
    return {
        "status": "AUTHORIZED",
        "freeze_sha256": verified["sha256"],
        "archive": verified["archive"],
        "output_root": str(locked_root),
        "ledger_root": str(ledger),
        "training_prepared_data": verified["pretraining"]["prepared_data"],
        "test_payload_accessed": False,
    }


def authorize_fastmri_test_evaluation(
    *, freeze: Path, config: Path, checkpoint: Path
) -> dict[str, Any]:
    verified = verify_fastmri_final_freeze(freeze)
    config = config.resolve()
    checkpoint = checkpoint.resolve()
    config_digest = sha256_file(config)
    checkpoint_digest = sha256_file(checkpoint)
    matches = [
        item
        for item in verified["trainings"]
        if item["config_path"] == str(config)
        and item["config_sha256"] == config_digest
        and item["checkpoint_path"] == str(checkpoint)
        and item["checkpoint_sha256"] == checkpoint_digest
    ]
    if len(matches) != 1:
        raise PermissionError("config/checkpoint is not authorized for fastMRI test")
    locked_root = Path(str(verified["locked_data_root"])).resolve()
    status_path = locked_root / "locked_preparation_status.json"
    status = _load_json(status_path)
    required = {
        "schema": "hypergan-fastmri-locked-validation-preparation-v1",
        "status": "COMPLETED",
        "dataset": "fastmri",
        "partition": "test",
        "freeze_sha256": verified["sha256"],
        "archive_sha256": verified["archive"]["declared_sha256"],
        "patient_disjoint_claimed": False,
        "test_outcomes_inspected_during_preparation": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": status.get(key)}
        for key, expected in required.items()
        if status.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid locked fastMRI preparation: {mismatches}")
    manifest = locked_root / str(status.get("manifest_path", ""))
    if not manifest.is_file() or sha256_file(manifest) != status.get("manifest_sha256"):
        raise ValueError("locked fastMRI manifest changed")
    identity = str(matches[0]["identity"])
    return {
        "status": "AUTHORIZED",
        "freeze_sha256": verified["sha256"],
        "training": matches[0],
        "dataset": {
            "data_root": str(locked_root),
            "manifest_path": str(manifest),
            "manifest_sha256": sha256_file(manifest),
            "preparation_status_sha256": sha256_file(status_path),
        },
        "evaluation": verified["evaluation_policy"],
        "output": str(Path(str(verified["evaluation_output_root"])) / identity),
        "invocation_ledger_root": verified["invocation_ledger_root"],
        "test_payload_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    record = subparsers.add_parser("record")
    record.add_argument("--pretraining-freeze", required=True, type=Path)
    record.add_argument("--validation-archive", required=True, type=Path)
    record.add_argument("--validation-receipt", required=True, type=Path)
    record.add_argument("--registry", required=True, type=Path)
    record.add_argument("--locked-data-root", required=True, type=Path)
    record.add_argument("--evaluation-output-root", required=True, type=Path)
    record.add_argument("--invocation-ledger-root", required=True, type=Path)
    record.add_argument("--output", required=True, type=Path)
    record.add_argument("--reviewer-identity", required=True)
    record.add_argument("--reviewer-role", required=True)
    record.add_argument("--frozen-at-utc", required=True)
    record.add_argument("--attest-human-final-freeze", action="store_true")
    verify = subparsers.add_parser("verify")
    verify.add_argument("--freeze", required=True, type=Path)
    data = subparsers.add_parser("authorize-data")
    data.add_argument("--freeze", required=True, type=Path)
    evaluation = subparsers.add_parser("authorize-evaluation")
    evaluation.add_argument("--freeze", required=True, type=Path)
    evaluation.add_argument("--config", required=True, type=Path)
    evaluation.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "record":
        result = record_fastmri_final_freeze(
            pretraining_freeze=args.pretraining_freeze,
            validation_archive=args.validation_archive,
            validation_receipt=args.validation_receipt,
            registry=args.registry,
            locked_data_root=args.locked_data_root,
            evaluation_output_root=args.evaluation_output_root,
            invocation_ledger_root=args.invocation_ledger_root,
            output=args.output,
            reviewer_identity=args.reviewer_identity,
            reviewer_role=args.reviewer_role,
            frozen_at_utc=args.frozen_at_utc,
            human_freeze_attested=args.attest_human_final_freeze,
        )
    elif args.command == "verify":
        result = verify_fastmri_final_freeze(args.freeze)
    elif args.command == "authorize-data":
        result = authorize_locked_data_access(freeze=args.freeze)
    else:
        result = authorize_fastmri_test_evaluation(
            freeze=args.freeze, config=args.config, checkpoint=args.checkpoint
        )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
