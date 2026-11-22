"""Verify immutable CPU checkpoint diagnostics for final Poincare GAN runs."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from hypergan_exp.data.checksums import sha256_file

DIAGNOSTIC_SCHEMA = "hypergan-poincare-checkpoint-diagnostics-v2"
REQUIRED_ARTIFACTS = {
    "checkpoint_diagnostics.parquet",
    "checkpoint_summary.parquet",
    "diagnostic_batch.json",
    "coverage.json",
    "input_snapshot.json",
    "source_provenance.json",
}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _read_status(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("\t")
        if not separator or not key or key in values:
            raise ValueError(f"malformed checkpoint-diagnostic status: {path}")
        values[key] = value
    return values


def verify_checkpoint_diagnostic(
    root: Path, training: dict[str, Any]
) -> dict[str, Any]:
    """Verify one diagnostic against its exact frozen-training candidate."""

    root = root.resolve()
    wrapper_path = root / "status.tsv"
    status_path = root / "artifacts/audit_status.json"
    if not wrapper_path.is_file() or not status_path.is_file():
        raise FileNotFoundError(f"checkpoint diagnostic is incomplete: {root}")
    wrapper = _read_status(wrapper_path)
    if wrapper.get("command_exit_status") != "0":
        raise ValueError(f"checkpoint diagnostic command failed: {root}")
    if wrapper.get("execution_backend") != "cpu":
        raise ValueError(f"checkpoint diagnostic did not use CPU: {root}")
    if wrapper.get("cuda_visible_devices") != "empty":
        raise ValueError(f"checkpoint diagnostic exposed a CUDA device: {root}")
    expected_training_root = str(Path(str(training["training_root"])).resolve())
    wrapper_training_root = str(Path(wrapper.get("producer_run_root", "")).resolve())
    if wrapper_training_root != expected_training_root:
        raise ValueError(f"checkpoint diagnostic binds the wrong producer: {root}")

    status = _load_json(status_path)
    expected = {
        "schema": DIAGNOSTIC_SCHEMA,
        "dataset": training["dataset"],
        "model_id": training["model_id"],
        "seed": training["seed"],
        "producer_run_root": expected_training_root,
        "producer_config_hash": training["config_hash"],
        "checkpoint_count": 20,
        "all_checkpoint_parameters_finite": True,
        "all_captured_activations_finite": True,
        "all_captured_activations_in_ball": True,
        "input_snapshot_unchanged": True,
        "hyperjax_source_match": True,
        "validation_data_accessed": False,
        "test_data_accessed": False,
    }
    mismatches = {
        key: {"expected": value, "actual": status.get(key)}
        for key, value in expected.items()
        if status.get(key) != value
    }
    if mismatches:
        raise ValueError(f"checkpoint diagnostic differs from training: {mismatches}")

    projection = float(status.get("maximum_checkpoint_projection_fraction", math.nan))
    radius = float(status.get("maximum_normalized_radius", math.nan))
    if not math.isfinite(projection) or not 0.0 <= projection <= 1.0:
        raise ValueError(
            f"invalid projection fraction in checkpoint diagnostic: {root}"
        )
    if not math.isfinite(radius) or not 0.0 <= radius < 1.0:
        raise ValueError(f"invalid normalized radius in checkpoint diagnostic: {root}")
    if projection > 0.05:
        raise ValueError(
            f"checkpoint diagnostic violates the 5% validity limit: {root}"
        )
    expected_disposition = "COMPLETED_WITH_WARNING" if projection > 0.01 else "PASSED"
    expected_wrapper = "COMPLETED_WITH_WARNING" if projection > 0.01 else "COMPLETED"
    if status.get("status") != expected_disposition:
        raise ValueError(f"checkpoint diagnostic disposition is inconsistent: {root}")
    if wrapper.get("status") != expected_wrapper:
        raise ValueError(f"checkpoint diagnostic wrapper is inconsistent: {root}")
    if wrapper.get("scientific_status") != expected_disposition:
        raise ValueError(
            f"checkpoint diagnostic wrapper lost scientific status: {root}"
        )
    completed_at = str(status.get("end_time", ""))
    try:
        parsed_completed_at = datetime.fromisoformat(
            completed_at.removesuffix("Z") + "+00:00"
            if completed_at.endswith("Z")
            else completed_at
        )
    except ValueError as error:
        raise ValueError(
            f"checkpoint diagnostic has no UTC completion time: {root}"
        ) from error
    if (
        parsed_completed_at.tzinfo is None
        or parsed_completed_at.utcoffset() != UTC.utcoffset(parsed_completed_at)
    ):
        raise ValueError(f"checkpoint diagnostic has no UTC completion time: {root}")

    artifacts = status.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != REQUIRED_ARTIFACTS:
        raise ValueError(f"checkpoint diagnostic artifact set is incomplete: {root}")
    for name, digest in artifacts.items():
        path = root / "artifacts" / str(name)
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"checkpoint diagnostic artifact changed: {path}")

    identity = str(training["identity"])
    return {
        "dataset": training["dataset"],
        "model_id": training["model_id"],
        "seed": training["seed"],
        "identity": identity,
        "training_root": expected_training_root,
        "diagnostic_root": str(root),
        "wrapper_status_sha256": sha256_file(wrapper_path),
        "audit_status_sha256": sha256_file(status_path),
        "disposition": expected_disposition,
        "completed_at": completed_at,
        "checkpoint_count": 20,
        "maximum_normalized_radius": radius,
        "maximum_checkpoint_projection_fraction": projection,
        "artifacts": {
            str(name): str(digest) for name, digest in sorted(artifacts.items())
        },
    }


def bind_checkpoint_diagnostics(
    trainings: tuple[dict[str, Any], ...], diagnostic_output_root: Path
) -> tuple[dict[str, Any], ...]:
    """Bind the exact 27 non-E/E diagnostic records in deterministic order."""

    diagnostic_output_root = diagnostic_output_root.resolve()
    expected = {
        str(training["identity"]): training
        for training in trainings
        if str(training["model_id"]) != "ee"
    }
    if len(expected) != 27:
        raise ValueError("the focused final matrix requires 27 Poincare diagnostics")
    records = tuple(
        verify_checkpoint_diagnostic(
            diagnostic_output_root / identity,
            expected[identity],
        )
        for identity in sorted(expected)
    )
    if {str(record["identity"]) for record in records} != set(expected):
        raise ValueError("checkpoint diagnostics do not cover the frozen matrix")
    return records
