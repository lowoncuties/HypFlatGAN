"""Freeze all post-M4 terminal checkpoints before locked evaluation access."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from hypergan_exp.checkpoint_diagnostic_evidence import (
    verify_checkpoint_diagnostic,
)
from hypergan_exp.config import config_hash
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.m4_queue import verify_registry_ingestion, verify_training
from hypergan_exp.phase1_config import load_phase1_config
from hypergan_exp.post_m4_evaluation_plan import verify_design_freeze
from hypergan_exp.post_m4_generator_program import SHARED_ROOT, verify_freeze
from hypergan_exp.reporting import source_tree_hash

SCHEMA = "hypergan-post-m4-generator-final-evaluation-freeze-v1"
SOURCE_SCOPE = (
    "src",
    "scripts",
    "protocols",
    "configs/experiment/post_m4_generator_confirmatory",
    "queues/post_m4_generator_confirmatory",
    "constraints",
    "pyproject.toml",
    "uv.lock",
    "EXPERIMENT_PROTOCOL.md",
)
HYPERJAX_SCOPE = ("src", "pyproject.toml", "uv.lock")
CORE_DATASETS = ("div2k", "jsrt_bone", "lodopab_ct_exploratory")
TRAINING_EVIDENCE_FILES = (
    "status.tsv",
    "gpu_utilization.csv",
    "artifacts/run_status.json",
    "artifacts/diagnostics.json",
    "artifacts/resolved_config.yaml",
    "artifacts/training_log.jsonl",
)
EXPECTED_LPIPS_STATE_SHA256 = (
    "4d344ce457211be4fee5cf6c6a932d1660a19f35f33c08017aabbe3b10c8c986"
)
CORE_EVALUATION_POLICY = {
    "partition": "test",
    "corruption_profile": "paper",
    "stochastic_replicates": 5,
    "tile_size": 256,
    "tile_overlap": 128,
    "tile_batch_size": 16,
    "metric_workers": 16,
    "inference_pipeline_depth": 3,
    "save_predictions": True,
    "checkpoint_policy": "terminal_ema_at_100000_updates",
    "lpips_device": "cpu",
    "lpips_state_sha256": EXPECTED_LPIPS_STATE_SHA256,
    "one_shot_per_training": True,
}
FASTMRI_EVALUATION_POLICY = {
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
    "one_shot_per_training": True,
}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _require_utc(value: str) -> str:
    if not value.endswith("Z"):
        raise ValueError("final freeze time must end in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError("final freeze time must be ISO-8601 UTC") from error
    if parsed.utcoffset() != timedelta(0):
        raise ValueError("final freeze time must be UTC")
    if parsed > datetime.now(timezone.utc) + timedelta(minutes=5):
        raise ValueError("final freeze time cannot be in the future")
    return value


def _require_recorded_utc(value: str) -> str:
    """Accept equivalent ISO-8601 UTC spellings used by persisted run records."""

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("recorded time must be ISO-8601 UTC") from error
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError("recorded time must be UTC")
    if parsed > datetime.now(timezone.utc) + timedelta(minutes=5):
        raise ValueError("recorded time cannot be in the future")
    return value


def _empty_or_absent(path: Path, label: str) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"{label} must be absent or empty at final freeze: {path}")


def _training_source_hashes(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in TRAINING_EVIDENCE_FILES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"terminal training evidence is missing: {path}")
        result[relative] = sha256_file(path)
    return result


def _verify_terminal_numerics(
    root: Path, *, model_id: str, expected_last_step: int
) -> dict[str, Any]:
    """Verify final parameters and every persisted training-metric record."""

    diagnostics_path = root / "artifacts/diagnostics.json"
    training_log_path = root / "artifacts/training_log.jsonl"
    diagnostics = _load_json(diagnostics_path)
    if diagnostics.get("all_parameters_finite") is not True:
        raise FloatingPointError(f"terminal parameters are non-finite: {root}")
    geometry_verified = model_id == "he"
    if geometry_verified:
        if (
            diagnostics.get("all_features_finite") is not True
            or diagnostics.get("all_features_in_ball") is not True
        ):
            raise FloatingPointError(
                f"terminal hyperbolic features are invalid: {root}"
            )
        maximum_radius = float(diagnostics.get("max_normalized_radius", math.nan))
        mean_radius = float(diagnostics.get("mean_normalized_radius", math.nan))
        if (
            not math.isfinite(maximum_radius)
            or not math.isfinite(mean_radius)
            or not 0.0 <= mean_radius <= maximum_radius < 1.0
        ):
            raise FloatingPointError(f"terminal hyperbolic radii are invalid: {root}")
    numeric_fields = (
        "discriminator_loss",
        "generator_loss",
        "adversarial_loss",
        "reconstruction_loss",
        "r1_penalty",
        "generator_gradient_norm",
        "discriminator_gradient_norm",
        "real_score_mean",
        "real_score_std",
        "fake_score_mean",
        "fake_score_std",
        "score_margin_mean",
        "mean_sigma_8bit",
        "elapsed_seconds",
        "interval_seconds",
    )
    rows = 0
    previous_step = 0
    with training_log_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError(
                    f"malformed training log row {line_number}: {training_log_path}"
                )
            step = int(record.get("step", -1))
            if step <= previous_step or record.get("all_finite") is not True:
                raise FloatingPointError(
                    f"invalid finite/step record {line_number}: {training_log_path}"
                )
            try:
                values = [float(record[name]) for name in numeric_fields]
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"training log row {line_number} lacks numeric evidence: "
                    f"{training_log_path}"
                ) from error
            if not all(math.isfinite(value) for value in values):
                raise FloatingPointError(
                    f"non-finite training log row {line_number}: {training_log_path}"
                )
            previous_step = step
            rows += 1
    if rows == 0 or previous_step != expected_last_step:
        raise ValueError(
            f"training log does not reach terminal step {expected_last_step}: {root}"
        )
    return {
        "all_parameters_finite": True,
        "all_logged_metrics_finite": True,
        "logged_metric_rows": rows,
        "terminal_logged_step": previous_step,
        "hyperbolic_feature_geometry_verified": geometry_verified,
    }


def _bind_terminal_trainings(
    *, training_freeze: dict[str, Any], registry: Path
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    output_root = Path(str(training_freeze["output_root"])).resolve()
    raw_configs = training_freeze.get("configs")
    if not isinstance(raw_configs, list) or len(raw_configs) != 28:
        raise ValueError("post-M4 final freeze requires exactly 28 configurations")
    bindings: list[dict[str, Any]] = []
    for raw in raw_configs:
        if not isinstance(raw, dict):
            raise ValueError("malformed post-M4 configuration binding")
        config_path = Path(str(raw.get("config_path", ""))).resolve()
        config = load_phase1_config(config_path)
        identity = config.experiment.id
        if (
            identity != raw.get("identity")
            or sha256_file(config_path) != raw.get("sha256")
            or config_hash(config) != raw.get("config_hash")
        ):
            raise ValueError(
                f"terminal config differs from training freeze: {identity}"
            )
        root = output_root / "training" / identity
        training = verify_training(config, root)
        registry_result = verify_registry_ingestion(config, root, registry)
        status_path = root / "artifacts/run_status.json"
        status = _load_json(status_path)
        completed_at = _require_recorded_utc(str(status.get("end_time", "")))
        numerical_verification = _verify_terminal_numerics(
            root,
            model_id=config.experiment.model_id,
            expected_last_step=(
                config.training.reconstruction_warmup_updates
                + config.training.adversarial_updates
            ),
        )
        ingestion_path = root / "registry_ingestion.json"
        bindings.append(
            {
                "identity": identity,
                "dataset": config.experiment.dataset,
                "model_id": config.experiment.model_id,
                "seed": config.experiment.seed,
                "config_path": str(config_path),
                "config_sha256": sha256_file(config_path),
                "config_hash": config_hash(config),
                "training_root": str(root),
                "training_completed_at": completed_at,
                "checkpoint_path": training["checkpoint"],
                "checkpoint_sha256": training["checkpoint_sha256"],
                "runner": training["runner"],
                "terminal_training_source_hashes": _training_source_hashes(root),
                "numerical_verification": numerical_verification,
                "registry_run_id": registry_result["run_id"],
                "registry_ingestion_path": str(ingestion_path),
                "registry_ingestion_sha256": sha256_file(ingestion_path),
                "generator_parameter_count": int(status["generator_parameter_count"]),
                "discriminator_parameter_count": int(
                    status["discriminator_parameter_count"]
                ),
                "trainable_curvature_parameter_count": int(
                    status["trainable_curvature_parameter_count"]
                ),
                "discriminator_receptive_field_pixels": int(
                    status["discriminator_receptive_field_pixels"]
                ),
            }
        )
    expected = {
        (str(item["dataset"]), str(item["model_id"]), int(item["seed"]))
        for item in raw_configs
    }
    actual = {
        (str(item["dataset"]), str(item["model_id"]), int(item["seed"]))
        for item in bindings
    }
    if actual != expected or len(actual) != 28:
        raise ValueError("terminal trainings do not cover the frozen 28-run grid")
    ordered = tuple(sorted(bindings, key=lambda item: str(item["identity"])))
    diagnostic_root = output_root / "checkpoint_diagnostics"
    diagnostics = tuple(
        verify_checkpoint_diagnostic(diagnostic_root / str(item["identity"]), item)
        for item in ordered
        if item["model_id"] == "he"
    )
    if len(diagnostics) != 14:
        raise ValueError("post-M4 final freeze requires 14 H/E diagnostics")
    return ordered, diagnostics


def _core_test_locks(
    training_document: dict[str, Any], *, require_outputs_absent: bool = True
) -> tuple[dict[str, Any], ...]:
    sealed = training_document.get("sealed_evaluation_inputs")
    if not isinstance(sealed, dict):
        raise ValueError("training freeze lacks sealed evaluation inputs")
    locks = sealed.get("core_test_locks")
    if not isinstance(locks, list) or len(locks) != 3:
        raise ValueError("training freeze lacks three core test locks")
    raw_inputs = training_document.get("input_files")
    if not isinstance(raw_inputs, list):
        raise ValueError("training freeze lacks input-file bindings")
    input_paths = {
        str(item.get("label")): str(item.get("path"))
        for item in raw_inputs
        if isinstance(item, dict)
    }
    bindings: list[dict[str, Any]] = []
    for raw in locks:
        if not isinstance(raw, dict):
            raise ValueError("malformed core test-lock binding")
        lock_path = Path(str(raw.get("path", ""))).resolve()
        if not lock_path.is_file() or sha256_file(lock_path) != raw.get("sha256"):
            raise ValueError(f"core test lock changed: {lock_path}")
        lock = _load_json(lock_path)
        dataset = str(raw.get("dataset", ""))
        if (
            dataset not in CORE_DATASETS
            or lock.get("dataset") != dataset
            or lock.get("status") != "SEALED"
            or lock.get("payload_extracted") is not False
            or lock.get("payload_decoded") is not False
            or lock.get("metrics_computed") is not False
        ):
            raise ValueError(f"invalid core test lock: {dataset}")
        training_manifest = Path(
            input_paths.get(f"{dataset}_training_manifest", "")
        ).resolve()
        if not training_manifest.is_file():
            raise FileNotFoundError(
                f"core training manifest is missing: {training_manifest}"
            )
        outputs = {
            "manifest_path": str(lock["expected_test_manifest_path"]),
            "data_root": str(lock["expected_test_data_root"]),
            "leakage_report_path": str(lock["expected_leakage_report_path"]),
            "receipt_path": str(lock["expected_materialization_receipt_path"]),
        }
        if require_outputs_absent:
            for label, value in outputs.items():
                target = Path(value).resolve()
                if target.exists():
                    raise ValueError(
                        f"core locked-test {label} exists before final freeze: {target}"
                    )
        bindings.append(
            {
                **raw,
                "sealed_sources": lock["sealed_sources"],
                "sealed_test_sources": lock["sealed_sources"],
                "training_manifest_path": input_paths.get(
                    f"{dataset}_training_manifest", ""
                ),
                "expected_test_independent_unit_count": raw[
                    "expected_test_independent_units"
                ],
                "expected_test_manifest_path": outputs["manifest_path"],
                "expected_test_data_root": outputs["data_root"],
                "expected_leakage_report_path": outputs["leakage_report_path"],
                "expected_materialization_receipt_path": outputs["receipt_path"],
                **outputs,
            }
        )
    return tuple(sorted(bindings, key=lambda item: str(item["dataset"])))


def _fastmri_prepared_data(training_document: dict[str, Any]) -> dict[str, Any]:
    inputs = training_document.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("training freeze lacks its generation-report binding")
    report_path = Path(str(inputs.get("generation_report_path", ""))).resolve()
    if not report_path.is_file() or sha256_file(report_path) != inputs.get(
        "generation_report_sha256"
    ):
        raise ValueError("post-M4 generation report changed")
    report = _load_json(report_path)
    prepared = report.get("fastmri_prepared_data")
    if not isinstance(prepared, dict):
        raise ValueError("generation report lacks fastMRI prepared-data binding")
    required_files = {
        "status_path": "status_sha256",
        "final_status_path": "final_status_sha256",
        "manifest_path": "manifest_sha256",
        "normalization_path": "normalization_sha256",
    }
    for path_key, digest_key in required_files.items():
        source = Path(str(prepared.get(path_key, ""))).resolve()
        if not source.is_file() or sha256_file(source) != prepared.get(digest_key):
            raise ValueError(f"fastMRI prepared-data input changed: {path_key}")
    if (
        int(prepared.get("train_volumes", -1)) != 436
        or int(prepared.get("validation_volumes", -1)) != 48
    ):
        raise ValueError("fastMRI prepared-data volume counts changed")
    return prepared


def record_final_freeze(
    *,
    project: Path,
    hyperjax: Path,
    training_freeze: Path,
    evaluation_design_freeze: Path,
    registry: Path,
    fastmri_locked_data_root: Path,
    evaluation_output_root: Path,
    invocation_ledger_root: Path,
    analysis_output_root: Path,
    output: Path,
    reviewer_identity: str,
    reviewer_role: str,
    frozen_at_utc: str,
    human_freeze_attested: bool,
) -> dict[str, Any]:
    """Freeze the exact 28 terminal checkpoints before opening test payloads."""

    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"post-M4 final freeze already exists: {output}")
    if not human_freeze_attested:
        raise ValueError("explicit human terminal-checkpoint freeze is required")
    reviewer_identity = reviewer_identity.strip()
    reviewer_role = reviewer_role.strip()
    if len(reviewer_identity) < 3 or len(reviewer_role) < 3:
        raise ValueError("reviewer identity and role must contain at least 3 chars")
    frozen_at_utc = _require_utc(frozen_at_utc)
    project = project.resolve()
    hyperjax = hyperjax.resolve()
    training_freeze = training_freeze.resolve()
    evaluation_design_freeze = evaluation_design_freeze.resolve()
    registry = registry.resolve()
    fastmri_locked_data_root = fastmri_locked_data_root.resolve()
    evaluation_output_root = evaluation_output_root.resolve()
    invocation_ledger_root = invocation_ledger_root.resolve()
    analysis_output_root = analysis_output_root.resolve()
    for path in (
        fastmri_locked_data_root,
        evaluation_output_root,
        invocation_ledger_root,
        analysis_output_root,
        output,
    ):
        if not path.is_relative_to(SHARED_ROOT):
            raise ValueError(f"post-M4 final path is outside shared storage: {path}")
    for path, label in (
        (fastmri_locked_data_root, "fastMRI locked-data root"),
        (evaluation_output_root, "evaluation output root"),
        (invocation_ledger_root, "invocation ledger root"),
        (analysis_output_root, "analysis output root"),
    ):
        _empty_or_absent(path, label)
    training = verify_freeze(training_freeze)
    design = verify_design_freeze(evaluation_design_freeze)
    if design["training_freeze_sha256"] != training["sha256"]:
        raise ValueError(
            "evaluation design and terminal trainings use different freezes"
        )
    if not registry.is_file():
        raise FileNotFoundError(f"terminal run registry is missing: {registry}")
    trainings, diagnostics = _bind_terminal_trainings(
        training_freeze=training, registry=registry
    )
    training_document = _load_json(training_freeze)
    core_locks = _core_test_locks(training_document)
    fastmri_prepared_data = _fastmri_prepared_data(training_document)
    fastmri_validation = training_document["sealed_evaluation_inputs"][
        "fastmri_validation"
    ]
    result = {
        "schema": SCHEMA,
        "status": "FROZEN_BEFORE_LOCKED_TEST_ACCESS",
        "protocol_version": "1.0.0",
        "scope": "post_m4_generator_focused_core_plus_fastmri",
        "human_freeze_attested": True,
        "frozen_at_utc": frozen_at_utc,
        "reviewer": {"identity": reviewer_identity, "role": reviewer_role},
        "test_payload_accessed_before_freeze": False,
        "training_count": 28,
        "diagnostic_count": 14,
        "models": ["ee", "he"],
        "training_freeze": {
            "path": str(training_freeze),
            "sha256": training["sha256"],
        },
        "evaluation_design_freeze": {
            "path": str(evaluation_design_freeze),
            "sha256": design["sha256"],
            "evaluation_plan_sha256": design["evaluation_plan_sha256"],
        },
        "trainings": list(trainings),
        "checkpoint_diagnostics": list(diagnostics),
        "registry": {
            "path": str(registry),
            "sha256_at_freeze": sha256_file(registry),
            "verification_policy": "per_frozen_run_binding",
        },
        "core_test_locks": list(core_locks),
        "fastmri_prepared_data": fastmri_prepared_data,
        "fastmri_validation": fastmri_validation,
        "fastmri_locked_data_root": str(fastmri_locked_data_root),
        "evaluation_output_root": str(evaluation_output_root),
        "invocation_ledger_root": str(invocation_ledger_root),
        "analysis_output_root": str(analysis_output_root),
        "evaluation_policy": {
            "core": CORE_EVALUATION_POLICY,
            "fastmri": FASTMRI_EVALUATION_POLICY,
        },
        "software": {
            "evaluation_project_root": str(project),
            "evaluation_source_scope": list(SOURCE_SCOPE),
            "evaluation_source_sha256": source_tree_hash(project, SOURCE_SCOPE),
            "hyperjax_root": str(hyperjax),
            "hyperjax_source_scope": list(HYPERJAX_SCOPE),
            "hyperjax_source_sha256": source_tree_hash(hyperjax, HYPERJAX_SCOPE),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_exclusive(output, result)
    return result


def verify_final_freeze(path: Path) -> dict[str, Any]:
    path = path.resolve()
    document = _load_json(path)
    required = {
        "schema": SCHEMA,
        "status": "FROZEN_BEFORE_LOCKED_TEST_ACCESS",
        "protocol_version": "1.0.0",
        "scope": "post_m4_generator_focused_core_plus_fastmri",
        "human_freeze_attested": True,
        "test_payload_accessed_before_freeze": False,
        "training_count": 28,
        "diagnostic_count": 14,
        "models": ["ee", "he"],
    }
    if any(document.get(key) != value for key, value in required.items()):
        raise ValueError("invalid post-M4 final evaluation freeze")
    training_binding = document.get("training_freeze")
    design_binding = document.get("evaluation_design_freeze")
    software = document.get("software")
    registry_binding = document.get("registry")
    if not all(
        isinstance(value, dict)
        for value in (
            training_binding,
            design_binding,
            software,
            registry_binding,
        )
    ):
        raise ValueError("post-M4 final freeze lacks required bindings")
    assert isinstance(training_binding, dict)
    assert isinstance(design_binding, dict)
    assert isinstance(software, dict)
    assert isinstance(registry_binding, dict)
    training_path = Path(str(training_binding.get("path", ""))).resolve()
    design_path = Path(str(design_binding.get("path", ""))).resolve()
    if sha256_file(training_path) != training_binding.get("sha256"):
        raise ValueError("post-M4 training freeze changed")
    if sha256_file(design_path) != design_binding.get("sha256"):
        raise ValueError("post-M4 evaluation-design freeze changed")
    training = verify_freeze(training_path)
    design = verify_design_freeze(design_path)
    if design["training_freeze_sha256"] != training["sha256"] or design[
        "evaluation_plan_sha256"
    ] != design_binding.get("evaluation_plan_sha256"):
        raise ValueError("post-M4 evaluation design no longer matches training")
    project = Path(str(software.get("evaluation_project_root", ""))).resolve()
    hyperjax = Path(str(software.get("hyperjax_root", ""))).resolve()
    if software.get("evaluation_source_scope") != list(
        SOURCE_SCOPE
    ) or source_tree_hash(project, SOURCE_SCOPE) != software.get(
        "evaluation_source_sha256"
    ):
        raise ValueError("post-M4 evaluation source changed after final freeze")
    if software.get("hyperjax_source_scope") != list(
        HYPERJAX_SCOPE
    ) or source_tree_hash(hyperjax, HYPERJAX_SCOPE) != software.get(
        "hyperjax_source_sha256"
    ):
        raise ValueError("HyperJAX changed after post-M4 final freeze")
    registry = Path(str(registry_binding.get("path", ""))).resolve()
    if not registry.is_file():
        raise FileNotFoundError("post-M4 terminal registry is missing")
    trainings, diagnostics = _bind_terminal_trainings(
        training_freeze=training, registry=registry
    )
    if list(trainings) != document.get("trainings"):
        raise ValueError("post-M4 terminal training bindings changed")
    if list(diagnostics) != document.get("checkpoint_diagnostics"):
        raise ValueError("post-M4 checkpoint diagnostics changed")
    training_document = _load_json(training_path)
    if list(
        _core_test_locks(training_document, require_outputs_absent=False)
    ) != document.get("core_test_locks"):
        raise ValueError("post-M4 core test locks changed")
    if training_document["sealed_evaluation_inputs"][
        "fastmri_validation"
    ] != document.get("fastmri_validation"):
        raise ValueError("post-M4 fastMRI validation binding changed")
    if _fastmri_prepared_data(training_document) != document.get(
        "fastmri_prepared_data"
    ):
        raise ValueError("post-M4 fastMRI prepared-data binding changed")
    if document.get("evaluation_policy") != {
        "core": CORE_EVALUATION_POLICY,
        "fastmri": FASTMRI_EVALUATION_POLICY,
    }:
        raise ValueError("post-M4 final evaluation policy changed")
    for key in (
        "fastmri_locked_data_root",
        "evaluation_output_root",
        "invocation_ledger_root",
        "analysis_output_root",
    ):
        value = Path(str(document.get(key, ""))).resolve()
        if not value.is_relative_to(SHARED_ROOT):
            raise ValueError(f"post-M4 final {key} is outside shared storage")
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "training_freeze": training,
        "evaluation_design_freeze": design,
        "trainings": list(trainings),
        "checkpoint_diagnostics": list(diagnostics),
        "core_test_locks": document["core_test_locks"],
        "fastmri_prepared_data": document["fastmri_prepared_data"],
        "fastmri_validation": document["fastmri_validation"],
        "fastmri_locked_data_root": document["fastmri_locked_data_root"],
        "evaluation_output_root": document["evaluation_output_root"],
        "invocation_ledger_root": document["invocation_ledger_root"],
        "analysis_output_root": document["analysis_output_root"],
        "evaluation_policy": document["evaluation_policy"],
        "test_payload_accessed": False,
    }


def authorize_core_materialization(*, freeze: Path, dataset: str) -> dict[str, Any]:
    """Authorize one sealed core dataset for deterministic materialization."""

    verified = verify_final_freeze(freeze)
    matches = [
        item for item in verified["core_test_locks"] if item["dataset"] == dataset
    ]
    if len(matches) != 1:
        raise ValueError(f"final freeze lacks one core test lock for {dataset}")
    binding = matches[0]
    for key in ("manifest_path", "data_root", "leakage_report_path", "receipt_path"):
        if Path(str(binding[key])).exists():
            raise PermissionError(
                f"core test materialization output already exists: {binding[key]}"
            )
    ledger_root = Path(str(verified["invocation_ledger_root"])) / "core_materialization"
    if tuple(ledger_root.glob(f"{dataset}.*.json")):
        raise PermissionError("core test materialization already has an attempt")
    return {
        "status": "AUTHORIZED",
        "freeze_path": str(freeze.resolve()),
        "freeze_sha256": verified["sha256"],
        "binding": binding,
        "ledger_root": str(ledger_root),
        "terminal_training_count": len(verified["trainings"]),
        "checkpoint_diagnostic_count": len(verified["checkpoint_diagnostics"]),
        "test_payload_accessed": False,
    }


def authorize_fastmri_data_access(*, freeze: Path) -> dict[str, Any]:
    """Authorize one streaming pass over the sealed fastMRI validation archive."""

    verified = verify_final_freeze(freeze)
    output_root = Path(str(verified["fastmri_locked_data_root"])).resolve()
    if output_root.exists():
        raise PermissionError("locked fastMRI data root already exists")
    ledger_root = Path(str(verified["invocation_ledger_root"])) / "fastmri_data_access"
    if tuple(ledger_root.glob("locked_data_access.*.json")):
        raise PermissionError("fastMRI locked-data access already has an attempt")
    validation = verified["fastmri_validation"]
    return {
        "status": "AUTHORIZED",
        "freeze_path": str(freeze.resolve()),
        "freeze_sha256": verified["sha256"],
        "archive": {
            "path": validation["archive_path"],
            "size_bytes": validation["archive_size_bytes"],
            "declared_sha256": validation["archive_sha256_claim"],
            "receipt_path": validation["receipt_path"],
            "receipt_sha256": validation["receipt_sha256"],
        },
        "output_root": str(output_root),
        "ledger_root": str(ledger_root),
        "training_prepared_data": verified["fastmri_prepared_data"],
        "test_payload_accessed": False,
    }


def _authorized_core_dataset(
    *, verified: dict[str, Any], dataset: str
) -> dict[str, Any]:
    matches = [
        item for item in verified["core_test_locks"] if item["dataset"] == dataset
    ]
    if len(matches) != 1:
        raise ValueError(f"final freeze lacks one core dataset binding: {dataset}")
    binding = matches[0]
    receipt_path = Path(str(binding["receipt_path"])).resolve()
    receipt = _load_json(receipt_path)
    required = {
        "schema": "hypergan-post-m4-locked-test-materialization-v1",
        "status": "COMPLETED",
        "dataset": dataset,
        "payload_materialized": True,
        "model_inference_performed": False,
        "metrics_computed": False,
        "visualization_performed": False,
        "final_freeze_sha256": verified["sha256"],
        "test_lock_sha256": binding["sha256"],
    }
    if any(receipt.get(key) != value for key, value in required.items()):
        raise ValueError(f"invalid post-M4 core materialization: {dataset}")
    manifest = Path(str(receipt.get("test_manifest_path", ""))).resolve()
    data_root = Path(str(receipt.get("test_data_root", ""))).resolve()
    leakage = Path(str(receipt.get("leakage_report_path", ""))).resolve()
    if (
        manifest != Path(str(binding["manifest_path"])).resolve()
        or data_root != Path(str(binding["data_root"])).resolve()
        or leakage != Path(str(binding["leakage_report_path"])).resolve()
        or not manifest.is_file()
        or not data_root.is_dir()
        or not leakage.is_file()
        or sha256_file(manifest) != receipt.get("test_manifest_sha256")
        or sha256_file(leakage) != receipt.get("leakage_report_sha256")
        or int(receipt.get("test_independent_units", -1))
        != int(binding["expected_test_independent_unit_count"])
    ):
        raise ValueError(f"core materialization binding changed: {dataset}")
    completed_path = (
        Path(str(verified["invocation_ledger_root"]))
        / "core_materialization"
        / f"{dataset}.completed.json"
    )
    completed = _load_json(completed_path)
    if (
        completed.get("schema")
        != "hypergan-post-m4-locked-test-materialization-ledger-v1"
        or completed.get("status") != "COMPLETED"
        or completed.get("receipt_sha256") != sha256_file(receipt_path)
    ):
        raise ValueError(f"core materialization ledger is invalid: {dataset}")
    return {
        "data_root": str(data_root),
        "manifest_path": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "materialization_receipt_path": str(receipt_path),
        "materialization_receipt_sha256": sha256_file(receipt_path),
    }


def _authorized_fastmri_dataset(*, verified: dict[str, Any]) -> dict[str, Any]:
    locked_root = Path(str(verified["fastmri_locked_data_root"])).resolve()
    status_path = locked_root / "locked_preparation_status.json"
    status = _load_json(status_path)
    validation = verified["fastmri_validation"]
    required = {
        "schema": "hypergan-fastmri-locked-validation-preparation-v1",
        "status": "COMPLETED",
        "dataset": "fastmri",
        "partition": "test",
        "freeze_sha256": verified["sha256"],
        "archive_sha256": validation["archive_sha256_claim"],
        "volume_disjoint_with_development_claimed": True,
        "patient_disjoint_claimed": False,
        "test_outcomes_inspected_during_preparation": False,
        "challenge_test_payload_accessed": False,
    }
    if any(status.get(key) != value for key, value in required.items()):
        raise ValueError("invalid post-M4 fastMRI locked-data preparation")
    manifest = locked_root / str(status.get("manifest_path", ""))
    if not manifest.is_file() or sha256_file(manifest) != status.get("manifest_sha256"):
        raise ValueError("post-M4 fastMRI locked manifest changed")
    return {
        "data_root": str(locked_root),
        "manifest_path": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "preparation_status_path": str(status_path),
        "preparation_status_sha256": sha256_file(status_path),
    }


def authorize_test_evaluation(
    *, freeze: Path, config: Path, checkpoint: Path
) -> dict[str, Any]:
    """Authorize one exact terminal checkpoint against one materialized test set."""

    freeze = freeze.resolve()
    config = config.resolve()
    checkpoint = checkpoint.resolve()
    verified = verify_final_freeze(freeze)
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
        raise PermissionError("config/checkpoint is not authorized by final freeze")
    training = matches[0]
    dataset_name = str(training["dataset"])
    if dataset_name == "fastmri":
        dataset = _authorized_fastmri_dataset(verified=verified)
        policy = verified["evaluation_policy"]["fastmri"]
        evidence_sha256 = dataset["preparation_status_sha256"]
    else:
        dataset = _authorized_core_dataset(verified=verified, dataset=dataset_name)
        policy = verified["evaluation_policy"]["core"]
        evidence_sha256 = dataset["materialization_receipt_sha256"]
    identity = str(training["identity"])
    return {
        "status": "AUTHORIZED",
        "freeze_sha256": verified["sha256"],
        "training": training,
        "dataset": dataset,
        "evaluation": policy,
        "output": str(Path(str(verified["evaluation_output_root"])) / identity),
        "invocation_ledger_root": str(
            Path(str(verified["invocation_ledger_root"])) / "evaluations"
        ),
        "frozen_context": {
            "schema": "hypergan-post-m4-locked-evaluation-context-v1",
            "path": str(freeze),
            "sha256": verified["sha256"],
            "training_identity": identity,
            "dataset_manifest_sha256": dataset["manifest_sha256"],
            "materialization_evidence_sha256": evidence_sha256,
        },
        "test_payload_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record")
    record.add_argument("--project", required=True, type=Path)
    record.add_argument("--hyperjax", required=True, type=Path)
    record.add_argument("--training-freeze", required=True, type=Path)
    record.add_argument("--evaluation-design-freeze", required=True, type=Path)
    record.add_argument("--registry", required=True, type=Path)
    record.add_argument("--fastmri-locked-data-root", required=True, type=Path)
    record.add_argument("--evaluation-output-root", required=True, type=Path)
    record.add_argument("--invocation-ledger-root", required=True, type=Path)
    record.add_argument("--analysis-output-root", required=True, type=Path)
    record.add_argument("--output", required=True, type=Path)
    record.add_argument("--reviewer-identity", required=True)
    record.add_argument("--reviewer-role", required=True)
    record.add_argument("--frozen-at-utc", required=True)
    record.add_argument("--attest-human-final-freeze", action="store_true")
    verify = commands.add_parser("verify")
    verify.add_argument("--freeze", required=True, type=Path)
    core_data = commands.add_parser("authorize-core-data")
    core_data.add_argument("--freeze", required=True, type=Path)
    core_data.add_argument("--dataset", required=True, choices=CORE_DATASETS)
    fastmri_data = commands.add_parser("authorize-fastmri-data")
    fastmri_data.add_argument("--freeze", required=True, type=Path)
    evaluation = commands.add_parser("authorize-evaluation")
    evaluation.add_argument("--freeze", required=True, type=Path)
    evaluation.add_argument("--config", required=True, type=Path)
    evaluation.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "record":
        result = record_final_freeze(
            project=args.project,
            hyperjax=args.hyperjax,
            training_freeze=args.training_freeze,
            evaluation_design_freeze=args.evaluation_design_freeze,
            registry=args.registry,
            fastmri_locked_data_root=args.fastmri_locked_data_root,
            evaluation_output_root=args.evaluation_output_root,
            invocation_ledger_root=args.invocation_ledger_root,
            analysis_output_root=args.analysis_output_root,
            output=args.output,
            reviewer_identity=args.reviewer_identity,
            reviewer_role=args.reviewer_role,
            frozen_at_utc=args.frozen_at_utc,
            human_freeze_attested=args.attest_human_final_freeze,
        )
    elif args.command == "verify":
        result = verify_final_freeze(args.freeze)
    elif args.command == "authorize-core-data":
        result = authorize_core_materialization(
            freeze=args.freeze, dataset=args.dataset
        )
    elif args.command == "authorize-fastmri-data":
        result = authorize_fastmri_data_access(freeze=args.freeze)
    else:
        result = authorize_test_evaluation(
            freeze=args.freeze,
            config=args.config,
            checkpoint=args.checkpoint,
        )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
