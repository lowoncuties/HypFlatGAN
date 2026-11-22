"""Create and verify the fail-closed protocol for one-shot test evaluation."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.analysis.m4_head_selection import verify_selection
from hypergan_exp.checkpoint_diagnostic_evidence import bind_checkpoint_diagnostics
from hypergan_exp.config import config_hash
from hypergan_exp.confirmatory_training_protocol import (
    EXPERIMENT_HASH_SCOPE,
    SHARED_ROOT,
    TEST_UNIT_COUNTS,
    verify_training_freeze,
)
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.m4_queue import verify_registry_ingestion, verify_training
from hypergan_exp.m4_scope_gate import verify_scope_adoption
from hypergan_exp.phase1_config import Phase1Config, load_phase1_config
from hypergan_exp.reporting import source_tree_hash
from hypergan_exp.statistical_plan import validate_statistical_plan

SCHEMA = "hypergan-focused-confirmatory-freeze-v1"
DATASET_PLAN_SCHEMA = "hypergan-confirmatory-materialized-test-plan-v1"
MATERIALIZATION_SCHEMA = "hypergan-locked-test-materialization-v1"
MATERIALIZATION_LEDGER_SCHEMA = "hypergan-locked-test-materialization-ledger-v1"
DATASETS = ("div2k", "jsrt_bone", "lodopab_ct_exploratory")
SEEDS = (1001, 1002, 1003)
INDEPENDENT_UNITS = {
    "div2k": "original_image",
    "jsrt_bone": "original_radiograph",
    "lodopab_ct_exploratory": "patient",
}
HYPERJAX_HASH_SCOPE = ("src", "pyproject.toml", "uv.lock")
EVALUATION_POLICY = {
    "split": "test",
    "checkpoint_policy": "final_ema_at_100000_updates",
    "corruption_profile": "paper",
    "stochastic_replicates": 5,
    "tile_size": 256,
    "tile_overlap": 128,
    "tile_batch_size": 16,
    "metric_workers": 16,
    "inference_pipeline_depth": 3,
    "save_predictions": True,
    "one_shot_per_training": True,
    "expected_evaluation_count": 36,
}


def _run_registry() -> Path:
    return SHARED_ROOT / "registries/run_registry.parquet"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _require_utc(value: str) -> str:
    if not value.endswith("Z"):
        raise ValueError("frozen_at_utc must end in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError("frozen_at_utc is not valid ISO-8601 UTC") from error
    if parsed.utcoffset() != timedelta(0):
        raise ValueError("frozen_at_utc must be UTC")
    if parsed > datetime.now(timezone.utc) + timedelta(minutes=5):
        raise ValueError("frozen_at_utc cannot be in the future")
    return value


def _expected_models(selected_head: str) -> tuple[str, ...]:
    suffix = "tan" if selected_head == "tangent" else "hyp"
    return ("ee", "he", f"eh_{suffix}", f"hh_{suffix}")


def _validate_dataset_plan(path: Path) -> tuple[dict[str, Any], ...]:
    document = _load_json(path)
    required = {
        "schema": DATASET_PLAN_SCHEMA,
        "status": "FROZEN_INPUT",
        "test_payload_materialized": True,
        "test_evaluation_performed": False,
        "test_metrics_computed": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": document.get(key)}
        for key, expected in required.items()
        if document.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid confirmatory dataset plan: {mismatches}")
    raw_entries = document.get("datasets")
    if not isinstance(raw_entries, list):
        raise ValueError("dataset plan must contain a datasets list")
    entries: list[dict[str, Any]] = []
    for raw in raw_entries:
        if not isinstance(raw, dict):
            raise ValueError("each dataset-plan entry must be an object")
        dataset = str(raw.get("dataset", ""))
        if dataset not in DATASETS:
            raise ValueError(f"unexpected confirmatory dataset: {dataset!r}")
        if raw.get("partition") != "test":
            raise ValueError(
                f"confirmatory dataset must bind test partition: {dataset}"
            )
        if raw.get("independent_unit") != INDEPENDENT_UNITS[dataset]:
            raise ValueError(f"wrong independent unit for {dataset}")
        data_root = Path(str(raw.get("data_root", ""))).resolve()
        manifest = Path(str(raw.get("manifest_path", ""))).resolve()
        leakage_report = Path(str(raw.get("leakage_report_path", ""))).resolve()
        receipt_path = Path(str(raw.get("materialization_receipt_path", ""))).resolve()
        if not data_root.is_dir():
            raise FileNotFoundError(f"confirmatory data root is missing: {data_root}")
        for source in (manifest, leakage_report, receipt_path):
            if not source.is_file():
                raise FileNotFoundError(f"confirmatory input is missing: {source}")
            if not source.is_relative_to(SHARED_ROOT):
                raise ValueError(f"test artifact must use shared storage: {source}")
        receipt = _load_json(receipt_path)
        receipt_required = {
            "schema": MATERIALIZATION_SCHEMA,
            "status": "COMPLETED",
            "dataset": dataset,
            "payload_materialized": True,
            "model_inference_performed": False,
            "metrics_computed": False,
            "visualization_performed": False,
            "test_manifest_path": str(manifest),
            "test_manifest_sha256": sha256_file(manifest),
            "test_data_root": str(data_root),
            "leakage_report_path": str(leakage_report),
            "leakage_report_sha256": sha256_file(leakage_report),
        }
        if any(receipt.get(key) != value for key, value in receipt_required.items()):
            raise ValueError(
                f"invalid locked-test materialization receipt: {receipt_path}"
            )
        started_path = Path(str(receipt.get("started_ledger_path", ""))).resolve()
        if not started_path.is_file() or sha256_file(started_path) != receipt.get(
            "started_ledger_sha256"
        ):
            raise ValueError("materialization start ledger changed or is missing")
        started = _load_json(started_path)
        started_required = {
            "schema": MATERIALIZATION_LEDGER_SCHEMA,
            "status": "STARTED",
            "dataset": dataset,
            "training_freeze_sha256": receipt.get("training_freeze_sha256"),
            "test_lock_sha256": receipt.get("test_lock_sha256"),
            "all_final_trainings_completed": True,
            "final_training_count": 36,
            "all_checkpoint_diagnostics_completed": True,
            "final_checkpoint_diagnostic_count": 27,
            "model_inference_performed": False,
            "metrics_computed": False,
            "visualization_performed": False,
        }
        if any(started.get(key) != value for key, value in started_required.items()):
            raise ValueError("invalid materialization start ledger")
        materialization_started_at = _require_utc(str(started.get("start_time", "")))
        latest_training_completion = _require_utc(
            str(started.get("latest_final_training_completion_time", ""))
        )
        latest_diagnostic_completion = _require_utc(
            str(started.get("latest_checkpoint_diagnostic_completion_time", ""))
        )
        if datetime.fromisoformat(materialization_started_at[:-1] + "+00:00") <= (
            datetime.fromisoformat(latest_training_completion[:-1] + "+00:00")
        ):
            raise ValueError("test materialization started before final training ended")
        if datetime.fromisoformat(materialization_started_at[:-1] + "+00:00") <= (
            datetime.fromisoformat(latest_diagnostic_completion[:-1] + "+00:00")
        ):
            raise ValueError(
                "test materialization started before checkpoint diagnostics ended"
            )
        frame = pd.read_parquet(manifest)
        required_columns = {"dataset", "partition", "source_unit_id"}
        missing = sorted(required_columns - set(frame.columns))
        if missing:
            raise ValueError(f"test manifest lacks required columns: {missing}")
        if frame.empty:
            raise ValueError(f"test manifest is empty: {manifest}")
        if set(frame["dataset"].astype(str)) != {dataset}:
            raise ValueError(f"test manifest mixes dataset identities: {manifest}")
        if set(frame["partition"].astype(str)) != {"test"}:
            raise ValueError(f"test manifest contains a non-test row: {manifest}")
        if frame["source_unit_id"].astype(str).duplicated().any():
            raise ValueError(f"test manifest repeats source_unit_id: {manifest}")
        if dataset == "lodopab_ct_exploratory":
            if "patient_id" not in frame.columns or frame["patient_id"].isna().any():
                raise ValueError(
                    "LoDoPaB test manifest requires patient_id for every row"
                )
        if "is_test_visible" in frame.columns and frame["is_test_visible"].any():
            raise ValueError(f"test manifest marks a test item visible: {manifest}")
        unit_column = (
            "patient_id" if dataset == "lodopab_ct_exploratory" else "source_unit_id"
        )
        independent_unit_count = int(frame[unit_column].astype(str).nunique())
        if (
            receipt.get("test_rows") != len(frame)
            or receipt.get("test_independent_units") != independent_unit_count
        ):
            raise ValueError("materialization receipt counts differ from its manifest")
        completed_path = started_path.with_name(f"{dataset}.completed.json")
        if not completed_path.is_file():
            raise ValueError("materialization completion ledger is missing")
        completed = _load_json(completed_path)
        if (
            completed.get("schema") != MATERIALIZATION_LEDGER_SCHEMA
            or completed.get("status") != "COMPLETED"
            or completed.get("dataset") != dataset
            or completed.get("receipt_sha256") != sha256_file(receipt_path)
        ):
            raise ValueError("materialization completion ledger is invalid")
        entries.append(
            {
                "dataset": dataset,
                "partition": "test",
                "independent_unit": INDEPENDENT_UNITS[dataset],
                "data_root": str(data_root),
                "manifest_path": str(manifest),
                "manifest_sha256": sha256_file(manifest),
                "leakage_report_path": str(leakage_report),
                "leakage_report_sha256": sha256_file(leakage_report),
                "materialization_receipt_path": str(receipt_path),
                "materialization_receipt_sha256": sha256_file(receipt_path),
                "test_lock_path": str(receipt.get("test_lock_path", "")),
                "test_lock_sha256": str(receipt.get("test_lock_sha256", "")),
                "training_freeze_path": str(receipt.get("training_freeze_path", "")),
                "training_freeze_sha256": str(
                    receipt.get("training_freeze_sha256", "")
                ),
                "materialization_started_at": materialization_started_at,
                "materialization_started_ledger_path": str(started_path),
                "materialization_started_ledger_sha256": sha256_file(started_path),
                "nested_source_count": int(len(frame)),
                "independent_unit_count": independent_unit_count,
            }
        )
        if entries[-1]["independent_unit_count"] != TEST_UNIT_COUNTS[dataset]:
            raise ValueError(f"wrong locked-test independent-unit count for {dataset}")
    if tuple(sorted(entry["dataset"] for entry in entries)) != tuple(sorted(DATASETS)):
        raise ValueError("dataset plan must bind exactly the three focused datasets")
    return tuple(sorted(entries, key=lambda entry: str(entry["dataset"])))


def _config_path(project: Path, config: Phase1Config) -> Path:
    return (
        project
        / "configs"
        / "experiment"
        / "m7_confirmatory"
        / f"{config.experiment.id}.yaml"
    )


PAPER_TRAINING_SOURCES = (
    "artifacts/training_log.jsonl",
    "status.tsv",
    "gpu_utilization.csv",
)


def _paper_training_source_hashes(root: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for relative in PAPER_TRAINING_SOURCES:
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"paper training source is missing: {path}")
        result[relative] = sha256_file(path)
    return result


def _training_bindings(
    project: Path,
    training_roots: tuple[Path, ...],
    selected_head: str,
) -> tuple[dict[str, Any], ...]:
    expected = {
        (dataset, model, seed)
        for dataset in DATASETS
        for model in _expected_models(selected_head)
        for seed in SEEDS
    }
    actual: dict[tuple[str, str, int], dict[str, Any]] = {}
    for raw_root in training_roots:
        root = raw_root.resolve()
        resolved = root / "artifacts/resolved_config.yaml"
        if not resolved.is_file():
            raise FileNotFoundError(f"training config is missing: {resolved}")
        config = load_phase1_config(resolved)
        if config.protocol.mode != "confirmatory":
            raise ValueError(f"final freeze rejects a development training: {root}")
        key = (
            config.experiment.dataset,
            config.experiment.model_id,
            config.experiment.seed,
        )
        if key in actual:
            raise ValueError(f"duplicate confirmatory training binding: {key}")
        canonical = _config_path(project, config)
        if not canonical.is_file():
            raise FileNotFoundError(f"canonical M7 config is missing: {canonical}")
        canonical_config = load_phase1_config(canonical)
        if config_hash(config) != config_hash(canonical_config):
            raise ValueError(f"training config differs from canonical config: {root}")
        verification = verify_training(canonical_config, root)
        registry_verification = verify_registry_ingestion(
            canonical_config, root, _run_registry()
        )
        registry_ingestion_path = root / "registry_ingestion.json"
        run_status_path = root / "artifacts/run_status.json"
        run_status = _load_json(run_status_path)
        actual[key] = {
            "dataset": key[0],
            "model_id": key[1],
            "seed": key[2],
            "identity": config.experiment.id,
            "config_path": str(canonical.resolve()),
            "config_sha256": sha256_file(canonical),
            "config_hash": config_hash(canonical_config),
            "training_root": str(root),
            "training_status_sha256": sha256_file(run_status_path),
            "training_completed_at": _require_utc(str(run_status.get("end_time", ""))),
            "generator_parameter_count": int(run_status["generator_parameter_count"]),
            "discriminator_parameter_count": int(
                run_status["discriminator_parameter_count"]
            ),
            "trainable_curvature_parameter_count": int(
                run_status["trainable_curvature_parameter_count"]
            ),
            "discriminator_receptive_field_pixels": int(
                run_status["discriminator_receptive_field_pixels"]
            ),
            "checkpoint_path": verification["checkpoint"],
            "checkpoint_sha256": verification["checkpoint_sha256"],
            "paper_training_source_hashes": _paper_training_source_hashes(root),
            "registry_run_id": registry_verification["run_id"],
            "registry_ingestion_path": str(registry_ingestion_path),
            "registry_ingestion_sha256": sha256_file(registry_ingestion_path),
        }
    if set(actual) != expected:
        missing = sorted(expected - set(actual))
        extra = sorted(set(actual) - expected)
        raise ValueError(
            "freeze requires the exact 36-run selected geometry matrix; "
            f"missing={missing}, extra={extra}"
        )
    return tuple(actual[key] for key in sorted(actual))


def _training_capacity_fairness(
    trainings: tuple[dict[str, Any], ...], selected_head: str
) -> dict[str, Any]:
    suffix = "tan" if selected_head == "tangent" else "hyp"
    models = {"ee", "he", f"eh_{suffix}", f"hh_{suffix}"}
    indexed = {
        (str(item["dataset"]), int(item["seed"]), str(item["model_id"])): item
        for item in trainings
    }
    expected = {
        (dataset, seed, model)
        for dataset in DATASETS
        for seed in SEEDS
        for model in models
    }
    if set(indexed) != expected:
        raise ValueError("capacity fairness requires the selected 36-run matrix")
    comparisons: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for seed in SEEDS:
            reference = indexed[(dataset, seed, "ee")]
            reference_generator = int(reference["generator_parameter_count"])
            reference_discriminator = int(reference["discriminator_parameter_count"])
            reference_receptive_field = int(
                reference["discriminator_receptive_field_pixels"]
            )
            reference_curvature_parameters = int(
                reference["trainable_curvature_parameter_count"]
            )
            if reference_curvature_parameters != 0:
                raise ValueError(
                    "focused protocol requires fixed E/E curvature metadata"
                )
            for model in sorted(models - {"ee"}):
                candidate = indexed[(dataset, seed, model)]
                generator_delta = (
                    int(candidate["generator_parameter_count"]) - reference_generator
                )
                discriminator_delta = (
                    int(candidate["discriminator_parameter_count"])
                    - reference_discriminator
                )
                receptive_field = int(candidate["discriminator_receptive_field_pixels"])
                curvature_parameters = int(
                    candidate["trainable_curvature_parameter_count"]
                )
                if (
                    generator_delta != 0
                    or discriminator_delta != 0
                    or receptive_field != reference_receptive_field
                    or curvature_parameters != 0
                ):
                    raise ValueError(
                        "confirmatory capacity or receptive-field advantage detected: "
                        f"{dataset}/seed{seed}/{model}/generator_delta="
                        f"{generator_delta}/discriminator_delta={discriminator_delta}/"
                        f"receptive_field={receptive_field}/"
                        f"trainable_curvature_parameters={curvature_parameters}"
                    )
                comparisons.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "reference_model_id": "ee",
                        "candidate_model_id": model,
                        "reference_generator_parameters": reference_generator,
                        "candidate_generator_parameters": int(
                            candidate["generator_parameter_count"]
                        ),
                        "generator_parameter_delta": generator_delta,
                        "reference_discriminator_parameters": reference_discriminator,
                        "candidate_discriminator_parameters": int(
                            candidate["discriminator_parameter_count"]
                        ),
                        "discriminator_parameter_delta": discriminator_delta,
                        "reference_trainable_curvature_parameters": (
                            reference_curvature_parameters
                        ),
                        "trainable_curvature_parameters": curvature_parameters,
                        "reference_receptive_field_pixels": reference_receptive_field,
                        "candidate_receptive_field_pixels": receptive_field,
                        "capacity_matched": True,
                    }
                )
    return {
        "schema": "hypergan-confirmatory-capacity-fairness-v1",
        "status": "PASSED",
        "comparison_count": 27,
        "comparisons": comparisons,
    }


def record_frozen_protocol(
    *,
    project: Path,
    hyperjax_root: Path,
    training_freeze: Path,
    scope_adoption: Path,
    head_selection: Path,
    dataset_plan: Path,
    statistical_plan: Path,
    training_roots: tuple[Path, ...],
    diagnostic_output_root: Path,
    invocation_ledger_root: Path,
    output: Path,
    reviewer_identity: str,
    reviewer_role: str,
    frozen_at_utc: str,
    human_freeze_attested: bool,
) -> dict[str, Any]:
    """Bind source, models, checkpoints, test manifests, and analysis before access."""

    if output.exists():
        raise FileExistsError(f"frozen protocol already exists: {output}")
    if not human_freeze_attested:
        raise ValueError("explicit human protocol-freeze attestation is required")
    reviewer_identity = reviewer_identity.strip()
    reviewer_role = reviewer_role.strip()
    if len(reviewer_identity) < 3 or len(reviewer_role) < 3:
        raise ValueError(
            "reviewer identity and role must each contain at least 3 chars"
        )
    frozen_at_utc = _require_utc(frozen_at_utc)
    project = project.resolve()
    hyperjax_root = hyperjax_root.resolve()
    training_freeze = training_freeze.resolve()
    scope_adoption = scope_adoption.resolve()
    head_selection = head_selection.resolve()
    dataset_plan = dataset_plan.resolve()
    statistical_plan = statistical_plan.resolve()
    diagnostic_output_root = diagnostic_output_root.resolve()
    invocation_ledger_root = invocation_ledger_root.resolve()
    if not diagnostic_output_root.is_relative_to(SHARED_ROOT):
        raise ValueError("checkpoint diagnostics must use shared approved storage")
    if not invocation_ledger_root.is_relative_to(SHARED_ROOT):
        raise ValueError("test invocation ledger must use shared approved storage")
    if invocation_ledger_root.exists() and any(invocation_ledger_root.iterdir()):
        raise ValueError("test invocation ledger must be absent or empty at freeze")
    pretraining = verify_training_freeze(training_freeze)
    scope = verify_scope_adoption(scope_adoption)
    selection_document = _load_json(head_selection)
    selected_head = str(selection_document.get("selected_head", ""))
    selection = verify_selection(head_selection, selected_head)
    statistical_plan_binding = validate_statistical_plan(
        statistical_plan,
        selected_head=selected_head,
    )
    if pretraining["selected_head"] != selected_head:
        raise ValueError("pre-training freeze and final head selection disagree")
    if Path(str(pretraining["experiment_root"])).resolve() != project:
        raise ValueError("pre-training freeze binds a different experiment source")
    if Path(str(pretraining["hyperjax_root"])).resolve() != hyperjax_root:
        raise ValueError("pre-training freeze binds a different HyperJAX source")
    pretraining_inputs = _load_json(training_freeze)["inputs"]
    expected_pretraining_inputs = {
        "scope_adoption_path": str(scope_adoption),
        "scope_adoption_sha256": scope["sha256"],
        "head_selection_path": str(head_selection),
        "head_selection_sha256": selection["sha256"],
        "statistical_plan_path": str(statistical_plan),
        "statistical_plan_sha256": sha256_file(statistical_plan),
    }
    if any(
        pretraining_inputs.get(key) != value
        for key, value in expected_pretraining_inputs.items()
    ):
        raise ValueError("final freeze inputs differ from the pre-training freeze")
    if pretraining.get("statistical_plan") != statistical_plan_binding:
        raise ValueError(
            "final freeze statistical plan differs from the pre-training freeze"
        )
    datasets = _validate_dataset_plan(dataset_plan)
    pretraining_datasets = {
        str(item["dataset"]): item for item in pretraining["datasets"]
    }
    for item in datasets:
        before = pretraining_datasets.get(str(item["dataset"]))
        if not isinstance(before, dict):
            raise ValueError("final dataset was absent from the pre-training freeze")
        expected = {
            "data_root": before["expected_test_data_root"],
            "manifest_path": before["expected_test_manifest_path"],
            "leakage_report_path": before["expected_leakage_report_path"],
            "materialization_receipt_path": before[
                "expected_materialization_receipt_path"
            ],
            "test_lock_path": before["test_lock_path"],
            "test_lock_sha256": before["test_lock_sha256"],
            "training_freeze_path": str(training_freeze),
            "training_freeze_sha256": pretraining["sha256"],
        }
        actual = {key: item[key] for key in expected}
        if actual != expected:
            raise ValueError(
                "final test binding differs from the pre-training freeze: "
                f"{item['dataset']}"
            )
    if not training_roots:
        frozen_training_root = Path(str(pretraining["output_root"])) / "training"
        training_roots = tuple(
            frozen_training_root / str(item["identity"])
            for item in pretraining["configs"]
        )
    trainings = _training_bindings(project, training_roots, selected_head)
    capacity_fairness = _training_capacity_fairness(trainings, selected_head)
    diagnostics = bind_checkpoint_diagnostics(trainings, diagnostic_output_root)
    last_training_completion = max(
        datetime.fromisoformat(str(item["training_completed_at"])[:-1] + "+00:00")
        for item in trainings
    )
    first_test_materialization = min(
        datetime.fromisoformat(str(item["materialization_started_at"])[:-1] + "+00:00")
        for item in datasets
    )
    if first_test_materialization <= last_training_completion:
        raise ValueError(
            "all 36 final trainings must finish before any test payload materialization"
        )
    pretraining_configs = {
        str(item["identity"]): item for item in pretraining["configs"]
    }
    pretraining_output = Path(str(pretraining["output_root"])).resolve()
    for item in trainings:
        before = pretraining_configs.get(str(item["identity"]))
        if not isinstance(before, dict):
            raise ValueError("final training was absent from the pre-training freeze")
        if any(
            item[key] != before[key]
            for key in ("config_path", "config_sha256", "config_hash")
        ):
            raise ValueError(
                "final training config differs from the pre-training freeze"
            )
        expected_root = pretraining_output / "training" / str(item["identity"])
        if Path(str(item["training_root"])).resolve() != expected_root:
            raise ValueError("final training is outside its pre-frozen output root")
    hyperjax_hash = source_tree_hash(hyperjax_root, HYPERJAX_HASH_SCOPE)
    expected_hyperjax_hashes = {
        load_phase1_config(Path(item["config_path"])).software.hyperjax_source_hash
        for item in trainings
    }
    if expected_hyperjax_hashes != {hyperjax_hash}:
        raise ValueError("frozen trainings and HyperJAX source do not match")
    amendment = project / "protocols/amendments/0009-focused-first-publication-scope.md"
    if not amendment.is_file():
        raise FileNotFoundError(f"focused-scope amendment is missing: {amendment}")
    result = {
        "schema": SCHEMA,
        "status": "FROZEN",
        "protocol_version": "1.0.0",
        "scope": "focused_gan_confirmatory_test",
        "human_freeze_attested": True,
        "test_payload_materialized_after_final_training": True,
        "test_evaluation_accessed_before_freeze": False,
        "test_metrics_computed_before_freeze": False,
        "frozen_at_utc": frozen_at_utc,
        "reviewer": {"identity": reviewer_identity, "role": reviewer_role},
        "selected_head": selected_head,
        "datasets": list(datasets),
        "trainings": list(trainings),
        "training_capacity_fairness": capacity_fairness,
        "statistical_plan": statistical_plan_binding,
        "checkpoint_diagnostic_root": str(diagnostic_output_root),
        "checkpoint_diagnostics": list(diagnostics),
        "terminal_registry": {
            "path": str(_run_registry()),
            "required_training_count": 36,
            "row_identity": "experiment_id-config_hash_prefix",
        },
        "software": {
            "experiment_root": str(project),
            "experiment_source_tree_sha256": source_tree_hash(
                project, EXPERIMENT_HASH_SCOPE
            ),
            "experiment_hash_scope": list(EXPERIMENT_HASH_SCOPE),
            "hyperjax_root": str(hyperjax_root),
            "hyperjax_source_tree_sha256": hyperjax_hash,
            "hyperjax_hash_scope": list(HYPERJAX_HASH_SCOPE),
        },
        "evaluation": dict(EVALUATION_POLICY),
        "statistics": {
            "hierarchical_bootstrap_replicates": 10000,
            "bootstrap_seed": 314159,
            "holm_correction": True,
            "independent_units": INDEPENDENT_UNITS,
        },
        "invocation_ledger_root": str(invocation_ledger_root),
        "inputs": {
            "training_freeze_path": str(training_freeze),
            "training_freeze_sha256": pretraining["sha256"],
            "scope_adoption_path": str(scope_adoption),
            "scope_adoption_sha256": scope["sha256"],
            "head_selection_path": str(head_selection),
            "head_selection_sha256": selection["sha256"],
            "dataset_plan_path": str(dataset_plan),
            "dataset_plan_sha256": sha256_file(dataset_plan),
            "statistical_plan_path": str(statistical_plan),
            "statistical_plan_sha256": sha256_file(statistical_plan),
            "amendment_path": str(amendment.resolve()),
            "amendment_sha256": sha256_file(amendment),
        },
    }
    write_json_exclusive(output, result)
    return result


def _rehash_bound_file(document: dict[str, Any], prefix: str) -> None:
    inputs = document["inputs"]
    path = Path(str(inputs.get(f"{prefix}_path", "")))
    digest = str(inputs.get(f"{prefix}_sha256", ""))
    if not path.is_file() or sha256_file(path) != digest:
        raise ValueError(f"frozen protocol input changed or is missing: {prefix}")


def verify_frozen_protocol(
    path: Path, *, verify_training_artifacts: bool = True
) -> dict[str, Any]:
    """Revalidate every bound byte except image payload before test decoding."""

    path = path.resolve()
    document = _load_json(path)
    required = {
        "schema": SCHEMA,
        "status": "FROZEN",
        "protocol_version": "1.0.0",
        "scope": "focused_gan_confirmatory_test",
        "human_freeze_attested": True,
        "test_payload_materialized_after_final_training": True,
        "test_evaluation_accessed_before_freeze": False,
        "test_metrics_computed_before_freeze": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": document.get(key)}
        for key, expected in required.items()
        if document.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid frozen protocol: {mismatches}")
    if not isinstance(document.get("inputs"), dict):
        raise ValueError("frozen protocol lacks input bindings")
    for prefix in (
        "training_freeze",
        "scope_adoption",
        "head_selection",
        "dataset_plan",
        "statistical_plan",
        "amendment",
    ):
        _rehash_bound_file(document, prefix)
    selected_head = str(document.get("selected_head", ""))
    pretraining = verify_training_freeze(
        Path(str(document["inputs"]["training_freeze_path"]))
    )
    if pretraining["selected_head"] != selected_head:
        raise ValueError("pre-training and final freezes select different heads")
    statistical_plan = validate_statistical_plan(
        Path(str(document["inputs"]["statistical_plan_path"])),
        selected_head=selected_head,
    )
    if statistical_plan != pretraining.get(
        "statistical_plan"
    ) or statistical_plan != document.get("statistical_plan"):
        raise ValueError("frozen statistical-plan binding no longer reproduces")
    verify_scope_adoption(Path(str(document["inputs"]["scope_adoption_path"])))
    verify_selection(
        Path(str(document["inputs"]["head_selection_path"])), selected_head
    )
    datasets = _validate_dataset_plan(
        Path(str(document["inputs"]["dataset_plan_path"]))
    )
    if list(datasets) != document.get("datasets"):
        raise ValueError("frozen dataset bindings no longer reproduce")
    pretraining_datasets = {
        str(item["dataset"]): item for item in pretraining["datasets"]
    }
    for item in datasets:
        before = pretraining_datasets.get(str(item["dataset"]))
        if not isinstance(before, dict) or any(
            item[key] != before[before_key]
            for key, before_key in (
                ("data_root", "expected_test_data_root"),
                ("manifest_path", "expected_test_manifest_path"),
                ("leakage_report_path", "expected_leakage_report_path"),
                (
                    "materialization_receipt_path",
                    "expected_materialization_receipt_path",
                ),
                ("test_lock_path", "test_lock_path"),
                ("test_lock_sha256", "test_lock_sha256"),
            )
        ):
            raise ValueError("final test binding differs from the pre-training freeze")
        if (
            item["training_freeze_path"]
            != str(Path(str(document["inputs"]["training_freeze_path"])).resolve())
            or item["training_freeze_sha256"] != pretraining["sha256"]
        ):
            raise ValueError("test materialization used a different training freeze")
    software = document.get("software")
    if not isinstance(software, dict):
        raise ValueError("frozen protocol lacks software bindings")
    project = Path(str(software.get("experiment_root", ""))).resolve()
    hyperjax_root = Path(str(software.get("hyperjax_root", ""))).resolve()
    if Path(str(pretraining["experiment_root"])).resolve() != project:
        raise ValueError("pre-training and final freezes bind different source trees")
    if Path(str(pretraining["hyperjax_root"])).resolve() != hyperjax_root:
        raise ValueError("pre-training and final freezes bind different HyperJAX trees")
    if software.get("experiment_hash_scope") != list(EXPERIMENT_HASH_SCOPE):
        raise ValueError("frozen protocol experiment source scope changed")
    if source_tree_hash(project, EXPERIMENT_HASH_SCOPE) != software.get(
        "experiment_source_tree_sha256"
    ):
        raise ValueError("frozen experiment source tree changed")
    if source_tree_hash(hyperjax_root, HYPERJAX_HASH_SCOPE) != software.get(
        "hyperjax_source_tree_sha256"
    ):
        raise ValueError("frozen HyperJAX source tree changed")
    trainings = document.get("trainings")
    if not isinstance(trainings, list) or len(trainings) != 36:
        raise ValueError("frozen protocol must bind exactly 36 trainings")
    terminal_registry = document.get("terminal_registry")
    expected_registry = {
        "path": str(_run_registry()),
        "required_training_count": 36,
        "row_identity": "experiment_id-config_hash_prefix",
    }
    if terminal_registry != expected_registry:
        raise ValueError("frozen protocol binds the wrong terminal registry")
    seen: set[tuple[str, str, int]] = set()
    for item in trainings:
        if not isinstance(item, dict):
            raise ValueError("invalid frozen training binding")
        key = (
            str(item.get("dataset", "")),
            str(item.get("model_id", "")),
            int(item.get("seed", -1)),
        )
        if key in seen:
            raise ValueError(f"frozen protocol repeats training: {key}")
        seen.add(key)
    expected = {
        (dataset, model, seed)
        for dataset in DATASETS
        for model in _expected_models(selected_head)
        for seed in SEEDS
    }
    if seen != expected:
        raise ValueError("frozen training bindings do not form the selected matrix")
    capacity_fairness = _training_capacity_fairness(tuple(trainings), selected_head)
    if capacity_fairness != document.get("training_capacity_fairness"):
        raise ValueError("frozen training capacity fairness no longer reproduces")
    diagnostic_output_root = Path(
        str(document.get("checkpoint_diagnostic_root", ""))
    ).resolve()
    if not diagnostic_output_root.is_relative_to(SHARED_ROOT):
        raise ValueError("frozen checkpoint diagnostics use unapproved storage")
    diagnostics = document.get("checkpoint_diagnostics")
    if not isinstance(diagnostics, list) or len(diagnostics) != 27:
        raise ValueError("frozen protocol must bind exactly 27 diagnostics")
    rebound_diagnostics = bind_checkpoint_diagnostics(
        tuple(trainings), diagnostic_output_root
    )
    if list(rebound_diagnostics) != diagnostics:
        raise ValueError("frozen checkpoint diagnostics no longer reproduce")
    training_completion_times = [
        datetime.fromisoformat(
            _require_utc(str(item.get("training_completed_at", "")))[:-1] + "+00:00"
        )
        for item in trainings
    ]
    materialization_start_times = [
        datetime.fromisoformat(
            _require_utc(str(item["materialization_started_at"]))[:-1] + "+00:00"
        )
        for item in datasets
    ]
    if min(materialization_start_times) <= max(training_completion_times):
        raise ValueError("test payload was materialized before final training ended")
    pretraining_configs = {
        str(item["identity"]): item for item in pretraining["configs"]
    }
    pretraining_output = Path(str(pretraining["output_root"])).resolve()
    for item in trainings:
        before = pretraining_configs.get(str(item.get("identity", "")))
        if not isinstance(before, dict) or any(
            item.get(key) != before.get(key)
            for key in ("config_path", "config_sha256", "config_hash")
        ):
            raise ValueError("final training differs from its pre-training freeze")
        root = Path(str(item["training_root"])).resolve()
        if root != pretraining_output / "training" / str(item["identity"]):
            raise ValueError("final training is outside its pre-frozen output root")
    if verify_training_artifacts:
        for item in trainings:
            config_path = Path(str(item["config_path"]))
            root = Path(str(item["training_root"]))
            config = load_phase1_config(config_path)
            if config_hash(config) != item.get("config_hash"):
                raise ValueError(f"frozen config identity changed: {config_path}")
            if sha256_file(config_path) != item.get("config_sha256"):
                raise ValueError(f"frozen config changed: {config_path}")
            verification = verify_training(config, root)
            registry_verification = verify_registry_ingestion(
                config, root, _run_registry()
            )
            if verification["checkpoint"] != item.get("checkpoint_path"):
                raise ValueError(f"frozen checkpoint path changed: {root}")
            if verification["checkpoint_sha256"] != item.get("checkpoint_sha256"):
                raise ValueError(f"frozen checkpoint bytes changed: {root}")
            if sha256_file(root / "artifacts/run_status.json") != item.get(
                "training_status_sha256"
            ):
                raise ValueError(f"frozen training status changed: {root}")
            if _paper_training_source_hashes(root) != item.get(
                "paper_training_source_hashes"
            ):
                raise ValueError(f"frozen paper training source changed: {root}")
            registry_ingestion_path = root / "registry_ingestion.json"
            if (
                registry_verification["run_id"] != item.get("registry_run_id")
                or str(registry_ingestion_path) != item.get("registry_ingestion_path")
                or sha256_file(registry_ingestion_path)
                != item.get("registry_ingestion_sha256")
            ):
                raise ValueError(f"frozen registry evidence changed: {root}")
            status = _load_json(root / "artifacts/run_status.json")
            if status.get("end_time") != item.get("training_completed_at"):
                raise ValueError(f"frozen training completion time changed: {root}")
    evaluation = document.get("evaluation")
    if evaluation != EVALUATION_POLICY:
        raise ValueError("frozen evaluation policy changed or is incomplete")
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "selected_head": selected_head,
        "experiment_root": str(project),
        "hyperjax_root": str(hyperjax_root),
        "training_output_root": str(pretraining_output),
        "invocation_ledger_root": str(document.get("invocation_ledger_root", "")),
        "evaluation": evaluation,
        "datasets": datasets,
        "trainings": tuple(trainings),
        "training_config_fairness": pretraining["config_fairness"],
        "training_capacity_fairness": capacity_fairness,
        "statistical_plan": statistical_plan,
        "checkpoint_diagnostic_root": str(diagnostic_output_root),
        "checkpoint_diagnostics": rebound_diagnostics,
        "test_payload_materialized": True,
        "test_evaluation_started": False,
    }


def authorize_test_evaluation(
    *,
    freeze: Path,
    config: Path,
    checkpoint: Path,
) -> dict[str, Any]:
    """Resolve one exact frozen training and its exact held-out dataset binding."""

    verified = verify_frozen_protocol(freeze, verify_training_artifacts=False)
    config = config.resolve()
    checkpoint = checkpoint.resolve()
    config_digest = sha256_file(config)
    checkpoint_digest = sha256_file(checkpoint)
    candidates = [
        item
        for item in verified["trainings"]
        if item["config_path"] == str(config)
        and item["config_sha256"] == config_digest
        and item["checkpoint_path"] == str(checkpoint)
        and item["checkpoint_sha256"] == checkpoint_digest
    ]
    if len(candidates) != 1:
        raise PermissionError("config/checkpoint pair is not authorized by the freeze")
    training = candidates[0]
    loaded_config = load_phase1_config(config)
    if loaded_config.protocol.mode != "confirmatory":
        raise PermissionError("locked test evaluation rejects development configs")
    if config_hash(loaded_config) != training.get("config_hash"):
        raise PermissionError("authorized config content does not match its identity")
    verification = verify_training(loaded_config, Path(str(training["training_root"])))
    registry_verification = verify_registry_ingestion(
        loaded_config,
        Path(str(training["training_root"])),
        _run_registry(),
    )
    if verification["checkpoint"] != str(checkpoint):
        raise PermissionError("authorized training resolves a different checkpoint")
    if verification["checkpoint_sha256"] != checkpoint_digest:
        raise PermissionError("authorized checkpoint bytes changed")
    if sha256_file(
        Path(str(training["training_root"])) / "artifacts/run_status.json"
    ) != training.get("training_status_sha256"):
        raise PermissionError("authorized training status changed")
    if _paper_training_source_hashes(
        Path(str(training["training_root"]))
    ) != training.get("paper_training_source_hashes"):
        raise PermissionError("authorized paper training source changed")
    registry_ingestion_path = (
        Path(str(training["training_root"])) / "registry_ingestion.json"
    )
    if (
        registry_verification["run_id"] != training.get("registry_run_id")
        or str(registry_ingestion_path) != training.get("registry_ingestion_path")
        or sha256_file(registry_ingestion_path)
        != training.get("registry_ingestion_sha256")
    ):
        raise PermissionError("authorized training registry evidence changed")
    dataset_candidates = [
        item for item in verified["datasets"] if item["dataset"] == training["dataset"]
    ]
    if len(dataset_candidates) != 1:
        raise ValueError("frozen dataset binding is missing or duplicated")
    return {
        "freeze_path": str(freeze.resolve()),
        "freeze_sha256": verified["sha256"],
        "training": training,
        "dataset": dataset_candidates[0],
        "evaluation": verified["evaluation"],
        "invocation_ledger_root": verified["invocation_ledger_root"],
        "test_payload_materialized": True,
        "test_evaluation_started": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    record = subparsers.add_parser("record")
    record.add_argument("--project", required=True, type=Path)
    record.add_argument("--hyperjax-root", required=True, type=Path)
    record.add_argument("--training-freeze", required=True, type=Path)
    record.add_argument("--scope-adoption", required=True, type=Path)
    record.add_argument("--head-selection", required=True, type=Path)
    record.add_argument("--dataset-plan", required=True, type=Path)
    record.add_argument("--statistical-plan", required=True, type=Path)
    record.add_argument("--training-root", action="append", type=Path, default=[])
    record.add_argument("--diagnostic-output-root", required=True, type=Path)
    record.add_argument("--invocation-ledger-root", required=True, type=Path)
    record.add_argument("--output", required=True, type=Path)
    record.add_argument("--reviewer-identity", required=True)
    record.add_argument("--reviewer-role", required=True)
    record.add_argument("--frozen-at-utc", required=True)
    record.add_argument(
        "--attest-human-protocol-freeze", action="store_true", required=True
    )
    verify = subparsers.add_parser("verify")
    verify.add_argument("--freeze", required=True, type=Path)
    authorize = subparsers.add_parser("authorize")
    authorize.add_argument("--freeze", required=True, type=Path)
    authorize.add_argument("--config", required=True, type=Path)
    authorize.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "record":
        result = record_frozen_protocol(
            project=args.project,
            hyperjax_root=args.hyperjax_root,
            training_freeze=args.training_freeze,
            scope_adoption=args.scope_adoption,
            head_selection=args.head_selection,
            dataset_plan=args.dataset_plan,
            statistical_plan=args.statistical_plan,
            training_roots=tuple(args.training_root),
            diagnostic_output_root=args.diagnostic_output_root,
            invocation_ledger_root=args.invocation_ledger_root,
            output=args.output,
            reviewer_identity=args.reviewer_identity,
            reviewer_role=args.reviewer_role,
            frozen_at_utc=args.frozen_at_utc,
            human_freeze_attested=args.attest_human_protocol_freeze,
        )
    elif args.command == "verify":
        result = verify_frozen_protocol(args.freeze)
    else:
        result = authorize_test_evaluation(
            freeze=args.freeze,
            config=args.config,
            checkpoint=args.checkpoint,
        )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
