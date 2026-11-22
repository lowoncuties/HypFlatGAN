"""Recommend and freeze the Poincare discriminator head on DIV2K development."""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.analysis.geometry_matrix import (
    EXPECTED_SEEDS,
    _aggregate_independent_units,
    _hierarchical_bootstrap,
    _load_evaluation,
)
from hypergan_exp.config import config_hash
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.m4_queue import verify_evaluation, verify_training
from hypergan_exp.m4_stabilization import verify_gate as verify_stabilization_gate
from hypergan_exp.phase1_config import load_phase1_config
from hypergan_exp.tracking import utc_now

HEADS = {"tangent": "eh_tan", "hyperplane": "eh_hyp"}
PRACTICAL_PSNR_THRESHOLD_DB = 0.05
SN1_CLEAN_NONINFERIORITY_MARGIN_DB = -0.20
SN1_BOOTSTRAP_NAMESPACE = (
    "div2k|m4-sn1-advancement|clean-psnr|eh-hyp-minus-ee"
)
RECOMMENDATION_V1 = "hypergan-m4-head-recommendation-v1"
RECOMMENDATION_V2 = "hypergan-m4-head-recommendation-v2"
RECOMMENDATION_V3 = "hypergan-m4-head-recommendation-v3"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _verified_recommendation(path: Path) -> dict[str, Any]:
    path = path.resolve()
    document = _load_json(path)
    schema = document.get("schema")
    if schema not in {RECOMMENDATION_V1, RECOMMENDATION_V2, RECOMMENDATION_V3}:
        raise ValueError(f"unsupported head-recommendation schema: {schema!r}")
    required = {
        "schema": schema,
        "scope": "div2k_development_validation_only",
        "test_data_accessed": False,
    }
    if schema != RECOMMENDATION_V3:
        required["status"] = "RECOMMENDATION_READY_PENDING_HUMAN_FREEZE"
    mismatches = {
        key: {"expected": expected, "actual": document.get(key)}
        for key, expected in required.items()
        if document.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid head recommendation: {mismatches}")
    inputs = document.get("inputs")
    artifacts = document.get("artifacts")
    if not isinstance(inputs, dict) or not isinstance(artifacts, dict):
        raise ValueError("head recommendation lacks hash-bound inputs or artifacts")
    method_path = Path(str(inputs.get("method_path", "")))
    method_digest = str(inputs.get("method_sha256", ""))
    if not method_path.is_file() or sha256_file(method_path) != method_digest:
        raise ValueError("head-selection method changed or is missing")
    artifact_name = (
        "paired_clean_psnr.parquet"
        if schema == RECOMMENDATION_V1
        else "eligible_head_clean_psnr.parquet"
    )
    if set(artifacts) != {artifact_name}:
        raise ValueError("head recommendation has an unexpected artifact set")
    artifact_path = path.parent / artifact_name
    artifact_digest = str(artifacts.get(artifact_name, ""))
    if not artifact_path.is_file() or sha256_file(artifact_path) != artifact_digest:
        raise ValueError("head-selection evidence changed or is missing")
    if schema == RECOMMENDATION_V2:
        review_path = Path(str(inputs.get("review_path", "")))
        review_digest = str(inputs.get("review_sha256", ""))
        if not review_path.is_file() or sha256_file(review_path) != review_digest:
            raise ValueError("stability-failover review changed or is missing")
        review = _load_json(review_path)
        required_review = {
            "schema": "hypergan-m4-failure-continuation-human-review-v1",
            "status": "COMPLETED_AS_RELAYED_BY_PROJECT_OWNER",
            "human_review_attested": True,
            "decision": "ADOPT_AMENDMENT_0015_AS_IMPLEMENTED",
        }
        if any(review.get(key) != value for key, value in required_review.items()):
            raise ValueError("stability-failover review has invalid content")
        reviewer = review.get("reviewer")
        if reviewer != {"identity": "Luke", "role": "MLE"}:
            raise ValueError("stability-failover review has the wrong reviewer")
        review_amendment = review.get("amendment")
        if (
            not isinstance(review_amendment, dict)
            or review_amendment.get("sha256") != method_digest
        ):
            raise ValueError("stability-failover review binds another amendment")
        conditions = review.get("conditions")
        required_conditions = {
            "preserve_tangent_seed1001_failed_numerical": True,
            "retry_failed_tangent_seed1001": False,
            "launch_remaining_tangent_seeds": False,
            "hyperplane_requires_all_three_original_gates": True,
            "locked_test_accessed": False,
        }
        if not isinstance(conditions, dict) or any(
            conditions.get(key) != value
            for key, value in required_conditions.items()
        ):
            raise ValueError("stability-failover review conditions are incomplete")
        failure = inputs.get("numerical_failure")
        if not isinstance(failure, dict):
            raise ValueError("stability-failover recommendation lacks failure evidence")
        for name in ("status", "stderr", "resolved_config", "registry_ingestion"):
            source = Path(str(failure.get(f"{name}_path", "")))
            digest = str(failure.get(f"{name}_sha256", ""))
            if not source.is_file() or sha256_file(source) != digest:
                raise ValueError(f"numerical-failure evidence changed: {name}")
        wrapper: dict[str, str] = {}
        status_path = Path(str(failure["status_path"]))
        for line in status_path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition("\t")
            if not separator or key in wrapper:
                raise ValueError("numerical-failure runner status is malformed")
            wrapper[key] = value
        failure_end = datetime.fromisoformat(
            str(wrapper.get("end_utc", "")).replace("Z", "+00:00")
        )
        reviewed_at = datetime.fromisoformat(
            str(review.get("reviewed_at_utc", "")).replace("Z", "+00:00")
        )
        if reviewed_at <= failure_end:
            raise ValueError("stability-failover review predates the observed failure")
    elif schema == RECOMMENDATION_V3:
        if document.get("selection_basis") != (
            "prospectively_selected_sn1_stabilized_hyperplane_candidate"
        ):
            raise ValueError("SN1 recommendation has an invalid selection basis")
        gate_path = Path(str(inputs.get("stabilization_gate_path", "")))
        gate_digest = str(inputs.get("stabilization_gate_sha256", ""))
        if not gate_path.is_file() or sha256_file(gate_path) != gate_digest:
            raise ValueError("SN1 stabilization gate changed or is missing")
        gate = verify_stabilization_gate(gate_path)
        if gate["gate_sha256"] != gate_digest:
            raise ValueError("SN1 recommendation binds another stabilization gate")
        gate_document = _load_json(gate_path)
        pair = gate_document.get("pair_verification")
        stabilization_method = Path(
            str(inputs.get("stabilization_method_path", ""))
        )
        stabilization_method_digest = str(
            inputs.get("stabilization_method_sha256", "")
        )
        if (
            not stabilization_method.is_file()
            or sha256_file(stabilization_method) != stabilization_method_digest
        ):
            raise ValueError("SN1 stabilization amendment changed or is missing")
        if (
            not isinstance(pair, dict)
            or pair.get("amendment") != str(stabilization_method.resolve())
            or pair.get("amendment_sha256") != stabilization_method_digest
        ):
            raise ValueError(
                "SN1 gate and recommendation bind different stabilization amendments"
            )
        evaluations = inputs.get("evaluations")
        if not isinstance(evaluations, list) or len(evaluations) != 6:
            raise ValueError("SN1 recommendation lacks six evaluation bindings")
        for record in evaluations:
            if not isinstance(record, dict):
                raise ValueError("SN1 recommendation has an invalid evaluation")
            root = Path(str(record.get("root", ""))).resolve()
            artifacts_root = _artifact_root(root)
            paths = {
                "status_sha256": artifacts_root / "evaluation_status.json",
                "settings_sha256": artifacts_root / "evaluation_settings.json",
                "metrics_sha256": artifacts_root / "validation_metrics.parquet",
            }
            for field, source in paths.items():
                if not source.is_file() or sha256_file(source) != record.get(field):
                    raise ValueError(f"SN1 evaluation changed: {source}")
        evidence = pd.read_parquet(artifact_path)
        required_columns = {
            "model_id",
            "seed",
            "independent_unit_id",
            "psnr_db",
        }
        if (
            evidence.empty
            or not required_columns.issubset(evidence.columns)
            or set(evidence["model_id"].astype(str)) != {"ee", "eh_hyp"}
            or set(evidence["seed"].astype(int)) != set(EXPECTED_SEEDS)
            or evidence.duplicated(
                ["model_id", "seed", "independent_unit_id"]
            ).any()
        ):
            raise ValueError("SN1 clean-PSNR evidence is invalid")
        effects = _sn1_clean_psnr_effects(evidence)
        inference = _hierarchical_bootstrap(
            effects[["seed", "independent_unit_id", "oriented_effect"]],
            namespace=SN1_BOOTSTRAP_NAMESPACE,
        )
        if document.get("paired_inference") != inference:
            raise ValueError("SN1 clean-PSNR inference does not match its evidence")
        if document.get("clean_noninferiority_margin_db") != (
            SN1_CLEAN_NONINFERIORITY_MARGIN_DB
        ):
            raise ValueError("SN1 recommendation has the wrong non-inferiority margin")
        expected_decision = _sn1_advancement_decision(inference)
        decision_mismatches = {
            key: {"expected": expected, "actual": document.get(key)}
            for key, expected in expected_decision.items()
            if document.get(key) != expected
        }
        if decision_mismatches:
            raise ValueError(
                f"SN1 advancement disposition is inconsistent: {decision_mismatches}"
            )
    return document


def _verify_failed_tangent_training(root: Path) -> dict[str, Any]:
    """Verify the immutable M4 tangent numerical failure and registry row."""

    root = root.resolve()
    paths = {
        "status": root / "status.tsv",
        "stderr": root / "command.stderr.log",
        "resolved_config": root / "artifacts/resolved_config.yaml",
        "registry_ingestion": root / "registry_ingestion.json",
    }
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"failed tangent evidence is incomplete: {missing}")
    wrapper: dict[str, str] = {}
    for line in paths["status"].read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("\t")
        if not separator or not key or key in wrapper:
            raise ValueError("failed tangent runner status is malformed")
        wrapper[key] = value
    required_wrapper = {
        "status": "FAILED_COMMAND",
        "gpu_id": "0",
        "allowed_physical_gpu_ids": "0",
        "utilization_policy": "enforce",
        "utilization_status": "PASSED",
        "memory_release_status": "PASSED",
    }
    if any(wrapper.get(key) != value for key, value in required_wrapper.items()):
        raise ValueError("failed tangent runner evidence does not pass resource gates")
    config = load_phase1_config(paths["resolved_config"])
    if (
        config.experiment.id != "div2k_eh_tan_m4_development_seed1001"
        or config.experiment.dataset != "div2k"
        or config.experiment.model_id != "eh_tan"
        or config.experiment.seed != 1001
    ):
        raise ValueError("failed tangent evidence has the wrong experiment identity")
    stderr = paths["stderr"].read_text(encoding="utf-8", errors="replace")
    if "FloatingPointError: non-finite Phase 1 metrics" not in stderr:
        raise ValueError("failed tangent stderr lacks the numerical-failure signature")
    ingestion = _load_json(paths["registry_ingestion"])
    expected_run_id = f"{config.experiment.id}-{config_hash(config)[:12]}"
    required_ingestion = {
        "schema": "hypergan-phase1-terminal-registry-ingestion-v1",
        "status": "PASSED",
        "run_id": expected_run_id,
        "terminal_status": "FAILED_NUMERICAL",
        "run_root": str(root),
        "test_data_accessed": False,
    }
    if any(ingestion.get(key) != value for key, value in required_ingestion.items()):
        raise ValueError("failed tangent registry-ingestion evidence is invalid")
    registry = Path(str(ingestion.get("registry", ""))).resolve()
    if not registry.is_file():
        raise FileNotFoundError("failed tangent terminal registry is missing")
    frame = pd.read_parquet(registry)
    matches = frame[frame["run_id"].astype(str) == expected_run_id]
    if len(matches) != 1 or str(matches.iloc[0]["status"]) != "FAILED_NUMERICAL":
        raise ValueError("failed tangent terminal registry row is missing or changed")
    if (root / "artifacts/run_status.json").exists():
        raise ValueError(
            "failed tangent attempt unexpectedly has a terminal success status"
        )
    result: dict[str, Any] = {
        "identity": config.experiment.id,
        "model_id": config.experiment.model_id,
        "seed": config.experiment.seed,
        "terminal_status": "FAILED_NUMERICAL",
        "registry": str(registry),
        "run_id": expected_run_id,
        "failure_signature": "non-finite Phase 1 metrics",
        "test_data_accessed": False,
    }
    for name, source in paths.items():
        result[f"{name}_path"] = str(source)
        result[f"{name}_sha256"] = sha256_file(source)
    return result


def _artifact_root(root: Path) -> Path:
    if (root / "artifacts/evaluation_status.json").is_file():
        return root / "artifacts"
    if (root / "evaluation_status.json").is_file():
        return root
    raise FileNotFoundError(f"evaluation status is missing below {root}")


def _evaluation_identity(root: Path) -> tuple[str, int]:
    status = _load_json(_artifact_root(root) / "evaluation_status.json")
    return str(status.get("model_id", "")), int(status.get("seed", -1))


def _verify_diagnostic(root: Path) -> tuple[tuple[str, int], dict[str, Any]]:
    root = root.resolve()
    wrapper_path = root / "status.tsv"
    status_path = root / "artifacts/audit_status.json"
    if not wrapper_path.is_file() or not status_path.is_file():
        raise FileNotFoundError(f"checkpoint diagnostic is incomplete: {root}")
    wrapper = {}
    for line in wrapper_path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("\t")
        if not separator or key in wrapper:
            raise ValueError(f"malformed checkpoint-diagnostic status: {root}")
        wrapper[key] = value
    if wrapper.get("status") != "COMPLETED":
        raise ValueError(f"head selection requires warning-free diagnostics: {root}")
    status = _load_json(status_path)
    required = {
        "schema": "hypergan-poincare-checkpoint-diagnostics-v2",
        "status": "PASSED",
        "dataset": "div2k",
        "validation_data_accessed": False,
        "test_data_accessed": False,
        "all_checkpoint_parameters_finite": True,
        "all_captured_activations_finite": True,
        "all_captured_activations_in_ball": True,
    }
    mismatches = {
        key: {"expected": expected, "actual": status.get(key)}
        for key, expected in required.items()
        if status.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"head checkpoint diagnostic failed: {mismatches}")
    artifacts = status.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError("checkpoint diagnostic lacks artifact hashes")
    for name, digest in artifacts.items():
        path = root / "artifacts" / str(name)
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"checkpoint diagnostic artifact changed: {path}")
    identity = (str(status.get("model_id", "")), int(status.get("seed", -1)))
    return identity, {
        "root": str(root),
        "status_sha256": sha256_file(status_path),
        "identity": list(identity),
        "maximum_normalized_radius": status.get("maximum_normalized_radius"),
        "maximum_checkpoint_projection_fraction": status.get(
            "maximum_checkpoint_projection_fraction"
        ),
    }


def recommend_head(
    *,
    evaluation_roots: tuple[Path, ...],
    training_roots: tuple[Path, ...],
    diagnostic_roots: tuple[Path, ...],
    output: Path,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"head-recommendation output already exists: {output}")
    expected_evaluations = {
        (model_id, seed)
        for model_id in ("ee", "eh_tan", "eh_hyp")
        for seed in EXPECTED_SEEDS
    }
    evaluation_index: dict[tuple[str, int], Path] = {}
    frames: list[pd.DataFrame] = []
    evaluation_provenance: list[dict[str, Any]] = []
    for raw_root in evaluation_roots:
        root = raw_root.resolve()
        identity = _evaluation_identity(root)
        if identity in evaluation_index:
            raise ValueError(f"duplicate head-selection evaluation: {identity}")
        frame, provenance = _load_evaluation(root)
        evaluation_index[identity] = root
        frames.append(frame)
        evaluation_provenance.append(provenance)
    if set(evaluation_index) != expected_evaluations:
        raise ValueError(
            "head selection requires E/E, tangent, and hyperplane at seeds "
            f"{EXPECTED_SEEDS}: actual={sorted(evaluation_index)}"
        )

    expected_training = {
        (model_id, seed) for model_id in ("eh_tan", "eh_hyp") for seed in EXPECTED_SEEDS
    }
    training_index: dict[tuple[str, int], Path] = {}
    training_provenance: list[dict[str, Any]] = []
    for raw_root in training_roots:
        root = raw_root.resolve()
        config_path = root / "artifacts/resolved_config.yaml"
        config = load_phase1_config(config_path)
        identity = (config.experiment.model_id, config.experiment.seed)
        if identity in training_index:
            raise ValueError(f"duplicate head-selection training: {identity}")
        training_index[identity] = root
        training_provenance.append(verify_training(config, root))
        verify_evaluation(config, root, evaluation_index[identity])
    if set(training_index) != expected_training:
        raise ValueError(
            "head selection requires completed tangent/hyperplane training at "
            f"seeds {EXPECTED_SEEDS}: actual={sorted(training_index)}"
        )

    diagnostic_index: dict[tuple[str, int], Path] = {}
    diagnostic_provenance: list[dict[str, Any]] = []
    for raw_root in diagnostic_roots:
        identity, provenance = _verify_diagnostic(raw_root)
        if identity in diagnostic_index:
            raise ValueError(f"duplicate head-selection diagnostic: {identity}")
        diagnostic_index[identity] = raw_root.resolve()
        diagnostic_provenance.append(provenance)
    if set(diagnostic_index) != expected_training:
        raise ValueError(
            "head selection requires warning-free tangent/hyperplane diagnostics "
            f"at seeds {EXPECTED_SEEDS}: actual={sorted(diagnostic_index)}"
        )

    aggregate = _aggregate_independent_units(pd.concat(frames, ignore_index=True))
    nominal = aggregate[
        (aggregate["corruption_axis"] == "gaussian")
        & (aggregate["severity_order"] == 0)
    ]
    tangent = nominal[nominal["model_id"] == "eh_tan"]
    hyperplane = nominal[nominal["model_id"] == "eh_hyp"]
    paired = tangent.merge(
        hyperplane,
        on=["dataset", "seed", "independent_unit_id"],
        how="outer",
        suffixes=("_tangent", "_hyperplane"),
        indicator=True,
        validate="one_to_one",
    )
    if set(paired["_merge"].astype(str)) != {"both"}:
        raise ValueError("tangent and hyperplane nominal units do not pair exactly")
    effects = pd.DataFrame(
        {
            "seed": paired["seed"].astype(int),
            "independent_unit_id": paired["independent_unit_id"].astype(str),
            "tangent_psnr_db": paired["psnr_db_tangent"].astype(float),
            "hyperplane_psnr_db": paired["psnr_db_hyperplane"].astype(float),
        }
    )
    effects["oriented_effect"] = (
        effects["hyperplane_psnr_db"] - effects["tangent_psnr_db"]
    )
    inference = _hierarchical_bootstrap(
        effects[["seed", "independent_unit_id", "oriented_effect"]],
        namespace="div2k|m4-head-selection|clean-psnr|hyperplane-minus-tangent",
    )
    project = Path(__file__).resolve().parents[3]
    method_path = project / "protocols/m4_discriminator_head_selection.md"
    if not method_path.is_file():
        raise FileNotFoundError(f"head-selection protocol is missing: {method_path}")
    if inference["ci_95_low"] > PRACTICAL_PSNR_THRESHOLD_DB:
        recommended_head = "hyperplane"
        reason = "hyperplane_clear_clean_psnr_advantage"
    elif inference["ci_95_high"] < -PRACTICAL_PSNR_THRESHOLD_DB:
        recommended_head = "tangent"
        reason = "tangent_clear_clean_psnr_advantage"
    else:
        recommended_head = "tangent"
        reason = "practical_tie_defaults_to_simpler_tangent_head"

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.pending.", dir=output.parent)
    )
    completed = False
    try:
        effects.to_parquet(temporary / "paired_clean_psnr.parquet", index=False)
        result = {
            "schema": "hypergan-m4-head-recommendation-v1",
            "status": "RECOMMENDATION_READY_PENDING_HUMAN_FREEZE",
            "created_at_utc": utc_now(),
            "scope": "div2k_development_validation_only",
            "test_data_accessed": False,
            "heads": sorted(HEADS),
            "seeds": list(EXPECTED_SEEDS),
            "stability_gate": {
                "all_six_training_runs_completed": True,
                "all_six_training_runner_gates_passed": True,
                "all_six_evaluations_completed_and_finite": True,
            },
            "primary_selection_endpoint": "paired clean PSNR (hyperplane - tangent)",
            "practical_difference_threshold_db": PRACTICAL_PSNR_THRESHOLD_DB,
            "paired_inference": inference,
            "recommended_head": recommended_head,
            "recommendation_reason": reason,
            "tie_break_rule": "select tangent unless the 95% CI excludes +/-0.05 dB",
            "inputs": {
                "method_path": str(method_path),
                "method_sha256": sha256_file(method_path),
                "evaluations": sorted(
                    evaluation_provenance,
                    key=lambda row: (str(row["model_id"]), int(row["seed"])),
                ),
                "trainings": sorted(
                    training_provenance,
                    key=lambda row: str(row["identity"]),
                ),
                "diagnostics": sorted(
                    diagnostic_provenance,
                    key=lambda row: tuple(row["identity"]),
                ),
            },
            "artifacts": {
                "paired_clean_psnr.parquet": sha256_file(
                    temporary / "paired_clean_psnr.parquet"
                )
            },
        }
        (temporary / "recommendation.json").write_text(
            json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)
        completed = True
        return result
    finally:
        if not completed and temporary.exists():
            for path in temporary.iterdir():
                path.unlink()
            temporary.rmdir()


def recommend_stability_failover(
    *,
    evaluation_roots: tuple[Path, ...],
    training_roots: tuple[Path, ...],
    diagnostic_roots: tuple[Path, ...],
    failed_training_root: Path,
    amendment: Path,
    review: Path,
    output: Path,
) -> dict[str, Any]:
    """Select hyperplane only after its full gate and one preserved tangent failure."""

    if output.exists():
        raise FileExistsError(f"head-recommendation output already exists: {output}")
    expected_evaluations = {
        (model_id, seed)
        for model_id in ("ee", "eh_hyp")
        for seed in EXPECTED_SEEDS
    }
    evaluation_index: dict[tuple[str, int], Path] = {}
    frames: list[pd.DataFrame] = []
    evaluation_provenance: list[dict[str, Any]] = []
    for raw_root in evaluation_roots:
        root = raw_root.resolve()
        identity = _evaluation_identity(root)
        if identity in evaluation_index:
            raise ValueError(f"duplicate stability-failover evaluation: {identity}")
        frame, provenance = _load_evaluation(root)
        evaluation_index[identity] = root
        frames.append(frame)
        evaluation_provenance.append(provenance)
    if set(evaluation_index) != expected_evaluations:
        raise ValueError(
            "stability failover requires E/E and hyperplane evaluations at "
            f"seeds {EXPECTED_SEEDS}: actual={sorted(evaluation_index)}"
        )

    expected_hyperplane = {("eh_hyp", seed) for seed in EXPECTED_SEEDS}
    training_index: dict[tuple[str, int], Path] = {}
    training_provenance: list[dict[str, Any]] = []
    for raw_root in training_roots:
        root = raw_root.resolve()
        config = load_phase1_config(root / "artifacts/resolved_config.yaml")
        identity = (config.experiment.model_id, config.experiment.seed)
        if identity in training_index:
            raise ValueError(f"duplicate stability-failover training: {identity}")
        training_index[identity] = root
        training_provenance.append(verify_training(config, root))
        verify_evaluation(config, root, evaluation_index[identity])
    if set(training_index) != expected_hyperplane:
        raise ValueError(
            "stability failover requires three completed hyperplane trainings: "
            f"actual={sorted(training_index)}"
        )

    diagnostic_index: dict[tuple[str, int], Path] = {}
    diagnostic_provenance: list[dict[str, Any]] = []
    for raw_root in diagnostic_roots:
        identity, provenance = _verify_diagnostic(raw_root)
        if identity in diagnostic_index:
            raise ValueError(f"duplicate stability-failover diagnostic: {identity}")
        diagnostic_index[identity] = raw_root.resolve()
        diagnostic_provenance.append(provenance)
    if set(diagnostic_index) != expected_hyperplane:
        raise ValueError(
            "stability failover requires warning-free hyperplane diagnostics at "
            f"seeds {EXPECTED_SEEDS}: actual={sorted(diagnostic_index)}"
        )

    failure = _verify_failed_tangent_training(failed_training_root)
    amendment = amendment.resolve()
    review = review.resolve()
    if not amendment.is_file() or not review.is_file():
        raise FileNotFoundError("stability-failover amendment or review is missing")
    aggregate = _aggregate_independent_units(pd.concat(frames, ignore_index=True))
    eligible = aggregate[
        (aggregate["corruption_axis"] == "gaussian")
        & (aggregate["severity_order"] == 0)
        & aggregate["model_id"].isin(("ee", "eh_hyp"))
    ].copy()
    required_columns = {"model_id", "seed", "independent_unit_id", "psnr_db"}
    if eligible.empty or not required_columns.issubset(eligible.columns):
        raise ValueError("eligible-head clean-PSNR evidence is incomplete")
    eligible = eligible[
        ["model_id", "seed", "independent_unit_id", "psnr_db"]
    ].sort_values(["model_id", "seed", "independent_unit_id"])
    if (
        set(eligible["model_id"].astype(str)) != {"ee", "eh_hyp"}
        or set(eligible["seed"].astype(int)) != set(EXPECTED_SEEDS)
        or eligible.duplicated(["model_id", "seed", "independent_unit_id"]).any()
    ):
        raise ValueError("eligible-head clean-PSNR identities are incomplete")

    method_path = amendment
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.pending.", dir=output.parent)
    )
    completed = False
    try:
        evidence_path = temporary / "eligible_head_clean_psnr.parquet"
        eligible.to_parquet(evidence_path, index=False)
        result = {
            "schema": RECOMMENDATION_V2,
            "status": "RECOMMENDATION_READY_PENDING_HUMAN_FREEZE",
            "created_at_utc": utc_now(),
            "scope": "div2k_development_validation_only",
            "test_data_accessed": False,
            "heads": sorted(HEADS),
            "seeds": list(EXPECTED_SEEDS),
            "selection_basis": "sole_numerically_eligible_head",
            "stability_gate": {
                "tangent": {
                    "eligible": False,
                    "terminal_status": "FAILED_NUMERICAL",
                    "failed_seed": 1001,
                    "unlaunched_seeds": [1002, 1003],
                },
                "hyperplane": {
                    "eligible": True,
                    "all_three_training_runs_completed": True,
                    "all_three_training_runner_gates_passed": True,
                    "all_three_evaluations_completed_and_finite": True,
                    "all_three_checkpoint_diagnostics_passed": True,
                },
            },
            "primary_selection_endpoint": "numerical eligibility",
            "paired_inference": None,
            "practical_difference_threshold_db": None,
            "recommended_head": "hyperplane",
            "recommendation_reason": (
                "sole_numerically_eligible_head_after_preserved_tangent_failure"
            ),
            "tie_break_rule": "not_evaluated_because_tangent_was_ineligible",
            "inputs": {
                "method_path": str(method_path),
                "method_sha256": sha256_file(method_path),
                "review_path": str(review),
                "review_sha256": sha256_file(review),
                "numerical_failure": failure,
                "evaluations": sorted(
                    evaluation_provenance,
                    key=lambda row: (str(row["model_id"]), int(row["seed"])),
                ),
                "trainings": sorted(
                    training_provenance, key=lambda row: str(row["identity"])
                ),
                "diagnostics": sorted(
                    diagnostic_provenance,
                    key=lambda row: tuple(row["identity"]),
                ),
            },
            "artifacts": {
                "eligible_head_clean_psnr.parquet": sha256_file(evidence_path)
            },
        }
        (temporary / "recommendation.json").write_text(
            json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)
        completed = True
        return result
    finally:
        if not completed and temporary.exists():
            for path in temporary.iterdir():
                path.unlink()
            temporary.rmdir()


def _sn1_clean_psnr_effects(eligible: pd.DataFrame) -> pd.DataFrame:
    """Pair SN1 hyperplane and E/E clean PSNR by seed and DIV2K image."""

    ee = eligible[eligible["model_id"] == "ee"]
    hyperplane = eligible[eligible["model_id"] == "eh_hyp"]
    paired = ee.merge(
        hyperplane,
        on=["seed", "independent_unit_id"],
        how="outer",
        suffixes=("_ee", "_hyperplane"),
        indicator=True,
        validate="one_to_one",
    )
    if set(paired["_merge"].astype(str)) != {"both"}:
        raise ValueError("SN1 E/E and hyperplane clean-PSNR units do not pair exactly")
    effects = pd.DataFrame(
        {
            "seed": paired["seed"].astype(int),
            "independent_unit_id": paired["independent_unit_id"].astype(str),
            "ee_psnr_db": paired["psnr_db_ee"].astype(float),
            "hyperplane_psnr_db": paired["psnr_db_hyperplane"].astype(float),
        }
    )
    effects["oriented_effect"] = (
        effects["hyperplane_psnr_db"] - effects["ee_psnr_db"]
    )
    return effects.sort_values(["seed", "independent_unit_id"]).reset_index(drop=True)


def _sn1_advancement_decision(inference: dict[str, Any]) -> dict[str, Any]:
    """Return the immutable pass/fail disposition for amendment 0017."""

    ci_95_low = float(inference["ci_95_low"])
    advance = ci_95_low > SN1_CLEAN_NONINFERIORITY_MARGIN_DB
    return {
        "status": (
            "RECOMMENDATION_READY_PENDING_HUMAN_FREEZE"
            if advance
            else "CANDIDATE_REJECTED_NO_CONFIRMATORY_LAUNCH"
        ),
        "advance_to_confirmatory": advance,
        "recommended_head": "hyperplane" if advance else None,
        "recommendation_reason": (
            "amendment_0017_clean_psnr_noninferiority_passed"
            if advance
            else "amendment_0017_clean_psnr_noninferiority_failed"
        ),
    }


def recommend_sn1_stabilization(
    *,
    evaluation_roots: tuple[Path, ...],
    training_roots: tuple[Path, ...],
    diagnostic_roots: tuple[Path, ...],
    stabilization_gate: Path,
    output: Path,
) -> dict[str, Any]:
    """Recommend the prospectively declared SN1 hyperplane candidate."""

    if output.exists():
        raise FileExistsError(f"head-recommendation output already exists: {output}")
    stabilization_gate = stabilization_gate.resolve()
    gate_verification = verify_stabilization_gate(stabilization_gate)
    gate_document = _load_json(stabilization_gate)
    expected = {
        (model_id, seed)
        for model_id in ("ee", "eh_hyp")
        for seed in EXPECTED_SEEDS
    }
    evaluation_index: dict[tuple[str, int], Path] = {}
    frames: list[pd.DataFrame] = []
    evaluation_provenance: list[dict[str, Any]] = []
    for raw_root in evaluation_roots:
        root = raw_root.resolve()
        identity = _evaluation_identity(root)
        if identity in evaluation_index:
            raise ValueError(f"duplicate SN1 head-selection evaluation: {identity}")
        frame, provenance = _load_evaluation(root)
        evaluation_index[identity] = root
        frames.append(frame)
        evaluation_provenance.append(provenance)
    if set(evaluation_index) != expected:
        raise ValueError(
            "SN1 head selection requires E/E and hyperplane evaluations at "
            f"seeds {EXPECTED_SEEDS}: actual={sorted(evaluation_index)}"
        )

    training_index: dict[tuple[str, int], Path] = {}
    training_provenance: list[dict[str, Any]] = []
    for raw_root in training_roots:
        root = raw_root.resolve()
        config = load_phase1_config(root / "artifacts/resolved_config.yaml")
        identity = (config.experiment.model_id, config.experiment.seed)
        if identity in training_index:
            raise ValueError(f"duplicate SN1 head-selection training: {identity}")
        training_index[identity] = root
        record = verify_training(config, root)
        training_provenance.append(record)
        verify_evaluation(config, root, evaluation_index[identity])
    if set(training_index) != expected:
        raise ValueError(
            "SN1 head selection requires all six matched trainings: "
            f"actual={sorted(training_index)}"
        )

    gate_trainings = gate_document.get("trainings")
    if not isinstance(gate_trainings, list):
        raise ValueError("SN1 gate lacks its training bindings")
    gate_checkpoints = {
        str(record.get("identity")): str(record.get("checkpoint_sha256"))
        for record in gate_trainings
        if isinstance(record, dict)
    }
    actual_checkpoints = {
        str(record["identity"]): str(record["checkpoint_sha256"])
        for record in training_provenance
    }
    if gate_checkpoints != actual_checkpoints:
        raise ValueError("SN1 recommendation training differs from stabilization gate")

    expected_diagnostics = {("eh_hyp", seed) for seed in EXPECTED_SEEDS}
    diagnostic_index: dict[tuple[str, int], Path] = {}
    diagnostic_provenance: list[dict[str, Any]] = []
    for raw_root in diagnostic_roots:
        identity, provenance = _verify_diagnostic(raw_root)
        if identity in diagnostic_index:
            raise ValueError(f"duplicate SN1 checkpoint diagnostic: {identity}")
        diagnostic_index[identity] = raw_root.resolve()
        diagnostic_provenance.append(provenance)
    if set(diagnostic_index) != expected_diagnostics:
        raise ValueError(
            "SN1 head selection requires three hyperplane diagnostics: "
            f"actual={sorted(diagnostic_index)}"
        )

    aggregate = _aggregate_independent_units(pd.concat(frames, ignore_index=True))
    eligible = aggregate[
        (aggregate["corruption_axis"] == "gaussian")
        & (aggregate["severity_order"] == 0)
        & aggregate["model_id"].isin(("ee", "eh_hyp"))
    ][["model_id", "seed", "independent_unit_id", "psnr_db"]].sort_values(
        ["model_id", "seed", "independent_unit_id"]
    )
    if (
        eligible.empty
        or set(eligible["model_id"].astype(str)) != {"ee", "eh_hyp"}
        or set(eligible["seed"].astype(int)) != set(EXPECTED_SEEDS)
        or eligible.duplicated(["model_id", "seed", "independent_unit_id"]).any()
    ):
        raise ValueError("SN1 eligible-head clean-PSNR evidence is incomplete")

    pair = gate_document.get("pair_verification")
    if not isinstance(pair, dict):
        raise ValueError("SN1 gate lacks amendment provenance")
    stabilization_method_path = Path(str(pair.get("amendment", ""))).resolve()
    stabilization_method_sha256 = str(pair.get("amendment_sha256", ""))
    if (
        not stabilization_method_path.is_file()
        or sha256_file(stabilization_method_path) != stabilization_method_sha256
    ):
        raise ValueError("SN1 amendment changed or is missing")
    project = Path(__file__).resolve().parents[3]
    method_path = (
        project / "protocols/amendments/0017-sn1-validation-advancement-gate.md"
    ).resolve()
    if not method_path.is_file():
        raise FileNotFoundError(
            f"SN1 validation advancement method is missing: {method_path}"
        )
    method_sha256 = sha256_file(method_path)
    effects = _sn1_clean_psnr_effects(eligible)
    inference = _hierarchical_bootstrap(
        effects[["seed", "independent_unit_id", "oriented_effect"]],
        namespace=SN1_BOOTSTRAP_NAMESPACE,
    )
    advancement = _sn1_advancement_decision(inference)

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.pending.", dir=output.parent)
    )
    completed = False
    try:
        evidence_path = temporary / "eligible_head_clean_psnr.parquet"
        eligible.to_parquet(evidence_path, index=False)
        result = {
            "schema": RECOMMENDATION_V3,
            **advancement,
            "created_at_utc": utc_now(),
            "scope": "div2k_development_validation_only",
            "test_data_accessed": False,
            "heads": sorted(HEADS),
            "seeds": list(EXPECTED_SEEDS),
            "selection_basis": (
                "prospectively_selected_sn1_stabilized_hyperplane_candidate"
            ),
            "stability_gate": {
                "spectral_normalization_target": 1.0,
                "all_six_matched_training_runs_completed": True,
                "all_six_evaluations_completed_and_finite": True,
                "all_three_hyperplane_checkpoint_diagnostics_passed": True,
                "hyperplane": {"eligible": True},
                "tangent": {"eligible": False, "reason": "not_in_sn1_protocol"},
            },
            "primary_selection_endpoint": (
                "paired clean PSNR non-inferiority (E/H hyperplane - E/E)"
            ),
            "paired_inference": inference,
            "clean_noninferiority_margin_db": (
                SN1_CLEAN_NONINFERIORITY_MARGIN_DB
            ),
            "tie_break_rule": (
                "advance only when the 95% CI lower bound exceeds -0.20 dB"
            ),
            "inputs": {
                "method_path": str(method_path),
                "method_sha256": method_sha256,
                "stabilization_method_path": str(stabilization_method_path),
                "stabilization_method_sha256": stabilization_method_sha256,
                "stabilization_gate_path": str(stabilization_gate),
                "stabilization_gate_sha256": gate_verification["gate_sha256"],
                "evaluations": sorted(
                    evaluation_provenance,
                    key=lambda row: (str(row["model_id"]), int(row["seed"])),
                ),
                "trainings": sorted(
                    training_provenance, key=lambda row: str(row["identity"])
                ),
                "diagnostics": sorted(
                    diagnostic_provenance,
                    key=lambda row: tuple(row["identity"]),
                ),
            },
            "artifacts": {
                "eligible_head_clean_psnr.parquet": sha256_file(evidence_path)
            },
        }
        (temporary / "recommendation.json").write_text(
            json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output)
        completed = True
        return result
    finally:
        if not completed and temporary.exists():
            for path in temporary.iterdir():
                path.unlink()
            temporary.rmdir()


def _require_utc(value: str) -> str:
    if not value.endswith("Z"):
        raise ValueError("reviewed_at_utc must end in Z")
    parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    if parsed.utcoffset() != timedelta(0):
        raise ValueError("reviewed_at_utc must be UTC")
    if parsed > datetime.now(timezone.utc) + timedelta(minutes=5):
        raise ValueError("reviewed_at_utc cannot be in the future")
    return value


def record_selection(
    *,
    recommendation: Path,
    rationale_file: Path,
    output: Path,
    selected_head: str,
    reviewer_identity: str,
    reviewer_role: str,
    reviewed_at_utc: str,
    human_selection_attested: bool,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"head-selection output already exists: {output}")
    if not human_selection_attested:
        raise ValueError("explicit human head-selection attestation is required")
    recommendation = recommendation.resolve()
    document = _verified_recommendation(recommendation)
    if (
        document.get("status") != "RECOMMENDATION_READY_PENDING_HUMAN_FREEZE"
        or document.get("advance_to_confirmatory") is False
    ):
        raise ValueError("a rejected SN1 candidate cannot be frozen or launched")
    if selected_head not in HEADS:
        raise ValueError(f"unknown Poincare discriminator head: {selected_head}")
    if selected_head != document.get("recommended_head"):
        raise ValueError("frozen head must follow the predeclared automated criterion")
    reviewer_identity = reviewer_identity.strip()
    reviewer_role = reviewer_role.strip()
    if len(reviewer_identity) < 3 or len(reviewer_role) < 3:
        raise ValueError(
            "reviewer identity and role must each contain at least 3 chars"
        )
    reviewed_at_utc = _require_utc(reviewed_at_utc)
    rationale_file = rationale_file.resolve()
    rationale = rationale_file.read_text(encoding="utf-8").strip()
    if len(rationale) < 40:
        raise ValueError("head-selection rationale must contain at least 40 characters")
    result = {
        "schema": "hypergan-m4-head-selection-v1",
        "status": "COMPLETED",
        "human_selection_attested": True,
        "reviewer": {"identity": reviewer_identity, "role": reviewer_role},
        "reviewed_at_utc": reviewed_at_utc,
        "selected_head": selected_head,
        "selected_model_ids": [
            f"eh_{'tan' if selected_head == 'tangent' else 'hyp'}",
            f"hh_{'tan' if selected_head == 'tangent' else 'hyp'}",
        ],
        "scope": "development_validation_only",
        "test_data_accessed": False,
        "rationale": rationale,
        "inputs": {
            "recommendation_path": str(recommendation),
            "recommendation_sha256": sha256_file(recommendation),
            "rationale_path": str(rationale_file),
            "rationale_sha256": sha256_file(rationale_file),
        },
    }
    write_json_exclusive(output, result)
    return result


def verify_selection(path: Path, required_head: str) -> dict[str, Any]:
    path = path.resolve()
    selection = _load_json(path)
    required = {
        "schema": "hypergan-m4-head-selection-v1",
        "status": "COMPLETED",
        "human_selection_attested": True,
        "selected_head": required_head,
        "scope": "development_validation_only",
        "test_data_accessed": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": selection.get(key)}
        for key, expected in required.items()
        if selection.get(key) != expected
    }
    if mismatches:
        raise ValueError(
            f"head-selection artifact does not authorize queue: {mismatches}"
        )
    inputs = selection.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("head selection lacks hash-bound inputs")
    for prefix in ("recommendation", "rationale"):
        source = Path(str(inputs.get(f"{prefix}_path", "")))
        expected = str(inputs.get(f"{prefix}_sha256", ""))
        if not source.is_file() or sha256_file(source) != expected:
            raise ValueError(f"head-selection input changed or is missing: {prefix}")
    recommendation = _verified_recommendation(Path(str(inputs["recommendation_path"])))
    if recommendation.get("recommended_head") != required_head:
        raise ValueError("selection differs from its bound recommendation")
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "selected_head": required_head,
        "test_data_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    recommend = subparsers.add_parser("recommend")
    recommend.add_argument(
        "--evaluation-root", action="append", required=True, type=Path
    )
    recommend.add_argument("--training-root", action="append", required=True, type=Path)
    recommend.add_argument(
        "--diagnostic-root", action="append", required=True, type=Path
    )
    recommend.add_argument("--output", required=True, type=Path)
    failover = subparsers.add_parser("recommend-stability-failover")
    failover.add_argument(
        "--evaluation-root", action="append", required=True, type=Path
    )
    failover.add_argument(
        "--training-root", action="append", required=True, type=Path
    )
    failover.add_argument(
        "--diagnostic-root", action="append", required=True, type=Path
    )
    failover.add_argument("--failed-training-root", required=True, type=Path)
    failover.add_argument("--amendment", required=True, type=Path)
    failover.add_argument("--review", required=True, type=Path)
    failover.add_argument("--output", required=True, type=Path)
    sn1 = subparsers.add_parser("recommend-sn1-stabilization")
    sn1.add_argument(
        "--evaluation-root", action="append", required=True, type=Path
    )
    sn1.add_argument("--training-root", action="append", required=True, type=Path)
    sn1.add_argument(
        "--diagnostic-root", action="append", required=True, type=Path
    )
    sn1.add_argument("--stabilization-gate", required=True, type=Path)
    sn1.add_argument("--output", required=True, type=Path)
    record = subparsers.add_parser("record")
    record.add_argument("--recommendation", required=True, type=Path)
    record.add_argument("--rationale-file", required=True, type=Path)
    record.add_argument("--output", required=True, type=Path)
    record.add_argument("--selected-head", required=True, choices=sorted(HEADS))
    record.add_argument("--reviewer-identity", required=True)
    record.add_argument("--reviewer-role", required=True)
    record.add_argument("--reviewed-at-utc", required=True)
    record.add_argument("--attest-human-selection", action="store_true", required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--selection", required=True, type=Path)
    verify.add_argument("--required-head", required=True, choices=sorted(HEADS))
    args = parser.parse_args()
    if args.command == "recommend":
        result = recommend_head(
            evaluation_roots=tuple(args.evaluation_root),
            training_roots=tuple(args.training_root),
            diagnostic_roots=tuple(args.diagnostic_root),
            output=args.output,
        )
    elif args.command == "recommend-stability-failover":
        result = recommend_stability_failover(
            evaluation_roots=tuple(args.evaluation_root),
            training_roots=tuple(args.training_root),
            diagnostic_roots=tuple(args.diagnostic_root),
            failed_training_root=args.failed_training_root,
            amendment=args.amendment,
            review=args.review,
            output=args.output,
        )
    elif args.command == "recommend-sn1-stabilization":
        result = recommend_sn1_stabilization(
            evaluation_roots=tuple(args.evaluation_root),
            training_roots=tuple(args.training_root),
            diagnostic_roots=tuple(args.diagnostic_root),
            stabilization_gate=args.stabilization_gate,
            output=args.output,
        )
    elif args.command == "record":
        result = record_selection(
            recommendation=args.recommendation,
            rationale_file=args.rationale_file,
            output=args.output,
            selected_head=args.selected_head,
            reviewer_identity=args.reviewer_identity,
            reviewer_role=args.reviewer_role,
            reviewed_at_utc=args.reviewed_at_utc,
            human_selection_attested=args.attest_human_selection,
        )
    else:
        result = verify_selection(args.selection, args.required_head)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
