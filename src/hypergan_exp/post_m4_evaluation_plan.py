"""Verify and bind the approved post-M4 evaluation design before training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.evaluation.corruptions import (
    fastmri_rician_cases,
    paper_corruption_cases,
)
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.post_m4_generator_program import verify_freeze
from hypergan_exp.tracking import utc_now

PLAN_SCHEMA = "hypergan-post-m4-generator-evaluation-plan-v1"
FREEZE_SCHEMA = "hypergan-post-m4-generator-evaluation-design-freeze-v1"
PLAN_STATUS = "FROZEN_BEFORE_TRAINING_AND_LOCKED_TEST_ACCESS"
DATASET_CONTRACTS = {
    "div2k": {
        "seeds": [1001, 1002, 1003],
        "independent_unit": "original_image",
        "expected_test_independent_units": 100,
        "corruption_profile": "paper",
        "primary_corruption_axis": "gaussian",
    },
    "jsrt_bone": {
        "seeds": [1001, 1002, 1003],
        "independent_unit": "original_radiograph",
        "expected_test_independent_units": 50,
        "corruption_profile": "paper",
        "primary_corruption_axis": "gaussian",
    },
    "lodopab_ct_exploratory": {
        "seeds": [1001, 1002, 1003],
        "independent_unit": "patient",
        "expected_test_independent_units": 60,
        "nested_unit": "slice",
        "nested_aggregation": "mean_within_patient_before_inference",
        "sensitivity_aggregation": "median_within_patient",
        "corruption_profile": "paper",
        "primary_corruption_axis": "gaussian",
    },
    "fastmri": {
        "seeds": [2001, 2002, 2003, 2004, 2005],
        "independent_unit": "volume",
        "nested_unit": "slice",
        "nested_aggregation": "mean_within_volume_before_inference",
        "patient_disjoint_claim": False,
        "corruption_profile": "fastmri_rician",
        "primary_corruption_axis": "rician",
    },
}


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return value


def _case_values(axis: str) -> list[float]:
    return [
        float(case.severity) for case in paper_corruption_cases() if case.axis == axis
    ]


def _verify_corruption_profiles(plan: dict[str, Any]) -> None:
    evaluation = plan.get("evaluation")
    if not isinstance(evaluation, dict):
        raise ValueError("evaluation plan lacks evaluation settings")
    expected_core = {
        "gaussian_sigma_8bit": _case_values("gaussian"),
        "poisson_peak": _case_values("poisson"),
        "speckle_sigma": _case_values("speckle"),
        "brightness_darkening_factor": [
            1.0,
            *_case_values("brightness_darkening"),
        ],
        "brightness_brightening_factor": [
            1.0,
            *_case_values("brightness_brightening"),
        ],
        "contrast_decrease_factor": [1.0, *_case_values("contrast_decrease")],
        "contrast_increase_factor": [1.0, *_case_values("contrast_increase")],
    }
    observed_core = evaluation.get("core_corruption_profiles")
    if not isinstance(observed_core, dict) or set(observed_core) != set(expected_core):
        raise ValueError("evaluation plan has the wrong core corruption profiles")
    for name, expected in expected_core.items():
        if [float(value) for value in observed_core[name]] != expected:
            raise ValueError(f"evaluation plan changed corruption profile {name}")
    expected_fastmri = [float(case.severity) for case in fastmri_rician_cases()]
    if [
        float(value) for value in evaluation.get("fastmri_rician_sigma_8bit", [])
    ] != expected_fastmri:
        raise ValueError("evaluation plan changed the fastMRI Rician profile")


def verify_evaluation_plan(path: Path) -> dict[str, Any]:
    """Validate the machine-readable form of amendment 0022."""

    path = path.resolve()
    plan = _load_yaml(path)
    required = {
        "schema": PLAN_SCHEMA,
        "status": PLAN_STATUS,
        "protocol_version": "1.0.0",
        "governing_amendment": "0022-post-m4-generator-focused-confirmation",
        "scope": "generator_focused_core_plus_fastmri",
    }
    if any(plan.get(key) != value for key, value in required.items()):
        raise ValueError("invalid post-M4 generator evaluation plan")
    review = plan.get("review")
    if review != {
        "reviewer_identity": "Luke",
        "reviewer_role": "MLE",
        "project_owner_approval": True,
        "implementation_basis": "user_reported_completed_review",
    }:
        raise ValueError("post-M4 evaluation plan lacks the accepted human review")
    boundary = plan.get("test_boundary")
    if boundary != {
        "locked_test_payload_accessed": False,
        "test_evaluation_performed": False,
        "model_selection_from_test_outcomes": "prohibited",
        "one_shot_evaluation_per_training": True,
    }:
        raise ValueError("post-M4 evaluation plan violates the test boundary")
    comparison = plan.get("comparison")
    required_comparison = {
        "reference_model": "ee",
        "candidate_model": "he",
        "effect_label": "H/E minus E/E",
        "discriminator_geometry_both_arms": "euclidean",
        "discriminator_head_both_arms": "euclidean_linear",
        "checkpoint_policy": "terminal_ema_at_100000_updates",
    }
    if comparison != required_comparison:
        raise ValueError("post-M4 evaluation plan changed the frozen comparison")
    if plan.get("datasets") != DATASET_CONTRACTS:
        raise ValueError("post-M4 evaluation plan changed a dataset contract")
    _verify_corruption_profiles(plan)

    evaluation = plan["evaluation"]
    required_evaluation = {
        "data_range": 1.0,
        "tile_size": 256,
        "tile_overlap": 128,
        "stochastic_replicates_nonzero_severity": 5,
        "deterministic_replicates_zero_severity": 1,
        "save_predictions": True,
        "primary_metric": "psnr",
        "required_secondary_metrics": ["ssim", "ms_ssim", "mae", "sobel_mae"],
        "qualified_secondary_metrics": ["lpips"],
    }
    if any(evaluation.get(key) != value for key, value in required_evaluation.items()):
        raise ValueError("post-M4 evaluation settings changed")
    inference = plan.get("inference")
    required_inference = {
        "procedure": "paired_crossed_seed_independent_unit_bootstrap",
        "bootstrap_replicates": 10000,
        "bootstrap_seed": 314159,
        "preserve_model_pairing": True,
        "shared_independent_unit_draw_across_sampled_seeds": True,
        "confidence_interval": "percentile_95",
        "point_estimate": "complete_seed_by_independent_unit_mean",
        "multiplicity": "no_within_dataset_candidate_family_only_one_candidate",
    }
    if inference != required_inference:
        raise ValueError("post-M4 inference settings changed")
    endpoints = plan.get("primary_endpoints")
    if not isinstance(endpoints, dict) or endpoints != {
        "clean_psnr": {
            "effect_definition": "mean_psnr_he_minus_mean_psnr_ee_db",
            "noninferiority_margin_db": -0.2,
            "support_rule": "bootstrap_ci95_lower_bound_greater_than_margin",
        },
        "normalized_clean_relative_psnr_degradation_auc": {
            "effect_definition": "degradation_auc_ee_minus_degradation_auc_he",
            "direction": "positive_favors_he",
            "support_rule": "bootstrap_ci95_lower_bound_greater_than_zero",
        },
    }:
        raise ValueError("post-M4 primary endpoints changed")
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "datasets": DATASET_CONTRACTS,
        "test_payload_accessed": False,
    }


def record_design_freeze(
    *,
    training_freeze: Path,
    evaluation_plan: Path,
    amendment: Path,
    output: Path,
) -> dict[str, Any]:
    """Bind the evaluation design while the 28-run output is still empty."""

    training_freeze = training_freeze.resolve()
    evaluation_plan = evaluation_plan.resolve()
    amendment = amendment.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"evaluation-design freeze already exists: {output}")
    training = verify_freeze(training_freeze)
    plan = verify_evaluation_plan(evaluation_plan)
    training_document = _load_json(training_freeze)
    training_root = Path(str(training["output_root"])) / "training"
    training_outputs = tuple(training_root.iterdir()) if training_root.is_dir() else ()
    if training_outputs:
        raise ValueError("evaluation design must be frozen before training starts")
    inputs = training_document.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("training freeze lacks its amendment binding")
    if str(amendment) != inputs.get("amendment_path") or sha256_file(
        amendment
    ) != inputs.get("amendment_sha256"):
        raise ValueError("evaluation design and training use different amendments")
    result = {
        "schema": FREEZE_SCHEMA,
        "status": "FROZEN_BEFORE_TRAINING_AND_LOCKED_TEST_ACCESS",
        "created_at_utc": utc_now(),
        "training_outputs_present_at_freeze": False,
        "training_output_count_at_freeze": 0,
        "locked_test_payload_accessed_before_freeze": False,
        "training_freeze": {
            "path": str(training_freeze),
            "sha256": training["sha256"],
        },
        "evaluation_plan": {
            "path": str(evaluation_plan),
            "sha256": plan["sha256"],
        },
        "governing_amendment": {
            "path": str(amendment),
            "sha256": sha256_file(amendment),
        },
        "verifier_source": {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_exclusive(output, result)
    return result


def verify_design_freeze(path: Path) -> dict[str, Any]:
    path = path.resolve()
    document = _load_json(path)
    required = {
        "schema": FREEZE_SCHEMA,
        "status": "FROZEN_BEFORE_TRAINING_AND_LOCKED_TEST_ACCESS",
        "training_outputs_present_at_freeze": False,
        "training_output_count_at_freeze": 0,
        "locked_test_payload_accessed_before_freeze": False,
    }
    if any(document.get(key) != value for key, value in required.items()):
        raise ValueError("invalid post-M4 evaluation-design freeze")
    for key in (
        "training_freeze",
        "evaluation_plan",
        "governing_amendment",
        "verifier_source",
    ):
        binding = document.get(key)
        if not isinstance(binding, dict):
            raise ValueError(f"evaluation-design freeze lacks {key}")
        source = Path(str(binding.get("path", ""))).resolve()
        if not source.is_file() or sha256_file(source) != binding.get("sha256"):
            raise ValueError(f"evaluation-design binding changed: {key}")
    training = verify_freeze(Path(document["training_freeze"]["path"]))
    plan = verify_evaluation_plan(Path(document["evaluation_plan"]["path"]))
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "training_freeze_sha256": training["sha256"],
        "evaluation_plan_sha256": plan["sha256"],
        "test_payload_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify_plan = commands.add_parser("verify-plan")
    verify_plan.add_argument("--plan", required=True, type=Path)
    record = commands.add_parser("record")
    record.add_argument("--training-freeze", required=True, type=Path)
    record.add_argument("--evaluation-plan", required=True, type=Path)
    record.add_argument("--amendment", required=True, type=Path)
    record.add_argument("--output", required=True, type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("--freeze", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "verify-plan":
        result = verify_evaluation_plan(args.plan)
    elif args.command == "record":
        result = record_design_freeze(
            training_freeze=args.training_freeze,
            evaluation_plan=args.evaluation_plan,
            amendment=args.amendment,
            output=args.output,
        )
    else:
        result = verify_design_freeze(args.freeze)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
