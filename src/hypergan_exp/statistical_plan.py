"""Validate the human-frozen statistical plan used by confirmatory training."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from hypergan_exp.data.checksums import sha256_file

SCHEMA = "hypergan-focused-statistical-analysis-plan-v1"
PLACEHOLDER = "HYPERGAN_HUMAN_REVIEW_PLACEHOLDER"
DATASETS = ["div2k", "jsrt_bone", "lodopab_ct_exploratory"]
MODELS = ["ee", "he", "eh", "hh"]
SEEDS = [1001, 1002, 1003]
INDEPENDENT_UNITS = {
    "div2k": "original_image",
    "jsrt_bone": "original_radiograph",
    "lodopab_ct_exploratory": "patient",
}
CORRUPTION_FAMILIES = [
    "gaussian",
    "poisson",
    "speckle",
    "brightness",
    "contrast",
]
PRIMARY_ENDPOINT: dict[str, Any] = {
    "name": "normalized_clean_relative_psnr_degradation_auc",
    "corruption_family": "gaussian",
    "metric": "psnr",
    "reference_model": "ee",
    "candidate_models": ["he", "eh", "hh"],
    "effect_definition": "reference_auc_minus_candidate_auc",
    "direction": "positive_candidate_effect_is_better",
}
CLEAN_GATE: dict[str, Any] = {
    "metric": "psnr",
    "effect_definition": "candidate_minus_reference_db",
    "noninferiority_margin_db": -0.2,
    "reference_model": "ee",
    "candidate_models": ["he", "eh", "hh"],
    "decision_rule": "paired_95_percent_ci_lower_bound_above_margin",
}
MULTIPLICITY: dict[str, Any] = {
    "family": "within_dataset_primary_endpoint_three_geometry_candidates",
    "method": "holm_family_wise_error_rate",
    "alpha": 0.05,
    "across_dataset_pooling": "none",
}
BOOTSTRAP: dict[str, Any] = {
    "replicates": 10000,
    "seed": 314159,
    "resampling_design": "crossed_random_effects",
    "crossed_factors": ["training_seed", "paired_independent_unit"],
    "shared_independent_unit_draw_across_sampled_seeds": True,
    "average_corruption_replicates_within_unit_first": True,
    "lodopab_average_slices_within_patient_first": True,
}
FAILURE_POLICY: dict[str, Any] = {
    "all_launched_seeds_reported": True,
    "failed_runs_retained": True,
    "primary_analysis_excludes_only_predeclared_technical_invalidity": True,
    "no_metric_outlier_exclusion": True,
}
REQUIRED_HEADINGS = (
    "## Primary confirmatory endpoint",
    "## Clean-performance gate",
    "## Multiplicity",
    "## Inferential units",
    "## Failure and missing-data policy",
    "## Test-access boundary",
)


def _require_utc(value: str) -> str:
    if not value.endswith("Z"):
        raise ValueError("reviewed_at_utc must end in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError("reviewed_at_utc is not valid ISO-8601 UTC") from error
    if parsed.utcoffset() != timedelta(0):
        raise ValueError("reviewed_at_utc must be UTC")
    if parsed > datetime.now(timezone.utc) + timedelta(minutes=5):
        raise ValueError("reviewed_at_utc cannot be in the future")
    return value


def _front_matter(path: Path) -> tuple[dict[str, Any], str]:
    text = path.read_text(encoding="utf-8")
    if PLACEHOLDER in text:
        raise ValueError("statistical plan still contains a human-review placeholder")
    if not text.startswith("---\n"):
        raise ValueError("statistical plan must start with YAML front matter")
    parts = text.split("---\n", maxsplit=2)
    if len(parts) != 3:
        raise ValueError("statistical plan YAML front matter is not closed")
    raw = yaml.safe_load(parts[1])
    if not isinstance(raw, dict):
        raise ValueError("statistical plan front matter must be a mapping")
    body = parts[2].strip()
    if len(body) < 200:
        raise ValueError("statistical plan narrative is too short")
    missing_headings = [heading for heading in REQUIRED_HEADINGS if heading not in body]
    if missing_headings:
        raise ValueError(
            f"statistical plan narrative lacks required headings: {missing_headings}"
        )
    return raw, body


def _mismatches(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    return {
        key: {"expected": value, "actual": actual.get(key)}
        for key, value in expected.items()
        if actual.get(key) != value
    }


def validate_statistical_plan(path: Path, *, selected_head: str) -> dict[str, Any]:
    """Return a canonical binding after checking every predeclared requirement."""

    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"statistical plan is missing: {path}")
    if selected_head not in {"tangent", "hyperplane"}:
        raise ValueError(f"invalid selected discriminator head: {selected_head}")
    plan, _ = _front_matter(path)
    expected = {
        "schema": SCHEMA,
        "status": "FROZEN_BEFORE_CONFIRMATORY_TRAINING",
        "human_statistical_review_attested": True,
        "amendment_id": "0009-focused-first-publication-scope",
        "selected_head": selected_head,
        "datasets": DATASETS,
        "models": MODELS,
        "training_seeds": SEEDS,
        "test_data_accessed": False,
        "test_evaluation_performed": False,
        "checkpoint_policy": "final_ema_at_100000_updates",
        "stochastic_corruption_replicates": 5,
        "corruption_families": CORRUPTION_FAMILIES,
        "independent_units": INDEPENDENT_UNITS,
        "primary_endpoint": PRIMARY_ENDPOINT,
        "clean_noninferiority_gate": CLEAN_GATE,
        "multiplicity": MULTIPLICITY,
        "hierarchical_bootstrap": BOOTSTRAP,
        "failure_policy": FAILURE_POLICY,
    }
    mismatches = _mismatches(plan, expected)
    if mismatches:
        raise ValueError(f"invalid frozen statistical plan: {mismatches}")
    reviewer = plan.get("reviewer")
    if not isinstance(reviewer, dict):
        raise ValueError("statistical plan lacks a human reviewer")
    identity = str(reviewer.get("identity", "")).strip()
    role = str(reviewer.get("role", "")).strip()
    if len(identity) < 3 or len(role) < 3:
        raise ValueError("statistical-plan reviewer identity and role are incomplete")
    reviewed_at_utc = _require_utc(str(plan.get("reviewed_at_utc", "")))
    return {
        "schema": SCHEMA,
        "status": "VERIFIED",
        "path": str(path),
        "sha256": sha256_file(path),
        "selected_head": selected_head,
        "reviewer": {"identity": identity, "role": role},
        "reviewed_at_utc": reviewed_at_utc,
        "datasets": DATASETS,
        "models": MODELS,
        "training_seeds": SEEDS,
        "checkpoint_policy": "final_ema_at_100000_updates",
        "stochastic_corruption_replicates": 5,
        "corruption_families": CORRUPTION_FAMILIES,
        "primary_endpoint": PRIMARY_ENDPOINT,
        "clean_noninferiority_gate": CLEAN_GATE,
        "multiplicity": MULTIPLICITY,
        "hierarchical_bootstrap": BOOTSTRAP,
        "independent_units": INDEPENDENT_UNITS,
        "failure_policy": FAILURE_POLICY,
        "test_data_accessed": False,
        "test_evaluation_performed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument(
        "--selected-head",
        required=True,
        choices=("tangent", "hyperplane"),
    )
    args = parser.parse_args()
    result = validate_statistical_plan(
        args.plan,
        selected_head=args.selected_head,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
