"""Analyze the paired three-seed GAN geometry matrix on development data."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.evaluation.corruptions import paper_corruption_cases
from hypergan_exp.statistical_plan import (
    BOOTSTRAP,
    CLEAN_GATE,
    INDEPENDENT_UNITS,
    MULTIPLICITY,
    PRIMARY_ENDPOINT,
)
from hypergan_exp.tracking import utc_now

EXPECTED_SEEDS = (1001, 1002, 1003)
BOOTSTRAP_SEED = 314159
BOOTSTRAP_REPLICATES = 10_000


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    direction: Literal["higher", "lower"]
    clean_margin: float | None

    @property
    def orientation(self) -> float:
        return 1.0 if self.direction == "higher" else -1.0


METRICS = (
    MetricDefinition("psnr_db", "higher", 0.20),
    MetricDefinition("ssim", "higher", 0.005),
    MetricDefinition("ms_ssim", "higher", 0.003),
    MetricDefinition("mae", "lower", None),
    MetricDefinition("sobel_magnitude_mae", "lower", None),
)


def _artifact_root(root: Path) -> Path:
    if (root / "artifacts/evaluation_status.json").is_file():
        return root / "artifacts"
    if (root / "evaluation_status.json").is_file():
        return root
    raise FileNotFoundError(f"evaluation_status.json is missing below {root}")


def _runner_gate(root: Path) -> dict[str, str] | None:
    path = root / "status.tsv"
    if not path.is_file():
        return None
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("\t")
        if not separator or key in rows:
            raise ValueError(f"malformed runner status: {path}")
        rows[key] = value
    if rows.get("status") != "COMPLETED":
        raise ValueError(f"evaluation runner is not complete: {root}")
    if rows.get("memory_release_status") not in {None, "PASSED"}:
        raise ValueError(f"evaluation did not release GPU memory: {root}")
    return rows


def _load_evaluation(
    root: Path,
    *,
    required_split: str = "validation",
    required_freeze_sha256: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = root.resolve()
    runner = _runner_gate(root)
    artifacts = _artifact_root(root)
    status_path = artifacts / "evaluation_status.json"
    settings_path = artifacts / "evaluation_settings.json"
    metrics_path = artifacts / f"{required_split}_metrics.parquet"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if status.get("status") != "COMPLETED" or status.get("split") != required_split:
        raise ValueError(f"completed {required_split} evaluation is required: {root}")
    if status.get("all_finite") is not True:
        raise FloatingPointError(f"non-finite evaluation is not analyzable: {root}")
    declared = status.get("artifacts")
    required_artifacts = {
        f"{required_split}_metrics.parquet",
        f"{required_split}_summary.parquet",
        "prediction_manifest.parquet",
        "evaluation_settings.json",
        "data_integrity.json",
    }
    if not isinstance(declared, dict) or set(declared) != required_artifacts:
        raise ValueError(f"evaluation has an unexpected artifact set: {root}")
    for name in required_artifacts:
        path = artifacts / name
        if not path.is_file() or sha256_file(path) != declared[name]:
            raise ValueError(f"evaluation artifact changed: {path}")
    if settings.get("corruption_profile") != "paper":
        raise ValueError(f"geometry analysis requires the frozen paper profile: {root}")
    if settings.get("stochastic_replicates") != 5:
        raise ValueError(
            f"geometry analysis requires five stochastic replicates: {root}"
        )
    settings_split = settings.get(
        "split", "validation" if required_split == "validation" else None
    )
    if settings_split != required_split:
        raise ValueError(f"evaluation settings bind the wrong split: {root}")
    frozen_context = settings.get("frozen_protocol")
    if required_split == "test":
        if (
            not isinstance(frozen_context, dict)
            or frozen_context.get("sha256") != required_freeze_sha256
        ):
            raise ValueError(
                f"test evaluation does not bind the required freeze: {root}"
            )
    elif frozen_context is not None or required_freeze_sha256 is not None:
        raise ValueError(f"development evaluation contains frozen-test context: {root}")
    frame = pd.read_parquet(metrics_path)
    if "stratum" not in frame.columns:
        frame["stratum"] = "not_available_in_legacy_evaluation"
    required = {
        "dataset",
        "model_id",
        "seed",
        "checkpoint_step",
        "partition",
        "source_unit_id",
        "independent_unit_id",
        "corruption",
        "corruption_axis",
        "severity",
        "severity_label",
        "severity_order",
        "normalized_severity",
        "replicate",
        *(metric.name for metric in METRICS),
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"evaluation metrics lack columns {missing}: {root}")
    identity = {
        "dataset": str(status["dataset"]),
        "model_id": str(status["model_id"]),
        "seed": int(status["seed"]),
        "checkpoint_step": int(status["checkpoint_step"]),
    }
    for field, expected in identity.items():
        values = set(frame[field].tolist())
        if values != {expected}:
            raise ValueError(f"{field} mismatch in {root}: {values} != {expected}")
    if set(frame["partition"].astype(str)) != {required_split}:
        raise ValueError(f"wrong-partition row detected: {root}")
    for metric in METRICS:
        if not bool(np.all(np.isfinite(frame[metric.name].to_numpy(float)))):
            raise FloatingPointError(f"non-finite {metric.name}: {root}")
    keys = [
        "seed",
        "source_unit_id",
        "corruption_axis",
        "severity_order",
        "replicate",
    ]
    if frame.duplicated(keys).any():
        raise ValueError(f"duplicate corruption case rows: {root}")
    registry = paper_corruption_cases()
    expected_cases = {(case.axis, case.severity_order): case for case in registry}
    actual_cases = set(
        zip(
            frame["corruption_axis"].astype(str),
            frame["severity_order"].astype(int),
            strict=True,
        )
    )
    if actual_cases != set(expected_cases):
        raise ValueError(f"evaluation does not contain the complete paper grid: {root}")
    if frame[["source_unit_id", "independent_unit_id"]].isna().any().any():
        raise ValueError(f"evaluation contains a missing unit identifier: {root}")
    for source_id, source_group in frame.groupby("source_unit_id", sort=False):
        source_cases = set(
            zip(
                source_group["corruption_axis"].astype(str),
                source_group["severity_order"].astype(int),
                strict=True,
            )
        )
        if source_cases != set(expected_cases):
            raise ValueError(
                f"source {source_id} does not contain the complete paper grid: {root}"
            )
        independent_units = set(source_group["independent_unit_id"].astype(str))
        if len(independent_units) != 1:
            raise ValueError(
                f"source {source_id} maps to multiple independent units: {root}"
            )
        strata = set(source_group["stratum"].astype(str))
        if len(strata) != 1:
            raise ValueError(f"source {source_id} maps to multiple strata: {root}")
    for (source_id, axis, order), group in frame.groupby(
        ["source_unit_id", "corruption_axis", "severity_order"], sort=False
    ):
        case = expected_cases[(str(axis), int(order))]
        expected_replicates = tuple(range(5)) if case.stochastic else (0,)
        actual_replicates = tuple(sorted(group["replicate"].astype(int)))
        if actual_replicates != expected_replicates:
            raise ValueError(
                "paper corruption replicates differ for "
                f"{source_id}/{axis}/{order}: {actual_replicates}"
            )
        expected_fields = {
            "corruption": case.corruption,
            "severity": case.severity,
            "severity_label": case.severity_label,
            "normalized_severity": case.normalized_severity,
        }
        for name, expected in expected_fields.items():
            if set(group[name].tolist()) != {expected}:
                raise ValueError(
                    f"paper corruption field {name} differs for "
                    f"{source_id}/{axis}/{order}"
                )
    provenance = {
        **identity,
        "root": str(root),
        "status_sha256": sha256_file(status_path),
        "settings_sha256": sha256_file(settings_path),
        "metrics_sha256": sha256_file(metrics_path),
        "split": required_split,
        "frozen_protocol": frozen_context,
        "row_count": len(frame),
        "nested_source_count": int(frame["source_unit_id"].nunique()),
        "independent_unit_count": int(frame["independent_unit_id"].nunique()),
        "runner_status": runner,
    }
    return frame, provenance


def _aggregate_independent_units(frame: pd.DataFrame) -> pd.DataFrame:
    columns = [metric.name for metric in METRICS]
    source = (
        frame.groupby(
            [
                "dataset",
                "model_id",
                "seed",
                "independent_unit_id",
                "stratum",
                "source_unit_id",
                "corruption",
                "corruption_axis",
                "severity",
                "severity_label",
                "severity_order",
                "normalized_severity",
            ],
            as_index=False,
        )[columns]
        .mean()
        .sort_values(
            [
                "model_id",
                "seed",
                "independent_unit_id",
                "corruption_axis",
                "severity_order",
            ]
        )
    )
    return (
        source.groupby(
            [
                "dataset",
                "model_id",
                "seed",
                "independent_unit_id",
                "stratum",
                "corruption",
                "corruption_axis",
                "severity",
                "severity_label",
                "severity_order",
                "normalized_severity",
            ],
            as_index=False,
        )[columns]
        .mean()
        .sort_values(
            [
                "model_id",
                "seed",
                "independent_unit_id",
                "corruption_axis",
                "severity_order",
            ]
        )
    )


def _with_nominal_for_axis(frame: pd.DataFrame, axis: str) -> pd.DataFrame:
    axis_rows = frame[frame["corruption_axis"] == axis].copy()
    if axis == "gaussian":
        result = axis_rows
    else:
        nominal = frame[
            (frame["corruption_axis"] == "gaussian") & (frame["severity_order"] == 0)
        ].copy()
        nominal["corruption_axis"] = axis
        nominal["corruption"] = axis.split("_", maxsplit=1)[0]
        nominal["severity"] = 0.0
        nominal["severity_label"] = "nominal"
        nominal["normalized_severity"] = 0.0
        result = pd.concat((nominal, axis_rows), ignore_index=True)
    counts = result.groupby(
        ["model_id", "seed", "independent_unit_id", "normalized_severity"]
    ).size()
    if not bool((counts == 1).all()):
        raise ValueError(f"axis {axis} does not contain one row per unit/severity")
    return result


def _trapezoid_degradation(
    values: np.ndarray, coordinates: np.ndarray, orientation: float
) -> float:
    if coordinates[0] != 0.0 or coordinates[-1] != 1.0:
        raise ValueError("robustness axis must span exactly [0,1]")
    if np.any(np.diff(coordinates) <= 0.0):
        raise ValueError("robustness coordinates must be strictly increasing")
    degradation = orientation * (values[0] - values)
    widths = np.diff(coordinates)
    return float(np.sum(0.5 * widths * (degradation[:-1] + degradation[1:])))


def _derived_seed(namespace: str) -> int:
    material = f"hypergan-geometry-bootstrap-v2|{BOOTSTRAP_SEED}|{namespace}"
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big")


def _crossed_bootstrap_means(
    matrix: np.ndarray,
    *,
    rng: np.random.Generator,
    replicate_count: int,
) -> np.ndarray:
    """Resample crossed training-seed and independent-unit factors."""
    if matrix.ndim != 2 or min(matrix.shape) < 1:
        raise ValueError("crossed bootstrap expects a non-empty two-dimensional matrix")
    if not bool(np.all(np.isfinite(matrix))):
        raise FloatingPointError("crossed bootstrap matrix must be finite")
    if replicate_count < 1:
        raise ValueError("crossed bootstrap replicate count must be positive")

    estimates = np.empty(replicate_count, dtype=np.float64)
    chunk = 256
    for start in range(0, replicate_count, chunk):
        stop = min(start + chunk, replicate_count)
        count = stop - start
        seed_indices = rng.integers(0, matrix.shape[0], size=(count, matrix.shape[0]))
        unit_indices = rng.integers(0, matrix.shape[1], size=(count, matrix.shape[1]))
        sampled = matrix[seed_indices[..., None], unit_indices[:, None, :]]
        estimates[start:stop] = np.mean(sampled, axis=(1, 2), dtype=np.float64)
    return estimates


def _hierarchical_bootstrap(frame: pd.DataFrame, *, namespace: str) -> dict[str, Any]:
    if frame.duplicated(["seed", "independent_unit_id"]).any():
        raise ValueError(f"duplicate paired unit effects: {namespace}")
    seeds = tuple(sorted(set(frame["seed"].astype(int))))
    if seeds != EXPECTED_SEEDS:
        raise ValueError(f"bootstrap requires seeds {EXPECTED_SEEDS}: {namespace}")
    unit_orders: list[tuple[str, ...]] = []
    values: list[np.ndarray] = []
    for seed in seeds:
        subset = frame[frame["seed"] == seed].sort_values("independent_unit_id")
        unit_orders.append(tuple(subset["independent_unit_id"].astype(str)))
        values.append(subset["oriented_effect"].to_numpy(dtype=np.float64))
    if len(set(unit_orders)) != 1:
        raise ValueError(f"independent units differ across seeds: {namespace}")
    matrix = np.stack(values)
    rng = np.random.Generator(np.random.PCG64(_derived_seed(namespace)))
    estimates = _crossed_bootstrap_means(
        matrix,
        rng=rng,
        replicate_count=BOOTSTRAP_REPLICATES,
    )
    observed = matrix.reshape(-1)
    standard_deviation = float(np.std(observed, ddof=1))
    probability_nonpositive = float(np.mean(estimates <= 0.0))
    probability_nonnegative = float(np.mean(estimates >= 0.0))
    return {
        "seed_count": len(seeds),
        "independent_unit_count_per_seed": matrix.shape[1],
        "paired_observation_count": observed.size,
        "observed_mean": float(np.mean(observed)),
        "observed_median": float(np.median(observed)),
        "standardized_paired_effect": (
            float(np.mean(observed) / standard_deviation)
            if standard_deviation > 0.0
            else None
        ),
        "ci_95_low": float(np.quantile(estimates, 0.025)),
        "ci_95_high": float(np.quantile(estimates, 0.975)),
        "two_sided_bootstrap_p": min(
            1.0, 2.0 * min(probability_nonpositive, probability_nonnegative)
        ),
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "derived_seed": _derived_seed(namespace),
        "bootstrap_resampling_design": "crossed_random_effects",
    }


def _holm(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["holm_adjusted_p"] = np.nan
    result["holm_family_size"] = 0
    family = ["dataset", "analysis", "corruption_axis", "metric"]
    for _, indices in result.groupby(family, dropna=False).groups.items():
        ordered = sorted(
            indices,
            key=lambda index: float(result.at[index, "two_sided_bootstrap_p"]),
        )
        running = 0.0
        count = len(ordered)
        result.loc[list(indices), "holm_family_size"] = count
        for rank, index in enumerate(ordered):
            adjusted = min(
                1.0,
                (count - rank) * float(result.at[index, "two_sided_bootstrap_p"]),
            )
            running = max(running, adjusted)
            result.at[index, "holm_adjusted_p"] = running
    return result


def _paired_tables(
    aggregate: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    models = tuple(sorted(set(aggregate["model_id"].astype(str))))
    if "ee" not in models or len(models) < 2:
        raise ValueError("analysis requires E/E and at least one candidate model")
    dataset_values = tuple(set(aggregate["dataset"].astype(str)))
    if len(dataset_values) != 1:
        raise ValueError("one analysis invocation must contain exactly one dataset")
    dataset = dataset_values[0]
    axes = tuple(sorted(set(aggregate["corruption_axis"].astype(str))))
    unit_rows: list[dict[str, Any]] = []
    auc_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    reference = aggregate[aggregate["model_id"] == "ee"]

    for candidate_id in (model for model in models if model != "ee"):
        candidate = aggregate[aggregate["model_id"] == candidate_id]
        nominal_reference = reference[
            (reference["corruption_axis"] == "gaussian")
            & (reference["severity_order"] == 0)
        ]
        nominal_candidate = candidate[
            (candidate["corruption_axis"] == "gaussian")
            & (candidate["severity_order"] == 0)
        ]
        clean = nominal_reference.merge(
            nominal_candidate,
            on=["dataset", "seed", "independent_unit_id"],
            how="outer",
            suffixes=("_ee", "_candidate"),
            indicator=True,
            validate="one_to_one",
        )
        if set(clean["_merge"].astype(str)) != {"both"}:
            raise ValueError(f"nominal units do not pair for {candidate_id}")
        for metric in METRICS:
            clean_effects = pd.DataFrame(
                {
                    "seed": clean["seed"].astype(int),
                    "independent_unit_id": clean["independent_unit_id"].astype(str),
                    "oriented_effect": metric.orientation
                    * (clean[f"{metric.name}_candidate"] - clean[f"{metric.name}_ee"]),
                }
            )
            namespace = f"{dataset}|clean|{metric.name}|ee|{candidate_id}"
            inference = _hierarchical_bootstrap(clean_effects, namespace=namespace)
            threshold = (
                -metric.clean_margin if metric.clean_margin is not None else None
            )
            summary_rows.append(
                {
                    "dataset": dataset,
                    "reference_model_id": "ee",
                    "candidate_model_id": candidate_id,
                    "analysis": "clean",
                    "corruption_axis": "nominal",
                    "metric": metric.name,
                    "direction": metric.direction,
                    "positive_favors": candidate_id,
                    "inference_role": (
                        "clean_noninferiority_gate"
                        if metric.name == "psnr_db"
                        else "secondary"
                    ),
                    "multiplicity_family": (
                        "within_dataset_clean_metric_geometry_candidates"
                    ),
                    "clean_noninferiority_margin": metric.clean_margin,
                    "clean_noninferiority_threshold": threshold,
                    "clean_noninferiority_pass": (
                        bool(inference["ci_95_low"] > threshold)
                        if threshold is not None
                        else None
                    ),
                    **inference,
                }
            )

        for axis in axes:
            reference_axis = _with_nominal_for_axis(reference, axis)
            candidate_axis = _with_nominal_for_axis(candidate, axis)
            keys = [
                "dataset",
                "seed",
                "independent_unit_id",
                "corruption_axis",
                "severity_order",
                "normalized_severity",
            ]
            paired = reference_axis.merge(
                candidate_axis,
                on=keys,
                how="outer",
                suffixes=("_ee", "_candidate"),
                indicator=True,
                validate="one_to_one",
            )
            if set(paired["_merge"].astype(str)) != {"both"}:
                raise ValueError(
                    f"severity units do not pair for {candidate_id}/{axis}"
                )
            for metric in METRICS:
                for (seed, unit_id), group in paired.groupby(
                    ["seed", "independent_unit_id"], sort=True
                ):
                    ordered = group.sort_values("normalized_severity")
                    coordinates = ordered["normalized_severity"].to_numpy(float)
                    ee_values = ordered[f"{metric.name}_ee"].to_numpy(float)
                    candidate_values = ordered[f"{metric.name}_candidate"].to_numpy(
                        float
                    )
                    ee_auc = _trapezoid_degradation(
                        ee_values, coordinates, metric.orientation
                    )
                    candidate_auc = _trapezoid_degradation(
                        candidate_values, coordinates, metric.orientation
                    )
                    auc_rows.append(
                        {
                            "dataset": dataset,
                            "reference_model_id": "ee",
                            "candidate_model_id": candidate_id,
                            "seed": int(seed),
                            "independent_unit_id": str(unit_id),
                            "corruption_axis": axis,
                            "metric": metric.name,
                            "ee_normalized_degradation_auc": ee_auc,
                            "candidate_normalized_degradation_auc": candidate_auc,
                            "oriented_effect": ee_auc - candidate_auc,
                        }
                    )
                    for position, (_, row) in enumerate(ordered.iterrows()):
                        unit_rows.append(
                            {
                                "dataset": dataset,
                                "reference_model_id": "ee",
                                "candidate_model_id": candidate_id,
                                "seed": int(seed),
                                "independent_unit_id": str(unit_id),
                                "corruption_axis": axis,
                                "metric": metric.name,
                                "severity_order": int(row["severity_order"]),
                                "normalized_severity": float(coordinates[position]),
                                "ee_value": float(ee_values[position]),
                                "candidate_value": float(candidate_values[position]),
                                "oriented_effect": float(
                                    metric.orientation
                                    * (candidate_values[position] - ee_values[position])
                                ),
                            }
                        )
                metric_auc = pd.DataFrame(
                    row
                    for row in auc_rows
                    if row["candidate_model_id"] == candidate_id
                    and row["corruption_axis"] == axis
                    and row["metric"] == metric.name
                )
                namespace = f"{dataset}|auc|{axis}|{metric.name}|ee|{candidate_id}"
                primary = axis == "gaussian" and metric.name == "psnr_db"
                summary_rows.append(
                    {
                        "dataset": dataset,
                        "reference_model_id": "ee",
                        "candidate_model_id": candidate_id,
                        "analysis": "normalized_degradation_auc",
                        "corruption_axis": axis,
                        "metric": metric.name,
                        "direction": metric.direction,
                        "positive_favors": candidate_id,
                        "inference_role": (
                            "primary_confirmatory" if primary else "secondary"
                        ),
                        "multiplicity_family": (
                            MULTIPLICITY["family"]
                            if primary
                            else "within_dataset_axis_metric_geometry_candidates"
                        ),
                        "clean_noninferiority_margin": None,
                        "clean_noninferiority_threshold": None,
                        "clean_noninferiority_pass": None,
                        **_hierarchical_bootstrap(metric_auc, namespace=namespace),
                    }
                )
    return (
        pd.DataFrame(unit_rows),
        pd.DataFrame(auc_rows),
        _holm(pd.DataFrame(summary_rows)),
    )


def _analyze(
    evaluation_roots: tuple[Path, ...],
    output: Path,
    *,
    split: str,
    frozen_protocol: dict[str, str] | None,
    statistical_plan: dict[str, Any] | None,
) -> dict[str, Any]:
    if not evaluation_roots:
        raise ValueError("at least one evaluation root is required")
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    loaded: list[pd.DataFrame] = []
    provenance: list[dict[str, Any]] = []
    for root in evaluation_roots:
        frame, record = _load_evaluation(
            root,
            required_split=split,
            required_freeze_sha256=(
                frozen_protocol["sha256"] if frozen_protocol is not None else None
            ),
        )
        loaded.append(frame)
        provenance.append(record)
    identities = pd.DataFrame(provenance)
    if identities["dataset"].nunique() != 1:
        raise ValueError("evaluation roots must contain exactly one dataset")
    model_seed_counts = identities.groupby("model_id")["seed"].apply(
        lambda values: tuple(sorted(values.astype(int)))
    )
    invalid = model_seed_counts[
        model_seed_counts.apply(lambda values: values != EXPECTED_SEEDS)
    ]
    if not invalid.empty:
        raise ValueError(f"every model requires seeds {EXPECTED_SEEDS}: {invalid}")
    if identities.duplicated(["model_id", "seed"]).any():
        raise ValueError("evaluation roots repeat a model/seed")
    aggregate = _aggregate_independent_units(pd.concat(loaded, ignore_index=True))
    per_unit_severity, per_unit_auc, effects = _paired_tables(aggregate)
    if split == "test":
        if frozen_protocol is None:
            raise ValueError("frozen test analysis lacks protocol context")
        if not isinstance(statistical_plan, dict):
            raise ValueError("frozen test analysis lacks a statistical-plan binding")
        expected_plan = {
            "primary_endpoint": PRIMARY_ENDPOINT,
            "clean_noninferiority_gate": CLEAN_GATE,
            "multiplicity": MULTIPLICITY,
            "hierarchical_bootstrap": BOOTSTRAP,
            "independent_units": INDEPENDENT_UNITS,
        }
        mismatches = {
            key: {"expected": expected, "actual": statistical_plan.get(key)}
            for key, expected in expected_plan.items()
            if statistical_plan.get(key) != expected
        }
        if mismatches:
            raise ValueError(
                f"analysis and frozen statistical plan disagree: {mismatches}"
            )
        if (
            BOOTSTRAP["replicates"] != BOOTSTRAP_REPLICATES
            or BOOTSTRAP["seed"] != BOOTSTRAP_SEED
        ):
            raise ValueError("analysis bootstrap constants differ from frozen plan")
        primary = effects[effects["inference_role"] == "primary_confirmatory"]
        clean_gate = effects[effects["inference_role"] == "clean_noninferiority_gate"]
        expected_candidates = len(PRIMARY_ENDPOINT["candidate_models"])
        if len(primary) != expected_candidates or set(
            primary["holm_family_size"].astype(int)
        ) != {expected_candidates}:
            raise ValueError("primary confirmatory Holm family is incomplete")
        if len(clean_gate) != expected_candidates or set(
            clean_gate["clean_noninferiority_threshold"].astype(float)
        ) != {float(CLEAN_GATE["noninferiority_margin_db"])}:
            raise ValueError("clean non-inferiority family is incomplete")

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.pending.", dir=output.parent)
    )
    completed = False
    try:
        aggregate.to_parquet(
            temporary / "independent_unit_metrics.parquet", index=False
        )
        per_unit_severity.to_parquet(
            temporary / "paired_independent_unit_severity.parquet", index=False
        )
        per_unit_auc.to_parquet(
            temporary / "paired_independent_unit_auc.parquet", index=False
        )
        effects.to_parquet(temporary / "paired_effects.parquet", index=False)
        inputs = {
            "schema": (
                "hypergan-frozen-geometry-matrix-analysis-inputs-v1"
                if split == "test"
                else "hypergan-geometry-matrix-analysis-inputs-v1"
            ),
            "evaluation_split": split,
            "test_data_accessed": split == "test",
            "frozen_protocol": frozen_protocol,
            "statistical_plan": statistical_plan,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_namespace_version": "v2",
            "bootstrap_resampling_design": "crossed_random_effects",
            "evaluations": provenance,
        }
        (temporary / "analysis_inputs.json").write_text(
            json.dumps(inputs, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        result = {
            "schema": (
                "hypergan-frozen-geometry-matrix-analysis-v1"
                if split == "test"
                else "hypergan-geometry-matrix-analysis-v1"
            ),
            "status": "COMPLETED",
            "created_at_utc": utc_now(),
            "evaluation_split": split,
            "dataset": str(identities["dataset"].iloc[0]),
            "models": sorted(identities["model_id"].astype(str).unique()),
            "seeds": list(EXPECTED_SEEDS),
            "test_data_accessed": split == "test",
            "frozen_protocol": frozen_protocol,
            "statistical_plan": statistical_plan,
            "independent_unit_count": int(aggregate["independent_unit_id"].nunique()),
            "effect_row_count": len(effects),
            "artifacts": {
                name: sha256_file(temporary / name)
                for name in (
                    "independent_unit_metrics.parquet",
                    "paired_independent_unit_severity.parquet",
                    "paired_independent_unit_auc.parquet",
                    "paired_effects.parquet",
                    "analysis_inputs.json",
                )
            },
        }
        (temporary / "analysis_status.json").write_text(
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


def analyze(evaluation_roots: tuple[Path, ...], output: Path) -> dict[str, Any]:
    """Analyze development-validation evaluations only."""

    return _analyze(
        evaluation_roots,
        output,
        split="validation",
        frozen_protocol=None,
        statistical_plan=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-root", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(tuple(args.evaluation_root), args.output)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
