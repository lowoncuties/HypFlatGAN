"""Run one hash-authorized, one-shot evaluation of a locked test partition."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.config import config_hash
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.evaluation.corruptions import (
    CorruptionCase,
    fastmri_rician_cases,
    gaussian_cases,
    paper_corruption_cases,
)
from hypergan_exp.evaluation.phase1 import (
    TilingSpec,
    _execute_evaluation,
    _independent_unit_id,
)
from hypergan_exp.frozen_protocol import (
    authorize_test_evaluation as authorize_legacy_test_evaluation,
)
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.phase1_config import load_phase1_config
from hypergan_exp.tracking import utc_now

CASE_KEY_COLUMNS = (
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
)
CASE_ID_COLUMNS = (
    "source_unit_id",
    "corruption_axis",
    "severity_order",
    "replicate",
)
CASE_GRID_COLUMNS = (
    "corruption",
    "corruption_axis",
    "severity",
    "severity_label",
    "severity_order",
    "normalized_severity",
    "replicate",
)
POST_M4_FINAL_FREEZE_SCHEMA = "hypergan-post-m4-generator-final-evaluation-freeze-v1"


def _existing_attempts(root: Path, identity: str) -> tuple[Path, ...]:
    if not root.is_dir():
        return ()
    return tuple(sorted(root.glob(f"{identity}.*.json")))


def _authorize_test_evaluation(
    *, freeze: Path, config: Path, checkpoint: Path
) -> dict[str, Any]:
    document = json.loads(freeze.read_text(encoding="utf-8"))
    if (
        isinstance(document, dict)
        and document.get("schema") == POST_M4_FINAL_FREEZE_SCHEMA
    ):
        from hypergan_exp.post_m4_final_protocol import authorize_test_evaluation

        return authorize_test_evaluation(
            freeze=freeze, config=config, checkpoint=checkpoint
        )
    return authorize_legacy_test_evaluation(
        freeze=freeze, config=config, checkpoint=checkpoint
    )


def _frozen_context(
    *,
    authorization: dict[str, Any],
    freeze: Path,
    attempt_id: str,
    training: dict[str, Any],
    dataset: dict[str, Any],
) -> dict[str, Any]:
    context = authorization.get("frozen_context")
    if isinstance(context, dict):
        return {**context, "attempt_id": attempt_id}
    return {
        "schema": "hypergan-core-locked-evaluation-context-v1",
        "path": str(freeze),
        "sha256": authorization["freeze_sha256"],
        "attempt_id": attempt_id,
        "training_identity": training["identity"],
        "dataset_manifest_sha256": dataset["manifest_sha256"],
    }


def execute_frozen_evaluation(
    *,
    freeze: Path,
    config_path: Path,
    checkpoint: Path,
    output: Path,
) -> dict[str, Any]:
    """Authorize exact bytes, record the one-shot attempt, then decode test data."""

    freeze = freeze.resolve()
    config_path = config_path.resolve()
    checkpoint = checkpoint.resolve()
    output = output.resolve()
    config = load_phase1_config(config_path)
    authorization = _authorize_test_evaluation(
        freeze=freeze,
        config=config_path,
        checkpoint=checkpoint,
    )
    training = authorization["training"]
    if training["identity"] != config.experiment.id:
        raise ValueError("frozen authorization returned the wrong experiment identity")
    evaluation = authorization["evaluation"]
    dataset = authorization["dataset"]
    ledger_root = Path(str(authorization["invocation_ledger_root"])).resolve()
    ledger_root.mkdir(parents=True, exist_ok=True)
    existing = _existing_attempts(ledger_root, config.experiment.id)
    if existing:
        raise PermissionError(
            "the frozen test evaluation is one-shot and already has an attempt: "
            f"{[str(path) for path in existing]}"
        )
    attempt_id = f"{config.experiment.id}.{authorization['freeze_sha256'][:12]}"
    started_path = ledger_root / f"{attempt_id}.started.json"
    completed_path = ledger_root / f"{attempt_id}.completed.json"
    failed_path = ledger_root / f"{attempt_id}.failed.json"
    started = {
        "schema": "hypergan-frozen-test-invocation-v1",
        "status": "STARTED",
        "start_time": utc_now(),
        "attempt_id": attempt_id,
        "experiment_id": config.experiment.id,
        "dataset": config.experiment.dataset,
        "model_id": config.experiment.model_id,
        "seed": config.experiment.seed,
        "freeze_path": str(freeze),
        "freeze_sha256": authorization["freeze_sha256"],
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "config_hash": config_hash(config),
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "manifest_path": dataset["manifest_path"],
        "manifest_sha256": dataset["manifest_sha256"],
        "output": str(output),
        "test_payload_decoding_started": False,
    }
    write_json_exclusive(started_path, started)
    try:
        result = _execute_evaluation(
            config=config,
            checkpoint=checkpoint,
            output=output,
            tiling=TilingSpec(
                tile_size=int(evaluation["tile_size"]),
                overlap=int(evaluation["tile_overlap"]),
                batch_size=int(evaluation["tile_batch_size"]),
            ),
            gaussian_severities_8bit=(0.0,),
            corruption_profile=str(evaluation["corruption_profile"]),
            stochastic_replicates=int(evaluation["stochastic_replicates"]),
            metric_workers=int(evaluation["metric_workers"]),
            inference_pipeline_depth=int(evaluation["inference_pipeline_depth"]),
            save_predictions=bool(evaluation["save_predictions"]),
            required_device_substring=config.runtime.required_device_substring,
            data_root=dataset["data_root"],
            manifest=dataset["manifest_path"],
            split="test",
            locked_test_authorized=True,
            frozen_protocol=_frozen_context(
                authorization=authorization,
                freeze=freeze,
                attempt_id=attempt_id,
                training=training,
                dataset=dataset,
            ),
        )
    except Exception as error:
        write_json_exclusive(
            failed_path,
            {
                **started,
                "status": "FAILED",
                "end_time": utc_now(),
                "failure_type": type(error).__name__,
                "failure_message": str(error),
                "test_payload_decoding_may_have_started": output.exists(),
            },
        )
        raise
    completed = {
        **started,
        "status": "COMPLETED",
        "end_time": utc_now(),
        "test_payload_decoding_started": True,
        "evaluation_status_path": str(output / "evaluation_status.json"),
        "evaluation_status_sha256": sha256_file(output / "evaluation_status.json"),
    }
    write_json_exclusive(completed_path, completed)
    return {
        "status": "COMPLETED",
        "attempt": completed,
        "evaluation": result,
    }


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _load_runner_status(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("\t")
        if not separator or not key or key in rows:
            raise ValueError(f"malformed frozen runner status: {path}")
        rows[key] = value
    required = {
        "status": "COMPLETED",
        "gpu_id": "0",
        "allowed_physical_gpu_ids": "0",
        "memory_release_status": "PASSED",
    }
    mismatches = {
        key: {"expected": expected, "actual": rows.get(key)}
        for key, expected in required.items()
        if rows.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"frozen runner gate failed: {mismatches}")
    utilization = (rows.get("utilization_policy"), rows.get("utilization_status"))
    if utilization not in {
        ("enforce", "PASSED"),
        ("observe", "OBSERVED_NOT_ENFORCED"),
    }:
        raise ValueError(
            f"frozen runner utilization evidence is invalid: {utilization}"
        )
    return rows


def _expected_corruption_cases(
    *, profile: str, gaussian_severities_8bit: Any
) -> tuple[CorruptionCase, ...]:
    if profile == "paper":
        return paper_corruption_cases()
    if profile == "fastmri_rician":
        return fastmri_rician_cases()
    if profile == "gaussian":
        if not isinstance(gaussian_severities_8bit, list):
            raise ValueError("Gaussian evaluation settings lack a severity list")
        return gaussian_cases(tuple(float(value) for value in gaussian_severities_8bit))
    raise ValueError(f"unsupported frozen corruption profile: {profile}")


def _manifest_unit_bindings(path: Path) -> dict[str, str]:
    """Reconstruct the evaluator's exact source-to-independent-unit mapping."""

    frame = pd.read_parquet(path)
    if "source_unit_id" not in frame.columns:
        raise ValueError("frozen evaluation manifest lacks source-unit IDs")
    if frame.empty or frame["source_unit_id"].isna().any():
        raise ValueError("frozen evaluation manifest has missing source-unit IDs")
    identifiers = tuple(frame["source_unit_id"].astype(str))
    if any(not value.strip() for value in identifiers) or len(set(identifiers)) != len(
        identifiers
    ):
        raise ValueError("frozen evaluation manifest repeats a source-unit ID")
    bindings = {
        str(row["source_unit_id"]): _independent_unit_id(
            row, str(row["source_unit_id"])
        )
        for _, row in frame.iterrows()
    }
    if any(not value.strip() for value in bindings.values()):
        raise ValueError("frozen evaluation manifest has an empty independent-unit ID")
    return dict(sorted(bindings.items()))


def _manifest_stratum_bindings(path: Path) -> dict[str, str]:
    """Reconstruct the evaluator's exact source-to-stratum mapping."""

    frame = pd.read_parquet(path)
    if "source_unit_id" not in frame.columns:
        raise ValueError("frozen evaluation manifest lacks source-unit IDs")
    if frame.empty or frame["source_unit_id"].isna().any():
        raise ValueError("frozen evaluation manifest has missing source-unit IDs")
    identifiers = tuple(frame["source_unit_id"].astype(str))
    if any(not value.strip() for value in identifiers) or len(set(identifiers)) != len(
        identifiers
    ):
        raise ValueError("frozen evaluation manifest repeats a source-unit ID")
    return dict(
        sorted(
            (
                str(row["source_unit_id"]),
                (
                    str(row["stratum"])
                    if "stratum" in row.index
                    else "not_applicable"
                ),
            )
            for _, row in frame.iterrows()
        )
    )


def _case_grid_key(
    *,
    corruption: Any,
    corruption_axis: Any,
    severity: Any,
    severity_label: Any,
    severity_order: Any,
    normalized_severity: Any,
    replicate: Any,
) -> tuple[str, str, float, str, int, float, int]:
    return (
        str(corruption),
        str(corruption_axis),
        float(severity),
        str(severity_label),
        int(severity_order),
        float(normalized_severity),
        int(replicate),
    )


def _verify_expected_case_grid(
    metrics: pd.DataFrame,
    *,
    expected_source_unit_ids: tuple[str, ...],
    corruption_cases: tuple[CorruptionCase, ...],
    stochastic_replicates: int,
) -> dict[str, Any]:
    """Prove every frozen source has exactly the prescribed evaluation cases."""

    if stochastic_replicates <= 0:
        raise ValueError("frozen case-grid replicate count must be positive")
    missing = sorted({"source_unit_id", *CASE_GRID_COLUMNS} - set(metrics.columns))
    if missing:
        raise ValueError(f"test metrics lack frozen case-grid columns {missing}")
    if not expected_source_unit_ids or len(set(expected_source_unit_ids)) != len(
        expected_source_unit_ids
    ):
        raise ValueError("expected frozen source-unit IDs are empty or repeated")

    expected_cases = {
        _case_grid_key(
            corruption=case.corruption,
            corruption_axis=case.axis,
            severity=case.severity,
            severity_label=case.severity_label,
            severity_order=case.severity_order,
            normalized_severity=case.normalized_severity,
            replicate=replicate,
        )
        for case in corruption_cases
        for replicate in (
            range(stochastic_replicates) if case.stochastic else (0,)
        )
    }
    observed_cases = {
        _case_grid_key(**dict(zip(CASE_GRID_COLUMNS, row, strict=True)))
        for row in metrics.loc[:, list(CASE_GRID_COLUMNS)].itertuples(
            index=False, name=None
        )
    }
    if observed_cases != expected_cases:
        raise ValueError("test metrics differ from the frozen corruption case grid")

    observed_sources = tuple(sorted(metrics["source_unit_id"].astype(str).unique()))
    if observed_sources != tuple(sorted(expected_source_unit_ids)):
        raise ValueError("test metrics differ from the frozen source-unit set")
    cases_per_source = metrics.groupby("source_unit_id", sort=False).size()
    if not bool((cases_per_source == len(expected_cases)).all()):
        raise ValueError("a frozen source lacks an exact corruption/replicate grid")
    expected_total = len(expected_source_unit_ids) * len(expected_cases)
    if len(metrics) != expected_total:
        raise ValueError("test metrics have the wrong frozen case-grid row count")
    return {
        "case_grid_verified": True,
        "expected_source_unit_count": len(expected_source_unit_ids),
        "expected_cases_per_source": len(expected_cases),
        "expected_case_count": expected_total,
    }


def _verify_prediction_artifacts(
    *,
    artifacts: Path,
    status: dict[str, Any],
    expected_independent_unit_ids: dict[str, str],
    expected_strata: dict[str, str],
    corruption_cases: tuple[CorruptionCase, ...],
    stochastic_replicates: int,
) -> dict[str, Any]:
    """Rehash predictions and prove their case keys match the metric table."""

    artifacts = artifacts.resolve()
    manifest_path = artifacts / "prediction_manifest.parquet"
    metrics_path = artifacts / "test_metrics.parquet"
    frame = pd.read_parquet(manifest_path)
    required = {
        "prediction_artifact_relpath",
        "prediction_artifact_sha256",
        *CASE_KEY_COLUMNS,
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"prediction manifest lacks columns {missing}")
    metrics = pd.read_parquet(metrics_path)
    metrics_missing = sorted(set(CASE_KEY_COLUMNS) - set(metrics.columns))
    if metrics_missing:
        raise ValueError(f"test metrics lack case-key columns {metrics_missing}")
    expected_count = int(status.get("case_count", -1))
    if (
        expected_count <= 0
        or len(frame) != expected_count
        or len(metrics) != expected_count
    ):
        raise ValueError("prediction/metric row count differs from evaluation status")
    if frame.loc[:, list(required)].isna().any().any():
        raise ValueError("prediction manifest contains null required values")
    if metrics.loc[:, list(CASE_KEY_COLUMNS)].isna().any().any():
        raise ValueError("test metrics contain null case-key values")
    if frame.duplicated(list(CASE_ID_COLUMNS)).any():
        raise ValueError("prediction manifest repeats a corruption case")
    if metrics.duplicated(list(CASE_ID_COLUMNS)).any():
        raise ValueError("test metrics repeat a corruption case")
    manifest_keys = (
        frame.loc[:, list(CASE_KEY_COLUMNS)]
        .sort_values(list(CASE_ID_COLUMNS), kind="stable")
        .reset_index(drop=True)
    )
    metric_keys = (
        metrics.loc[:, list(CASE_KEY_COLUMNS)]
        .sort_values(list(CASE_ID_COLUMNS), kind="stable")
        .reset_index(drop=True)
    )
    if not manifest_keys.equals(metric_keys):
        raise ValueError("prediction manifest case keys differ from test metrics")
    case_grid_verification = _verify_expected_case_grid(
        metrics,
        expected_source_unit_ids=tuple(expected_independent_unit_ids),
        corruption_cases=corruption_cases,
        stochastic_replicates=stochastic_replicates,
    )
    observed_units = metrics.loc[
        :, ["source_unit_id", "independent_unit_id"]
    ].drop_duplicates()
    if observed_units["source_unit_id"].duplicated().any():
        raise ValueError("test metrics map one source to multiple independent units")
    observed_bindings = dict(
        sorted(
            zip(
                observed_units["source_unit_id"].astype(str),
                observed_units["independent_unit_id"].astype(str),
                strict=True,
            )
        )
    )
    if observed_bindings != dict(sorted(expected_independent_unit_ids.items())):
        raise ValueError(
            "test metrics differ from the frozen independent-unit mapping"
        )
    if "stratum" not in metrics.columns or metrics["stratum"].isna().any():
        raise ValueError("test metrics lack non-null frozen stratum values")
    observed_strata = metrics.loc[:, ["source_unit_id", "stratum"]].drop_duplicates()
    if observed_strata["source_unit_id"].duplicated().any():
        raise ValueError("test metrics map one source to multiple strata")
    observed_stratum_bindings = dict(
        sorted(
            zip(
                observed_strata["source_unit_id"].astype(str),
                observed_strata["stratum"].astype(str),
                strict=True,
            )
        )
    )
    if observed_stratum_bindings != dict(sorted(expected_strata.items())):
        raise ValueError("test metrics differ from the frozen stratum mapping")
    nested_source_count = int(metrics["source_unit_id"].nunique())
    independent_unit_count = int(metrics["independent_unit_id"].nunique())
    if int(status.get("nested_source_count", -1)) != nested_source_count:
        raise ValueError("evaluation status has the wrong nested-source count")
    if int(status.get("independent_unit_count", -1)) != independent_unit_count:
        raise ValueError("evaluation status has the wrong independent-unit count")
    if frame["prediction_artifact_relpath"].astype(str).duplicated().any():
        raise ValueError("prediction manifest repeats an artifact path")
    digest_set = hashlib.sha256()
    for row in frame.sort_values("prediction_artifact_relpath").itertuples(index=False):
        relative = Path(str(row.prediction_artifact_relpath))
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError(f"prediction manifest contains an unsafe path: {relative}")
        if relative.parts[0] != "predictions":
            raise ValueError(f"prediction artifact is outside predictions/: {relative}")
        expected = str(row.prediction_artifact_sha256).lower()
        if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise ValueError(
                f"prediction manifest contains an invalid SHA256: {relative}"
            )
        path = (artifacts / relative).resolve()
        if not path.is_relative_to(artifacts) or not path.is_file():
            raise FileNotFoundError(f"prediction artifact is missing: {path}")
        if sha256_file(path) != expected:
            raise ValueError(f"prediction artifact changed: {path}")
        digest_set.update(relative.as_posix().encode("utf-8"))
        digest_set.update(b"\0")
        digest_set.update(expected.encode("ascii"))
        digest_set.update(b"\n")
    return {
        "prediction_artifact_count": len(frame),
        "prediction_artifact_set_sha256": digest_set.hexdigest(),
        "nested_source_count": nested_source_count,
        "independent_unit_count": independent_unit_count,
        "independent_unit_mapping_verified": True,
        "stratum_mapping_verified": True,
        **case_grid_verification,
    }


def verify_frozen_evaluation(
    *,
    freeze: Path,
    config_path: Path,
    checkpoint: Path,
    root: Path,
) -> dict[str, Any]:
    """Verify one completed test result, its runner, ledger, and bound bytes."""

    freeze = freeze.resolve()
    config_path = config_path.resolve()
    checkpoint = checkpoint.resolve()
    root = root.resolve()
    authorization = _authorize_test_evaluation(
        freeze=freeze,
        config=config_path,
        checkpoint=checkpoint,
    )
    runner = _load_runner_status(root / "status.tsv")
    artifacts = root / "artifacts"
    status_path = artifacts / "evaluation_status.json"
    settings_path = artifacts / "evaluation_settings.json"
    status = _load_json(status_path)
    settings = _load_json(settings_path)
    training = authorization["training"]
    dataset = authorization["dataset"]
    evaluation = authorization["evaluation"]
    corruption_cases = _expected_corruption_cases(
        profile=str(evaluation["corruption_profile"]),
        gaussian_severities_8bit=settings.get("gaussian_severities_8bit"),
    )
    attempt_id = f"{training['identity']}.{authorization['freeze_sha256'][:12]}"
    required_status = {
        "status": "COMPLETED",
        "split": "test",
        "dataset": training["dataset"],
        "model_id": training["model_id"],
        "seed": training["seed"],
        "checkpoint_step": 100000,
        "all_finite": True,
    }
    mismatches = {
        key: {"expected": expected, "actual": status.get(key)}
        for key, expected in required_status.items()
        if status.get(key) != expected
    }
    context = settings.get("frozen_protocol")
    required_settings = {
        "schema": "hypergan-frozen-test-evaluation-v1",
        "split": "test",
        "dataset": training["dataset"],
        "model_id": training["model_id"],
        "seed": training["seed"],
        "checkpoint_step": 100000,
        "checkpoint_path": str(checkpoint),
        "config_hash": training["config_hash"],
        "checkpoint_sha256": training["checkpoint_sha256"],
        "data_root": str(Path(str(dataset["data_root"])).resolve()),
        "manifest_path": str(Path(str(dataset["manifest_path"])).resolve()),
        "manifest_sha256": dataset["manifest_sha256"],
        "tiling": {
            "tile_size": evaluation["tile_size"],
            "overlap": evaluation["tile_overlap"],
            "batch_size": evaluation["tile_batch_size"],
        },
        "corruption_profile": evaluation["corruption_profile"],
        "corruption_cases": [asdict(case) for case in corruption_cases],
        "stochastic_replicates": evaluation["stochastic_replicates"],
        "metric_workers": evaluation["metric_workers"],
        "inference_pipeline_depth": evaluation["inference_pipeline_depth"],
        "save_predictions": evaluation["save_predictions"],
    }
    mismatches.update(
        {
            f"settings.{key}": {"expected": expected, "actual": settings.get(key)}
            for key, expected in required_settings.items()
            if settings.get(key) != expected
        }
    )
    required_context = _frozen_context(
        authorization=authorization,
        freeze=freeze,
        attempt_id=attempt_id,
        training=training,
        dataset=dataset,
    )
    if context != required_context:
        mismatches["settings.frozen_protocol"] = {
            "expected": required_context,
            "actual": context,
        }
    if mismatches:
        raise ValueError(f"frozen evaluation identity mismatch: {mismatches}")
    declared = status.get("artifacts")
    required_artifacts = (
        "test_metrics.parquet",
        "test_summary.parquet",
        "prediction_manifest.parquet",
        "evaluation_settings.json",
        "data_integrity.json",
    )
    if not isinstance(declared, dict) or set(declared) != set(required_artifacts):
        raise ValueError("frozen evaluation has an unexpected artifact set")
    for name in required_artifacts:
        path = artifacts / name
        if not path.is_file() or sha256_file(path) != declared[name]:
            raise ValueError(f"frozen evaluation artifact changed: {path}")
    prediction_verification = _verify_prediction_artifacts(
        artifacts=artifacts,
        status=status,
        expected_independent_unit_ids=_manifest_unit_bindings(
            Path(str(dataset["manifest_path"])).resolve()
        ),
        expected_strata=_manifest_stratum_bindings(
            Path(str(dataset["manifest_path"])).resolve()
        ),
        corruption_cases=corruption_cases,
        stochastic_replicates=int(evaluation["stochastic_replicates"]),
    )
    ledger_root = Path(str(authorization["invocation_ledger_root"])).resolve()
    started_path = ledger_root / f"{attempt_id}.started.json"
    completed_path = ledger_root / f"{attempt_id}.completed.json"
    expected_ledger_files = {started_path, completed_path}
    if (
        set(_existing_attempts(ledger_root, training["identity"]))
        != expected_ledger_files
    ):
        raise ValueError("frozen one-shot invocation ledger is incomplete or failed")
    started = _load_json(started_path)
    completed = _load_json(completed_path)
    ledger_bindings = {
        "schema": "hypergan-frozen-test-invocation-v1",
        "attempt_id": attempt_id,
        "experiment_id": training["identity"],
        "dataset": training["dataset"],
        "model_id": training["model_id"],
        "seed": training["seed"],
        "freeze_path": str(freeze),
        "freeze_sha256": authorization["freeze_sha256"],
        "config_path": str(config_path),
        "config_sha256": sha256_file(config_path),
        "config_hash": training["config_hash"],
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": training["checkpoint_sha256"],
        "manifest_path": dataset["manifest_path"],
        "manifest_sha256": dataset["manifest_sha256"],
        "output": str(artifacts),
    }
    for name, ledger in (("started", started), ("completed", completed)):
        ledger_mismatches = {
            key: {"expected": expected, "actual": ledger.get(key)}
            for key, expected in ledger_bindings.items()
            if ledger.get(key) != expected
        }
        if ledger_mismatches:
            raise ValueError(
                f"frozen {name} ledger binding mismatch: {ledger_mismatches}"
            )
    if (
        started.get("status") != "STARTED"
        or started.get("test_payload_decoding_started") is not False
    ):
        raise ValueError("frozen started ledger has an invalid state")
    if (
        completed.get("status") != "COMPLETED"
        or completed.get("test_payload_decoding_started") is not True
        or completed.get("evaluation_status_path") != str(status_path)
        or completed.get("evaluation_status_sha256") != sha256_file(status_path)
    ):
        raise ValueError("frozen completed ledger differs from evaluation output")
    return {
        "status": "PASSED",
        "root": str(root),
        "identity": training["identity"],
        "freeze_sha256": authorization["freeze_sha256"],
        "evaluation_status_sha256": sha256_file(status_path),
        "started_ledger_sha256": sha256_file(started_path),
        "completed_ledger_sha256": sha256_file(completed_path),
        **prediction_verification,
        "runner": runner,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify-existing", action="store_true")
    args = parser.parse_args()
    if args.verify_existing:
        result = verify_frozen_evaluation(
            freeze=args.freeze,
            config_path=args.config,
            checkpoint=args.checkpoint,
            root=args.output,
        )
    else:
        result = execute_frozen_evaluation(
            freeze=args.freeze,
            config_path=args.config,
            checkpoint=args.checkpoint,
            output=args.output,
        )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
