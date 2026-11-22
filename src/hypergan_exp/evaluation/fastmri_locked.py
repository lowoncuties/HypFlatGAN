"""Execute and verify one-shot frozen fastMRI official-validation evaluation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.config import config_hash
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.evaluation.corruptions import fastmri_rician_cases
from hypergan_exp.evaluation.frozen import (
    _load_runner_status,
    _manifest_stratum_bindings,
    _manifest_unit_bindings,
    _verify_prediction_artifacts,
)
from hypergan_exp.evaluation.phase1 import TilingSpec, _execute_evaluation
from hypergan_exp.fastmri_final_protocol import (
    authorize_fastmri_test_evaluation as authorize_legacy_fastmri_test_evaluation,
)
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.phase1_config import load_phase1_config
from hypergan_exp.tracking import utc_now


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _authorize_fastmri_test_evaluation(
    *, freeze: Path, config: Path, checkpoint: Path
) -> dict[str, Any]:
    document = _load_json(freeze)
    if (
        document.get("schema")
        == "hypergan-post-m4-generator-final-evaluation-freeze-v1"
    ):
        from hypergan_exp.post_m4_final_protocol import authorize_test_evaluation

        return authorize_test_evaluation(
            freeze=freeze, config=config, checkpoint=checkpoint
        )
    return authorize_legacy_fastmri_test_evaluation(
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
        "schema": "hypergan-fastmri-locked-evaluation-context-v1",
        "path": str(freeze),
        "sha256": authorization["freeze_sha256"],
        "attempt_id": attempt_id,
        "training_identity": training["identity"],
        "preparation_status_sha256": dataset["preparation_status_sha256"],
        "dataset_manifest_sha256": dataset["manifest_sha256"],
    }


def execute_fastmri_locked_evaluation(
    *, freeze: Path, config_path: Path, checkpoint: Path, output: Path
) -> dict[str, Any]:
    """Authorize exact bytes, ledger the attempt, then decode locked test data."""

    freeze = freeze.resolve()
    config_path = config_path.resolve()
    checkpoint = checkpoint.resolve()
    output = output.resolve()
    config = load_phase1_config(config_path)
    authorization = _authorize_fastmri_test_evaluation(
        freeze=freeze, config=config_path, checkpoint=checkpoint
    )
    expected_wrapper = Path(str(authorization["output"])).resolve()
    if output != expected_wrapper / "artifacts":
        raise ValueError("fastMRI evaluation output differs from frozen authorization")
    training = authorization["training"]
    dataset = authorization["dataset"]
    evaluation = authorization["evaluation"]
    ledger_root = Path(str(authorization["invocation_ledger_root"])).resolve()
    ledger_root.mkdir(parents=True, exist_ok=True)
    prefix = f"fastmri_evaluation.{config.experiment.id}."
    if tuple(ledger_root.glob(f"{prefix}*.json")):
        raise PermissionError("fastMRI locked evaluation already has an attempt")
    attempt_id = f"{config.experiment.id}.{authorization['freeze_sha256'][:12]}"
    started_path = ledger_root / f"{prefix}{attempt_id}.started.json"
    completed_path = ledger_root / f"{prefix}{attempt_id}.completed.json"
    failed_path = ledger_root / f"{prefix}{attempt_id}.failed.json"
    started = {
        "schema": "hypergan-fastmri-locked-evaluation-invocation-v1",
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
    return {"status": "COMPLETED", "attempt": completed, "evaluation": result}


def verify_fastmri_locked_evaluation(
    *, freeze: Path, config_path: Path, checkpoint: Path, root: Path
) -> dict[str, Any]:
    """Rehash one terminal runner, volume grouping, metrics, and predictions."""

    freeze = freeze.resolve()
    config_path = config_path.resolve()
    checkpoint = checkpoint.resolve()
    root = root.resolve()
    authorization = _authorize_fastmri_test_evaluation(
        freeze=freeze, config=config_path, checkpoint=checkpoint
    )
    if root != Path(str(authorization["output"])).resolve():
        raise ValueError("fastMRI evaluation root differs from frozen authorization")
    runner = _load_runner_status(root / "status.tsv")
    artifacts = root / "artifacts"
    status_path = artifacts / "evaluation_status.json"
    settings_path = artifacts / "evaluation_settings.json"
    status = _load_json(status_path)
    settings = _load_json(settings_path)
    training = authorization["training"]
    dataset = authorization["dataset"]
    evaluation = authorization["evaluation"]
    corruption_cases = fastmri_rician_cases()
    attempt_id = f"{training['identity']}.{authorization['freeze_sha256'][:12]}"
    required_status = {
        "status": "COMPLETED",
        "split": "test",
        "dataset": "fastmri",
        "model_id": training["model_id"],
        "seed": training["seed"],
        "checkpoint_step": 100000,
        "all_finite": True,
    }
    required_settings = {
        "schema": "hypergan-frozen-test-evaluation-v1",
        "split": "test",
        "dataset": "fastmri",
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
    mismatches = {
        key: {"expected": expected, "actual": status.get(key)}
        for key, expected in required_status.items()
        if status.get(key) != expected
    }
    mismatches.update(
        {
            f"settings.{key}": {"expected": expected, "actual": settings.get(key)}
            for key, expected in required_settings.items()
            if settings.get(key) != expected
        }
    )
    if mismatches:
        raise ValueError(f"invalid fastMRI locked evaluation: {mismatches}")
    context = settings.get("frozen_protocol")
    required_context = _frozen_context(
        authorization=authorization,
        freeze=freeze,
        attempt_id=attempt_id,
        training=training,
        dataset=dataset,
    )
    if context != required_context:
        raise ValueError("fastMRI evaluation lacks its frozen context")
    declared = status.get("artifacts")
    required_artifacts = {
        "test_metrics.parquet",
        "test_summary.parquet",
        "prediction_manifest.parquet",
        "evaluation_settings.json",
        "data_integrity.json",
    }
    if not isinstance(declared, dict) or set(declared) != required_artifacts:
        raise ValueError("fastMRI evaluation has an unexpected artifact set")
    for name in required_artifacts:
        path = artifacts / name
        if not path.is_file() or sha256_file(path) != declared[name]:
            raise ValueError(f"fastMRI evaluation artifact changed: {path}")
    manifest = pd.read_parquet(dataset["manifest_path"])
    metrics_path = artifacts / "test_metrics.parquet"
    metrics = pd.read_parquet(metrics_path)
    expected_groups = (
        manifest.set_index("source_unit_id")["group_id"].astype(str).sort_index()
    )
    observed = metrics.loc[
        :, ["source_unit_id", "independent_unit_id"]
    ].drop_duplicates()
    if observed["source_unit_id"].duplicated().any():
        raise ValueError("fastMRI metrics map one slice to multiple inference units")
    observed_groups = (
        observed.set_index("source_unit_id")["independent_unit_id"]
        .astype(str)
        .sort_index()
    )
    if not observed_groups.equals(expected_groups):
        raise ValueError("fastMRI metrics do not preserve volume-level inference units")
    volume_count = int(expected_groups.nunique())
    if int(status.get("independent_unit_count", -1)) != volume_count:
        raise ValueError("fastMRI status has the wrong independent-volume count")
    predictions = _verify_prediction_artifacts(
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
    prefix = f"fastmri_evaluation.{training['identity']}."
    started_path = ledger_root / f"{prefix}{attempt_id}.started.json"
    completed_path = ledger_root / f"{prefix}{attempt_id}.completed.json"
    if set(ledger_root.glob(f"{prefix}*.json")) != {started_path, completed_path}:
        raise ValueError("fastMRI one-shot invocation ledger is not terminal-clean")
    started = _load_json(started_path)
    completed = _load_json(completed_path)
    ledger_bindings = {
        "schema": "hypergan-fastmri-locked-evaluation-invocation-v1",
        "attempt_id": attempt_id,
        "experiment_id": training["identity"],
        "dataset": "fastmri",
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
                f"fastMRI {name} ledger binding mismatch: {ledger_mismatches}"
            )
    if (
        started.get("status") != "STARTED"
        or started.get("test_payload_decoding_started") is not False
    ):
        raise ValueError("fastMRI started invocation ledger has an invalid state")
    if (
        completed.get("status") != "COMPLETED"
        or completed.get("test_payload_decoding_started") is not True
        or completed.get("evaluation_status_path") != str(status_path)
        or completed.get("evaluation_status_sha256") != sha256_file(status_path)
    ):
        raise ValueError("fastMRI completed invocation ledger changed")
    return {
        "status": "PASSED",
        "root": str(root),
        "identity": training["identity"],
        "runner": runner,
        "evaluation_status_sha256": sha256_file(status_path),
        "evaluation_settings_sha256": sha256_file(settings_path),
        "metrics_sha256": sha256_file(metrics_path),
        "started_ledger_sha256": sha256_file(started_path),
        "completed_ledger_sha256": sha256_file(completed_path),
        "independent_volume_count": volume_count,
        **predictions,
        "test_payload_accessed": True,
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
        result = verify_fastmri_locked_evaluation(
            freeze=args.freeze,
            config_path=args.config,
            checkpoint=args.checkpoint,
            root=args.output,
        )
    else:
        result = execute_fastmri_locked_evaluation(
            freeze=args.freeze,
            config_path=args.config,
            checkpoint=args.checkpoint,
            output=args.output,
        )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
