"""Freeze and authorize the focused ten-run fastMRI training extension."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.analysis.m4_head_selection import verify_selection
from hypergan_exp.config import config_hash
from hypergan_exp.confirmatory_training_protocol import (
    HYPERJAX_HASH_SCOPE,
)
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.phase1_config import load_phase1_config
from hypergan_exp.reporting import source_tree_hash

SCHEMA = "hypergan-fastmri-pretraining-freeze-v1"
SHARED_ROOT = Path(os.environ.get("HYPERGAN_SHARED_ROOT", "shared")).resolve()
SEEDS = (2001, 2002, 2003, 2004, 2005)
CLUSTERS = ("cluster1a", "cluster1b")
FASTMRI_EXPERIMENT_HASH_SCOPE = (
    "src",
    "configs/experiment/m7_confirmatory",
    "configs/experiment/m7_fastmri_replication",
    "scripts",
    "tests",
    "queues/m7_confirmatory",
    "queues/m7_fastmri_replication",
    "protocols",
    "pyproject.toml",
    "uv.lock",
    "EXPERIMENT_PROTOCOL.md",
)


def _training_policy() -> dict[str, Any]:
    return {
        "training_count": 10,
        "seeds": list(SEEDS),
        "checkpoint_policy": "final_ema_at_100000_updates",
        "physical_gpu_ids": [0],
        "gpu_utilization_policy": (
            "minimum_mean_80_percent_target_90_to_100_percent"
        ),
        "gpu_utilization_acceptance_minimum_mean_percent": 80,
        "gpu_utilization_optimization_target_percent": [90, 100],
        "development_checkpoint_reuse": False,
        "official_validation_payload_accessed": False,
        "challenge_test_payload_accessed": False,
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


def _verify_file(path_value: Any, digest_value: Any, label: str) -> Path:
    path = Path(str(path_value)).resolve()
    if not path.is_file() or sha256_file(path) != digest_value:
        raise ValueError(f"fastMRI freeze input changed or is missing: {label}")
    return path


def _verify_data_bindings(report: dict[str, Any]) -> None:
    prepared = report.get("prepared_data")
    review = report.get("leakage_review")
    if not isinstance(prepared, dict) or not isinstance(review, dict):
        raise ValueError("fastMRI queue report lacks data/review bindings")
    for prefix in ("status", "final_status", "manifest", "normalization"):
        _verify_file(
            prepared.get(f"{prefix}_path"),
            prepared.get(f"{prefix}_sha256"),
            f"prepared_{prefix}",
        )
    _verify_file(review.get("audit_path"), review.get("audit_sha256"), "audit")
    _verify_file(
        review.get("disposition_path"),
        review.get("disposition_sha256"),
        "duplicate_disposition",
    )


def _queue_bindings(
    project: Path, queue_root: Path, report: dict[str, Any], selected_head: str
) -> tuple[tuple[dict[str, Any], ...], dict[str, Any]]:
    required_report = {
        "schema": "hypergan-fastmri-replication-queue-v1",
        "status": "GENERATED_NOT_AUTHORIZED",
        "selected_head": selected_head,
        "seeds": list(SEEDS),
        "run_count": 10,
        "cluster_run_counts": {"cluster1a": 5, "cluster1b": 5},
        "test_payload_accessed": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": report.get(key)}
        for key, expected in required_report.items()
        if report.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid fastMRI queue generation report: {mismatches}")
    models = ("ee", "hh_tan" if selected_head == "tangent" else "hh_hyp")
    if report.get("models") != list(models):
        raise ValueError("fastMRI queue report has the wrong model pair")
    raw_runs = report.get("runs")
    queue_hashes = report.get("queue_sha256")
    if not isinstance(raw_runs, list) or not isinstance(queue_hashes, dict):
        raise ValueError("fastMRI queue report lacks run or queue bindings")
    reported_by_path = {
        str(item.get("path")): item for item in raw_runs if isinstance(item, dict)
    }
    if len(reported_by_path) != 10:
        raise ValueError("fastMRI queue report does not contain ten unique configs")

    bound: list[dict[str, Any]] = []
    queue_bindings: dict[str, Any] = {}
    observed_paths: set[str] = set()
    for cluster in CLUSTERS:
        manifest = (queue_root / f"{cluster}.tsv").resolve()
        if not manifest.is_file() or sha256_file(manifest) != queue_hashes.get(cluster):
            raise ValueError(f"fastMRI queue manifest changed: {cluster}")
        frame = pd.read_csv(manifest, sep="\t", dtype=str)
        if list(frame.columns) != ["order", "config", "config_sha256"]:
            raise ValueError(f"malformed fastMRI queue manifest: {manifest}")
        if len(frame) != 5 or list(frame["order"]) != ["1", "2", "3", "4", "5"]:
            raise ValueError(f"fastMRI queue manifest is not ordered 1..5: {manifest}")
        for row in frame.itertuples(index=False):
            relative = str(row.config)
            config_path = (project / relative).resolve()
            if not config_path.is_relative_to(project):
                raise ValueError("fastMRI config escapes the project root")
            digest = sha256_file(config_path)
            reported = reported_by_path.get(relative)
            if (
                digest != str(row.config_sha256)
                or not isinstance(reported, dict)
                or reported.get("sha256") != digest
                or reported.get("cluster") != cluster
            ):
                raise ValueError(f"fastMRI config/report binding changed: {relative}")
            config = load_phase1_config(config_path)
            if (
                config.protocol.version != "1.0.0"
                or config.protocol.mode != "confirmatory"
                or config.experiment.dataset != "fastmri"
                or config.experiment.model_id not in models
                or config.experiment.seed not in SEEDS
                or config.experiment.precision != "float32"
                or config.experiment.devices != 1
            ):
                raise ValueError(f"invalid fastMRI training config: {config_path}")
            identity = config.experiment.id
            if reported.get("identity") != identity:
                raise ValueError("fastMRI queue identity differs from config")
            observed_paths.add(relative)
            bound.append(
                {
                    "identity": identity,
                    "model_id": config.experiment.model_id,
                    "seed": config.experiment.seed,
                    "cluster": cluster,
                    "config_path": str(config_path),
                    "config_sha256": digest,
                    "config_hash": config_hash(config),
                }
            )
        queue_bindings[cluster] = {
            "path": str(manifest),
            "sha256": sha256_file(manifest),
            "run_count": len(frame),
        }
    if observed_paths != set(reported_by_path):
        raise ValueError("fastMRI queue manifests and generation report differ")
    identities = {(item["model_id"], item["seed"]) for item in bound}
    if identities != {(model, seed) for model in models for seed in SEEDS}:
        raise ValueError("fastMRI queue does not cover the complete model/seed grid")
    return tuple(sorted(bound, key=lambda item: item["identity"])), queue_bindings


def _fairness(project: Path, configs: tuple[dict[str, Any], ...]) -> dict[str, Any]:
    documents = [load_phase1_config(Path(item["config_path"])) for item in configs]
    reference = documents[0]
    frozen_fields = {
        "data": reference.data.model_dump(mode="json"),
        "loss": reference.loss.model_dump(mode="json"),
        "optimizer": reference.optimizer.model_dump(mode="json"),
        "training": reference.training.model_dump(mode="json"),
        "loader": reference.loader.model_dump(mode="json"),
        "runtime": reference.runtime.model_dump(mode="json"),
    }
    for config in documents[1:]:
        actual = {
            "data": config.data.model_dump(mode="json"),
            "loss": config.loss.model_dump(mode="json"),
            "optimizer": config.optimizer.model_dump(mode="json"),
            "training": config.training.model_dump(mode="json"),
            "loader": config.loader.model_dump(mode="json"),
            "runtime": config.runtime.model_dump(mode="json"),
        }
        if actual != frozen_fields:
            raise ValueError(
                "fastMRI model arms do not share the frozen training budget"
            )
    manifest = Path(reference.data.manifest).resolve()
    if not manifest.is_file():
        raise FileNotFoundError("fastMRI training manifest is missing")
    return {
        "status": "PASSED",
        "matched_fields": sorted(frozen_fields),
        "updates_per_run": (
            reference.training.reconstruction_warmup_updates
            + reference.training.adversarial_updates
        ),
        "batch_size": reference.training.batch_size,
        "microbatch_size": reference.training.microbatch_size,
        "data_root": str(Path(reference.data.root).resolve()),
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "project": str(project),
    }


def record_fastmri_training_freeze(
    *,
    project: Path,
    hyperjax_root: Path,
    head_selection: Path,
    queue_root: Path,
    output_root: Path,
    output: Path,
    reviewer_identity: str,
    reviewer_role: str,
    frozen_at_utc: str,
    human_freeze_attested: bool,
) -> dict[str, Any]:
    """Record the human-authorized training freeze before any MRI run exists."""

    if output.exists():
        raise FileExistsError(f"fastMRI training freeze already exists: {output}")
    if not human_freeze_attested:
        raise ValueError("explicit human fastMRI pre-training attestation is required")
    reviewer_identity = reviewer_identity.strip()
    reviewer_role = reviewer_role.strip()
    if len(reviewer_identity) < 3 or len(reviewer_role) < 3:
        raise ValueError("reviewer identity and role must contain at least 3 chars")
    frozen_at_utc = _require_utc(frozen_at_utc)
    project = project.resolve()
    hyperjax_root = hyperjax_root.resolve()
    head_selection = head_selection.resolve()
    queue_root = queue_root.resolve()
    output_root = output_root.resolve()
    if not output_root.is_relative_to(SHARED_ROOT):
        raise ValueError("fastMRI output root must use shared approved storage")
    training_root = output_root / "training"
    if training_root.exists() and any(training_root.iterdir()):
        raise ValueError("fastMRI training output must be absent or empty at freeze")
    selection_document = _load_json(head_selection)
    selected_head = str(selection_document.get("selected_head", ""))
    selection = verify_selection(head_selection, selected_head)
    report_path = queue_root / "generation_report.json"
    report = _load_json(report_path)
    _verify_data_bindings(report)
    configs, queues = _queue_bindings(project, queue_root, report, selected_head)
    fairness = _fairness(project, configs)
    hyperjax_hash = source_tree_hash(hyperjax_root, HYPERJAX_HASH_SCOPE)
    if {
        load_phase1_config(Path(item["config_path"])).software.hyperjax_source_hash
        for item in configs
    } != {hyperjax_hash}:
        raise ValueError("fastMRI configs and HyperJAX source do not match")
    amendments = {}
    for identifier in (
        "0011-focused-fastmri-replication-and-direct-core-launch.md",
        "0012-fastmri-train-only-preprocessing-freeze.md",
        "0013-fastmri-evaluation-and-analysis-freeze.md",
        "0014-gpu-utilization-acceptance-floor.md",
    ):
        path = (project / "protocols/amendments" / identifier).resolve()
        amendments[identifier] = {"path": str(path), "sha256": sha256_file(path)}
    result = {
        "schema": SCHEMA,
        "status": "FROZEN_BEFORE_TRAINING",
        "protocol_version": "1.0.0",
        "scope": "focused_fastmri_replication_training",
        "human_freeze_attested": True,
        "frozen_at_utc": frozen_at_utc,
        "reviewer": {"identity": reviewer_identity, "role": reviewer_role},
        "selected_head": selected_head,
        "configs": list(configs),
        "queues": queues,
        "fairness": fairness,
        "output_root": str(output_root),
        "software": {
            "experiment_root": str(project),
            "experiment_source_tree_sha256": source_tree_hash(
                project, FASTMRI_EXPERIMENT_HASH_SCOPE
            ),
            "experiment_source_hash_scope": list(FASTMRI_EXPERIMENT_HASH_SCOPE),
            "hyperjax_root": str(hyperjax_root),
            "hyperjax_source_tree_sha256": hyperjax_hash,
        },
        "inputs": {
            "head_selection_path": str(head_selection),
            "head_selection_sha256": selection["sha256"],
            "generation_report_path": str(report_path),
            "generation_report_sha256": sha256_file(report_path),
            "amendments": amendments,
        },
        "training_policy": _training_policy(),
    }
    write_json_exclusive(output, result)
    return result


def verify_fastmri_training_freeze(path: Path) -> dict[str, Any]:
    path = path.resolve()
    document = _load_json(path)
    required = {
        "schema": SCHEMA,
        "status": "FROZEN_BEFORE_TRAINING",
        "protocol_version": "1.0.0",
        "scope": "focused_fastmri_replication_training",
        "human_freeze_attested": True,
    }
    if any(document.get(key) != value for key, value in required.items()):
        raise ValueError("invalid fastMRI training freeze")
    inputs = document.get("inputs")
    software = document.get("software")
    if not isinstance(inputs, dict) or not isinstance(software, dict):
        raise ValueError("fastMRI training freeze lacks input/software bindings")
    if document.get("training_policy") != _training_policy():
        raise ValueError("fastMRI training policy changed after freeze")
    head_selection = _verify_file(
        inputs.get("head_selection_path"),
        inputs.get("head_selection_sha256"),
        "head_selection",
    )
    report_path = _verify_file(
        inputs.get("generation_report_path"),
        inputs.get("generation_report_sha256"),
        "generation_report",
    )
    amendments = inputs.get("amendments")
    if not isinstance(amendments, dict) or set(amendments) != {
        "0011-focused-fastmri-replication-and-direct-core-launch.md",
        "0012-fastmri-train-only-preprocessing-freeze.md",
        "0013-fastmri-evaluation-and-analysis-freeze.md",
        "0014-gpu-utilization-acceptance-floor.md",
    }:
        raise ValueError("fastMRI training freeze lacks amendment bindings")
    for name, binding in amendments.items():
        if not isinstance(binding, dict):
            raise ValueError(f"invalid fastMRI amendment binding: {name}")
        _verify_file(binding.get("path"), binding.get("sha256"), name)
    selected_head = str(document.get("selected_head", ""))
    verify_selection(head_selection, selected_head)
    project = Path(str(software.get("experiment_root", ""))).resolve()
    hyperjax = Path(str(software.get("hyperjax_root", ""))).resolve()
    if software.get("experiment_source_hash_scope") != list(
        FASTMRI_EXPERIMENT_HASH_SCOPE
    ):
        raise ValueError("frozen fastMRI experiment source scope changed")
    if source_tree_hash(project, FASTMRI_EXPERIMENT_HASH_SCOPE) != software.get(
        "experiment_source_tree_sha256"
    ):
        raise ValueError("frozen fastMRI experiment source tree changed")
    if source_tree_hash(hyperjax, HYPERJAX_HASH_SCOPE) != software.get(
        "hyperjax_source_tree_sha256"
    ):
        raise ValueError("frozen fastMRI HyperJAX source tree changed")
    report = _load_json(report_path)
    _verify_data_bindings(report)
    configs, queues = _queue_bindings(
        project, report_path.parent, report, selected_head
    )
    fairness = _fairness(project, configs)
    if list(configs) != document.get("configs") or queues != document.get("queues"):
        raise ValueError("fastMRI frozen queue/config bindings no longer reproduce")
    if fairness != document.get("fairness"):
        raise ValueError("fastMRI frozen fairness binding no longer reproduces")
    output_root = Path(str(document.get("output_root", ""))).resolve()
    if not output_root.is_relative_to(SHARED_ROOT):
        raise ValueError("frozen fastMRI output is outside shared storage")
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "selected_head": selected_head,
        "experiment_root": str(project),
        "hyperjax_root": str(hyperjax),
        "output_root": str(output_root),
        "configs": configs,
        "queues": queues,
        "fairness": fairness,
        "prepared_data": report["prepared_data"],
        "leakage_review": report["leakage_review"],
        "test_payload_accessed": False,
    }


def authorize_fastmri_training(*, freeze: Path, config: Path) -> dict[str, Any]:
    verified = verify_fastmri_training_freeze(freeze)
    config = config.resolve()
    digest = sha256_file(config)
    candidates = [
        item
        for item in verified["configs"]
        if item["config_path"] == str(config) and item["config_sha256"] == digest
    ]
    if len(candidates) != 1:
        raise PermissionError("config is not authorized by the fastMRI freeze")
    item = candidates[0]
    training_root = (
        Path(str(verified["output_root"])) / "training" / str(item["identity"])
    ).resolve()
    return {
        "status": "AUTHORIZED",
        "freeze_sha256": verified["sha256"],
        "config": item,
        "training_root": str(training_root),
        "test_payload_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    record = subparsers.add_parser("record")
    record.add_argument("--project", required=True, type=Path)
    record.add_argument("--hyperjax-root", required=True, type=Path)
    record.add_argument("--head-selection", required=True, type=Path)
    record.add_argument("--queue-root", required=True, type=Path)
    record.add_argument("--output-root", required=True, type=Path)
    record.add_argument("--output", required=True, type=Path)
    record.add_argument("--reviewer-identity", required=True)
    record.add_argument("--reviewer-role", required=True)
    record.add_argument("--frozen-at-utc", required=True)
    record.add_argument("--attest-human-pretraining-freeze", action="store_true")
    verify = subparsers.add_parser("verify")
    verify.add_argument("--freeze", required=True, type=Path)
    authorize = subparsers.add_parser("authorize")
    authorize.add_argument("--freeze", required=True, type=Path)
    authorize.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "record":
        result = record_fastmri_training_freeze(
            project=args.project,
            hyperjax_root=args.hyperjax_root,
            head_selection=args.head_selection,
            queue_root=args.queue_root,
            output_root=args.output_root,
            output=args.output,
            reviewer_identity=args.reviewer_identity,
            reviewer_role=args.reviewer_role,
            frozen_at_utc=args.frozen_at_utc,
            human_freeze_attested=args.attest_human_pretraining_freeze,
        )
    elif args.command == "verify":
        result = verify_fastmri_training_freeze(args.freeze)
    else:
        result = authorize_fastmri_training(freeze=args.freeze, config=args.config)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
