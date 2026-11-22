"""Validate immutable Milestone-4 queue inputs and completed job outputs."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.config import config_hash
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.phase1_config import (
    Phase1Config,
    discriminator_receptive_field_pixels,
    load_phase1_config,
)

MANIFEST_HEADER = ("order", "config", "config_sha256")
_CONFIRMATORY_DATASETS = ("div2k", "jsrt_bone", "lodopab_ct_exploratory")
_CONFIRMATORY_SEEDS = (1001, 1002, 1003)
_M4_STAGE_SPECS = {
    "head_selection": (("div2k",), ("ee", "eh_tan", "eh_hyp")),
    "selected_tangent": (
        _CONFIRMATORY_DATASETS,
        ("ee", "he", "eh_tan", "hh_tan"),
    ),
    "selected_hyperplane": (
        _CONFIRMATORY_DATASETS,
        ("ee", "he", "eh_hyp", "hh_hyp"),
    ),
}
_M4_PILOT_TASKS = {
    "selected_tangent_pilot": (
        ("div2k", "hh_tan", 1001),
        ("jsrt_bone", "eh_tan", 1001),
        ("jsrt_bone", "hh_tan", 1001),
        ("lodopab_ct_exploratory", "ee", 1001),
        ("lodopab_ct_exploratory", "he", 1001),
        ("lodopab_ct_exploratory", "eh_tan", 1001),
        ("lodopab_ct_exploratory", "hh_tan", 1001),
    ),
    "selected_hyperplane_pilot": (
        ("div2k", "hh_hyp", 1001),
        ("jsrt_bone", "eh_hyp", 1001),
        ("jsrt_bone", "hh_hyp", 1001),
        ("lodopab_ct_exploratory", "ee", 1001),
        ("lodopab_ct_exploratory", "he", 1001),
        ("lodopab_ct_exploratory", "eh_hyp", 1001),
        ("lodopab_ct_exploratory", "hh_hyp", 1001),
    ),
}
M4_QUEUE_STAGES = tuple((*_M4_STAGE_SPECS, *_M4_PILOT_TASKS))
_M4_FAILURE_CONTINUATION_TASKS = {
    "cluster1a": (
        ("div2k", "ee", 1003),
        ("div2k", "eh_hyp", 1001),
        ("div2k", "eh_hyp", 1003),
    ),
    "cluster1b": (("div2k", "eh_hyp", 1002),),
}
_M4_SN1_STABILIZATION_TASKS = {
    "cluster1a": (
        ("div2k", "ee", 1001),
        ("div2k", "eh_hyp", 1002),
        ("div2k", "ee", 1003),
    ),
    "cluster1b": (
        ("div2k", "eh_hyp", 1001),
        ("div2k", "ee", 1002),
        ("div2k", "eh_hyp", 1003),
    ),
}


@dataclass(frozen=True)
class QueueEntry:
    order: int
    config: Path
    config_sha256: str
    identity: str
    dataset: str
    model_id: str
    seed: int
    total_updates: int


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _runner_status(
    root: Path, *, allow_observed_utilization: bool = False
) -> dict[str, str]:
    path = root / "status.tsv"
    if not path.is_file():
        raise FileNotFoundError(f"runner status is missing: {path}")
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("\t")
        if not separator or not key or key in rows:
            raise ValueError(f"malformed runner status: {path}")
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
        raise ValueError(f"runner gate failed for {root}: {mismatches}")
    utilization = (rows.get("utilization_policy"), rows.get("utilization_status"))
    accepted_utilization = {("enforce", "PASSED")}
    if allow_observed_utilization:
        accepted_utilization.add(("observe", "OBSERVED_NOT_ENFORCED"))
    if utilization not in accepted_utilization:
        raise ValueError(
            f"runner utilization policy failed for {root}: {utilization}"
        )
    return rows


def _entry(config_path: Path, *, order: int, digest: str) -> QueueEntry:
    config_path = config_path.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"queue configuration is missing: {config_path}")
    actual = sha256_file(config_path)
    if actual != digest:
        raise ValueError(
            f"queue configuration hash mismatch: {config_path}: {actual} != {digest}"
        )
    config = load_phase1_config(config_path)
    return QueueEntry(
        order=order,
        config=config_path,
        config_sha256=digest,
        identity=config.experiment.id,
        dataset=config.experiment.dataset,
        model_id=config.experiment.model_id,
        seed=config.experiment.seed,
        total_updates=(
            config.training.reconstruction_warmup_updates
            + config.training.adversarial_updates
        ),
    )


def load_queue_manifest(path: Path, project: Path) -> tuple[QueueEntry, ...]:
    path = path.resolve()
    project = project.resolve()
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or tuple(lines[0].split("\t")) != MANIFEST_HEADER:
        raise ValueError(f"unexpected queue manifest header: {path}")
    entries: list[QueueEntry] = []
    for line_number, line in enumerate(lines[1:], start=2):
        fields = line.split("\t")
        if len(fields) != len(MANIFEST_HEADER):
            raise ValueError(f"malformed queue manifest row {line_number}: {path}")
        raw_order, raw_config, digest = fields
        try:
            order = int(raw_order)
        except ValueError as error:
            raise ValueError(f"invalid queue order at row {line_number}") from error
        relative = Path(raw_config)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"queue config must be project-relative: {raw_config}")
        if len(digest) != 64 or any(
            character not in "0123456789abcdef" for character in digest
        ):
            raise ValueError(f"invalid SHA-256 at queue row {line_number}")
        entries.append(_entry(project / relative, order=order, digest=digest))
    if not entries:
        raise ValueError("queue manifest must contain at least one run")
    if tuple(entry.order for entry in entries) != tuple(range(1, len(entries) + 1)):
        raise ValueError("queue order must be consecutive and start at one")
    identities = [entry.identity for entry in entries]
    if len(set(identities)) != len(identities):
        raise ValueError("queue manifest repeats an experiment identity")
    return tuple(entries)


def verify_confirmatory_manifest_pair(
    project: Path, selected_head: str
) -> dict[str, Any]:
    """Independently verify one deterministic two-host 36-run final queue pair."""

    if selected_head not in {"tangent", "hyperplane"}:
        raise ValueError("selected confirmatory head must be tangent or hyperplane")
    project = project.resolve()
    queue_root = project / "queues/m7_confirmatory"
    paths = {
        "cluster1a": queue_root / f"selected_{selected_head}_cluster1a.tsv",
        "cluster1b": queue_root / f"selected_{selected_head}_cluster1b.tsv",
    }
    entries = {
        cluster: load_queue_manifest(path, project) for cluster, path in paths.items()
    }
    if {cluster: len(values) for cluster, values in entries.items()} != {
        "cluster1a": 18,
        "cluster1b": 18,
    }:
        raise ValueError("confirmatory queue pair must allocate 18 runs per cluster")
    suffix = "tan" if selected_head == "tangent" else "hyp"
    models = ("ee", "he", f"eh_{suffix}", f"hh_{suffix}")
    expected = {
        (dataset, model, seed)
        for dataset in _CONFIRMATORY_DATASETS
        for model in models
        for seed in _CONFIRMATORY_SEEDS
    }
    observed: dict[str, set[tuple[str, str, int]]] = {}
    for cluster, values in entries.items():
        observed[cluster] = {
            (entry.dataset, entry.model_id, entry.seed) for entry in values
        }
        for entry in values:
            config = load_phase1_config(entry.config)
            if config.protocol.mode != "confirmatory" or entry.total_updates != 100_000:
                raise ValueError(
                    f"non-confirmatory config in final queue: {entry.config}"
                )
            expected_cluster_index = (
                _CONFIRMATORY_DATASETS.index(entry.dataset)
                + models.index(entry.model_id)
                + _CONFIRMATORY_SEEDS.index(entry.seed)
            ) % 2
            expected_cluster = (
                "cluster1a" if expected_cluster_index == 0 else "cluster1b"
            )
            if cluster != expected_cluster:
                raise ValueError(
                    "confirmatory queue assignment differs from the deterministic "
                    f"two-cluster rule: {entry.identity}"
                )
    if observed["cluster1a"] & observed["cluster1b"]:
        raise ValueError("confirmatory cluster manifests overlap")
    if observed["cluster1a"] | observed["cluster1b"] != expected:
        raise ValueError(
            "confirmatory queue pair is not the exact selected 36-run matrix"
        )
    return {
        "status": "PASSED",
        "selected_head": selected_head,
        "entry_count": 36,
        "cluster_entry_counts": {cluster: 18 for cluster in paths},
        "manifests": {
            cluster: {"path": str(path), "sha256": sha256_file(path)}
            for cluster, path in paths.items()
        },
    }


def verify_m4_manifest_pair(project: Path, stage: str) -> dict[str, Any]:
    """Verify an exact deterministic two-host Milestone-4 queue pair."""

    if stage not in M4_QUEUE_STAGES:
        raise ValueError(f"unknown Milestone-4 queue stage: {stage}")
    project = project.resolve()
    queue_root = project / "queues/m4_development"
    paths = {
        cluster: queue_root / f"{stage}_{cluster}.tsv"
        for cluster in ("cluster1a", "cluster1b")
    }
    entries = {
        cluster: load_queue_manifest(path, project) for cluster, path in paths.items()
    }
    expected: dict[str, set[tuple[str, str, int]]] = {
        "cluster1a": set(),
        "cluster1b": set(),
    }
    if stage in _M4_STAGE_SPECS:
        datasets, models = _M4_STAGE_SPECS[stage]
        for dataset in datasets:
            for model in models:
                for seed in _CONFIRMATORY_SEEDS:
                    cluster_index = (
                        datasets.index(dataset)
                        + models.index(model)
                        + _CONFIRMATORY_SEEDS.index(seed)
                    ) % 2
                    cluster = "cluster1a" if cluster_index == 0 else "cluster1b"
                    expected[cluster].add((dataset, model, seed))
    else:
        for index, identity in enumerate(_M4_PILOT_TASKS[stage]):
            cluster = "cluster1a" if index % 2 == 0 else "cluster1b"
            expected[cluster].add(identity)
    observed: dict[str, set[tuple[str, str, int]]] = {}
    for cluster, values in entries.items():
        observed[cluster] = {
            (entry.dataset, entry.model_id, entry.seed) for entry in values
        }
        for entry in values:
            config = load_phase1_config(entry.config)
            if (
                config.protocol.mode != "ablation-development"
                or entry.total_updates != 100_000
            ):
                raise ValueError(f"invalid config in Milestone-4 queue: {entry.config}")
        if observed[cluster] != expected[cluster]:
            raise ValueError(
                "Milestone-4 queue assignment differs from its deterministic "
                f"stage contract: {stage}/{cluster}"
            )
    if observed["cluster1a"] & observed["cluster1b"]:
        raise ValueError("Milestone-4 cluster manifests overlap")
    expected_union = expected["cluster1a"] | expected["cluster1b"]
    if observed["cluster1a"] | observed["cluster1b"] != expected_union:
        raise ValueError(f"Milestone-4 queue pair is incomplete: {stage}")
    return {
        "status": "PASSED",
        "stage": stage,
        "entry_count": len(expected_union),
        "cluster_entry_counts": {cluster: len(expected[cluster]) for cluster in paths},
        "manifests": {
            cluster: {"path": str(path), "sha256": sha256_file(path)}
            for cluster, path in paths.items()
        },
    }


def verify_m4_failure_continuation_manifest(
    project: Path, cluster_slot: str
) -> dict[str, Any]:
    """Verify the exact amendment-0015 cluster continuation manifest."""

    if cluster_slot not in _M4_FAILURE_CONTINUATION_TASKS:
        raise ValueError("cluster_slot must be cluster1a or cluster1b")
    project = project.resolve()
    amendment = (
        project
        / "protocols/amendments/0015-m4-numerical-failure-continuation.md"
    )
    if not amendment.is_file():
        raise FileNotFoundError("M4 failure-continuation amendment is missing")
    manifest = (
        project
        / "queues/m4_failure_continuation"
        / f"head_selection_{cluster_slot}.tsv"
    )
    entries = load_queue_manifest(manifest, project)
    observed = tuple(
        (entry.dataset, entry.model_id, entry.seed) for entry in entries
    )
    expected = _M4_FAILURE_CONTINUATION_TASKS[cluster_slot]
    if observed != expected:
        raise ValueError(
            "M4 failure-continuation manifest differs from amendment 0015: "
            f"expected={expected}, actual={observed}"
        )
    for entry in entries:
        config = load_phase1_config(entry.config)
        if (
            config.protocol.mode != "ablation-development"
            or entry.total_updates != 100_000
        ):
            raise ValueError("invalid config in M4 failure-continuation manifest")
    return {
        "status": "PASSED",
        "cluster_slot": cluster_slot,
        "entry_count": len(entries),
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "amendment": str(amendment),
        "amendment_sha256": sha256_file(amendment),
        "identities": [entry.identity for entry in entries],
        "test_data_accessed": False,
    }


def verify_m4_sn1_stabilization_pair(project: Path) -> dict[str, Any]:
    """Verify the exact prospective amendment-0016 stabilization queues."""

    project = project.resolve()
    amendment = (
        project
        / "protocols/amendments"
        / "0016-m4-spectral-normalization-stabilization.md"
    )
    if not amendment.is_file():
        raise FileNotFoundError("M4 SN1 stabilization amendment is missing")
    manifests = {
        cluster: (
            project
            / "queues/m4_stabilization_sn1"
            / f"sn1_{cluster}.tsv"
        )
        for cluster in _M4_SN1_STABILIZATION_TASKS
    }
    entries = {
        cluster: load_queue_manifest(manifest, project)
        for cluster, manifest in manifests.items()
    }
    observed: dict[str, tuple[tuple[str, str, int], ...]] = {}
    hyperjax_hashes: set[str] = set()
    for cluster, values in entries.items():
        observed[cluster] = tuple(
            (entry.dataset, entry.model_id, entry.seed) for entry in values
        )
        if observed[cluster] != _M4_SN1_STABILIZATION_TASKS[cluster]:
            raise ValueError(
                "M4 SN1 stabilization assignment differs from amendment 0016: "
                f"{cluster}: expected={_M4_SN1_STABILIZATION_TASKS[cluster]}, "
                f"actual={observed[cluster]}"
            )
        for entry in values:
            config = load_phase1_config(entry.config)
            discriminator = config.model.discriminator
            if (
                config.protocol.mode != "ablation-development"
                or entry.total_updates != 100_000
                or discriminator.spectral_norm_target != 1.0
                or discriminator.spectral_norm_power_iterations != 16
                or discriminator.r1_gamma != 0.0
            ):
                raise ValueError(
                    f"invalid amendment-0016 stabilization config: {entry.config}"
                )
            hyperjax_hashes.add(config.software.hyperjax_source_hash)
    identities = {
        entry.identity for values in entries.values() for entry in values
    }
    if len(identities) != 6:
        raise ValueError("M4 SN1 stabilization queues must contain six identities")
    if len(hyperjax_hashes) != 1:
        raise ValueError("M4 SN1 configs do not share one HyperJAX source hash")
    return {
        "status": "PASSED",
        "entry_count": len(identities),
        "cluster_entry_counts": {
            cluster: len(values) for cluster, values in entries.items()
        },
        "manifests": {
            cluster: {"path": str(path), "sha256": sha256_file(path)}
            for cluster, path in manifests.items()
        },
        "amendment": str(amendment),
        "amendment_sha256": sha256_file(amendment),
        "hyperjax_source_hash": next(iter(hyperjax_hashes)),
        "test_data_accessed": False,
    }


def config_record(config_path: Path) -> dict[str, Any]:
    config_path = config_path.resolve()
    config = load_phase1_config(config_path)
    total_updates = (
        config.training.reconstruction_warmup_updates
        + config.training.adversarial_updates
    )
    return {
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "config_hash": config_hash(config),
        "identity": config.experiment.id,
        "dataset": config.experiment.dataset,
        "model_id": config.experiment.model_id,
        "seed": config.experiment.seed,
        "total_updates": total_updates,
        "required_device_substring": config.runtime.required_device_substring,
        "checkpoint_relative_path": (
            f"artifacts/checkpoints/step_{total_updates:07d}/generator_ema.npz"
        ),
    }


def verify_training(config: Phase1Config, root: Path) -> dict[str, Any]:
    root = root.resolve()
    runner = _runner_status(root)
    artifacts = root / "artifacts"
    status_path = artifacts / "run_status.json"
    resolved_config = artifacts / "resolved_config.yaml"
    if not status_path.is_file() or not resolved_config.is_file():
        raise FileNotFoundError(f"training artifacts are incomplete below {root}")
    status = _load_json(status_path)
    total_updates = (
        config.training.reconstruction_warmup_updates
        + config.training.adversarial_updates
    )
    required = {
        "status": "COMPLETED",
        "config_hash": config_hash(config),
        "dataset": config.experiment.dataset,
        "model_id": config.experiment.model_id,
        "seed": config.experiment.seed,
        "updates": total_updates,
        "backend": "gpu",
        "trainable_curvature_parameter_count": 0,
        "discriminator_receptive_field_pixels": (
            discriminator_receptive_field_pixels(config)
        ),
    }
    mismatches = {
        key: {"expected": expected, "actual": status.get(key)}
        for key, expected in required.items()
        if status.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"training identity/status mismatch: {mismatches}")
    resolved = load_phase1_config(resolved_config)
    if config_hash(resolved) != config_hash(config):
        raise ValueError("resolved training config differs from queued config")
    checkpoint_root = artifacts / "checkpoints" / f"step_{total_updates:07d}"
    checkpoint = checkpoint_root / "generator_ema.npz"
    declared_hashes = status.get("checkpoint_hashes")
    if not isinstance(declared_hashes, dict):
        raise ValueError("training status lacks checkpoint hashes")
    expected_checkpoints = {
        "generator_sha256": checkpoint_root / "generator.npz",
        "discriminator_sha256": checkpoint_root / "discriminator.npz",
        "generator_ema_sha256": checkpoint,
    }
    for key, checkpoint_path in expected_checkpoints.items():
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"final checkpoint is missing: {checkpoint_path}")
        if declared_hashes.get(key) != sha256_file(checkpoint_path):
            raise ValueError(f"final checkpoint hash differs from run status: {key}")
    checkpoint_digest = sha256_file(checkpoint)
    return {
        "status": "PASSED",
        "root": str(root),
        "identity": config.experiment.id,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_digest,
        "runner": runner,
    }


def verify_registry_ingestion(
    config: Phase1Config, root: Path, registry: Path
) -> dict[str, Any]:
    """Verify that one completed M4/M7 training has one exact registry row."""

    training = verify_training(config, root)
    root = root.resolve()
    registry = registry.resolve()
    ingestion_path = root / "registry_ingestion.json"
    if not ingestion_path.is_file():
        raise FileNotFoundError(
            f"terminal registry-ingestion evidence is missing: {ingestion_path}"
        )
    if not registry.is_file():
        raise FileNotFoundError(f"terminal registry is missing: {registry}")
    ingestion = _load_json(ingestion_path)
    expected_run_id = f"{config.experiment.id}-{config_hash(config)[:12]}"
    required_ingestion = {
        "schema": "hypergan-phase1-terminal-registry-ingestion-v1",
        "status": "PASSED",
        "run_id": expected_run_id,
        "terminal_status": "COMPLETED",
        "run_root": str(root),
        "registry": str(registry),
        "test_data_accessed": False,
    }
    ingestion_mismatches = {
        key: {"expected": expected, "actual": ingestion.get(key)}
        for key, expected in required_ingestion.items()
        if ingestion.get(key) != expected
    }
    if ingestion.get("action") not in {"APPENDED", "ALREADY_PRESENT_IDENTICAL"}:
        ingestion_mismatches["action"] = {
            "expected": ["APPENDED", "ALREADY_PRESENT_IDENTICAL"],
            "actual": ingestion.get("action"),
        }
    if ingestion_mismatches:
        raise ValueError(
            f"invalid terminal registry-ingestion evidence: {ingestion_mismatches}"
        )

    frame = pd.read_parquet(registry)
    required_columns = {
        "run_id",
        "dataset",
        "model_id",
        "seed",
        "status",
        "config_hash",
        "checkpoint_hash",
    }
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"terminal registry lacks columns: {missing_columns}")
    matches = frame[frame["run_id"].astype(str) == expected_run_id]
    if len(matches) != 1:
        raise ValueError(
            f"terminal registry run ID must have exactly one row: "
            f"{expected_run_id}: {len(matches)}"
        )
    row = matches.iloc[0]
    expected_row = {
        "dataset": config.experiment.dataset,
        "model_id": config.experiment.model_id,
        "seed": config.experiment.seed,
        "status": "COMPLETED",
        "config_hash": config_hash(config),
        "checkpoint_hash": training["checkpoint_sha256"],
    }
    row_mismatches = {
        key: {"expected": expected, "actual": row[key]}
        for key, expected in expected_row.items()
        if row[key] != expected
    }
    if row_mismatches:
        raise ValueError(f"terminal registry row mismatch: {row_mismatches}")
    return {
        "status": "PASSED",
        "run_id": expected_run_id,
        "root": str(root),
        "registry": str(registry),
        "checkpoint_sha256": training["checkpoint_sha256"],
        "test_data_accessed": False,
    }


def verify_evaluation(
    config: Phase1Config, training_root: Path, evaluation_root: Path
) -> dict[str, Any]:
    training = verify_training(config, training_root)
    evaluation_root = evaluation_root.resolve()
    runner = _runner_status(evaluation_root, allow_observed_utilization=True)
    artifacts = evaluation_root / "artifacts"
    status_path = artifacts / "evaluation_status.json"
    settings_path = artifacts / "evaluation_settings.json"
    if not status_path.is_file() or not settings_path.is_file():
        raise FileNotFoundError(
            f"evaluation artifacts are incomplete below {evaluation_root}"
        )
    status = _load_json(status_path)
    settings = _load_json(settings_path)
    required_status = {
        "status": "COMPLETED",
        "split": "validation",
        "dataset": config.experiment.dataset,
        "model_id": config.experiment.model_id,
        "seed": config.experiment.seed,
        "checkpoint_step": (
            config.training.reconstruction_warmup_updates
            + config.training.adversarial_updates
        ),
        "all_finite": True,
    }
    status_mismatches = {
        key: {"expected": expected, "actual": status.get(key)}
        for key, expected in required_status.items()
        if status.get(key) != expected
    }
    required_settings = {
        "split": "validation",
        "config_hash": config_hash(config),
        "corruption_profile": "paper",
        "stochastic_replicates": 5,
        "checkpoint_sha256": training["checkpoint_sha256"],
    }
    settings_mismatches = {
        key: {"expected": expected, "actual": settings.get(key)}
        for key, expected in required_settings.items()
        if settings.get(key) != expected
    }
    if status_mismatches or settings_mismatches:
        raise ValueError(
            "evaluation identity/status mismatch: "
            f"status={status_mismatches}, settings={settings_mismatches}"
        )
    declared_artifacts = status.get("artifacts")
    if not isinstance(declared_artifacts, dict) or not declared_artifacts:
        raise ValueError("evaluation status lacks artifact hashes")
    for name, expected_digest in declared_artifacts.items():
        artifact = artifacts / str(name)
        if not artifact.is_file() or sha256_file(artifact) != expected_digest:
            raise ValueError(f"evaluation artifact changed or is missing: {artifact}")
    return {
        "status": "PASSED",
        "root": str(evaluation_root),
        "identity": config.experiment.id,
        "case_count": status.get("case_count"),
        "runner": runner,
    }


def _print(value: Any) -> None:
    print(json.dumps(value, allow_nan=False, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    manifest_parser = subparsers.add_parser("verify-manifest")
    manifest_parser.add_argument("--manifest", required=True, type=Path)
    manifest_parser.add_argument("--project", required=True, type=Path)
    pair_parser = subparsers.add_parser("verify-confirmatory-pair")
    pair_parser.add_argument("--project", required=True, type=Path)
    pair_parser.add_argument(
        "--selected-head", required=True, choices=("tangent", "hyperplane")
    )
    m4_pair_parser = subparsers.add_parser("verify-m4-pair")
    m4_pair_parser.add_argument("--project", required=True, type=Path)
    m4_pair_parser.add_argument("--stage", required=True, choices=M4_QUEUE_STAGES)
    continuation_parser = subparsers.add_parser("verify-m4-failure-continuation")
    continuation_parser.add_argument("--project", required=True, type=Path)
    continuation_parser.add_argument(
        "--cluster-slot", required=True, choices=("cluster1a", "cluster1b")
    )
    sn1_parser = subparsers.add_parser("verify-m4-sn1-stabilization-pair")
    sn1_parser.add_argument("--project", required=True, type=Path)
    config_parser = subparsers.add_parser("config-record")
    config_parser.add_argument("--config", required=True, type=Path)
    training_parser = subparsers.add_parser("verify-training")
    training_parser.add_argument("--config", required=True, type=Path)
    training_parser.add_argument("--root", required=True, type=Path)
    registry_parser = subparsers.add_parser("verify-registry-ingestion")
    registry_parser.add_argument("--config", required=True, type=Path)
    registry_parser.add_argument("--root", required=True, type=Path)
    registry_parser.add_argument("--registry", required=True, type=Path)
    evaluation_parser = subparsers.add_parser("verify-evaluation")
    evaluation_parser.add_argument("--config", required=True, type=Path)
    evaluation_parser.add_argument("--training-root", required=True, type=Path)
    evaluation_parser.add_argument("--evaluation-root", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "verify-manifest":
        entries = load_queue_manifest(args.manifest, args.project)
        _print(
            {
                "status": "PASSED",
                "manifest": str(args.manifest.resolve()),
                "manifest_sha256": sha256_file(args.manifest),
                "entry_count": len(entries),
                "identities": [entry.identity for entry in entries],
            }
        )
    elif args.command == "verify-confirmatory-pair":
        _print(verify_confirmatory_manifest_pair(args.project, args.selected_head))
    elif args.command == "verify-m4-pair":
        _print(verify_m4_manifest_pair(args.project, args.stage))
    elif args.command == "verify-m4-failure-continuation":
        _print(
            verify_m4_failure_continuation_manifest(
                args.project, args.cluster_slot
            )
        )
    elif args.command == "verify-m4-sn1-stabilization-pair":
        _print(verify_m4_sn1_stabilization_pair(args.project))
    elif args.command == "config-record":
        _print(config_record(args.config))
    elif args.command == "verify-training":
        _print(verify_training(load_phase1_config(args.config), args.root))
    elif args.command == "verify-registry-ingestion":
        _print(
            verify_registry_ingestion(
                load_phase1_config(args.config), args.root, args.registry
            )
        )
    else:
        _print(
            verify_evaluation(
                load_phase1_config(args.config),
                args.training_root,
                args.evaluation_root,
            )
        )


if __name__ == "__main__":
    main()
