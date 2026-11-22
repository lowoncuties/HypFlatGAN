"""Generate, freeze, verify, and authorize the post-M4 generator programme."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from hypergan_exp.config import config_hash
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.fastmri_queue import (
    _verify_leakage_review,
    _verify_prepared_data,
)
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.phase1_config import Phase1Config, load_phase1_config
from hypergan_exp.reporting import source_tree_hash
from hypergan_exp.tracking import utc_now

GENERATION_SCHEMA = "hypergan-post-m4-generator-program-generation-v2"
FREEZE_SCHEMA = "hypergan-post-m4-generator-program-freeze-v2"
HYPERJAX_SCOPE = ("src", "pyproject.toml", "uv.lock")
PROGRAM_SOURCE_SCOPE = (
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
SHARED_ROOT = Path(os.environ.get("HYPERGAN_SHARED_ROOT", "shared")).resolve()
MODELS = ("ee", "he")
CORE_DATASETS = ("div2k", "jsrt_bone", "lodopab_ct_exploratory")
CORE_SEEDS = (1001, 1002, 1003)
FASTMRI_SEEDS = (2001, 2002, 2003, 2004, 2005)
CLUSTERS = ("cluster1a", "cluster1b")
TOTAL_UPDATES = 100_000
HYPERJAX_BASE_COMMIT = "e6bf3aa54412d6089562c86822fbc5955af8f002"
CORE_MANIFESTS = {
    "div2k": (
        "data/manifests/div2k/"
        "confirmatory_train_all800_v1.parquet"
    ),
    "jsrt_bone": (
        "data/manifests/jsrt_bone/"
        "confirmatory_outer_fold0_train_v1.parquet"
    ),
    "lodopab_ct_exploratory": (
        "data/manifests/"
        "lodopab_ct_exploratory/confirmatory_train_v1.parquet"
    ),
}
CORE_ROW_COUNTS = {
    "div2k": 800,
    "jsrt_bone": 191,
    "lodopab_ct_exploratory": 39_342,
}
CORE_TEST_UNIT_COUNTS = {
    "div2k": 100,
    "jsrt_bone": 50,
    "lodopab_ct_exploratory": 60,
}


@dataclass(frozen=True)
class Task:
    dataset: str
    model_id: str
    seed: int


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return value


def _require_utc(value: str) -> str:
    if not value.endswith("Z"):
        raise ValueError("freeze time must end in Z")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as error:
        raise ValueError("freeze time must be ISO-8601 UTC") from error
    if parsed.utcoffset() != timedelta(0):
        raise ValueError("freeze time must be UTC")
    if parsed > datetime.now(timezone.utc) + timedelta(minutes=5):
        raise ValueError("freeze time cannot be in the future")
    return value


def _verify_m4_rejection(path: Path) -> dict[str, Any]:
    document = _load_json(path)
    required = {
        "schema": "hypergan-m4-head-recommendation-v3",
        "status": "CANDIDATE_REJECTED_NO_CONFIRMATORY_LAUNCH",
        "advance_to_confirmatory": False,
        "recommended_head": None,
        "clean_noninferiority_margin_db": -0.2,
        "test_data_accessed": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": document.get(key)}
        for key, expected in required.items()
        if document.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid terminal M4 rejection: {mismatches}")
    paired = document.get("paired_inference")
    if not isinstance(paired, dict) or float(paired.get("ci_95_low", 0.0)) > -0.2:
        raise ValueError("M4 rejection does not reproduce the failed lower-bound gate")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "status": document["status"],
        "observed_mean_db": float(paired["observed_mean"]),
        "ci_95": [float(paired["ci_95_low"]), float(paired["ci_95_high"])],
        "test_data_accessed": False,
    }


def _identity(task: Task) -> str:
    prefix = "lodopab_ct" if task.dataset == "lodopab_ct_exploratory" else task.dataset
    fold = "_fold0" if task.dataset == "jsrt_bone" else ""
    return f"{prefix}_{task.model_id}_m7_generator_confirmatory{fold}_seed{task.seed}"


def _development_identity(task: Task) -> str:
    prefix = "lodopab_ct" if task.dataset == "lodopab_ct_exploratory" else task.dataset
    fold = "_fold0" if task.dataset == "jsrt_bone" else ""
    return f"{prefix}_{task.model_id}_m4_development{fold}_seed{task.seed}"


def expected_tasks() -> tuple[Task, ...]:
    core = tuple(
        Task(dataset, model, seed)
        for dataset in CORE_DATASETS
        for model in MODELS
        for seed in CORE_SEEDS
    )
    fastmri = tuple(
        Task("fastmri", model, seed) for model in MODELS for seed in FASTMRI_SEEDS
    )
    return core + fastmri


def _cluster_for(task: Task) -> str:
    per_model = [
        candidate
        for candidate in expected_tasks()
        if candidate.model_id == task.model_id
    ]
    index = per_model.index(task)
    model_offset = MODELS.index(task.model_id)
    return CLUSTERS[(index + model_offset) % 2]


def _validate_core_manifests() -> list[dict[str, Any]]:
    bindings: list[dict[str, Any]] = []
    for dataset in CORE_DATASETS:
        path = Path(CORE_MANIFESTS[dataset]).resolve()
        if not path.is_file() or not path.is_relative_to(SHARED_ROOT):
            raise FileNotFoundError(f"missing shared core training manifest: {path}")
        frame = pd.read_parquet(path)
        required = {"dataset", "partition", "source_unit_id"}
        if not required.issubset(frame.columns):
            raise ValueError(f"core manifest lacks required fields: {path}")
        if set(frame["dataset"].astype(str)) != {dataset}:
            raise ValueError(f"core manifest mixes datasets: {path}")
        if set(frame["partition"].astype(str)) != {"train"}:
            raise ValueError(f"core manifest contains non-training rows: {path}")
        if len(frame) != CORE_ROW_COUNTS[dataset]:
            raise ValueError(f"unexpected row count for {dataset}: {len(frame)}")
        if dataset == "lodopab_ct_exploratory":
            if "patient_id" not in frame.columns or frame["patient_id"].isna().any():
                raise ValueError("LoDoPaB training manifest lacks patient grouping")
            independent_units = int(frame["patient_id"].astype(str).nunique())
            if independent_units != 692:
                raise ValueError(
                    f"unexpected LoDoPaB training patient count: {independent_units}"
                )
        else:
            independent_units = int(frame["source_unit_id"].astype(str).nunique())
            if independent_units != CORE_ROW_COUNTS[dataset]:
                raise ValueError(f"unexpected independent-unit count for {dataset}")
        bindings.append(
            {
                "dataset": dataset,
                "path": str(path),
                "sha256": sha256_file(path),
                "row_count": len(frame),
                "training_independent_unit_count": independent_units,
            }
        )
    return bindings


def _resolve_core_config(
    project: Path, task: Task, *, hyperjax_hash: str
) -> dict[str, Any]:
    template = (
        project
        / "configs/experiment/m4_development"
        / f"{_development_identity(task)}.yaml"
    )
    config = deepcopy(_read_yaml(template))
    config["protocol"].update({"version": "1.0.0", "mode": "confirmatory"})
    config["software"].update(
        {
            "hyperjax_commit": HYPERJAX_BASE_COMMIT,
            "hyperjax_source_hash": hyperjax_hash,
            "dirty_worktree_allowed": False,
        }
    )
    config["experiment"]["id"] = _identity(task)
    config["data"]["manifest"] = CORE_MANIFESTS[task.dataset]
    return Phase1Config.model_validate(config).model_dump(mode="json")


def _resolve_fastmri_config(
    project: Path,
    task: Task,
    *,
    hyperjax_hash: str,
    prepared_root: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    template_task = Task("jsrt_bone", task.model_id, 1001)
    config = _resolve_core_config(project, template_task, hyperjax_hash=hyperjax_hash)
    config["experiment"].update(
        {
            "id": _identity(task),
            "dataset": "fastmri",
            "model_id": task.model_id,
            "seed": task.seed,
            "precision": "float32",
            "devices": 1,
        }
    )
    config["data"].update(
        {
            "root": str(prepared_root),
            "manifest": str(manifest_path),
            "crop_size": 256,
            "channels": 1,
            "fold": None,
            "gaussian_sigma_max_8bit": 0.0,
        }
    )
    return Phase1Config.model_validate(config).model_dump(mode="json")


def _validate_model_contract(config: Phase1Config, task: Task) -> None:
    total = (
        config.training.reconstruction_warmup_updates
        + config.training.adversarial_updates
    )
    expected_geometry = "euclidean" if task.model_id == "ee" else "poincare"
    discriminator = config.model.discriminator
    if (
        config.protocol.version != "1.0.0"
        or config.protocol.mode != "confirmatory"
        or config.experiment.id != _identity(task)
        or config.experiment.dataset != task.dataset
        or config.experiment.model_id != task.model_id
        or config.experiment.seed != task.seed
        or config.model.generator.geometry != expected_geometry
        or discriminator.geometry != "euclidean"
        or discriminator.head != "euclidean_linear"
        or discriminator.spectral_norm_target is not None
        or discriminator.r1_gamma != 0.0
        or total != TOTAL_UPDATES
    ):
        raise ValueError(f"configuration violates amendment 0022: {_identity(task)}")


def _input_file(path: Path, label: str) -> dict[str, Any]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    return {"label": label, "path": str(path), "sha256": sha256_file(path)}


def _read_tsv_receipt(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("\t")
        if not separator or not key or key in rows:
            raise ValueError(f"malformed receipt: {path}")
        rows[key] = value
    return rows


def _verify_sealed_evaluation_inputs(
    *,
    core_dataset_plan: Path,
    fastmri_validation_archive: Path,
    fastmri_validation_receipt: Path,
) -> dict[str, Any]:
    """Bind sealed-test controls without extracting or decoding payloads."""

    core_dataset_plan = core_dataset_plan.resolve()
    fastmri_validation_archive = fastmri_validation_archive.resolve()
    fastmri_validation_receipt = fastmri_validation_receipt.resolve()
    plan = _load_json(core_dataset_plan)
    required_plan = {
        "schema": "hypergan-confirmatory-train-sealed-test-plan-v1",
        "status": "FROZEN_INPUT",
        "test_payload_accessed": False,
    }
    if any(plan.get(key) != value for key, value in required_plan.items()):
        raise ValueError("invalid sealed core dataset plan")
    raw_datasets = plan.get("datasets")
    if not isinstance(raw_datasets, list) or len(raw_datasets) != 3:
        raise ValueError("sealed core dataset plan must contain three datasets")

    locks: list[dict[str, Any]] = []
    for raw in raw_datasets:
        if not isinstance(raw, dict):
            raise ValueError("malformed sealed dataset-plan entry")
        dataset = str(raw.get("dataset", ""))
        if dataset not in CORE_DATASETS:
            raise ValueError(f"unexpected sealed core dataset: {dataset}")
        if raw.get("training_manifest_path") != CORE_MANIFESTS[dataset]:
            raise ValueError(f"sealed plan has the wrong {dataset} training manifest")
        lock_path = Path(str(raw.get("test_lock_path", ""))).resolve()
        lock = _load_json(lock_path)
        required_lock = {
            "schema": "hypergan-locked-test-input-v1",
            "status": "SEALED",
            "dataset": dataset,
            "payload_extracted": False,
            "payload_decoded": False,
            "metrics_computed": False,
            "expected_test_independent_units": CORE_TEST_UNIT_COUNTS[dataset],
        }
        if any(lock.get(key) != value for key, value in required_lock.items()):
            raise ValueError(f"invalid sealed test lock for {dataset}")
        sources = lock.get("sealed_sources")
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"sealed test lock lacks source bindings for {dataset}")
        for source in sources:
            if not isinstance(source, dict):
                raise ValueError(f"malformed sealed source binding for {dataset}")
            source_path = Path(str(source.get("path", ""))).resolve()
            if (
                not source_path.is_file()
                or not source_path.is_relative_to(SHARED_ROOT)
                or source_path.stat().st_size != int(source.get("bytes", -1))
            ):
                raise ValueError(f"sealed source path/size changed: {source_path}")
            digest = str(source.get("sha256", ""))
            if len(digest) != 64 or any(
                char not in "0123456789abcdef" for char in digest
            ):
                raise ValueError(f"sealed source has invalid SHA256: {source_path}")
        locks.append(
            {
                "dataset": dataset,
                "path": str(lock_path),
                "sha256": sha256_file(lock_path),
                "sealed_source_count": len(sources),
                "expected_test_independent_units": CORE_TEST_UNIT_COUNTS[dataset],
            }
        )
    if {item["dataset"] for item in locks} != set(CORE_DATASETS):
        raise ValueError("sealed dataset plan does not cover all core datasets")

    receipt = _read_tsv_receipt(fastmri_validation_receipt)
    required_receipt = {
        "schema": "hypergan-fastmri-download-receipt-v1",
        "label": "knee_singlecoil_val",
        "filename": "knee_singlecoil_val.tar.xz",
    }
    if any(receipt.get(key) != value for key, value in required_receipt.items()):
        raise ValueError("invalid sealed fastMRI validation receipt")
    if (
        not fastmri_validation_archive.is_file()
        or not fastmri_validation_archive.is_relative_to(SHARED_ROOT)
    ):
        raise FileNotFoundError("sealed fastMRI validation archive is missing")
    if fastmri_validation_archive.name != receipt["filename"]:
        raise ValueError("fastMRI receipt and validation archive names differ")
    expected_size = int(receipt.get("size_bytes", -1))
    if fastmri_validation_archive.stat().st_size != expected_size:
        raise ValueError("sealed fastMRI validation archive size changed")
    claimed_sha256 = str(receipt.get("sha256", ""))
    if len(claimed_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in claimed_sha256
    ):
        raise ValueError("fastMRI validation receipt has an invalid SHA256")
    return {
        "core_dataset_plan": {
            "path": str(core_dataset_plan),
            "sha256": sha256_file(core_dataset_plan),
            "test_payload_accessed": False,
        },
        "core_test_locks": sorted(locks, key=lambda item: str(item["dataset"])),
        "fastmri_validation": {
            "archive_path": str(fastmri_validation_archive),
            "archive_size_bytes": expected_size,
            "archive_sha256_claim": claimed_sha256,
            "receipt_path": str(fastmri_validation_receipt),
            "receipt_sha256": sha256_file(fastmri_validation_receipt),
            "payload_extracted": False,
            "payload_decoded": False,
        },
        "locked_test_payload_accessed": False,
    }


def generate_program(
    *,
    project: Path,
    hyperjax: Path,
    m4_recommendation: Path,
    publication_readiness: Path,
    prepared_root: Path,
    manifest_root: Path,
    leakage_audit_root: Path,
    duplicate_disposition: Path,
    core_dataset_plan: Path,
    fastmri_validation_archive: Path,
    fastmri_validation_receipt: Path,
    config_output: Path,
    queue_output: Path,
) -> dict[str, Any]:
    """Generate the exact 28 configs and two balanced queues, without training."""

    project = project.resolve()
    hyperjax = hyperjax.resolve()
    m4_recommendation = m4_recommendation.resolve()
    publication_readiness = publication_readiness.resolve()
    prepared_root = prepared_root.resolve()
    manifest_root = manifest_root.resolve()
    leakage_audit_root = leakage_audit_root.resolve()
    duplicate_disposition = duplicate_disposition.resolve()
    core_dataset_plan = core_dataset_plan.resolve()
    fastmri_validation_archive = fastmri_validation_archive.resolve()
    fastmri_validation_receipt = fastmri_validation_receipt.resolve()
    config_output = config_output.resolve()
    queue_output = queue_output.resolve()
    if config_output.exists() or queue_output.exists():
        raise FileExistsError("post-M4 generated config/queue output already exists")
    if not config_output.is_relative_to(project) or not queue_output.is_relative_to(
        project
    ):
        raise ValueError("generated outputs must remain inside the source package")

    rejection = _verify_m4_rejection(m4_recommendation)
    readiness = _load_json(publication_readiness)
    if (
        readiness.get("schema") != "hypergan-publication-dataset-readiness-v1"
        or readiness.get("status") != "PASSED"
    ):
        raise ValueError("publication dataset readiness did not pass")
    if (
        readiness.get("sealed_evaluation_sources", {}).get("payload_accessed")
        is not False
    ):
        raise ValueError("locked evaluation payload was accessed before generation")
    core_manifests = _validate_core_manifests()
    prepared = _verify_prepared_data(prepared_root, manifest_root)
    leakage = _verify_leakage_review(
        audit_root=leakage_audit_root,
        disposition=duplicate_disposition,
        prepared=prepared,
    )
    sealed_evaluation = _verify_sealed_evaluation_inputs(
        core_dataset_plan=core_dataset_plan,
        fastmri_validation_archive=fastmri_validation_archive,
        fastmri_validation_receipt=fastmri_validation_receipt,
    )
    fastmri_manifest = Path(str(prepared["manifest_path"])).resolve()
    hyperjax_hash = source_tree_hash(hyperjax, HYPERJAX_SCOPE)

    config_output.parent.mkdir(parents=True, exist_ok=True)
    queue_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_configs = Path(
        tempfile.mkdtemp(prefix=".post-m4-configs.pending.", dir=config_output.parent)
    )
    temporary_queues = Path(
        tempfile.mkdtemp(prefix=".post-m4-queues.pending.", dir=queue_output.parent)
    )
    try:
        (temporary_configs / ".generated-by").write_text(
            "hypergan_exp.post_m4_generator_program:v2\n", encoding="utf-8"
        )
        generated: list[dict[str, Any]] = []
        assignments: dict[str, list[dict[str, Any]]] = {
            cluster: [] for cluster in CLUSTERS
        }
        for task in expected_tasks():
            document = (
                _resolve_fastmri_config(
                    project,
                    task,
                    hyperjax_hash=hyperjax_hash,
                    prepared_root=prepared_root,
                    manifest_path=fastmri_manifest,
                )
                if task.dataset == "fastmri"
                else _resolve_core_config(project, task, hyperjax_hash=hyperjax_hash)
            )
            parsed = Phase1Config.model_validate(document)
            _validate_model_contract(parsed, task)
            filename = _identity(task) + ".yaml"
            target = temporary_configs / filename
            target.write_text(
                yaml.safe_dump(document, allow_unicode=False, sort_keys=False),
                encoding="utf-8",
            )
            relative = (
                Path("configs/experiment/post_m4_generator_confirmatory") / filename
            )
            cluster = _cluster_for(task)
            record = {
                "identity": _identity(task),
                "dataset": task.dataset,
                "model_id": task.model_id,
                "seed": task.seed,
                "cluster": cluster,
                "path": relative.as_posix(),
                "sha256": sha256_file(target),
                "config_hash": config_hash(parsed),
                "total_updates": TOTAL_UPDATES,
            }
            generated.append(record)
            assignments[cluster].append(record)
        if {key: len(value) for key, value in assignments.items()} != {
            "cluster1a": 14,
            "cluster1b": 14,
        }:
            raise ValueError("post-M4 queues are not balanced 14/14")
        for records in assignments.values():
            if {item["model_id"] for item in records} != set(MODELS):
                raise ValueError("each cluster must receive both model arms")
            if {
                model: sum(item["model_id"] == model for item in records)
                for model in MODELS
            } != {"ee": 7, "he": 7}:
                raise ValueError("each cluster must receive seven runs per arm")

        (temporary_queues / ".generated-by").write_text(
            "hypergan_exp.post_m4_generator_program:v2\n", encoding="utf-8"
        )
        queue_hashes: dict[str, str] = {}
        for cluster, records in assignments.items():
            ordered = sorted(
                records,
                key=lambda item: (
                    0 if item["model_id"] == "he" else 1,
                    CORE_DATASETS.index(item["dataset"])
                    if item["dataset"] in CORE_DATASETS
                    else len(CORE_DATASETS),
                    item["seed"],
                ),
            )
            lines = ["order\tconfig\tconfig_sha256"]
            lines.extend(
                f"{index}\t{item['path']}\t{item['sha256']}"
                for index, item in enumerate(ordered, start=1)
            )
            path = temporary_queues / f"{cluster}.tsv"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            queue_hashes[cluster] = sha256_file(path)

        input_files = [
            _input_file(publication_readiness, "publication_dataset_readiness"),
            _input_file(
                Path(str(prepared["status_path"])), "fastmri_preparation_status"
            ),
            _input_file(
                Path(str(prepared["final_status_path"])), "fastmri_manifest_status"
            ),
            _input_file(
                Path(str(prepared["manifest_path"])), "fastmri_development_manifest"
            ),
            _input_file(
                Path(str(prepared["normalization_path"])), "fastmri_normalization"
            ),
            _input_file(Path(str(leakage["audit_path"])), "fastmri_leakage_audit"),
            _input_file(
                Path(str(leakage["disposition_path"])), "fastmri_duplicate_disposition"
            ),
        ]
        input_files.extend(
            _input_file(Path(str(item["path"])), f"{item['dataset']}_training_manifest")
            for item in core_manifests
        )
        input_files.append(_input_file(core_dataset_plan, "core_sealed_dataset_plan"))
        input_files.extend(
            _input_file(Path(str(item["path"])), f"{item['dataset']}_test_lock")
            for item in sealed_evaluation["core_test_locks"]
        )
        input_files.append(
            _input_file(
                fastmri_validation_receipt,
                "fastmri_validation_archive_receipt",
            )
        )
        report = {
            "schema": GENERATION_SCHEMA,
            "status": "GENERATED_NOT_AUTHORIZED",
            "created_at_utc": utc_now(),
            "governing_amendment": "0022-post-m4-generator-focused-confirmation",
            "m4_rejection": rejection,
            "models": list(MODELS),
            "core_seeds": list(CORE_SEEDS),
            "fastmri_seeds": list(FASTMRI_SEEDS),
            "run_count": len(generated),
            "cluster_run_counts": {
                key: len(value) for key, value in assignments.items()
            },
            "cluster_model_counts": {
                cluster: {
                    model: sum(item["model_id"] == model for item in records)
                    for model in MODELS
                }
                for cluster, records in assignments.items()
            },
            "hyperjax_root": str(hyperjax),
            "hyperjax_source_sha256": hyperjax_hash,
            "core_manifests": core_manifests,
            "fastmri_prepared_data": prepared,
            "fastmri_leakage_review": leakage,
            "sealed_evaluation_inputs": sealed_evaluation,
            "input_files": input_files,
            "runs": generated,
            "queue_sha256": queue_hashes,
            "locked_test_payload_accessed": False,
        }
        (temporary_queues / "generation_report.json").write_text(
            json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_configs.replace(config_output)
        temporary_queues.replace(queue_output)
        return report
    except BaseException:
        if temporary_configs.exists():
            temporary_configs.rename(
                temporary_configs.with_name(temporary_configs.name + ".failed")
            )
        if temporary_queues.exists():
            temporary_queues.rename(
                temporary_queues.with_name(temporary_queues.name + ".failed")
            )
        raise


def _shared_signature(config: Phase1Config) -> dict[str, Any]:
    generator = config.model.generator.model_dump(mode="json")
    for field in (
        "geometry",
        "initialization",
        "calibration_batch_size",
        "calibration_max_steps",
    ):
        generator.pop(field)
    return {
        "protocol": config.protocol.model_dump(mode="json"),
        "software": config.software.model_dump(mode="json"),
        "experiment": {
            "dataset": config.experiment.dataset,
            "seed": config.experiment.seed,
            "precision": config.experiment.precision,
            "devices": config.experiment.devices,
        },
        "data": config.data.model_dump(mode="json"),
        "generator_shared": generator,
        "discriminator": config.model.discriminator.model_dump(mode="json"),
        "loss": config.loss.model_dump(mode="json"),
        "optimizer": config.optimizer.model_dump(mode="json"),
        "training": config.training.model_dump(mode="json"),
        "loader": config.loader.model_dump(mode="json"),
        "runtime": config.runtime.model_dump(mode="json"),
    }


def _verify_generation(project: Path, report_path: Path) -> dict[str, Any]:
    report = _load_json(report_path)
    required = {
        "schema": GENERATION_SCHEMA,
        "status": "GENERATED_NOT_AUTHORIZED",
        "models": list(MODELS),
        "core_seeds": list(CORE_SEEDS),
        "fastmri_seeds": list(FASTMRI_SEEDS),
        "run_count": 28,
        "cluster_run_counts": {"cluster1a": 14, "cluster1b": 14},
        "cluster_model_counts": {
            "cluster1a": {"ee": 7, "he": 7},
            "cluster1b": {"ee": 7, "he": 7},
        },
        "locked_test_payload_accessed": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": report.get(key)}
        for key, expected in required.items()
        if report.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid post-M4 generation report: {mismatches}")
    m4 = report.get("m4_rejection")
    if not isinstance(m4, dict):
        raise ValueError("generation report lacks M4 rejection binding")
    rejection = _verify_m4_rejection(Path(str(m4.get("path", ""))))
    if rejection != m4:
        raise ValueError("M4 rejection binding changed after generation")
    input_files = report.get("input_files")
    required_input_labels = {
        "publication_dataset_readiness",
        "fastmri_preparation_status",
        "fastmri_manifest_status",
        "fastmri_development_manifest",
        "fastmri_normalization",
        "fastmri_leakage_audit",
        "fastmri_duplicate_disposition",
        "div2k_training_manifest",
        "jsrt_bone_training_manifest",
        "lodopab_ct_exploratory_training_manifest",
        "core_sealed_dataset_plan",
        "div2k_test_lock",
        "jsrt_bone_test_lock",
        "lodopab_ct_exploratory_test_lock",
        "fastmri_validation_archive_receipt",
    }
    if not isinstance(input_files, list) or len(input_files) != len(
        required_input_labels
    ):
        raise ValueError("generation report has an incomplete input-file inventory")
    indexed_inputs: dict[str, dict[str, Any]] = {}
    for item in input_files:
        if not isinstance(item, dict):
            raise ValueError("malformed generation input-file binding")
        label = str(item.get("label", ""))
        if label in indexed_inputs:
            raise ValueError(f"duplicate generation input-file label: {label}")
        indexed_inputs[label] = item
        path = Path(str(item.get("path", ""))).resolve()
        if not path.is_file() or sha256_file(path) != item.get("sha256"):
            raise ValueError(f"generation input changed: {path}")
    if set(indexed_inputs) != required_input_labels:
        raise ValueError("generation input-file labels do not match the v2 protocol")
    raw_sealed = report.get("sealed_evaluation_inputs")
    if not isinstance(raw_sealed, dict):
        raise ValueError("generation report lacks sealed evaluation bindings")
    raw_fastmri_validation = raw_sealed.get("fastmri_validation")
    if not isinstance(raw_fastmri_validation, dict):
        raise ValueError("generation report lacks fastMRI validation binding")
    sealed_evaluation = _verify_sealed_evaluation_inputs(
        core_dataset_plan=Path(
            str(indexed_inputs["core_sealed_dataset_plan"].get("path", ""))
        ),
        fastmri_validation_archive=Path(
            str(raw_fastmri_validation.get("archive_path", ""))
        ),
        fastmri_validation_receipt=Path(
            str(indexed_inputs["fastmri_validation_archive_receipt"].get("path", ""))
        ),
    )
    if sealed_evaluation != raw_sealed:
        raise ValueError("sealed evaluation inputs changed after generation")

    raw_runs = report.get("runs")
    if not isinstance(raw_runs, list) or len(raw_runs) != 28:
        raise ValueError("generation report does not bind 28 runs")
    configs: list[dict[str, Any]] = []
    indexed: dict[tuple[str, str, int], Phase1Config] = {}
    for raw in raw_runs:
        if not isinstance(raw, dict):
            raise ValueError("malformed generated run binding")
        task = Task(
            str(raw.get("dataset")), str(raw.get("model_id")), int(raw.get("seed", -1))
        )
        if task not in expected_tasks() or raw.get("identity") != _identity(task):
            raise ValueError(f"unexpected generated task: {task}")
        config_path = (project / str(raw.get("path", ""))).resolve()
        if not config_path.is_relative_to(project) or sha256_file(
            config_path
        ) != raw.get("sha256"):
            raise ValueError(f"generated config changed: {config_path}")
        config = load_phase1_config(config_path)
        _validate_model_contract(config, task)
        if config.software.hyperjax_source_hash != report.get("hyperjax_source_sha256"):
            raise ValueError("generated config has the wrong HyperJAX binding")
        indexed[(task.dataset, task.model_id, task.seed)] = config
        configs.append(
            {
                **raw,
                "config_path": str(config_path),
            }
        )
    if set(indexed) != {
        (task.dataset, task.model_id, task.seed) for task in expected_tasks()
    }:
        raise ValueError("generated configs do not cover the exact 28-run grid")

    fairness: list[dict[str, Any]] = []
    for task in expected_tasks():
        if task.model_id != "ee":
            continue
        reference = _shared_signature(indexed[(task.dataset, "ee", task.seed)])
        candidate = _shared_signature(indexed[(task.dataset, "he", task.seed)])
        if candidate != reference:
            differing = sorted(
                key for key in reference if candidate.get(key) != reference[key]
            )
            raise ValueError(
                "E/E and H/E are not matched for "
                f"{task.dataset}/seed{task.seed}: {differing}"
            )
        digest = hashlib.sha256(
            json.dumps(reference, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        fairness.append(
            {
                "dataset": task.dataset,
                "seed": task.seed,
                "shared_configuration_sha256": digest,
                "matched": True,
            }
        )

    queue_root = report_path.parent
    queue_hashes = report.get("queue_sha256")
    if not isinstance(queue_hashes, dict):
        raise ValueError("generation report lacks queue hashes")
    queues: dict[str, Any] = {}
    observed: set[str] = set()
    for cluster in CLUSTERS:
        path = (queue_root / f"{cluster}.tsv").resolve()
        if sha256_file(path) != queue_hashes.get(cluster):
            raise ValueError(f"post-M4 queue changed: {path}")
        frame = pd.read_csv(path, sep="\t", dtype=str)
        if (
            list(frame.columns) != ["order", "config", "config_sha256"]
            or len(frame) != 14
        ):
            raise ValueError(f"malformed post-M4 queue: {path}")
        if list(frame["order"]) != [str(index) for index in range(1, 15)]:
            raise ValueError(f"post-M4 queue order is not 1..14: {path}")
        for row in frame.itertuples(index=False):
            relative = str(row.config)
            matching = [item for item in configs if item["path"] == relative]
            if len(matching) != 1 or matching[0]["sha256"] != str(row.config_sha256):
                raise ValueError(f"queue/config binding mismatch: {relative}")
            if matching[0]["cluster"] != cluster:
                raise ValueError(f"queue assigns config to wrong cluster: {relative}")
            observed.add(relative)
        queues[cluster] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "run_count": 14,
        }
    if observed != {str(item["path"]) for item in configs}:
        raise ValueError("queues do not cover all generated configs exactly once")
    return {
        "report_path": str(report_path.resolve()),
        "report_sha256": sha256_file(report_path),
        "hyperjax_source_sha256": report["hyperjax_source_sha256"],
        "configs": sorted(configs, key=lambda item: str(item["identity"])),
        "queues": queues,
        "fairness": {
            "status": "PASSED",
            "comparison_count": len(fairness),
            "comparisons": fairness,
        },
        "input_files": input_files,
        "sealed_evaluation_inputs": sealed_evaluation,
        "m4_rejection": rejection,
        "test_payload_accessed": False,
    }


def record_freeze(
    *,
    project: Path,
    hyperjax: Path,
    amendment: Path,
    generation_report: Path,
    output_root: Path,
    output: Path,
    reviewer_identity: str,
    reviewer_role: str,
    frozen_at_utc: str,
    human_freeze_attested: bool,
) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(f"post-M4 training freeze already exists: {output}")
    if not human_freeze_attested:
        raise ValueError("explicit project-owner pre-training attestation is required")
    reviewer_identity = reviewer_identity.strip()
    reviewer_role = reviewer_role.strip()
    if len(reviewer_identity) < 3 or len(reviewer_role) < 3:
        raise ValueError(
            "reviewer identity and role must each contain at least 3 chars"
        )
    frozen_at_utc = _require_utc(frozen_at_utc)
    project = project.resolve()
    hyperjax = hyperjax.resolve()
    amendment = amendment.resolve()
    generation_report = generation_report.resolve()
    output_root = output_root.resolve()
    output = output.resolve()
    if not output_root.is_relative_to(SHARED_ROOT):
        raise ValueError("post-M4 output root must use approved shared storage")
    training_root = output_root / "training"
    if training_root.exists() and any(training_root.iterdir()):
        raise ValueError("post-M4 training root must be absent or empty at freeze")
    if amendment.name != "0022-post-m4-generator-focused-confirmation.md":
        raise ValueError("wrong governing post-M4 amendment")
    generated = _verify_generation(project, generation_report)
    hyperjax_hash = source_tree_hash(hyperjax, HYPERJAX_SCOPE)
    if hyperjax_hash != generated["hyperjax_source_sha256"]:
        raise ValueError("generated configs and HyperJAX source differ")
    result = {
        "schema": FREEZE_SCHEMA,
        "status": "FROZEN_BEFORE_TRAINING",
        "protocol_version": "1.0.0",
        "scope": "post_m4_generator_focused_core_plus_fastmri",
        "human_freeze_attested": True,
        "frozen_at_utc": frozen_at_utc,
        "reviewer": {"identity": reviewer_identity, "role": reviewer_role},
        "test_payload_accessed_before_freeze": False,
        "models": list(MODELS),
        "training_count": 28,
        "checkpoint_policy": "terminal_ema_at_100000_updates",
        "physical_gpu_ids": [0],
        "gpu_utilization_acceptance_minimum_mean_percent": 80,
        "gpu_utilization_optimization_target_percent": [90, 100],
        "output_root": str(output_root),
        "configs": generated["configs"],
        "queues": generated["queues"],
        "fairness": generated["fairness"],
        "m4_rejection": generated["m4_rejection"],
        "input_files": generated["input_files"],
        "sealed_evaluation_inputs": generated["sealed_evaluation_inputs"],
        "software": {
            "experiment_root": str(project),
            "experiment_source_scope": list(PROGRAM_SOURCE_SCOPE),
            "experiment_source_sha256": source_tree_hash(project, PROGRAM_SOURCE_SCOPE),
            "hyperjax_root": str(hyperjax),
            "hyperjax_source_scope": list(HYPERJAX_SCOPE),
            "hyperjax_source_sha256": hyperjax_hash,
        },
        "inputs": {
            "amendment_path": str(amendment),
            "amendment_sha256": sha256_file(amendment),
            "generation_report_path": str(generation_report),
            "generation_report_sha256": generated["report_sha256"],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_exclusive(output, result)
    return result


def verify_freeze(path: Path) -> dict[str, Any]:
    path = path.resolve()
    document = _load_json(path)
    required = {
        "schema": FREEZE_SCHEMA,
        "status": "FROZEN_BEFORE_TRAINING",
        "protocol_version": "1.0.0",
        "scope": "post_m4_generator_focused_core_plus_fastmri",
        "human_freeze_attested": True,
        "test_payload_accessed_before_freeze": False,
        "models": list(MODELS),
        "training_count": 28,
        "checkpoint_policy": "terminal_ema_at_100000_updates",
        "physical_gpu_ids": [0],
        "gpu_utilization_acceptance_minimum_mean_percent": 80,
        "gpu_utilization_optimization_target_percent": [90, 100],
    }
    if any(document.get(key) != value for key, value in required.items()):
        raise ValueError("invalid post-M4 generator training freeze")
    inputs = document.get("inputs")
    software = document.get("software")
    if not isinstance(inputs, dict) or not isinstance(software, dict):
        raise ValueError("post-M4 freeze lacks input/software bindings")
    amendment = Path(str(inputs.get("amendment_path", ""))).resolve()
    report = Path(str(inputs.get("generation_report_path", ""))).resolve()
    if sha256_file(amendment) != inputs.get("amendment_sha256"):
        raise ValueError("governing amendment changed after freeze")
    if sha256_file(report) != inputs.get("generation_report_sha256"):
        raise ValueError("generation report changed after freeze")
    project = Path(str(software.get("experiment_root", ""))).resolve()
    hyperjax = Path(str(software.get("hyperjax_root", ""))).resolve()
    if software.get("experiment_source_scope") != list(PROGRAM_SOURCE_SCOPE):
        raise ValueError("post-M4 experiment source scope changed")
    if software.get("hyperjax_source_scope") != list(HYPERJAX_SCOPE):
        raise ValueError("post-M4 HyperJAX source scope changed")
    if source_tree_hash(project, PROGRAM_SOURCE_SCOPE) != software.get(
        "experiment_source_sha256"
    ):
        raise ValueError("post-M4 experiment source changed after freeze")
    if source_tree_hash(hyperjax, HYPERJAX_SCOPE) != software.get(
        "hyperjax_source_sha256"
    ):
        raise ValueError("HyperJAX source changed after post-M4 freeze")
    generated = _verify_generation(project, report)
    for key in (
        "configs",
        "queues",
        "fairness",
        "m4_rejection",
        "input_files",
        "sealed_evaluation_inputs",
    ):
        if generated[key] != document.get(key):
            raise ValueError(f"post-M4 frozen {key} no longer reproduces")
    output_root = Path(str(document.get("output_root", ""))).resolve()
    if not output_root.is_relative_to(SHARED_ROOT):
        raise ValueError("post-M4 frozen output root is outside shared storage")
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "experiment_root": str(project),
        "hyperjax_root": str(hyperjax),
        "output_root": str(output_root),
        "configs": generated["configs"],
        "queues": generated["queues"],
        "fairness": generated["fairness"],
        "m4_rejection": generated["m4_rejection"],
        "input_files": generated["input_files"],
        "sealed_evaluation_inputs": generated["sealed_evaluation_inputs"],
        "test_payload_accessed": False,
    }


def authorize_training(*, freeze: Path, config: Path) -> dict[str, Any]:
    verified = verify_freeze(freeze)
    config = config.resolve()
    digest = sha256_file(config)
    matches = [
        item
        for item in verified["configs"]
        if item["config_path"] == str(config) and item["sha256"] == digest
    ]
    if len(matches) != 1:
        raise PermissionError("config is not authorized by the post-M4 freeze")
    item = matches[0]
    training_root = (
        Path(str(verified["output_root"])) / "training" / str(item["identity"])
    )
    return {
        "status": "AUTHORIZED",
        "freeze_sha256": verified["sha256"],
        "config": item,
        "training_root": str(training_root.resolve()),
        "test_payload_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate")
    generate.add_argument("--project", required=True, type=Path)
    generate.add_argument("--hyperjax", required=True, type=Path)
    generate.add_argument("--m4-recommendation", required=True, type=Path)
    generate.add_argument("--publication-readiness", required=True, type=Path)
    generate.add_argument("--prepared-root", required=True, type=Path)
    generate.add_argument("--manifest-root", required=True, type=Path)
    generate.add_argument("--leakage-audit-root", required=True, type=Path)
    generate.add_argument("--duplicate-disposition", required=True, type=Path)
    generate.add_argument("--core-dataset-plan", required=True, type=Path)
    generate.add_argument("--fastmri-validation-archive", required=True, type=Path)
    generate.add_argument("--fastmri-validation-receipt", required=True, type=Path)
    generate.add_argument("--config-output", required=True, type=Path)
    generate.add_argument("--queue-output", required=True, type=Path)

    freeze = commands.add_parser("freeze")
    freeze.add_argument("--project", required=True, type=Path)
    freeze.add_argument("--hyperjax", required=True, type=Path)
    freeze.add_argument("--amendment", required=True, type=Path)
    freeze.add_argument("--generation-report", required=True, type=Path)
    freeze.add_argument("--output-root", required=True, type=Path)
    freeze.add_argument("--output", required=True, type=Path)
    freeze.add_argument("--reviewer-identity", required=True)
    freeze.add_argument("--reviewer-role", required=True)
    freeze.add_argument("--frozen-at-utc", required=True)
    freeze.add_argument("--attest-human-pretraining-freeze", action="store_true")

    verify = commands.add_parser("verify")
    verify.add_argument("--freeze", required=True, type=Path)
    authorize = commands.add_parser("authorize")
    authorize.add_argument("--freeze", required=True, type=Path)
    authorize.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    if args.command == "generate":
        result = generate_program(
            project=args.project,
            hyperjax=args.hyperjax,
            m4_recommendation=args.m4_recommendation,
            publication_readiness=args.publication_readiness,
            prepared_root=args.prepared_root,
            manifest_root=args.manifest_root,
            leakage_audit_root=args.leakage_audit_root,
            duplicate_disposition=args.duplicate_disposition,
            core_dataset_plan=args.core_dataset_plan,
            fastmri_validation_archive=args.fastmri_validation_archive,
            fastmri_validation_receipt=args.fastmri_validation_receipt,
            config_output=args.config_output,
            queue_output=args.queue_output,
        )
    elif args.command == "freeze":
        result = record_freeze(
            project=args.project,
            hyperjax=args.hyperjax,
            amendment=args.amendment,
            generation_report=args.generation_report,
            output_root=args.output_root,
            output=args.output,
            reviewer_identity=args.reviewer_identity,
            reviewer_role=args.reviewer_role,
            frozen_at_utc=args.frozen_at_utc,
            human_freeze_attested=args.attest_human_pretraining_freeze,
        )
    elif args.command == "verify":
        result = verify_freeze(args.freeze)
    else:
        result = authorize_training(freeze=args.freeze, config=args.config)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
