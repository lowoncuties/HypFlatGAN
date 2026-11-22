"""Freeze and authorize the distinct final-training matrix before it starts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.analysis.m4_head_selection import verify_selection
from hypergan_exp.config import config_hash
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.m4_queue import verify_confirmatory_manifest_pair
from hypergan_exp.m4_scope_gate import verify_scope_adoption
from hypergan_exp.m4_stabilization import verify_gate as verify_stabilization_gate
from hypergan_exp.phase1_config import load_phase1_config
from hypergan_exp.reporting import source_tree_hash
from hypergan_exp.statistical_plan import validate_statistical_plan

SCHEMA = "hypergan-confirmatory-training-freeze-v2"
DATASET_PLAN_SCHEMA = "hypergan-confirmatory-train-sealed-test-plan-v1"
TEST_LOCK_SCHEMA = "hypergan-locked-test-input-v1"
DATASETS = ("div2k", "jsrt_bone", "lodopab_ct_exploratory")
SEEDS = (1001, 1002, 1003)
INDEPENDENT_UNITS = {
    "div2k": "original_image",
    "jsrt_bone": "original_radiograph",
    "lodopab_ct_exploratory": "patient",
}
EXPERIMENT_HASH_SCOPE = (
    "src",
    "configs/experiment/m7_confirmatory",
    "scripts",
    "tests",
    "queues/m7_confirmatory",
    "protocols",
    "pyproject.toml",
    "uv.lock",
    "EXPERIMENT_PROTOCOL.md",
)
HYPERJAX_HASH_SCOPE = ("src", "pyproject.toml", "uv.lock")
SCOPE_AMENDMENT_ID = "0009-focused-first-publication-scope"
SHARED_ROOT = Path(os.environ.get("HYPERGAN_SHARED_ROOT", "shared")).resolve()
TRAINING_UNIT_COUNTS = {
    "div2k": 800,
    "jsrt_bone": 191,
    "lodopab_ct_exploratory": 692,
}
TEST_UNIT_COUNTS = {
    "div2k": 100,
    "jsrt_bone": 50,
    "lodopab_ct_exploratory": 60,
}


def _training_policy() -> dict[str, Any]:
    return {
        "training_count": 36,
        "seeds": list(SEEDS),
        "checkpoint_policy": "final_ema_at_100000_updates",
        "physical_gpu_ids": [0],
        "gpu_utilization_policy": (
            "minimum_mean_80_percent_target_90_to_100_percent"
        ),
        "gpu_utilization_acceptance_minimum_mean_percent": 80,
        "gpu_utilization_optimization_target_percent": [90, 100],
        "development_checkpoint_reuse": False,
        "discriminator_stabilization": {
            "spectral_norm_target": 1.0,
            "spectral_norm_power_iterations": 16,
            "r1_gamma": 0.0,
            "matched_across_all_discriminator_geometries": True,
        },
    }


def _adopted_scope_amendment_sha256(inputs: object) -> str:
    if not isinstance(inputs, dict):
        raise ValueError("scope adoption lacks a hash-bound input map")
    amendments = inputs.get("amendments")
    if not isinstance(amendments, dict):
        raise ValueError("scope adoption lacks its amendment map")
    record = amendments.get(SCOPE_AMENDMENT_ID)
    if not isinstance(record, dict):
        raise ValueError("scope adoption lacks amendment 0009")
    digest = str(record.get("sha256", ""))
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError("scope adoption has an invalid amendment 0009 SHA256")
    return digest
REQUIRED_TEST_SOURCE_NAMES = {
    "div2k": {"DIV2K_valid_HR.zip"},
    "jsrt_bone": {
        "jsrt_grouped_outer_fold0_v1.parquet",
        "jsrt_clinical_metadata_v1.csv",
        "xray-bone-shadow-supression-v1.zip",
    },
    "lodopab_ct_exploratory": {
        "ground_truth_test.zip",
        "observation_test.zip",
        "patient_ids_rand_test.csv",
    },
}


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


def _identity(dataset: str, model_id: str, seed: int) -> str:
    if dataset == "jsrt_bone":
        return f"jsrt_bone_{model_id}_m7_confirmatory_fold0_seed{seed}"
    prefix = "lodopab_ct" if dataset == "lodopab_ct_exploratory" else dataset
    return f"{prefix}_{model_id}_m7_confirmatory_seed{seed}"


def _manifest_units(frame: pd.DataFrame, dataset: str) -> set[str]:
    column = "patient_id" if dataset == "lodopab_ct_exploratory" else "source_unit_id"
    if column not in frame.columns or frame[column].isna().any():
        raise ValueError(f"{dataset} manifest requires non-null {column}")
    return set(frame[column].astype(str))


def _validate_test_lock(
    path: Path, dataset: str, *, verify_source_bytes: bool = True
) -> dict[str, Any]:
    lock = _load_json(path)
    required = {
        "schema": TEST_LOCK_SCHEMA,
        "status": "SEALED",
        "dataset": dataset,
        "payload_extracted": False,
        "payload_decoded": False,
        "metrics_computed": False,
        "expected_test_independent_units": TEST_UNIT_COUNTS[dataset],
    }
    if any(lock.get(key) != value for key, value in required.items()):
        raise ValueError(f"invalid sealed test lock for {dataset}")
    sources = lock.get("sealed_sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"sealed test lock lacks sources for {dataset}")
    verified_sources: list[dict[str, Any]] = []
    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("each sealed test source must be an object")
        source_path = Path(str(source.get("path", ""))).resolve()
        expected_hash = str(source.get("sha256", ""))
        if not source_path.is_file():
            raise ValueError(f"sealed test source changed or is missing: {source_path}")
        if source_path.stat().st_size != int(source.get("bytes", -1)):
            raise ValueError(f"sealed test source size changed: {source_path}")
        if verify_source_bytes and sha256_file(source_path) != expected_hash:
            raise ValueError(f"sealed test source bytes changed: {source_path}")
        if not source_path.is_relative_to(SHARED_ROOT):
            raise ValueError(
                f"sealed test source must use shared storage: {source_path}"
            )
        verified_sources.append(
            {
                "path": str(source_path),
                "sha256": expected_hash,
                "bytes": source_path.stat().st_size,
            }
        )
    source_names = {Path(str(item["path"])).name for item in verified_sources}
    required_names = REQUIRED_TEST_SOURCE_NAMES.get(dataset)
    if required_names is not None and not required_names.issubset(source_names):
        missing = sorted(required_names - source_names)
        raise ValueError(
            f"sealed test lock lacks required {dataset} sources: {missing}"
        )
    return {**lock, "sealed_sources": verified_sources}


def _validate_dataset_plan(
    path: Path, *, verify_sealed_source_bytes: bool = True
) -> tuple[dict[str, Any], ...]:
    document = _load_json(path)
    required = {
        "schema": DATASET_PLAN_SCHEMA,
        "status": "FROZEN_INPUT",
        "test_payload_accessed": False,
    }
    if any(document.get(key) != value for key, value in required.items()):
        raise ValueError("invalid confirmatory train/test dataset plan")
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
        if raw.get("independent_unit") != INDEPENDENT_UNITS[dataset]:
            raise ValueError(f"wrong independent unit for {dataset}")
        data_root = Path(str(raw.get("data_root", ""))).resolve()
        training_manifest = Path(str(raw.get("training_manifest_path", ""))).resolve()
        test_lock = Path(str(raw.get("test_lock_path", ""))).resolve()
        expected_test_manifest = Path(
            str(raw.get("expected_test_manifest_path", ""))
        ).resolve()
        expected_test_data_root = Path(
            str(raw.get("expected_test_data_root", ""))
        ).resolve()
        expected_leakage = Path(
            str(raw.get("expected_leakage_report_path", ""))
        ).resolve()
        expected_receipt = Path(
            str(raw.get("expected_materialization_receipt_path", ""))
        ).resolve()
        if not data_root.is_dir():
            raise FileNotFoundError(f"confirmatory data root is missing: {data_root}")
        for source in (training_manifest, test_lock):
            if not source.is_file():
                raise FileNotFoundError(f"confirmatory input is missing: {source}")
            if not source.is_relative_to(SHARED_ROOT):
                raise ValueError(
                    f"confirmatory manifest/audit must use shared storage: {source}"
                )
        for expected in (
            expected_test_manifest,
            expected_test_data_root,
            expected_leakage,
            expected_receipt,
        ):
            if not expected.is_relative_to(SHARED_ROOT):
                raise ValueError(
                    f"expected test artifact must use shared storage: {expected}"
                )
        train = pd.read_parquet(training_manifest)
        required_columns = {"dataset", "partition", "source_unit_id"}
        missing = sorted(required_columns - set(train.columns))
        if missing:
            raise ValueError(
                "training manifest lacks required columns "
                f"{missing}: {training_manifest}"
            )
        if train.empty:
            raise ValueError(
                f"confirmatory training manifest is empty: {training_manifest}"
            )
        if set(train["dataset"].astype(str)) != {dataset}:
            raise ValueError(f"training manifest mixes datasets: {training_manifest}")
        if set(train["partition"].astype(str)) != {"train"}:
            raise ValueError(
                f"training manifest has a non-train row: {training_manifest}"
            )
        train_units = _manifest_units(train, dataset)
        if len(train_units) != TRAINING_UNIT_COUNTS[dataset]:
            raise ValueError(
                f"unexpected {dataset} final training unit count: {len(train_units)}"
            )
        lock = _validate_test_lock(
            test_lock,
            dataset,
            verify_source_bytes=verify_sealed_source_bytes,
        )
        expected_lock_outputs = {
            "expected_test_manifest_path": str(expected_test_manifest),
            "expected_test_data_root": str(expected_test_data_root),
            "expected_leakage_report_path": str(expected_leakage),
            "expected_materialization_receipt_path": str(expected_receipt),
        }
        if any(lock.get(key) != value for key, value in expected_lock_outputs.items()):
            raise ValueError(
                f"dataset plan and sealed test lock disagree for {dataset}"
            )
        entries.append(
            {
                "dataset": dataset,
                "independent_unit": INDEPENDENT_UNITS[dataset],
                "data_root": str(data_root),
                "training_manifest_path": str(training_manifest),
                "training_manifest_sha256": sha256_file(training_manifest),
                "test_lock_path": str(test_lock),
                "test_lock_sha256": sha256_file(test_lock),
                "sealed_test_sources": lock["sealed_sources"],
                "expected_test_manifest_path": str(expected_test_manifest),
                "expected_test_data_root": str(expected_test_data_root),
                "expected_leakage_report_path": str(expected_leakage),
                "expected_materialization_receipt_path": str(expected_receipt),
                "training_row_count": int(len(train)),
                "training_independent_unit_count": len(train_units),
                "expected_test_independent_unit_count": TEST_UNIT_COUNTS[dataset],
                "test_payload_accessed": False,
            }
        )
    if tuple(sorted(item["dataset"] for item in entries)) != tuple(sorted(DATASETS)):
        raise ValueError("dataset plan must bind exactly the three focused datasets")
    return tuple(sorted(entries, key=lambda item: str(item["dataset"])))


def _config_bindings(
    project: Path, selected_head: str, datasets: tuple[dict[str, Any], ...]
) -> tuple[dict[str, Any], ...]:
    dataset_by_name = {str(item["dataset"]): item for item in datasets}
    bindings: list[dict[str, Any]] = []
    for dataset in DATASETS:
        plan = dataset_by_name[dataset]
        for model_id in _expected_models(selected_head):
            for seed in SEEDS:
                identity = _identity(dataset, model_id, seed)
                path = (
                    project / "configs/experiment/m7_confirmatory" / f"{identity}.yaml"
                ).resolve()
                config = load_phase1_config(path)
                expected = {
                    "protocol.mode": "confirmatory",
                    "protocol.version": "1.0.0",
                    "experiment.id": identity,
                    "experiment.dataset": dataset,
                    "experiment.model_id": model_id,
                    "experiment.seed": seed,
                    "data.root": plan["data_root"],
                    "data.manifest": plan["training_manifest_path"],
                    "model.discriminator.spectral_norm_target": 1.0,
                    "model.discriminator.spectral_norm_power_iterations": 16,
                    "model.discriminator.r1_gamma": 0.0,
                }
                actual = {
                    "protocol.mode": config.protocol.mode,
                    "protocol.version": config.protocol.version,
                    "experiment.id": config.experiment.id,
                    "experiment.dataset": config.experiment.dataset,
                    "experiment.model_id": config.experiment.model_id,
                    "experiment.seed": config.experiment.seed,
                    "data.root": str(Path(config.data.root).resolve()),
                    "data.manifest": str(Path(config.data.manifest).resolve()),
                    "model.discriminator.spectral_norm_target": (
                        config.model.discriminator.spectral_norm_target
                    ),
                    "model.discriminator.spectral_norm_power_iterations": (
                        config.model.discriminator.spectral_norm_power_iterations
                    ),
                    "model.discriminator.r1_gamma": (
                        config.model.discriminator.r1_gamma
                    ),
                }
                if actual != expected:
                    raise ValueError(
                        f"confirmatory config differs from frozen plan: {path}: "
                        f"expected={expected}, actual={actual}"
                    )
                bindings.append(
                    {
                        "dataset": dataset,
                        "model_id": model_id,
                        "seed": seed,
                        "identity": identity,
                        "config_path": str(path),
                        "config_sha256": sha256_file(path),
                        "config_hash": config_hash(config),
                        "total_updates": (
                            config.training.reconstruction_warmup_updates
                            + config.training.adversarial_updates
                        ),
                    }
                )
    return tuple(bindings)


def _shared_config_signature(config: Any) -> dict[str, Any]:
    generator = config.model.generator.model_dump(mode="json")
    discriminator = config.model.discriminator.model_dump(mode="json")
    for field in (
        "geometry",
        "initialization",
        "calibration_batch_size",
        "calibration_max_steps",
    ):
        generator.pop(field)
    for field in ("geometry", "head"):
        discriminator.pop(field)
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
        "discriminator_shared": discriminator,
        "loss": config.loss.model_dump(mode="json"),
        "optimizer": config.optimizer.model_dump(mode="json"),
        "training": config.training.model_dump(mode="json"),
        "loader": config.loader.model_dump(mode="json"),
        "runtime": config.runtime.model_dump(mode="json"),
    }


def _validate_sn1_generation_receipts(
    project: Path, stabilization_gate_sha256: str
) -> dict[str, Any]:
    config_receipt_path = (
        project
        / "configs/experiment/m7_confirmatory/sn1_generation_receipt.json"
    ).resolve()
    queue_receipt_path = (
        project / "queues/m7_confirmatory/sn1_queue_generation_receipt.json"
    ).resolve()
    config_receipt = _load_json(config_receipt_path)
    queue_receipt = _load_json(queue_receipt_path)
    required_config = {
        "schema": "hypergan-m7-sn1-config-generation-v1",
        "status": "GENERATED_NOT_AUTHORIZED",
        "stabilization_gate_sha256": stabilization_gate_sha256,
        "generated_config_count": 54,
        "test_data_accessed": False,
    }
    required_queue = {
        "schema": "hypergan-m7-sn1-queue-generation-v1",
        "status": "GENERATED_NOT_AUTHORIZED",
        "stabilization_gate_sha256": stabilization_gate_sha256,
        "config_generation_receipt": (
            "configs/experiment/m7_confirmatory/sn1_generation_receipt.json"
        ),
        "config_generation_receipt_sha256": sha256_file(config_receipt_path),
        "config_generation_receipt_status": "GENERATED_NOT_AUTHORIZED",
        "test_data_accessed": False,
    }
    if any(config_receipt.get(key) != value for key, value in required_config.items()):
        raise ValueError("invalid M7 SN1 config-generation receipt")
    if any(queue_receipt.get(key) != value for key, value in required_queue.items()):
        raise ValueError("invalid M7 SN1 queue-generation receipt")
    generated_configs = config_receipt.get("generated_configs")
    generated_manifests = queue_receipt.get("generated_manifests")
    if not isinstance(generated_configs, dict) or len(generated_configs) != 54:
        raise ValueError("M7 SN1 config-generation receipt is incomplete")
    if not isinstance(generated_manifests, dict) or len(generated_manifests) != 4:
        raise ValueError("M7 SN1 queue-generation receipt is incomplete")
    for name, digest in generated_configs.items():
        path = config_receipt_path.parent / str(name)
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"M7 SN1 generated config changed: {path}")
    for name, digest in generated_manifests.items():
        path = queue_receipt_path.parent / str(name)
        if not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"M7 SN1 generated manifest changed: {path}")
    return {
        "config_receipt_path": str(config_receipt_path),
        "config_receipt_sha256": sha256_file(config_receipt_path),
        "queue_receipt_path": str(queue_receipt_path),
        "queue_receipt_sha256": sha256_file(queue_receipt_path),
    }


def _config_fairness(
    bindings: tuple[dict[str, Any], ...], selected_head: str
) -> dict[str, Any]:
    """Allow only declared geometry/initialization differences within a seed."""

    suffix = "tan" if selected_head == "tangent" else "hyp"
    models = {"ee", "he", f"eh_{suffix}", f"hh_{suffix}"}
    indexed: dict[tuple[str, int, str], Any] = {}
    for binding in bindings:
        key = (
            str(binding["dataset"]),
            int(binding["seed"]),
            str(binding["model_id"]),
        )
        if key in indexed:
            raise ValueError(f"duplicate config fairness identity: {key}")
        indexed[key] = load_phase1_config(Path(str(binding["config_path"])))
    expected = {
        (dataset, seed, model)
        for dataset in DATASETS
        for seed in SEEDS
        for model in models
    }
    if set(indexed) != expected:
        raise ValueError("config fairness requires the exact selected 36-run matrix")

    comparisons: list[dict[str, Any]] = []
    for dataset in DATASETS:
        for seed in SEEDS:
            reference = _shared_config_signature(indexed[(dataset, seed, "ee")])
            digest = hashlib.sha256(
                json.dumps(reference, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            for model in sorted(models - {"ee"}):
                candidate = _shared_config_signature(indexed[(dataset, seed, model)])
                if candidate != reference:
                    differing_sections = [
                        name
                        for name in sorted(reference)
                        if candidate.get(name) != reference[name]
                    ]
                    raise ValueError(
                        "confirmatory config fairness violation: "
                        f"{dataset}/seed{seed}/{model}/sections={differing_sections}"
                    )
                comparisons.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "reference_model_id": "ee",
                        "candidate_model_id": model,
                        "shared_configuration_sha256": digest,
                        "matched": True,
                    }
                )
    return {
        "schema": "hypergan-confirmatory-config-fairness-v1",
        "status": "PASSED",
        "comparison_count": 27,
        "allowed_differences": [
            "experiment.id",
            "experiment.model_id",
            "model.generator.geometry",
            "model.generator.initialization",
            "model.generator.calibration_batch_size",
            "model.generator.calibration_max_steps",
            "model.discriminator.geometry",
            "model.discriminator.head",
        ],
        "comparisons": comparisons,
    }


def record_training_freeze(
    *,
    project: Path,
    hyperjax_root: Path,
    stabilization_gate: Path,
    scope_adoption: Path,
    head_selection: Path,
    dataset_plan: Path,
    statistical_plan: Path,
    output_root: Path,
    output: Path,
    reviewer_identity: str,
    reviewer_role: str,
    frozen_at_utc: str,
    human_freeze_attested: bool,
) -> dict[str, Any]:
    """Record the pre-training freeze; never create it after a final run exists."""

    if output.exists():
        raise FileExistsError(f"training freeze already exists: {output}")
    if not human_freeze_attested:
        raise ValueError("explicit human pre-training freeze attestation is required")
    reviewer_identity = reviewer_identity.strip()
    reviewer_role = reviewer_role.strip()
    if len(reviewer_identity) < 3 or len(reviewer_role) < 3:
        raise ValueError(
            "reviewer identity and role must each contain at least 3 chars"
        )
    frozen_at_utc = _require_utc(frozen_at_utc)
    project = project.resolve()
    hyperjax_root = hyperjax_root.resolve()
    stabilization_gate = stabilization_gate.resolve()
    scope_adoption = scope_adoption.resolve()
    head_selection = head_selection.resolve()
    dataset_plan = dataset_plan.resolve()
    statistical_plan = statistical_plan.resolve()
    output_root = output_root.resolve()
    if not output_root.is_relative_to(SHARED_ROOT):
        raise ValueError("confirmatory output root must use shared approved storage")
    training_dir = output_root / "training"
    if training_dir.exists() and any(training_dir.iterdir()):
        raise ValueError("confirmatory training root must be absent or empty at freeze")
    scope = verify_scope_adoption(scope_adoption)
    stabilization = verify_stabilization_gate(stabilization_gate)
    generation = _validate_sn1_generation_receipts(
        project, str(stabilization["gate_sha256"])
    )
    adoption = _load_json(scope_adoption)
    adoption_inputs = adoption.get("inputs")
    amendment = (
        project / "protocols/amendments/0009-focused-first-publication-scope.md"
    ).resolve()
    if _adopted_scope_amendment_sha256(adoption_inputs) != sha256_file(amendment):
        raise ValueError(
            "scope adoption does not bind this source package's amendment bytes"
        )
    utilization_amendment = (
        project / "protocols/amendments/0014-gpu-utilization-acceptance-floor.md"
    ).resolve()
    if not utilization_amendment.is_file():
        raise FileNotFoundError(
            "GPU-utilization amendment 0014 is missing from the source package"
        )
    selection_document = _load_json(head_selection)
    selected_head = str(selection_document.get("selected_head", ""))
    selection = verify_selection(head_selection, selected_head)
    statistical_plan_binding = validate_statistical_plan(
        statistical_plan,
        selected_head=selected_head,
    )
    datasets = _validate_dataset_plan(dataset_plan)
    configs = _config_bindings(project, selected_head, datasets)
    config_fairness = _config_fairness(configs, selected_head)
    queue_pair = verify_confirmatory_manifest_pair(project, selected_head)
    hyperjax_hash = source_tree_hash(hyperjax_root, HYPERJAX_HASH_SCOPE)
    if {
        load_phase1_config(Path(item["config_path"])).software.hyperjax_source_hash
        for item in configs
    } != {hyperjax_hash}:
        raise ValueError("confirmatory configs and HyperJAX source do not match")
    result = {
        "schema": SCHEMA,
        "status": "FROZEN_BEFORE_TRAINING",
        "protocol_version": "1.0.0",
        "scope": "focused_gan_confirmatory_training",
        "human_freeze_attested": True,
        "test_payload_accessed_before_freeze": False,
        "frozen_at_utc": frozen_at_utc,
        "reviewer": {"identity": reviewer_identity, "role": reviewer_role},
        "selected_head": selected_head,
        "datasets": list(datasets),
        "configs": list(configs),
        "config_fairness": config_fairness,
        "queue_pair": queue_pair,
        "statistical_plan": statistical_plan_binding,
        "output_root": str(output_root),
        "software": {
            "experiment_root": str(project),
            "experiment_source_tree_sha256": source_tree_hash(
                project, EXPERIMENT_HASH_SCOPE
            ),
            "experiment_hash_scope": list(EXPERIMENT_HASH_SCOPE),
            "hyperjax_root": str(hyperjax_root),
            "hyperjax_source_tree_sha256": hyperjax_hash,
        },
        "inputs": {
            "scope_adoption_path": str(scope_adoption),
            "scope_adoption_sha256": scope["sha256"],
            "amendment_path": str(amendment),
            "amendment_sha256": sha256_file(amendment),
            "head_selection_path": str(head_selection),
            "head_selection_sha256": selection["sha256"],
            "dataset_plan_path": str(dataset_plan),
            "dataset_plan_sha256": sha256_file(dataset_plan),
            "statistical_plan_path": str(statistical_plan),
            "statistical_plan_sha256": sha256_file(statistical_plan),
            "utilization_amendment_path": str(utilization_amendment),
            "utilization_amendment_sha256": sha256_file(utilization_amendment),
            "stabilization_gate_path": str(stabilization_gate),
            "stabilization_gate_sha256": stabilization["gate_sha256"],
            "config_generation_receipt_path": generation["config_receipt_path"],
            "config_generation_receipt_sha256": generation[
                "config_receipt_sha256"
            ],
            "queue_generation_receipt_path": generation["queue_receipt_path"],
            "queue_generation_receipt_sha256": generation[
                "queue_receipt_sha256"
            ],
        },
        "training_policy": _training_policy(),
    }
    write_json_exclusive(output, result)
    return result


def _rehash(document: dict[str, Any], prefix: str) -> None:
    inputs = document["inputs"]
    path = Path(str(inputs.get(f"{prefix}_path", "")))
    if not path.is_file() or sha256_file(path) != inputs.get(f"{prefix}_sha256"):
        raise ValueError(f"training-freeze input changed or is missing: {prefix}")


def verify_training_freeze(
    path: Path, *, verify_sealed_source_bytes: bool = True
) -> dict[str, Any]:
    path = path.resolve()
    document = _load_json(path)
    required = {
        "schema": SCHEMA,
        "status": "FROZEN_BEFORE_TRAINING",
        "protocol_version": "1.0.0",
        "scope": "focused_gan_confirmatory_training",
        "human_freeze_attested": True,
        "test_payload_accessed_before_freeze": False,
    }
    if any(document.get(key) != value for key, value in required.items()):
        raise ValueError("invalid confirmatory training freeze")
    if not isinstance(document.get("inputs"), dict):
        raise ValueError("training freeze lacks input bindings")
    for prefix in (
        "scope_adoption",
        "amendment",
        "head_selection",
        "dataset_plan",
        "statistical_plan",
        "utilization_amendment",
        "stabilization_gate",
        "config_generation_receipt",
        "queue_generation_receipt",
    ):
        _rehash(document, prefix)
    stabilization = verify_stabilization_gate(
        Path(str(document["inputs"]["stabilization_gate_path"]))
    )
    if stabilization["gate_sha256"] != document["inputs"][
        "stabilization_gate_sha256"
    ]:
        raise ValueError("training freeze binds a different SN1 stabilization gate")
    selected_head = str(document.get("selected_head", ""))
    statistical_plan = validate_statistical_plan(
        Path(str(document["inputs"]["statistical_plan_path"])),
        selected_head=selected_head,
    )
    if statistical_plan != document.get("statistical_plan"):
        raise ValueError("frozen statistical-plan binding no longer reproduces")
    scope_path = Path(str(document["inputs"]["scope_adoption_path"]))
    verify_scope_adoption(scope_path)
    adoption_inputs = _load_json(scope_path).get("inputs")
    if _adopted_scope_amendment_sha256(adoption_inputs) != document["inputs"][
        "amendment_sha256"
    ]:
        raise ValueError(
            "training freeze and scope adoption bind different amendment bytes"
        )
    verify_selection(
        Path(str(document["inputs"]["head_selection_path"])), selected_head
    )
    datasets = _validate_dataset_plan(
        Path(str(document["inputs"]["dataset_plan_path"])),
        verify_sealed_source_bytes=verify_sealed_source_bytes,
    )
    if list(datasets) != document.get("datasets"):
        raise ValueError("training dataset bindings no longer reproduce")
    software = document.get("software")
    if not isinstance(software, dict):
        raise ValueError("training freeze lacks software bindings")
    project = Path(str(software.get("experiment_root", ""))).resolve()
    hyperjax = Path(str(software.get("hyperjax_root", ""))).resolve()
    output_root = Path(str(document.get("output_root", ""))).resolve()
    if not output_root.is_relative_to(SHARED_ROOT):
        raise ValueError("frozen training output is outside shared approved storage")
    if software.get("experiment_hash_scope") != list(EXPERIMENT_HASH_SCOPE):
        raise ValueError("frozen experiment source scope changed")
    if source_tree_hash(project, EXPERIMENT_HASH_SCOPE) != software.get(
        "experiment_source_tree_sha256"
    ):
        raise ValueError("frozen experiment source tree changed")
    if source_tree_hash(hyperjax, HYPERJAX_HASH_SCOPE) != software.get(
        "hyperjax_source_tree_sha256"
    ):
        raise ValueError("frozen HyperJAX source tree changed")
    generation = _validate_sn1_generation_receipts(
        project, str(stabilization["gate_sha256"])
    )
    if (
        generation["config_receipt_sha256"]
        != document["inputs"]["config_generation_receipt_sha256"]
        or generation["queue_receipt_sha256"]
        != document["inputs"]["queue_generation_receipt_sha256"]
    ):
        raise ValueError("frozen M7 SN1 generation receipts no longer reproduce")
    configs = _config_bindings(project, selected_head, datasets)
    if list(configs) != document.get("configs"):
        raise ValueError("frozen confirmatory config bindings no longer reproduce")
    config_fairness = _config_fairness(configs, selected_head)
    if config_fairness != document.get("config_fairness"):
        raise ValueError("frozen confirmatory config fairness no longer reproduces")
    queue_pair = verify_confirmatory_manifest_pair(project, selected_head)
    if queue_pair != document.get("queue_pair"):
        raise ValueError("frozen confirmatory queue pair no longer reproduces")
    if document.get("training_policy") != _training_policy():
        raise ValueError("confirmatory training policy changed after freeze")
    return {
        "status": "PASSED",
        "path": str(path),
        "sha256": sha256_file(path),
        "selected_head": selected_head,
        "experiment_root": str(project),
        "hyperjax_root": str(hyperjax),
        "output_root": str(output_root),
        "datasets": datasets,
        "configs": configs,
        "config_fairness": config_fairness,
        "queue_pair": queue_pair,
        "test_payload_accessed": False,
    }


def authorize_training(*, freeze: Path, config: Path) -> dict[str, Any]:
    verified = verify_training_freeze(freeze, verify_sealed_source_bytes=False)
    config = config.resolve()
    digest = sha256_file(config)
    candidates = [
        item
        for item in verified["configs"]
        if item["config_path"] == str(config) and item["config_sha256"] == digest
    ]
    if len(candidates) != 1:
        raise PermissionError("config is not authorized by the pre-training freeze")
    item = candidates[0]
    expected_root = (
        Path(str(verified["output_root"])) / "training" / str(item["identity"])
    ).resolve()
    return {
        "status": "AUTHORIZED",
        "freeze_sha256": verified["sha256"],
        "config": item,
        "training_root": str(expected_root),
        "test_payload_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    record = subparsers.add_parser("record")
    record.add_argument("--project", required=True, type=Path)
    record.add_argument("--hyperjax-root", required=True, type=Path)
    record.add_argument("--stabilization-gate", required=True, type=Path)
    record.add_argument("--scope-adoption", required=True, type=Path)
    record.add_argument("--head-selection", required=True, type=Path)
    record.add_argument("--dataset-plan", required=True, type=Path)
    record.add_argument("--statistical-plan", required=True, type=Path)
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
        result = record_training_freeze(
            project=args.project,
            hyperjax_root=args.hyperjax_root,
            stabilization_gate=args.stabilization_gate,
            scope_adoption=args.scope_adoption,
            head_selection=args.head_selection,
            dataset_plan=args.dataset_plan,
            statistical_plan=args.statistical_plan,
            output_root=args.output_root,
            output=args.output,
            reviewer_identity=args.reviewer_identity,
            reviewer_role=args.reviewer_role,
            frozen_at_utc=args.frozen_at_utc,
            human_freeze_attested=args.attest_human_pretraining_freeze,
        )
    elif args.command == "verify":
        result = verify_training_freeze(args.freeze)
    else:
        result = authorize_training(freeze=args.freeze, config=args.config)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
