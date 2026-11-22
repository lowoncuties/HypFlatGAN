"""Generate the fixed two-model, five-seed fastMRI replication queue."""

from __future__ import annotations

import argparse
import json
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from hypergan_exp.analysis.m4_head_selection import verify_selection
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.data.fastmri_manifest import REQUIRED_PROTOCOL_COLUMNS
from hypergan_exp.phase1_config import Phase1Config
from hypergan_exp.reporting import source_tree_hash

SEEDS = (2001, 2002, 2003, 2004, 2005)
HYPERJAX_SCOPE = ("src", "pyproject.toml", "uv.lock")
CONFIG_MARKER = "hypergan_exp.fastmri_queue:v1\n"
QUEUE_MARKER = "hypergan_exp.fastmri_queue:v1\n"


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


def _verify_prepared_data(
    prepared_root: Path, manifest_root: Path
) -> dict[str, Any]:
    status_path = prepared_root / "preparation_status.json"
    status = _load_json(status_path)
    required = {
        "schema": "hypergan-fastmri-development-preparation-v1",
        "status": "COMPLETED",
        "dataset": "fastmri",
        "acquisition": "CORPD_FBK",
        "volume_disjoint": True,
        "patient_disjoint_claimed": False,
        "all_official_train_slices_included": True,
        "locked_official_validation_archive_accessed": False,
        "challenge_test_archive_accessed": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": status.get(key)}
        for key, expected in required.items()
        if status.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid fastMRI preparation status: {mismatches}")
    normalization = prepared_root / str(status.get("normalization_path", ""))
    if not normalization.is_file() or sha256_file(normalization) != status.get(
        "normalization_sha256"
    ):
        raise ValueError("fastMRI normalization hash differs from status")
    final_status_path = manifest_root / "manifest_status.json"
    final_status = _load_json(final_status_path)
    required_final = {
        "schema": "hypergan-fastmri-development-manifest-v2",
        "status": "FROZEN",
        "dataset": "fastmri",
        "protocol_version": "1.0.0",
        "volume_disjoint": True,
        "patient_disjoint_claimed": False,
        "unknown_identity_fields_explicit_null": True,
        "official_validation_payload_accessed": False,
        "challenge_test_payload_accessed": False,
        "preparation_status_sha256": sha256_file(
            prepared_root / "preparation_status.json"
        ),
    }
    final_mismatches = {
        key: {"expected": expected, "actual": final_status.get(key)}
        for key, expected in required_final.items()
        if final_status.get(key) != expected
    }
    if final_mismatches:
        raise ValueError(f"invalid final fastMRI manifest status: {final_mismatches}")
    manifest = manifest_root / str(final_status.get("manifest_path", ""))
    if not manifest.is_file() or sha256_file(manifest) != final_status.get(
        "manifest_sha256"
    ):
        raise ValueError("final fastMRI manifest hash differs from status")
    frame = pd.read_parquet(manifest)
    required_columns = {
        "dataset",
        "source_unit_id",
        "group_id",
        "source_relpath",
        "target_relpath",
        "source_sha256",
        "target_sha256",
        "partition",
    }
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"fastMRI prepared manifest lacks columns: {missing}")
    protocol_missing = sorted(set(REQUIRED_PROTOCOL_COLUMNS) - set(frame.columns))
    if protocol_missing:
        raise ValueError(
            f"fastMRI final manifest lacks protocol columns: {protocol_missing}"
        )
    if set(frame["dataset"].astype(str)) != {"fastmri"} or set(
        frame["partition"].astype(str)
    ) != {"train", "validation"}:
        raise ValueError("fastMRI prepared manifest has wrong dataset/partitions")
    if frame["source_unit_id"].duplicated().any():
        raise ValueError("fastMRI prepared manifest repeats slices")
    if int(frame.groupby("group_id")["partition"].nunique().max()) != 1:
        raise ValueError("fastMRI prepared manifest crosses volume partitions")
    return {
        "status_path": str(status_path),
        "status_sha256": sha256_file(status_path),
        "final_status_path": str(final_status_path),
        "final_status_sha256": sha256_file(final_status_path),
        "manifest_path": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "normalization_path": str(normalization),
        "normalization_sha256": sha256_file(normalization),
        "train_slices": int((frame["partition"] == "train").sum()),
        "validation_slices": int((frame["partition"] == "validation").sum()),
        "train_volumes": int(
            frame.loc[frame["partition"] == "train", "group_id"].nunique()
        ),
        "validation_volumes": int(
            frame.loc[frame["partition"] == "validation", "group_id"].nunique()
        ),
    }


def _verify_leakage_review(
    *, audit_root: Path, disposition: Path, prepared: dict[str, Any]
) -> dict[str, Any]:
    audit_path = audit_root / "audit_status.json"
    audit = _load_json(audit_path)
    required_audit = {
        "schema": "hypergan-phase1-real-near-duplicate-audit-v1",
        "dataset": "fastmri",
        "manifest_sha256": prepared["manifest_sha256"],
        "partitions_loaded": ["train", "validation"],
        "test_data_accessed": False,
        "exact_cross_partition_overlap": {"source": 0, "target": 0},
        "manual_review_required": True,
    }
    mismatches = {
        key: {"expected": expected, "actual": audit.get(key)}
        for key, expected in required_audit.items()
        if audit.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid fastMRI leakage audit: {mismatches}")
    disposition_document = _load_json(disposition)
    required_disposition = {
        "schema": "hypergan-fastmri-duplicate-review-v1",
        "status": "ACCEPTED_FOR_TRAINING",
        "audit_sha256": sha256_file(audit_path),
        "manifest_sha256": prepared["manifest_sha256"],
        "contact_sheet_reviewed": True,
        "cross_partition_identity_overlap_found": False,
        "test_data_accessed": False,
    }
    disposition_mismatches = {
        key: {"expected": expected, "actual": disposition_document.get(key)}
        for key, expected in required_disposition.items()
        if disposition_document.get(key) != expected
    }
    if disposition_mismatches:
        raise ValueError(
            f"invalid fastMRI duplicate disposition: {disposition_mismatches}"
        )
    if disposition_document.get("reviewed_high_confidence_count") != audit.get(
        "high_confidence_candidate_count"
    ):
        raise ValueError("fastMRI disposition does not cover all high-confidence flags")
    reviewer = disposition_document.get("reviewer")
    if not isinstance(reviewer, dict) or len(str(reviewer.get("identity", ""))) < 3:
        raise ValueError("fastMRI duplicate disposition lacks reviewer identity")
    return {
        "audit_path": str(audit_path),
        "audit_sha256": sha256_file(audit_path),
        "audit_status": audit["status"],
        "candidate_pairs": int(audit["unique_candidate_pairs"]),
        "high_confidence_candidate_count": int(
            audit["high_confidence_candidate_count"]
        ),
        "disposition_path": str(disposition),
        "disposition_sha256": sha256_file(disposition),
    }


def _identity(model_id: str, seed: int) -> str:
    return f"fastmri_{model_id}_m7_replication_seed{seed}"


def _resolve_config(
    template: dict[str, Any],
    *,
    model_id: str,
    seed: int,
    prepared_root: Path,
    manifest_path: Path,
    hyperjax_hash: str,
) -> dict[str, Any]:
    config = deepcopy(template)
    config["protocol"].update({"version": "1.0.0", "mode": "confirmatory"})
    config["software"].update(
        {
            "hyperjax_source_hash": hyperjax_hash,
            "dirty_worktree_allowed": False,
        }
    )
    config["experiment"].update(
        {
            "id": _identity(model_id, seed),
            "dataset": "fastmri",
            "model_id": model_id,
            "seed": seed,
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
        }
    )
    return Phase1Config.model_validate(config).model_dump(mode="json")


def generate_fastmri_queue(
    *,
    project: Path,
    hyperjax: Path,
    selection: Path,
    prepared_root: Path,
    manifest_root: Path,
    leakage_audit_root: Path,
    duplicate_disposition: Path,
    config_output: Path,
    queue_output: Path,
) -> dict[str, Any]:
    """Generate immutable-ready configs and balanced host manifests."""

    project = project.resolve()
    hyperjax = hyperjax.resolve()
    selection = selection.resolve()
    prepared_root = prepared_root.resolve()
    manifest_root = manifest_root.resolve()
    leakage_audit_root = leakage_audit_root.resolve()
    duplicate_disposition = duplicate_disposition.resolve()
    config_output = config_output.resolve()
    queue_output = queue_output.resolve()
    if config_output.exists() or queue_output.exists():
        raise FileExistsError("fastMRI generated config/queue output already exists")
    if not config_output.is_relative_to(project) or not queue_output.is_relative_to(
        project
    ):
        raise ValueError("fastMRI generated outputs must be within the project")
    selection_document = _load_json(selection)
    selected_head = str(selection_document.get("selected_head", ""))
    selection_verification = verify_selection(selection, selected_head)
    suffix = "tan" if selected_head == "tangent" else "hyp"
    models = ("ee", f"hh_{suffix}")
    prepared = _verify_prepared_data(prepared_root, manifest_root)
    leakage_review = _verify_leakage_review(
        audit_root=leakage_audit_root,
        disposition=duplicate_disposition,
        prepared=prepared,
    )
    manifest_path = Path(str(prepared["manifest_path"]))
    hyperjax_hash = source_tree_hash(hyperjax, HYPERJAX_SCOPE)

    templates = {
        model: _read_yaml(
            project
            / "configs/experiment/m7_confirmatory"
            / f"jsrt_bone_{model}_m7_confirmatory_fold0_seed1001.yaml"
        )
        for model in models
    }
    config_output.parent.mkdir(parents=True, exist_ok=True)
    queue_output.parent.mkdir(parents=True, exist_ok=True)
    temporary_configs = Path(
        tempfile.mkdtemp(prefix=".fastmri-configs.pending.", dir=config_output.parent)
    )
    temporary_queues = Path(
        tempfile.mkdtemp(prefix=".fastmri-queues.pending.", dir=queue_output.parent)
    )
    generated: list[dict[str, Any]] = []
    try:
        (temporary_configs / ".generated-by").write_text(
            CONFIG_MARKER, encoding="utf-8"
        )
        assignments: dict[str, list[dict[str, Any]]] = {
            "cluster1a": [],
            "cluster1b": [],
        }
        for seed_index, seed in enumerate(SEEDS):
            for model_index, model in enumerate(models):
                document = _resolve_config(
                    templates[model],
                    model_id=model,
                    seed=seed,
                    prepared_root=prepared_root,
                    manifest_path=manifest_path,
                    hyperjax_hash=hyperjax_hash,
                )
                filename = _identity(model, seed) + ".yaml"
                target = temporary_configs / filename
                target.write_text(
                    yaml.safe_dump(document, allow_unicode=False, sort_keys=False),
                    encoding="utf-8",
                )
                final_path = config_output / filename
                cluster = (
                    "cluster1a"
                    if (seed_index + model_index) % 2 == 0
                    else "cluster1b"
                )
                record = {
                    "identity": _identity(model, seed),
                    "model_id": model,
                    "seed": seed,
                    "cluster": cluster,
                    "path": str(final_path.relative_to(project)),
                    "sha256": sha256_file(target),
                }
                generated.append(record)
                assignments[cluster].append(record)
        if {key: len(value) for key, value in assignments.items()} != {
            "cluster1a": 5,
            "cluster1b": 5,
        }:
            raise ValueError("fastMRI queue assignment is not balanced 5/5")

        (temporary_queues / ".generated-by").write_text(
            QUEUE_MARKER, encoding="utf-8"
        )
        queue_hashes = {}
        for cluster, records in assignments.items():
            lines = ["order\tconfig\tconfig_sha256"]
            lines.extend(
                f"{index}\t{record['path']}\t{record['sha256']}"
                for index, record in enumerate(records, start=1)
            )
            path = temporary_queues / f"{cluster}.tsv"
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            queue_hashes[cluster] = sha256_file(path)

        report = {
            "schema": "hypergan-fastmri-replication-queue-v1",
            "status": "GENERATED_NOT_AUTHORIZED",
            "selected_head": selected_head,
            "selection": selection_verification,
            "prepared_data": prepared,
            "leakage_review": leakage_review,
            "hyperjax_source_sha256": hyperjax_hash,
            "seeds": list(SEEDS),
            "models": list(models),
            "run_count": len(generated),
            "cluster_run_counts": {
                key: len(value) for key, value in assignments.items()
            },
            "queue_sha256": queue_hashes,
            "runs": generated,
            "test_payload_accessed": False,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--hyperjax", required=True, type=Path)
    parser.add_argument("--selection", required=True, type=Path)
    parser.add_argument("--prepared-root", required=True, type=Path)
    parser.add_argument("--manifest-root", required=True, type=Path)
    parser.add_argument("--leakage-audit-root", required=True, type=Path)
    parser.add_argument("--duplicate-disposition", required=True, type=Path)
    parser.add_argument(
        "--config-output",
        type=Path,
        default=Path("configs/experiment/m7_fastmri_replication"),
    )
    parser.add_argument(
        "--queue-output",
        type=Path,
        default=Path("queues/m7_fastmri_replication"),
    )
    args = parser.parse_args()
    project = args.project.resolve()
    config_output = (
        args.config_output
        if args.config_output.is_absolute()
        else project / args.config_output
    )
    queue_output = (
        args.queue_output
        if args.queue_output.is_absolute()
        else project / args.queue_output
    )
    result = generate_fastmri_queue(
        project=project,
        hyperjax=args.hyperjax,
        selection=args.selection,
        prepared_root=args.prepared_root,
        manifest_root=args.manifest_root,
        leakage_audit_root=args.leakage_audit_root,
        duplicate_disposition=args.duplicate_disposition,
        config_output=config_output,
        queue_output=queue_output,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
