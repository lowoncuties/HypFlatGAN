"""Freeze the train-only evidence for amendment-0016 discriminator stabilization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from hypergan_exp.checkpoint_diagnostic_evidence import (
    verify_checkpoint_diagnostic,
)
from hypergan_exp.config import config_hash
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.m4_queue import (
    load_queue_manifest,
    verify_m4_sn1_stabilization_pair,
    verify_registry_ingestion,
    verify_training,
)
from hypergan_exp.phase1_config import load_phase1_config
from hypergan_exp.tracking import utc_now

SCHEMA = "hypergan-m4-sn1-stabilization-gate-v1"
EXPECTED_IDENTITIES = {
    f"div2k_{model}_m4_sn1_stabilization_seed{seed}"
    for model in ("ee", "eh_hyp")
    for seed in (1001, 1002, 1003)
}
TREATMENT_FIELDS = (
    "step",
    "source_unit_ids",
    "crop_yx",
    "transforms",
    "mean_sigma_8bit",
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _treatment(path: Path) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"invalid training log row: {path}:{line_number}")
            missing = [field for field in TREATMENT_FIELDS if field not in row]
            if missing:
                raise ValueError(
                    f"training treatment row lacks {missing}: {path}:{line_number}"
                )
            rows.append({field: row[field] for field in TREATMENT_FIELDS})
    if not rows or int(rows[-1]["step"]) != 100_000:
        raise ValueError(f"training treatment is incomplete: {path}")
    return tuple(rows)


def _input(path: Path) -> dict[str, str]:
    path = path.resolve()
    return {"path": str(path), "sha256": sha256_file(path)}


def record_gate(
    *,
    project: Path,
    experiment_root: Path,
    diagnostic_root: Path,
    registry: Path,
    output: Path,
) -> dict[str, Any]:
    """Record acceptance only after all six train-only gates reproduce."""

    project = project.resolve()
    experiment_root = experiment_root.resolve()
    diagnostic_root = diagnostic_root.resolve()
    registry = registry.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"M4 SN1 stabilization gate exists: {output}")
    pair = verify_m4_sn1_stabilization_pair(project)
    entries = tuple(
        entry
        for cluster in ("cluster1a", "cluster1b")
        for entry in load_queue_manifest(
            project
            / "queues/m4_stabilization_sn1"
            / f"sn1_{cluster}.tsv",
            project,
        )
    )
    if {entry.identity for entry in entries} != EXPECTED_IDENTITIES:
        raise ValueError("M4 SN1 stabilization identities are incomplete")

    trainings: list[dict[str, Any]] = []
    treatment_by_key: dict[tuple[str, int], tuple[dict[str, Any], ...]] = {}
    status_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    inputs: list[dict[str, str]] = []
    for entry in sorted(entries, key=lambda item: (item.model_id, item.seed)):
        config = load_phase1_config(entry.config)
        root = experiment_root / "training" / entry.identity
        verified = verify_training(config, root)
        registry_record = verify_registry_ingestion(config, root, registry)
        run_status_path = root / "artifacts/run_status.json"
        diagnostics_path = root / "artifacts/diagnostics.json"
        training_log_path = root / "artifacts/training_log.jsonl"
        run_status = _load_json(run_status_path)
        final_diagnostics = _load_json(diagnostics_path)
        if final_diagnostics.get("all_parameters_finite") is not True:
            raise FloatingPointError(f"non-finite final parameters: {entry.identity}")
        treatment_by_key[(entry.model_id, entry.seed)] = _treatment(
            training_log_path
        )
        status_by_key[(entry.model_id, entry.seed)] = run_status
        inputs.extend(
            _input(path)
            for path in (
                entry.config,
                root / "status.tsv",
                root / "registry_ingestion.json",
                run_status_path,
                diagnostics_path,
                training_log_path,
            )
        )
        trainings.append(
            {
                "identity": entry.identity,
                "dataset": entry.dataset,
                "model_id": entry.model_id,
                "seed": entry.seed,
                "config": str(entry.config),
                "config_hash": config_hash(config),
                "training_root": str(root),
                "checkpoint_sha256": verified["checkpoint_sha256"],
                "registry_run_id": registry_record["run_id"],
                "generator_parameter_count": run_status[
                    "generator_parameter_count"
                ],
                "discriminator_parameter_count": run_status[
                    "discriminator_parameter_count"
                ],
                "utilization_mean_percent": float(
                    verified["runner"]["utilization_mean_percent"]
                ),
            }
        )

    paired_audits: list[dict[str, Any]] = []
    for seed in (1001, 1002, 1003):
        ee_treatment = treatment_by_key[("ee", seed)]
        eh_treatment = treatment_by_key[("eh_hyp", seed)]
        if ee_treatment != eh_treatment:
            raise ValueError(f"E/E and E/H training treatment differs: seed {seed}")
        ee_status = status_by_key[("ee", seed)]
        eh_status = status_by_key[("eh_hyp", seed)]
        capacity_fields = (
            "generator_parameter_count",
            "discriminator_parameter_count",
            "discriminator_receptive_field_pixels",
            "updates",
        )
        mismatches = {
            field: {"ee": ee_status.get(field), "eh_hyp": eh_status.get(field)}
            for field in capacity_fields
            if ee_status.get(field) != eh_status.get(field)
        }
        if mismatches:
            raise ValueError(
                f"E/E and E/H capacity/update mismatch for seed {seed}: {mismatches}"
            )
        paired_audits.append(
            {
                "seed": seed,
                "logged_treatment_rows": len(ee_treatment),
                "treatment_fields": list(TREATMENT_FIELDS),
                "treatment_exact_match": True,
                "capacity_fields": {
                    field: ee_status[field] for field in capacity_fields
                },
                "capacity_exact_match": True,
            }
        )

    diagnostics: list[dict[str, Any]] = []
    for training in trainings:
        if training["model_id"] == "ee":
            continue
        record = verify_checkpoint_diagnostic(
            diagnostic_root / str(training["identity"]), training
        )
        if record["disposition"] != "PASSED":
            raise ValueError(
                "SN1 requires warning-free checkpoint diagnostics: "
                f"{training['identity']}/{record['disposition']}"
            )
        diagnostics.append(record)
        diagnostic_path = Path(str(record["diagnostic_root"]))
        inputs.extend(
            (
                _input(diagnostic_path / "status.tsv"),
                _input(diagnostic_path / "artifacts/audit_status.json"),
                *(
                    _input(diagnostic_path / "artifacts" / str(name))
                    for name in record["artifacts"]
                ),
            )
        )
    if len(diagnostics) != 3:
        raise ValueError("SN1 stabilization requires three Poincare diagnostics")

    inputs.extend(
        (
            _input(Path(str(pair["amendment"]))),
            *(
                _input(Path(str(record["path"])))
                for record in pair["manifests"].values()
            ),
        )
    )
    result = {
        "schema": SCHEMA,
        "status": "ACCEPTED_FOR_DEVELOPMENT_VALIDATION",
        "created_at_utc": utc_now(),
        "scope": "real_div2k_train_only_stabilization",
        "test_data_accessed": False,
        "validation_data_accessed": False,
        "project": str(project),
        "experiment_root": str(experiment_root),
        "diagnostic_root": str(diagnostic_root),
        "registry": str(registry),
        "pair_verification": pair,
        "trainings": trainings,
        "paired_treatment_and_capacity_audits": paired_audits,
        "checkpoint_diagnostics": diagnostics,
        "inputs": sorted(inputs, key=lambda value: value["path"]),
        "scientific_disposition": (
            "Spectral normalization target 1.0 is stable enough for "
            "development-validation evaluation of the matched E/E and E/H runs."
        ),
    }
    write_json_exclusive(output, result)
    return result


def verify_gate(path: Path) -> dict[str, Any]:
    """Verify an immutable gate and every file it binds."""

    path = path.resolve()
    value = _load_json(path)
    required = {
        "schema": SCHEMA,
        "status": "ACCEPTED_FOR_DEVELOPMENT_VALIDATION",
        "scope": "real_div2k_train_only_stabilization",
        "test_data_accessed": False,
        "validation_data_accessed": False,
    }
    mismatches = {
        key: {"expected": expected, "actual": value.get(key)}
        for key, expected in required.items()
        if value.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"invalid M4 SN1 stabilization gate: {mismatches}")
    trainings = value.get("trainings")
    diagnostics = value.get("checkpoint_diagnostics")
    if not isinstance(trainings, list) or len(trainings) != 6:
        raise ValueError("M4 SN1 gate does not bind six trainings")
    if not isinstance(diagnostics, list) or len(diagnostics) != 3:
        raise ValueError("M4 SN1 gate does not bind three diagnostics")
    registry = Path(str(value.get("registry", ""))).resolve()
    for training in trainings:
        if not isinstance(training, dict):
            raise ValueError("M4 SN1 gate has an invalid training record")
        config = load_phase1_config(Path(str(training.get("config", ""))))
        verified = verify_registry_ingestion(
            config,
            Path(str(training.get("training_root", ""))),
            registry,
        )
        if verified["run_id"] != training.get("registry_run_id"):
            raise ValueError("M4 SN1 gate registry binding changed")
    inputs = value.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("M4 SN1 gate has no immutable inputs")
    for record in inputs:
        if not isinstance(record, dict):
            raise ValueError("M4 SN1 gate has an invalid input record")
        input_path = Path(str(record.get("path", "")))
        expected = str(record.get("sha256", ""))
        if not input_path.is_file() or sha256_file(input_path) != expected:
            raise ValueError(f"M4 SN1 gate input changed: {input_path}")
    return {
        "status": "PASSED",
        "gate": str(path),
        "gate_sha256": sha256_file(path),
        "training_count": len(trainings),
        "diagnostic_count": len(diagnostics),
        "test_data_accessed": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    record = subparsers.add_parser("record")
    record.add_argument("--project", required=True, type=Path)
    record.add_argument("--experiment-root", required=True, type=Path)
    record.add_argument("--diagnostic-root", required=True, type=Path)
    record.add_argument("--registry", required=True, type=Path)
    record.add_argument("--output", required=True, type=Path)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--gate", required=True, type=Path)
    args = parser.parse_args()
    result = (
        record_gate(
            project=args.project,
            experiment_root=args.experiment_root,
            diagnostic_root=args.diagnostic_root,
            registry=args.registry,
            output=args.output,
        )
        if args.command == "record"
        else verify_gate(args.gate)
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
