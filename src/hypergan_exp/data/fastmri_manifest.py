"""Freeze the full provenance manifest for prepared fastMRI development data."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.data.checksums import sha256_file

DATASET = "fastmri"
PROTOCOL_VERSION = "1.0.0"
REQUIRED_PROTOCOL_COLUMNS = (
    "dataset",
    "protocol_version",
    "sample_id",
    "raw_path_or_uri",
    "raw_sha256",
    "source_unit_id",
    "group_id",
    "patient_id",
    "study_id",
    "series_id",
    "volume_id",
    "slice_index",
    "derivation_parent_id",
    "derivation_type",
    "label_or_stratum",
    "site",
    "scanner",
    "acquisition_protocol",
    "partition",
    "fold",
    "is_original",
    "is_augmented",
    "is_test_visible",
    "license_status",
    "notes",
)
MODEL_COLUMNS = (
    "source_relpath",
    "target_relpath",
    "source_sha256",
    "target_sha256",
    "source_array_sha256",
    "target_array_sha256",
    "width",
    "height",
    "channels",
    "stratum",
)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _canonical_hash(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for raw in frame.to_dict(orient="records"):
        row = {
            key: None if pd.isna(value) else value
            for key, value in raw.items()
        }
        digest.update(
            (
                json.dumps(row, allow_nan=False, separators=(",", ":"), sort_keys=True)
                + "\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def _verify_inputs(
    extraction_root: Path, prepared_root: Path
) -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame]:
    extraction_path = extraction_root / "extraction_status.json"
    preparation_path = prepared_root / "preparation_status.json"
    extraction = _load_json(extraction_path)
    preparation = _load_json(preparation_path)
    required_extraction = {
        "schema": "hypergan-fastmri-train-extraction-v1",
        "status": "COMPLETED",
        "development_archive_only": True,
        "validation_archive_accessed": False,
        "test_archive_accessed": False,
        "required_acquisition": "CORPD_FBK",
    }
    required_preparation = {
        "schema": "hypergan-fastmri-development-preparation-v1",
        "status": "COMPLETED",
        "dataset": DATASET,
        "acquisition": "CORPD_FBK",
        "volume_disjoint": True,
        "locked_official_validation_archive_accessed": False,
        "challenge_test_archive_accessed": False,
    }
    for name, document, required in (
        ("extraction", extraction, required_extraction),
        ("preparation", preparation, required_preparation),
    ):
        mismatches = {
            key: {"expected": expected, "actual": document.get(key)}
            for key, expected in required.items()
            if document.get(key) != expected
        }
        if mismatches:
            raise ValueError(f"invalid fastMRI {name} status: {mismatches}")
    manifest_path = prepared_root / str(preparation.get("manifest_path", ""))
    if not manifest_path.is_file() or sha256_file(manifest_path) != preparation.get(
        "manifest_sha256"
    ):
        raise ValueError("prepared fastMRI manifest differs from its status")
    frame = pd.read_parquet(manifest_path)
    required_columns = {
        "dataset",
        "sample_id",
        "source_unit_id",
        "group_id",
        "volume_id",
        "slice_index",
        "source_relpath",
        "target_relpath",
        "source_sha256",
        "target_sha256",
        "source_array_sha256",
        "target_array_sha256",
        "partition",
        "derivation_type",
    }
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"prepared fastMRI manifest lacks columns: {missing}")
    if set(frame["dataset"].astype(str)) != {DATASET}:
        raise ValueError("prepared manifest has the wrong dataset")
    return extraction, preparation, frame


def freeze_manifest(
    *, extraction_root: Path, prepared_root: Path, output_root: Path
) -> dict[str, Any]:
    """Bind raw HDF5 volumes and explicit unknown fields without test access."""

    extraction_root = extraction_root.resolve()
    prepared_root = prepared_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"fastMRI manifest output already exists: {output_root}")
    extraction, preparation, frame = _verify_inputs(extraction_root, prepared_root)
    volume_paths = {
        path.stem: path for path in sorted((extraction_root / "volumes").glob("*.h5"))
    }
    expected_volumes = set(frame["volume_id"].astype(str))
    if set(volume_paths) != expected_volumes:
        raise ValueError("prepared manifest and extracted volume inventory differ")

    started = time.perf_counter()
    raw_hashes: dict[str, str] = {}
    for index, volume_id in enumerate(sorted(volume_paths), start=1):
        raw_hashes[volume_id] = sha256_file(volume_paths[volume_id])
        if index == 1 or index % 25 == 0:
            print(
                f"fastMRI manifest freeze: hashed={index}/{len(volume_paths)}",
                flush=True,
            )

    enriched = frame.copy()
    enriched["protocol_version"] = PROTOCOL_VERSION
    enriched["raw_path_or_uri"] = enriched["volume_id"].map(
        lambda value: str(volume_paths[str(value)])
    )
    enriched["raw_sha256"] = enriched["volume_id"].map(raw_hashes)
    enriched["patient_id"] = None
    enriched["study_id"] = None
    enriched["series_id"] = None
    enriched["derivation_parent_id"] = enriched["volume_id"]
    enriched["label_or_stratum"] = "CORPD_FBK"
    enriched["site"] = None
    enriched["scanner"] = None
    enriched["acquisition_protocol"] = "CORPD_FBK"
    enriched["is_augmented"] = False
    enriched["is_test_visible"] = False
    enriched["license_status"] = "authorized_restricted_fastmri_dsa"
    enriched["notes"] = (
        "patient/study/series/site/scanner unavailable; volume-disjoint claim only"
    )
    ordered_columns = (*REQUIRED_PROTOCOL_COLUMNS, *MODEL_COLUMNS)
    missing_after = sorted(set(ordered_columns) - set(enriched.columns))
    if missing_after:
        raise ValueError(f"final fastMRI manifest lacks columns: {missing_after}")
    enriched = enriched.loc[:, ordered_columns].sort_values("sample_id").reset_index(
        drop=True
    )
    if enriched["sample_id"].duplicated().any():
        raise ValueError("final fastMRI manifest repeats sample IDs")
    if int(enriched.groupby("volume_id")["partition"].nunique().max()) != 1:
        raise ValueError("final fastMRI manifest crosses volume partitions")
    if enriched.loc[
        :, ["patient_id", "study_id", "series_id", "site", "scanner"]
    ].notna().any().any():
        raise ValueError("unknown fastMRI identity fields must remain explicit nulls")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.pending.", dir=output_root.parent)
    )
    completed = False
    try:
        parquet_path = temporary / "development_manifest.parquet"
        csv_path = temporary / "development_manifest.csv"
        enriched.to_parquet(parquet_path, index=False)
        enriched.to_csv(csv_path, index=False)
        volume_hash_path = temporary / "raw_volume_hashes.json"
        volume_hash_path.write_text(
            json.dumps(raw_hashes, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        counts = {
            str(key): int(value)
            for key, value in enriched["partition"].value_counts().sort_index().items()
        }
        volume_counts = {
            str(key): int(value)
            for key, value in (
                enriched.groupby("partition")["volume_id"].nunique().items()
            )
        }
        card_path = temporary / "dataset_card.md"
        card_path.write_text(
            "# fastMRI knee development dataset card\n\n"
            "- Dataset: official fastMRI emulated single-coil knee training archive\n"
            "- Acquisition retained: `CORPD_FBK`\n"
            "- Storage unit: HDF5 volume and derived PNG slice pair\n"
            "- Split/inference unit: volume\n"
            "- Patient-disjointness claimed: no\n"
            "- Generalization claim: volume-disjoint fastMRI knee reconstruction\n"
            f"- Volumes: {len(volume_paths)}\n"
            f"- Slices: {len(enriched)}\n"
            f"- Partition volumes: `{json.dumps(volume_counts, sort_keys=True)}`\n"
            f"- Partition slices: `{json.dumps(counts, sort_keys=True)}`\n"
            "- Official validation/test payload accessed: no\n"
            "- Redistribution: restricted by the applicable fastMRI agreement\n",
            encoding="utf-8",
        )
        elapsed = time.perf_counter() - started
        status = {
            "schema": "hypergan-fastmri-development-manifest-v2",
            "status": "FROZEN",
            "dataset": DATASET,
            "protocol_version": PROTOCOL_VERSION,
            "manifest_path": "development_manifest.parquet",
            "manifest_sha256": sha256_file(parquet_path),
            "logical_manifest_sha256": _canonical_hash(enriched),
            "csv_sha256": sha256_file(csv_path),
            "raw_volume_hashes_sha256": sha256_file(volume_hash_path),
            "dataset_card_sha256": sha256_file(card_path),
            "rows": len(enriched),
            "volumes": len(volume_paths),
            "partition_slices": counts,
            "partition_volumes": volume_counts,
            "volume_disjoint": True,
            "patient_disjoint_claimed": False,
            "unknown_identity_fields_explicit_null": True,
            "official_validation_payload_accessed": False,
            "challenge_test_payload_accessed": False,
            "source_archive_sha256": extraction["archive_sha256"],
            "extraction_status_sha256": sha256_file(
                extraction_root / "extraction_status.json"
            ),
            "preparation_status_sha256": sha256_file(
                prepared_root / "preparation_status.json"
            ),
            "normalization_sha256": preparation["normalization_sha256"],
            "source_sha256": sha256_file(Path(__file__).resolve()),
            "elapsed_seconds": elapsed,
        }
        (temporary / "manifest_status.json").write_text(
            json.dumps(status, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output_root)
        completed = True
        return status
    finally:
        if not completed and temporary.exists():
            temporary.replace(
                temporary.with_name(
                    temporary.name
                    + time.strftime(".failed.%Y%m%dT%H%M%SZ", time.gmtime())
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extraction-root", required=True, type=Path)
    parser.add_argument("--prepared-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    result = freeze_manifest(
        extraction_root=args.extraction_root,
        prepared_root=args.prepared_root,
        output_root=args.output_root,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
