"""One-shot preparation of frozen official fastMRI validation volumes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from hypergan_exp.data.checksums import canonical_pixel_sha256, sha256_file
from hypergan_exp.data.fastmri_knee import (
    ACQUISITION,
    CROP_SHAPE,
    NORMALIZATION_LOWER,
    quantize_pair,
    zero_filled_input,
)
from hypergan_exp.data.fastmri_knee_extract import (
    _finish_stream_sha256,
    _HashingReader,
    _inspect_volume,
    _safe_member,
)
from hypergan_exp.data.fastmri_knee_prepare import _save_png, _target_slice
from hypergan_exp.fastmri_final_protocol import (
    authorize_locked_data_access as authorize_legacy_locked_data_access,
)
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.tracking import utc_now

MANIFEST_COLUMNS = (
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
POST_M4_FINAL_FREEZE_SCHEMA = "hypergan-post-m4-generator-final-evaluation-freeze-v1"


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _authorize_locked_data_access(*, freeze: Path) -> dict[str, Any]:
    if _load_json(freeze).get("schema") == POST_M4_FINAL_FREEZE_SCHEMA:
        from hypergan_exp.post_m4_final_protocol import (
            authorize_fastmri_data_access,
        )

        return authorize_fastmri_data_access(freeze=freeze)
    return authorize_legacy_locked_data_access(freeze=freeze)


def _canonical_hash(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for raw in frame.to_dict(orient="records"):
        row = {key: None if pd.isna(value) else value for key, value in raw.items()}
        digest.update(
            (
                json.dumps(row, allow_nan=False, separators=(",", ":"), sort_keys=True)
                + "\n"
            ).encode("utf-8")
        )
    return digest.hexdigest()


def prepare_locked_validation(*, freeze: Path) -> dict[str, Any]:
    """Authorize once, then decode and materialize the official validation set."""

    freeze = freeze.resolve()
    authorization = _authorize_locked_data_access(freeze=freeze)
    archive_binding = authorization["archive"]
    archive = Path(str(archive_binding["path"])).resolve()
    output_root = Path(str(authorization["output_root"])).resolve()
    ledger_root = Path(str(authorization["ledger_root"])).resolve()
    prepared = authorization["training_prepared_data"]
    if not isinstance(prepared, dict):
        raise ValueError("fastMRI authorization lacks training normalization binding")
    normalization_path = Path(str(prepared.get("normalization_path", ""))).resolve()
    if not normalization_path.is_file() or sha256_file(
        normalization_path
    ) != prepared.get("normalization_sha256"):
        raise ValueError("fastMRI training normalization changed")
    normalization = _load_json(normalization_path)
    if (
        normalization.get("schema") != "hypergan-fastmri-training-normalization-v1"
        or normalization.get("status") != "FROZEN"
        or normalization.get("locked_official_validation_archive_accessed") is not False
    ):
        raise ValueError("invalid fastMRI training-only normalization")
    upper = float(normalization.get("upper", 0.0))
    if not np.isfinite(upper) or upper <= NORMALIZATION_LOWER:
        raise ValueError("invalid frozen fastMRI normalization upper bound")

    ledger_root.mkdir(parents=True, exist_ok=True)
    if tuple(ledger_root.glob("locked_data_access.*.json")):
        raise PermissionError("locked fastMRI data already has an access attempt")
    attempt_id = authorization["freeze_sha256"][:12]
    started_path = ledger_root / f"locked_data_access.{attempt_id}.started.json"
    completed_path = ledger_root / f"locked_data_access.{attempt_id}.completed.json"
    failed_path = ledger_root / f"locked_data_access.{attempt_id}.failed.json"
    started = {
        "schema": "hypergan-fastmri-locked-data-access-v1",
        "status": "STARTED",
        "start_time": utc_now(),
        "freeze_path": str(freeze),
        "freeze_sha256": authorization["freeze_sha256"],
        "archive_path": str(archive),
        "archive_declared_sha256": archive_binding["declared_sha256"],
        "output_root": str(output_root),
        "test_payload_decoding_started": False,
    }
    write_json_exclusive(started_path, started)

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.pending.", dir=output_root.parent)
    )
    staging_root = temporary / ".staging"
    volumes_root = temporary / "volumes"
    staging_root.mkdir()
    volumes_root.mkdir()
    completed = False
    started_clock = time.perf_counter()
    total_hdf5 = 0
    retained_slices = 0
    inventory: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    seen_basenames: set[str] = set()
    try:
        with archive.open("rb") as raw_stream:
            hashing_stream = _HashingReader(raw_stream)
            with tarfile.open(fileobj=hashing_stream, mode="r|xz") as stream:
                for member in stream:
                    safe_name = _safe_member(member)
                    if member.isdir() or safe_name.suffix.lower() != ".h5":
                        continue
                    basename = safe_name.name
                    if basename in seen_basenames:
                        raise ValueError(f"duplicate locked HDF5 basename: {basename}")
                    seen_basenames.add(basename)
                    total_hdf5 += 1
                    source = stream.extractfile(member)
                    if source is None:
                        raise ValueError(f"cannot read archive member: {member.name}")
                    staged = staging_root / basename
                    with staged.open("xb") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)
                    if staged.stat().st_size != member.size:
                        raise ValueError(f"short archive extraction: {member.name}")
                    details = _inspect_volume(staged)
                    if details["acquisition"] != ACQUISITION:
                        staged.unlink()
                        continue
                    volume_id = staged.stem
                    retained_path = volumes_root / basename
                    staged.replace(retained_path)
                    raw_sha256 = sha256_file(retained_path)
                    inventory.append(
                        {
                            "volume_id": volume_id,
                            "filename": basename,
                            "size_bytes": retained_path.stat().st_size,
                            "raw_sha256": raw_sha256,
                            **details,
                        }
                    )
                    with h5py.File(retained_path, "r") as handle:
                        kspaces = handle["kspace"]
                        targets = handle["reconstruction_esc"]
                        for slice_index in range(int(kspaces.shape[0])):
                            target_float = _target_slice(targets, slice_index)
                            source_float, _mask = zero_filled_input(
                                np.asarray(kspaces[slice_index]),
                                volume_id=volume_id,
                                slice_index=slice_index,
                            )
                            source_u8, target_u8 = quantize_pair(
                                source_float,
                                target_float,
                                lower=NORMALIZATION_LOWER,
                                upper=upper,
                            )
                            sample_id = f"{volume_id}-slice{slice_index:03d}"
                            source_relative = Path(
                                "images",
                                "test",
                                "source",
                                volume_id,
                                f"{slice_index:03d}.png",
                            )
                            target_relative = Path(
                                "images",
                                "test",
                                "target",
                                volume_id,
                                f"{slice_index:03d}.png",
                            )
                            source_sha256 = _save_png(
                                temporary / source_relative, source_u8
                            )
                            target_sha256 = _save_png(
                                temporary / target_relative, target_u8
                            )
                            rows.append(
                                {
                                    "dataset": "fastmri",
                                    "protocol_version": "1.0.0",
                                    "sample_id": sample_id,
                                    "raw_path_or_uri": str(
                                        output_root / "volumes" / basename
                                    ),
                                    "raw_sha256": raw_sha256,
                                    "source_unit_id": sample_id,
                                    "group_id": volume_id,
                                    "patient_id": None,
                                    "study_id": None,
                                    "series_id": None,
                                    "volume_id": volume_id,
                                    "slice_index": slice_index,
                                    "derivation_parent_id": volume_id,
                                    "derivation_type": (
                                        "mask4_cf0.08_seed271828_ifft2c_magnitude_"
                                        "crop320_global_train_p99.5_u8"
                                    ),
                                    "label_or_stratum": ACQUISITION,
                                    "site": None,
                                    "scanner": None,
                                    "acquisition_protocol": ACQUISITION,
                                    "partition": "test",
                                    "fold": -1,
                                    "is_original": False,
                                    "is_augmented": False,
                                    "is_test_visible": False,
                                    "license_status": (
                                        "authorized_restricted_fastmri_dsa"
                                    ),
                                    "notes": (
                                        "official validation; patient/study/series/"
                                        "site/scanner unavailable"
                                    ),
                                    "source_relpath": source_relative.as_posix(),
                                    "target_relpath": target_relative.as_posix(),
                                    "source_sha256": source_sha256,
                                    "target_sha256": target_sha256,
                                    "source_array_sha256": (
                                        canonical_pixel_sha256(source_u8)
                                    ),
                                    "target_array_sha256": (
                                        canonical_pixel_sha256(target_u8)
                                    ),
                                    "width": CROP_SHAPE[1],
                                    "height": CROP_SHAPE[0],
                                    "channels": 1,
                                    "stratum": ACQUISITION,
                                }
                            )
                            retained_slices += 1
                    if total_hdf5 == 1 or total_hdf5 % 25 == 0:
                        print(
                            "fastMRI locked preparation: "
                            f"inspected={total_hdf5} retained={len(inventory)} "
                            f"slices={retained_slices}",
                            flush=True,
                        )
            archive_sha256 = _finish_stream_sha256(hashing_stream)
        if archive_sha256 != archive_binding["declared_sha256"]:
            raise ValueError("locked validation archive SHA256 differs from freeze")
        if not inventory or not rows:
            raise ValueError("locked validation archive yielded no eligible data")
        volume_ids = [str(item["volume_id"]) for item in inventory]
        if len(set(volume_ids)) != len(volume_ids):
            raise ValueError("locked validation volume IDs are not unique")
        shutil.rmtree(staging_root)
        frame = pd.DataFrame(rows).loc[:, MANIFEST_COLUMNS]
        frame = frame.sort_values("sample_id").reset_index(drop=True)
        if frame["sample_id"].duplicated().any():
            raise ValueError("locked fastMRI manifest repeats slice identifiers")
        manifest_path = temporary / "locked_validation_manifest.parquet"
        csv_path = temporary / "locked_validation_manifest.csv"
        frame.to_parquet(manifest_path, index=False)
        frame.to_csv(csv_path, index=False)
        inventory_path = temporary / "locked_volume_inventory.json"
        inventory_path.write_text(
            json.dumps(inventory, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        elapsed = time.perf_counter() - started_clock
        status = {
            "schema": "hypergan-fastmri-locked-validation-preparation-v1",
            "status": "COMPLETED",
            "dataset": "fastmri",
            "partition": "test",
            "freeze_path": str(freeze),
            "freeze_sha256": authorization["freeze_sha256"],
            "archive_sha256": archive_sha256,
            "download_receipt_sha256": archive_binding["receipt_sha256"],
            "training_normalization_path": str(normalization_path),
            "training_normalization_sha256": sha256_file(normalization_path),
            "normalization_lower": NORMALIZATION_LOWER,
            "normalization_upper": upper,
            "eligible_volumes": len(inventory),
            "eligible_slices": len(frame),
            "all_eligible_official_validation_slices_included": True,
            "volume_disjoint_with_development_claimed": True,
            "patient_disjoint_claimed": False,
            "unknown_identity_fields_explicit_null": True,
            "manifest_path": manifest_path.name,
            "manifest_sha256": sha256_file(manifest_path),
            "logical_manifest_sha256": _canonical_hash(frame),
            "csv_sha256": sha256_file(csv_path),
            "volume_inventory_sha256": sha256_file(inventory_path),
            "test_outcomes_inspected_during_preparation": False,
            "challenge_test_payload_accessed": False,
            "elapsed_seconds": elapsed,
            "source_sha256": sha256_file(Path(__file__).resolve()),
        }
        status_path = temporary / "locked_preparation_status.json"
        status_path.write_text(
            json.dumps(status, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.sync()
        temporary.replace(output_root)
        completed = True
        write_json_exclusive(
            completed_path,
            {
                **started,
                "status": "COMPLETED",
                "end_time": utc_now(),
                "test_payload_decoding_started": True,
                "preparation_status_path": str(
                    output_root / "locked_preparation_status.json"
                ),
                "preparation_status_sha256": sha256_file(
                    output_root / "locked_preparation_status.json"
                ),
            },
        )
        return status
    except Exception as error:
        write_json_exclusive(
            failed_path,
            {
                **started,
                "status": "FAILED",
                "end_time": utc_now(),
                "failure_type": type(error).__name__,
                "failure_message": str(error),
                "test_payload_decoding_may_have_started": True,
            },
        )
        raise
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
    parser.add_argument("--freeze", required=True, type=Path)
    args = parser.parse_args()
    result = prepare_locked_validation(freeze=args.freeze)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
