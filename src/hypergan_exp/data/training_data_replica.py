"""Create a hash-verified local replica of non-test file training data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import IO, Any

import pandas as pd

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.tracking import utc_now

DATASETS = ("div2k", "jsrt_bone")
EXPECTED_UNITS = {"div2k": 800, "jsrt_bone": 191}
EXPECTED_ARCHIVE_BYTES = {"div2k": 3530603713, "jsrt_bone": 5611104882}
EXPECTED_ARCHIVE_SHA256 = {
    "div2k": "9d0b9c463f6e35b6c62cc6a930ee2224f670b34c1df841a57670f9acf0f6c335",
    "jsrt_bone": "d045ba8fd91f1202742229cee404d07b6fc71cd24d86e78e6ee146370870397f",
}
COPY_BUFFER_BYTES = 16 * 1024 * 1024
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def _safe_relative(value: Any) -> Path:
    path = Path(str(value))
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe manifest path: {value!r}")
    return path


def _copy_member(source: IO[bytes], output: Path, expected: str) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with output.open("xb") as stream:
        while block := source.read(COPY_BUFFER_BYTES):
            stream.write(block)
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"archive member differs from frozen manifest: {output}")


def _member_map(
    archive: zipfile.ZipFile, relatives: set[str]
) -> dict[str, zipfile.ZipInfo]:
    result: dict[str, zipfile.ZipInfo] = {}
    members = [member for member in archive.infolist() if not member.is_dir()]
    for relative in sorted(relatives):
        relative_parts = PurePosixPath(relative).parts
        matches = [
            member
            for member in members
            if PurePosixPath(member.filename).parts[-len(relative_parts) :]
            == relative_parts
        ]
        if len(matches) != 1:
            raise ValueError(
                f"archive does not contain one unique manifest path: {relative}"
            )
        result[relative] = matches[0]
    return result


def _failed_path(path: Path) -> Path:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    candidate = path.with_name(f"{path.name}.failed.{stamp}")
    if candidate.exists():
        raise FileExistsError(f"failure quarantine already exists: {candidate}")
    return candidate


def materialize_training_replica(
    *,
    dataset: str,
    archive: Path,
    source_manifest: Path,
    output_data_root: Path,
    output_manifest: Path,
) -> dict[str, Any]:
    """Extract only train/validation members; a test row is never opened."""

    if dataset not in DATASETS:
        raise ValueError(f"unsupported training replica dataset: {dataset}")
    archive = archive.resolve()
    source_manifest = source_manifest.resolve()
    output_data_root = output_data_root.resolve()
    output_manifest = output_manifest.resolve()
    if (
        not archive.is_file()
        or archive.stat().st_size != EXPECTED_ARCHIVE_BYTES[dataset]
    ):
        raise ValueError("training archive is missing or has the wrong byte count")
    archive_digest = sha256_file(archive)
    if archive_digest != EXPECTED_ARCHIVE_SHA256[dataset]:
        raise ValueError("training archive differs from the frozen source checksum")
    if not source_manifest.is_file():
        raise FileNotFoundError(f"source manifest is missing: {source_manifest}")
    if output_data_root.exists() or output_manifest.exists():
        raise FileExistsError("training replica outputs must be new paths")
    source_manifest_digest = sha256_file(source_manifest)
    frame = pd.read_parquet(source_manifest)
    required = {
        "dataset",
        "partition",
        "source_unit_id",
        "source_relpath",
        "target_relpath",
        "source_sha256",
        "target_sha256",
    }
    if not required.issubset(frame.columns):
        raise ValueError("source manifest lacks training payload lineage columns")
    selected = frame[
        (frame["dataset"].astype(str) == dataset)
        & frame["partition"].astype(str).isin(("train", "validation"))
    ].copy()
    if selected["source_unit_id"].isna().any():
        raise ValueError("training replica has a null independent-unit ID")
    if selected["source_unit_id"].astype(str).nunique() != EXPECTED_UNITS[dataset]:
        raise ValueError("training replica has the wrong independent-unit count")
    if (selected["partition"].astype(str) == "test").any():
        raise PermissionError("training replica selected a locked test row")
    expected_hashes: dict[str, str] = {}
    for record in selected.to_dict(orient="records"):
        for path_key, hash_key in (
            ("source_relpath", "source_sha256"),
            ("target_relpath", "target_sha256"),
        ):
            relative = _safe_relative(record[path_key]).as_posix()
            digest = str(record[hash_key]).lower()
            if SHA256_PATTERN.fullmatch(digest) is None:
                raise ValueError(f"manifest has an invalid SHA256 for {relative}")
            previous = expected_hashes.setdefault(relative, digest)
            if previous != digest:
                raise ValueError(f"manifest assigns conflicting hashes: {relative}")

    output_data_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{output_data_root.name}.pending.", dir=output_data_root.parent
        )
    )
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_handle, manifest_pending_text = tempfile.mkstemp(
        prefix=f".{output_manifest.name}.pending.", dir=output_manifest.parent
    )
    # mkstemp returns an open descriptor; close it before copying into the path.
    os.close(manifest_handle)
    manifest_pending = Path(manifest_pending_text)
    manifest_pending.chmod(0o600)
    committed_data = False
    committed_manifest = False
    completed = False
    try:
        with zipfile.ZipFile(archive) as zip_archive:
            members = _member_map(zip_archive, set(expected_hashes))
            for relative, digest in sorted(expected_hashes.items()):
                with zip_archive.open(members[relative]) as source:
                    _copy_member(source, temporary / relative, digest)
        status = {
            "schema": "hypergan-local-training-data-replica-v1",
            "status": "COMPLETED",
            "created_at": utc_now(),
            "dataset": dataset,
            "archive_path": str(archive),
            "archive_sha256": archive_digest,
            "source_manifest_path": str(source_manifest),
            "source_manifest_sha256": source_manifest_digest,
            "training_independent_units": int(
                selected["source_unit_id"].astype(str).nunique()
            ),
            "encoded_files": len(expected_hashes),
            "test_rows_extracted": 0,
            "test_archive_bytes_hashed": True,
            "test_payload_extracted": False,
            "test_payload_decoded": False,
            "test_manifest_metadata_included": dataset == "jsrt_bone",
            "pixels_decoded": False,
        }
        write_json_exclusive(temporary / "replica_status.json", status)
        shutil.copyfile(source_manifest, manifest_pending)
        if sha256_file(manifest_pending) != source_manifest_digest:
            raise ValueError("pending local manifest replica hash mismatch")
        temporary.replace(output_data_root)
        committed_data = True
        manifest_pending.replace(output_manifest)
        committed_manifest = True
        if sha256_file(output_manifest) != source_manifest_digest:
            raise ValueError("local manifest replica hash mismatch")
        completed = True
        return status
    finally:
        if not completed:
            for path, committed in (
                (temporary, temporary.exists()),
                (manifest_pending, manifest_pending.exists()),
                (output_data_root, committed_data and output_data_root.exists()),
                (
                    output_manifest,
                    committed_manifest and output_manifest.exists(),
                ),
            ):
                if committed:
                    path.replace(_failed_path(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--output-data-root", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    args = parser.parse_args()
    result = materialize_training_replica(
        dataset=args.dataset,
        archive=args.archive,
        source_manifest=args.source_manifest,
        output_data_root=args.output_data_root,
        output_manifest=args.output_manifest,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
