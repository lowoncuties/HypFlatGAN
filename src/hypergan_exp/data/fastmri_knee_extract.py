"""Safely retain only CORPD_FBK volumes from the fastMRI knee train archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

import h5py
import numpy as np

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.data.fastmri_knee import ACQUISITION, CROP_SHAPE

ARCHIVE_NAME = "knee_singlecoil_train.tar.xz"
RECEIPT_NAME = f"{ARCHIVE_NAME}.tsv"


class _HashingReader(io.RawIOBase):
    """Minimal read wrapper used to hash compressed bytes during extraction."""

    def __init__(self, stream: BinaryIO) -> None:
        super().__init__()
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        payload = self.stream.read(size)
        self.digest.update(payload)
        return payload

    def readable(self) -> bool:
        return True


def _finish_stream_sha256(stream: _HashingReader) -> str:
    """Drain compressed bytes buffered past the tar end marker before hashing."""

    while stream.read(8 * 1024 * 1024):
        pass
    return stream.digest.hexdigest()


def _read_receipt(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("\t")
        if not separator or not key or key in rows:
            raise ValueError(f"invalid download receipt row in {path}")
        rows[key] = value
    required = {
        "schema": "hypergan-fastmri-download-receipt-v1",
        "label": "knee_singlecoil_train",
        "filename": ARCHIVE_NAME,
    }
    mismatches = {
        key: {"expected": expected, "actual": rows.get(key)}
        for key, expected in required.items()
        if rows.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"train download receipt mismatch: {mismatches}")
    if not rows.get("size_bytes", "").isdigit():
        raise ValueError("download receipt has an invalid archive size")
    expected_sha256 = rows.get("sha256", "")
    if len(expected_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in expected_sha256
    ):
        raise ValueError("download receipt has an invalid archive SHA256")
    return rows


def _safe_member(member: tarfile.TarInfo) -> PurePosixPath:
    name = PurePosixPath(member.name)
    if name.is_absolute() or not name.parts or ".." in name.parts:
        raise ValueError(f"unsafe archive member path: {member.name!r}")
    if member.issym() or member.islnk() or member.isdev() or member.isfifo():
        raise ValueError(f"unsupported archive member type: {member.name!r}")
    if not member.isdir() and not member.isfile():
        raise ValueError(f"unknown archive member type: {member.name!r}")
    return name


def _decode_attribute(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    return str(value)


def _inspect_volume(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as handle:
        acquisition = _decode_attribute(handle.attrs.get("acquisition", ""))
        if "kspace" not in handle or "reconstruction_esc" not in handle:
            raise ValueError(f"fastMRI volume lacks required datasets: {path.name}")
        kspace = handle["kspace"]
        reconstruction = handle["reconstruction_esc"]
        if kspace.ndim != 3 or reconstruction.ndim != 3:
            raise ValueError(f"fastMRI volume has invalid ranks: {path.name}")
        if kspace.shape[0] != reconstruction.shape[0] or kspace.shape[0] <= 0:
            raise ValueError(f"fastMRI volume has inconsistent slices: {path.name}")
        if not np.issubdtype(kspace.dtype, np.complexfloating):
            raise ValueError(f"fastMRI k-space is not complex: {path.name}")
        if not np.issubdtype(reconstruction.dtype, np.floating):
            raise ValueError(f"fastMRI target is not floating point: {path.name}")
        for shape in (kspace.shape[-2:], reconstruction.shape[-2:]):
            if shape[0] < CROP_SHAPE[0] or shape[1] < CROP_SHAPE[1]:
                raise ValueError(f"fastMRI volume is smaller than crop: {path.name}")
        return {
            "acquisition": acquisition,
            "slices": int(kspace.shape[0]),
            "kspace_shape": [int(value) for value in kspace.shape],
            "kspace_dtype": str(kspace.dtype),
            "target_shape": [int(value) for value in reconstruction.shape],
            "target_dtype": str(reconstruction.dtype),
        }


def extract_train_archive(
    *, archive: Path, receipt: Path, output_root: Path
) -> dict[str, Any]:
    """Stream one train archive and persist only eligible development volumes."""

    archive = archive.resolve()
    receipt = receipt.resolve()
    output_root = output_root.resolve()
    if archive.name != ARCHIVE_NAME:
        raise ValueError(f"only {ARCHIVE_NAME} may enter development extraction")
    if output_root.exists():
        raise FileExistsError(f"extraction output already exists: {output_root}")
    if not archive.is_file() or not receipt.is_file():
        raise FileNotFoundError("complete train archive and receipt are required")
    receipt_rows = _read_receipt(receipt)
    if archive.stat().st_size != int(receipt_rows["size_bytes"]):
        raise ValueError("train archive size differs from its download receipt")

    output_root.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output_root.name}.pending.", dir=output_root.parent)
    )
    volumes_root = temporary / "volumes"
    staging_root = temporary / ".staging"
    volumes_root.mkdir()
    staging_root.mkdir()
    started = time.perf_counter()
    completed = False
    inventory: list[dict[str, Any]] = []
    total_hdf5 = 0
    retained_slices = 0
    seen_basenames: set[str] = set()
    compressed_sha256 = ""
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
                        raise ValueError(f"duplicate HDF5 basename: {basename}")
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
                    retained = details["acquisition"] == ACQUISITION
                    if retained:
                        retained_path = volumes_root / basename
                        staged.replace(retained_path)
                        retained_slices += int(details["slices"])
                        inventory.append(
                            {
                                "volume_id": Path(basename).stem,
                                "filename": basename,
                                "size_bytes": retained_path.stat().st_size,
                                **details,
                            }
                        )
                    else:
                        staged.unlink()
                    if total_hdf5 == 1 or total_hdf5 % 25 == 0:
                        print(
                            f"fastMRI train extraction: inspected={total_hdf5} "
                            f"retained={len(inventory)}",
                            flush=True,
                        )
            compressed_sha256 = _finish_stream_sha256(hashing_stream)

        if compressed_sha256 != receipt_rows["sha256"]:
            raise ValueError("train archive SHA256 differs from download receipt")
        if total_hdf5 == 0 or len(inventory) < 2:
            raise ValueError("train archive yielded too few eligible volumes")
        volume_ids = [str(item["volume_id"]) for item in inventory]
        if len(set(volume_ids)) != len(volume_ids):
            raise ValueError("eligible fastMRI volume identifiers are not unique")
        inventory.sort(key=lambda item: str(item["volume_id"]))
        shutil.rmtree(staging_root)
        elapsed = time.perf_counter() - started
        report = {
            "schema": "hypergan-fastmri-train-extraction-v1",
            "status": "COMPLETED",
            "archive_name": ARCHIVE_NAME,
            "archive_size_bytes": archive.stat().st_size,
            "archive_sha256": compressed_sha256,
            "download_receipt_path": str(receipt),
            "download_receipt_sha256": sha256_file(receipt),
            "development_archive_only": True,
            "validation_archive_accessed": False,
            "test_archive_accessed": False,
            "required_acquisition": ACQUISITION,
            "hdf5_members_inspected": total_hdf5,
            "eligible_volumes_retained": len(inventory),
            "eligible_slices_retained": retained_slices,
            "volumes": inventory,
            "elapsed_seconds": elapsed,
            "extractor_source_sha256": sha256_file(Path(__file__).resolve()),
        }
        (temporary / "extraction_status.json").write_text(
            json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.sync()
        temporary.replace(output_root)
        completed = True
        return report
    finally:
        if not completed and temporary.exists():
            failure = temporary.with_name(
                temporary.name + time.strftime(".failed.%Y%m%dT%H%M%SZ", time.gmtime())
            )
            temporary.replace(failure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args()
    result = extract_train_archive(
        archive=args.archive,
        receipt=args.receipt,
        output_root=args.output_root,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
