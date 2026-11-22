"""Materialize dataset-specific locked tests after the pre-training freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import IO, Any

import pandas as pd

from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.data.real_manifest import MANIFEST_COLUMNS
from hypergan_exp.frozen_test_materialization import (
    begin_materialization,
    complete_materialization,
    fail_materialization,
)
from hypergan_exp.io import write_text_exclusive

DIV2K_DATASET = "div2k"
LODOPAB_DATASET = "lodopab_ct_exploratory"
COPY_BUFFER_BYTES = 16 * 1024 * 1024


def _failure_path(path: Path) -> Path:
    return path.with_name(
        path.name + time.strftime(".failed.%Y%m%dT%H%M%SZ", time.gmtime())
    )


def _sealed_sources(binding: dict[str, Any]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for item in binding["sealed_test_sources"]:
        path = Path(str(item["path"])).resolve()
        if path.name in result:
            raise ValueError(f"sealed test lock repeats basename: {path.name}")
        if sha256_file(path) != str(item["sha256"]):
            raise ValueError(f"sealed test source changed: {path}")
        result[path.name] = path
    return result


def _archive_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    result: dict[str, zipfile.ZipInfo] = {}
    for member in archive.infolist():
        if member.is_dir():
            continue
        name = PurePosixPath(member.filename)
        if name.is_absolute() or ".." in name.parts or not name.name:
            raise ValueError(f"unsafe locked archive member: {member.filename!r}")
        if name.name in result:
            raise ValueError(f"locked archive repeats basename: {name.name}")
        result[name.name] = member
    return result


def _copy_stream(source: IO[bytes], output: Path) -> str:
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with output.open("xb") as target:
        while block := source.read(COPY_BUFFER_BYTES):
            target.write(block)
            digest.update(block)
    return digest.hexdigest()


def _png_info(path: Path) -> tuple[int, int, int]:
    """Read only the fixed PNG signature/IHDR metadata, never image pixels."""

    with path.open("rb") as stream:
        header = stream.read(33)
    if len(header) != 33 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"invalid PNG signature: {path}")
    length, chunk = struct.unpack(">I4s", header[8:16])
    if length != 13 or chunk != b"IHDR":
        raise ValueError(f"PNG lacks a canonical first IHDR chunk: {path}")
    width, height, bit_depth, colour_type = struct.unpack(">IIBB", header[16:26])
    if width <= 0 or height <= 0 or bit_depth != 8 or colour_type != 2:
        raise ValueError(f"DIV2K image is not 8-bit RGB: {path}")
    return width, height, 3


def materialize_div2k(*, freeze: Path) -> dict[str, Any]:
    """Extract the 100 official validation PNG files without pixel decoding."""

    authorization = begin_materialization(freeze=freeze, dataset=DIV2K_DATASET)
    binding = authorization["binding"]
    temporary: Path | None = None
    try:
        sources = _sealed_sources(binding)
        archive_path = sources.get("DIV2K_valid_HR.zip")
        if archive_path is None:
            raise ValueError("DIV2K sealed lock lacks DIV2K_valid_HR.zip")
        data_root = Path(str(binding["expected_test_data_root"])).resolve()
        manifest = Path(str(binding["expected_test_manifest_path"])).resolve()
        leakage = Path(str(binding["expected_leakage_report_path"])).resolve()
        data_root.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{data_root.name}.pending.", dir=data_root.parent)
        )
        expected_ids = {f"{index:04d}" for index in range(801, 901)}
        expected_names = {f"{sample_id}.png" for sample_id in expected_ids}
        rows: list[dict[str, Any]] = []
        with zipfile.ZipFile(archive_path) as archive:
            members = _archive_members(archive)
            if set(members) != expected_names:
                raise ValueError(
                    "DIV2K validation archive inventory differs from IDs 0801--0900"
                )
            for name in sorted(expected_names):
                target = temporary / "DIV2K_valid_HR" / name
                with archive.open(members[name]) as source:
                    digest = _copy_stream(source, target)
                width, height, channels = _png_info(target)
                relative = target.relative_to(temporary).as_posix()
                sample_id = Path(name).stem
                rows.append(
                    {
                        "dataset": DIV2K_DATASET,
                        "sample_id": sample_id,
                        "source_unit_id": sample_id,
                        "source_relpath": relative,
                        "target_relpath": relative,
                        "source_sha256": digest,
                        "target_sha256": digest,
                        "width": width,
                        "height": height,
                        "channels": channels,
                        "stratum": "natural_image",
                        "partition": "test",
                        "fold": -1,
                        "is_original": True,
                        "is_test_visible": False,
                    }
                )
        frame = pd.DataFrame(rows).loc[:, (*MANIFEST_COLUMNS, "is_test_visible")]
        training = pd.read_parquet(binding["training_manifest_path"])
        required_training = {"source_unit_id", "source_sha256", "target_sha256"}
        if not required_training.issubset(training.columns):
            raise ValueError("DIV2K final-training manifest lacks lineage columns")
        if set(training["source_unit_id"].astype(str)) & expected_ids:
            raise ValueError("DIV2K source ID crosses final train and test")
        train_hashes = set(training["source_sha256"].astype(str)) | set(
            training["target_sha256"].astype(str)
        )
        test_hashes = set(frame["source_sha256"].astype(str))
        if train_hashes & test_hashes:
            raise ValueError("exact DIV2K payload crosses final train and test")
        temporary.replace(data_root)
        temporary = None
        manifest.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(manifest, index=False)
        write_text_exclusive(
            leakage,
            "# DIV2K locked-test leakage gate\n\n"
            "- Official validation image IDs: 0801--0900\n"
            "- Test independent units: 100\n"
            "- Source IDs crossing final train/test: 0\n"
            "- Exact encoded images crossing final train/test: 0\n"
            "- Pixels decoded: no (PNG IHDR metadata only)\n"
            "- Model inference or quality metrics: no\n"
            "- Visualization: no\n",
        )
        return complete_materialization(freeze=freeze, dataset=DIV2K_DATASET)
    except Exception as error:
        try:
            fail_materialization(
                freeze=freeze,
                dataset=DIV2K_DATASET,
                reason=f"{type(error).__name__}: {error}",
            )
        except Exception:
            pass
        if temporary is not None and temporary.exists():
            temporary.replace(_failure_path(temporary))
        raise


def _extract_exact_archive(
    archive_path: Path, expected_names: set[str], output_root: Path
) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        members = _archive_members(archive)
        if set(members) != expected_names:
            raise ValueError(
                f"locked archive inventory mismatch: {archive_path.name}; "
                f"expected={len(expected_names)}, actual={len(members)}"
            )
        for name in sorted(expected_names):
            with archive.open(members[name]) as source:
                _copy_stream(source, output_root / name)


def _write_lodopab_extraction_status(
    *, root: Path, training_freeze_sha256: str
) -> None:
    write_text_exclusive(
        root / "extraction_status.tsv",
        "status\tCOMPLETED\n"
        "dataset\tLoDoPaB-CT\n"
        "version\t1.0.0\n"
        "partitions\ttest\n"
        "test_payload_extracted\ttrue\n"
        f"training_freeze_sha256\t{training_freeze_sha256}\n",
    )


def materialize_lodopab(*, freeze: Path) -> dict[str, Any]:
    """Extract and reconstruct the fixed LoDoPaB test partition once."""

    authorization = begin_materialization(freeze=freeze, dataset=LODOPAB_DATASET)
    binding = authorization["binding"]
    freeze_sha256 = str(authorization["training_freeze_sha256"])
    temporary: Path | None = None
    try:
        sources = _sealed_sources(binding)
        required = {
            "observation_test.zip",
            "ground_truth_test.zip",
            "patient_ids_rand_test.csv",
        }
        if not required.issubset(sources):
            raise ValueError("LoDoPaB sealed lock lacks a required test source")
        data_root = Path(str(binding["expected_test_data_root"])).resolve()
        manifest = Path(str(binding["expected_test_manifest_path"])).resolve()
        leakage = Path(str(binding["expected_leakage_report_path"])).resolve()
        data_root.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{data_root.name}.pending.", dir=data_root.parent)
        )
        extraction = temporary / "raw"
        extraction.mkdir()
        shard_names = {f"{index:03d}.hdf5" for index in range(28)}
        _extract_exact_archive(
            sources["observation_test.zip"],
            {f"observation_test_{name}" for name in shard_names},
            extraction,
        )
        _extract_exact_archive(
            sources["ground_truth_test.zip"],
            {f"ground_truth_test_{name}" for name in shard_names},
            extraction,
        )
        shutil.copyfile(
            sources["patient_ids_rand_test.csv"],
            extraction / "patient_ids_rand_test.csv",
        )
        _write_lodopab_extraction_status(
            root=extraction, training_freeze_sha256=freeze_sha256
        )

        # Imported lazily so DIV2K/JSRT materialization does not require ASTRA/ODL.
        from hypergan_exp.data.lodopab_fbp import derive_fbp
        from hypergan_exp.data.lodopab_manifest import freeze_test_manifest

        derivation = temporary / "fbp"
        derive_fbp(
            input_root=extraction,
            output_root=derivation,
            partition="test",
            backend="astra_cpu",
            maximum_shards=None,
            locked_test_context={
                "status": "AUTHORIZED_AND_STARTED",
                "training_freeze_sha256": freeze_sha256,
            },
        )
        freeze_test_manifest(
            data_root=temporary,
            extraction_root=extraction,
            test_root=derivation,
            training_manifest=Path(str(binding["training_manifest_path"])),
            output=manifest,
            leakage_report=leakage,
            training_freeze_sha256=freeze_sha256,
        )
        temporary.replace(data_root)
        temporary = None
        return complete_materialization(freeze=freeze, dataset=LODOPAB_DATASET)
    except Exception as error:
        try:
            fail_materialization(
                freeze=freeze,
                dataset=LODOPAB_DATASET,
                reason=f"{type(error).__name__}: {error}",
            )
        except Exception:
            pass
        if temporary is not None and temporary.exists():
            temporary.replace(_failure_path(temporary))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=(DIV2K_DATASET, LODOPAB_DATASET))
    parser.add_argument("--freeze", required=True, type=Path)
    args = parser.parse_args()
    if args.dataset == DIV2K_DATASET:
        result = materialize_div2k(freeze=args.freeze)
    else:
        result = materialize_lodopab(freeze=args.freeze)
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
