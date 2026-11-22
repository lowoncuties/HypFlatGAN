"""Prepare final training metadata and materialize locked file-based tests."""

from __future__ import annotations

import argparse
import json
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from hypergan_exp.confirmatory_training_protocol import TRAINING_UNIT_COUNTS
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.data.training_data_replica import (
    SHA256_PATTERN,
    _copy_member,
    _failed_path,
    _member_map,
    _safe_relative,
)
from hypergan_exp.frozen_test_materialization import (
    begin_materialization,
    complete_materialization,
    fail_materialization,
)
from hypergan_exp.io import write_json_exclusive, write_text_exclusive
from hypergan_exp.tracking import utc_now

TRAINING_SCHEMA = "hypergan-confirmatory-training-manifest-derivation-v1"
FILE_TEST_DATASETS = ("jsrt_bone",)
JSRT_CLINICAL_METADATA_NAME = "jsrt_clinical_metadata_v1.csv"
JSRT_PIXEL_SPACING_MM = 0.175
JSRT_SOURCE_COHORT_SIZE = 247
JSRT_STATE_COUNTS = {"malignant": 100, "benign": 54, "non-nodule": 93}


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    required = {"dataset", "partition", "source_unit_id"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"manifest lacks required columns {missing}: {path}")
    return frame


def _unit_column(dataset: str) -> str:
    return "patient_id" if dataset == "lodopab_ct_exploratory" else "source_unit_id"


def _normalize_jsrt_clinical_metadata(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate the published JSRT nodule metadata and minimize its fields."""

    required = {
        "study_id",
        "subtlety",
        "size",
        "x",
        "y",
        "state",
        "position",
        "diagnosis",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"JSRT clinical metadata lacks columns {missing}")
    if len(frame) != JSRT_SOURCE_COHORT_SIZE:
        raise ValueError(
            f"JSRT clinical metadata must contain 247 rows, found {len(frame)}"
        )
    clinical = frame.loc[:, sorted(required)].copy()
    clinical["source_unit_id"] = (
        clinical["study_id"].astype(str).map(lambda value: Path(value).stem)
    )
    if clinical["source_unit_id"].duplicated().any() or not bool(
        clinical["source_unit_id"].str.fullmatch(r"JPC(?:LN|NN)\d{3}").all()
    ):
        raise ValueError("JSRT clinical metadata has duplicate or malformed study IDs")
    states = clinical["state"].astype(str)
    if states.value_counts().to_dict() != JSRT_STATE_COUNTS:
        raise ValueError("JSRT clinical metadata has unexpected pathology counts")
    nodule = states.isin(("malignant", "benign"))
    numeric = ("subtlety", "size", "x", "y")
    for column in numeric:
        clinical[column] = pd.to_numeric(clinical[column], errors="coerce")
        values = clinical.loc[nodule, column].to_numpy(float)
        if len(values) != int(nodule.sum()) or not bool(pd.notna(values).all()):
            raise ValueError(f"JSRT nodule metadata has missing {column}")
        if clinical.loc[~nodule, column].notna().any():
            raise ValueError(f"JSRT normal records unexpectedly contain {column}")
    if not bool(clinical.loc[nodule, "subtlety"].between(1.0, 5.0).all()):
        raise ValueError("JSRT nodule subtlety is outside [1,5]")
    if not bool(clinical.loc[nodule, "size"].between(5.0, 60.0).all()):
        raise ValueError("JSRT nodule diameter is outside [5,60] mm")
    for coordinate in ("x", "y"):
        if not bool(clinical.loc[nodule, coordinate].between(0.0, 2047.0).all()):
            raise ValueError(
                f"JSRT nodule coordinate {coordinate} is outside the image"
            )
    for column in ("position", "diagnosis"):
        if clinical.loc[nodule, column].isna().any():
            raise ValueError(f"JSRT nodule metadata has missing {column}")
    return (
        clinical.assign(
            nodule_present=nodule,
            nodule_pathology=states.replace({"non-nodule": "normal"}),
            nodule_pixel_spacing_mm=JSRT_PIXEL_SPACING_MM,
            nodule_coordinate_origin="upper_left",
        )
        .rename(
            columns={
                "subtlety": "nodule_subtlety",
                "size": "nodule_diameter_mm",
                "x": "nodule_center_x_px",
                "y": "nodule_center_y_px",
                "position": "nodule_anatomical_position",
                "diagnosis": "nodule_diagnosis",
            }
        )
        .loc[
            :,
            [
                "source_unit_id",
                "nodule_present",
                "nodule_pathology",
                "nodule_subtlety",
                "nodule_diameter_mm",
                "nodule_center_x_px",
                "nodule_center_y_px",
                "nodule_anatomical_position",
                "nodule_diagnosis",
                "nodule_pixel_spacing_mm",
                "nodule_coordinate_origin",
            ],
        ]
        .sort_values("source_unit_id", kind="stable")
    )


def _bound_source_by_name(
    sealed_sources: list[dict[str, Any]], name: str
) -> tuple[Path, str]:
    matches = [
        (Path(str(item["path"])).resolve(), str(item["sha256"]))
        for item in sealed_sources
        if Path(str(item["path"])).name == name
    ]
    if len(matches) != 1:
        raise ValueError(f"sealed JSRT inputs do not contain exactly one {name}")
    return matches[0]


def derive_training_manifest(
    *,
    dataset: str,
    development_manifest: Path,
    output: Path,
    lineage_output: Path,
) -> dict[str, Any]:
    """Combine train/validation metadata; never expose or copy a test payload."""

    if dataset not in TRAINING_UNIT_COUNTS:
        raise ValueError(f"unsupported confirmatory dataset: {dataset}")
    if output.exists() or lineage_output.exists():
        raise FileExistsError("refusing to overwrite final-training metadata")
    development_manifest = development_manifest.resolve()
    development = _read(development_manifest)
    if set(development["dataset"].astype(str)) != {dataset}:
        raise ValueError("development manifest has the wrong dataset identity")
    training = development[
        development["partition"].isin(("train", "validation"))
    ].copy()
    training.loc[:, "partition"] = "train"
    training["is_test_visible"] = False
    unit = _unit_column(dataset)
    if unit not in training.columns or training[unit].isna().any():
        raise ValueError(f"{dataset} requires non-null {unit}")
    count = int(training[unit].astype(str).nunique())
    if count != TRAINING_UNIT_COUNTS[dataset]:
        raise ValueError(f"unexpected {dataset} final-training unit count: {count}")
    training = training.sort_values([unit, "source_unit_id"], kind="stable")
    output.parent.mkdir(parents=True, exist_ok=True)
    training.to_parquet(output, index=False)
    result = {
        "schema": TRAINING_SCHEMA,
        "status": "COMPLETED",
        "created_at": utc_now(),
        "dataset": dataset,
        "payload_decoded": False,
        "test_payload_accessed": False,
        "operation": "train_and_validation_metadata_to_final_train",
        "independent_unit_column": unit,
        "development_manifest": str(development_manifest),
        "development_manifest_sha256": sha256_file(development_manifest),
        "training_manifest": str(output.resolve()),
        "training_manifest_sha256": sha256_file(output),
        "training_rows": int(len(training)),
        "training_independent_units": count,
    }
    write_json_exclusive(lineage_output, result)
    return result


def materialize_file_test(
    *,
    freeze: Path,
    dataset: str,
    source_manifest: Path,
    source_archive: Path,
) -> dict[str, Any]:
    """Extract JSRT test images from its bound ZIP without pixel decoding."""

    if dataset not in FILE_TEST_DATASETS:
        raise ValueError("file-test materializer accepts only JSRT")
    authorization = begin_materialization(freeze=freeze, dataset=dataset)
    binding = authorization["binding"]
    source_manifest = source_manifest.resolve()
    source_archive = source_archive.resolve()
    source_digest = sha256_file(source_manifest)
    archive_digest = sha256_file(source_archive)
    sealed_sources = binding["sealed_test_sources"]
    sealed = {str(item["path"]): str(item["sha256"]) for item in sealed_sources}
    clinical_path, clinical_digest = _bound_source_by_name(
        sealed_sources, JSRT_CLINICAL_METADATA_NAME
    )
    if (
        sealed.get(str(source_manifest)) != source_digest
        or sealed.get(str(source_archive)) != archive_digest
        or sha256_file(clinical_path) != clinical_digest
    ):
        fail_materialization(
            freeze=freeze,
            dataset=dataset,
            reason="source manifest/archive was not bound by the sealed test lock",
        )
        raise PermissionError("JSRT sources are not bound by the sealed test lock")
    data_root = Path(str(binding["expected_test_data_root"])).resolve()
    manifest_output = Path(str(binding["expected_test_manifest_path"])).resolve()
    leakage_output = Path(str(binding["expected_leakage_report_path"])).resolve()
    temporary: Path | None = None
    committed: list[Path] = []
    try:
        frame = _read(source_manifest)
        clinical = _normalize_jsrt_clinical_metadata(pd.read_csv(clinical_path))
        manifest_ids = set(frame["source_unit_id"].astype(str))
        clinical_ids = set(clinical["source_unit_id"].astype(str))
        if not manifest_ids.issubset(clinical_ids):
            raise ValueError(
                "JSRT grouped manifest contains IDs absent from clinical metadata"
            )
        manifest_states = frame.loc[:, ["source_unit_id", "stratum"]].merge(
            clinical.loc[:, ["source_unit_id", "nodule_pathology"]],
            on="source_unit_id",
            how="left",
            validate="one_to_one",
        )
        if not bool(
            (
                manifest_states["stratum"].astype(str)
                == manifest_states["nodule_pathology"].astype(str)
            ).all()
        ):
            raise ValueError("JSRT grouped strata differ from clinical pathology")
        test = frame[
            (frame["dataset"].astype(str) == dataset)
            & (frame["partition"].astype(str) == "test")
        ].copy()
        expected_units = int(binding["expected_test_independent_unit_count"])
        if test["source_unit_id"].isna().any():
            raise ValueError("locked source manifest has a null test-unit ID")
        if test["source_unit_id"].astype(str).nunique() != expected_units:
            raise ValueError("locked source manifest has the wrong test-unit count")
        if {"width", "height"}.issubset(test.columns) and not bool(
            ((test["width"] == 2048) & (test["height"] == 2048)).all()
        ):
            raise ValueError(
                "JSRT coordinate analysis requires native 2048x2048 images"
            )
        test = test.merge(
            clinical,
            on="source_unit_id",
            how="left",
            validate="one_to_one",
        )
        if int(test["nodule_present"].sum()) != 31:
            raise ValueError(
                "JSRT outer fold 0 must contain exactly 31 annotated nodules"
            )
        required_payload = {
            "source_relpath",
            "target_relpath",
            "source_sha256",
            "target_sha256",
        }
        if not required_payload.issubset(test.columns):
            raise ValueError("file test manifest lacks encoded payload lineage")
        training = pd.read_parquet(binding["training_manifest_path"])
        required_training = {
            "source_unit_id",
            "source_sha256",
            "target_sha256",
        }
        if not required_training.issubset(training.columns):
            raise ValueError("JSRT final-training manifest lacks payload lineage")
        if set(training["source_unit_id"].astype(str)) & set(
            test["source_unit_id"].astype(str)
        ):
            raise ValueError("JSRT radiograph ID crosses final train and test")
        train_hashes = set(training["source_sha256"].astype(str)) | set(
            training["target_sha256"].astype(str)
        )
        test_hashes = set(test["source_sha256"].astype(str)) | set(
            test["target_sha256"].astype(str)
        )
        if train_hashes & test_hashes:
            raise ValueError("exact encoded payload crosses final train and test")
        data_root.parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{data_root.name}.pending.", dir=data_root.parent)
        )
        temporary_data = temporary / "data"
        temporary_data.mkdir()
        temporary_manifest = temporary / "manifest.parquet"
        temporary_leakage = temporary / "leakage_report.md"
        copied: dict[str, str] = {}
        for row in test.to_dict(orient="records"):
            for path_key, hash_key in (
                ("source_relpath", "source_sha256"),
                ("target_relpath", "target_sha256"),
            ):
                relative = _safe_relative(row[path_key])
                relative_text = relative.as_posix()
                digest = str(row[hash_key]).lower()
                if SHA256_PATTERN.fullmatch(digest) is None:
                    raise ValueError(
                        f"JSRT manifest has an invalid SHA256 for {relative_text}"
                    )
                previous = copied.setdefault(relative_text, digest)
                if previous != digest:
                    raise ValueError("JSRT manifest assigns conflicting file hashes")
        with zipfile.ZipFile(source_archive) as archive:
            members = _member_map(archive, set(copied))
            for relative_text, digest in sorted(copied.items()):
                with archive.open(members[relative_text]) as source:
                    _copy_member(source, temporary_data / relative_text, digest)
        test["partition"] = "test"
        test["is_test_visible"] = False
        test = test.sort_values("source_unit_id", kind="stable")
        test.to_parquet(temporary_manifest, index=False)
        write_text_exclusive(
            temporary_leakage,
            "# Final locked-test leakage gate\n\n"
            f"- Dataset: {dataset}\n"
            f"- Test independent units: {expected_units}\n"
            "- Annotated nodule units: 31\n"
            "- Normal units: 19\n"
            f"- Clinical metadata SHA256: {clinical_digest}\n"
            "- Coordinate convention: upper-left origin, 0.175 mm pixels\n"
            "- Exact encoded train/test overlaps: 0\n"
            "- Pixels decoded: no\n"
            "- Model inference or metrics: no\n",
        )
        manifest_output.parent.mkdir(parents=True, exist_ok=True)
        leakage_output.parent.mkdir(parents=True, exist_ok=True)
        for pending, output in (
            (temporary_data, data_root),
            (temporary_manifest, manifest_output),
            (temporary_leakage, leakage_output),
        ):
            pending.replace(output)
            committed.append(output)
        temporary.rmdir()
        temporary = None
        result = complete_materialization(freeze=freeze, dataset=dataset)
        committed.clear()
        return result
    except Exception as error:
        try:
            fail_materialization(
                freeze=freeze,
                dataset=dataset,
                reason=f"{type(error).__name__}: {error}",
            )
        except Exception:
            pass
        if temporary is not None and temporary.exists():
            temporary.replace(_failed_path(temporary))
        for output in committed:
            if output.exists():
                output.replace(_failed_path(output))
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    training = subparsers.add_parser("training")
    training.add_argument(
        "--dataset", required=True, choices=tuple(TRAINING_UNIT_COUNTS)
    )
    training.add_argument("--development-manifest", required=True, type=Path)
    training.add_argument("--output", required=True, type=Path)
    training.add_argument("--lineage-output", required=True, type=Path)
    test = subparsers.add_parser("materialize-file-test")
    test.add_argument("--freeze", required=True, type=Path)
    test.add_argument("--dataset", required=True, choices=FILE_TEST_DATASETS)
    test.add_argument("--source-manifest", required=True, type=Path)
    test.add_argument("--source-archive", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "training":
        result = derive_training_manifest(
            dataset=args.dataset,
            development_manifest=args.development_manifest,
            output=args.output,
            lineage_output=args.lineage_output,
        )
    else:
        result = materialize_file_test(
            freeze=args.freeze,
            dataset=args.dataset,
            source_manifest=args.source_manifest,
            source_archive=args.source_archive,
        )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
