"""Build immutable source-level manifests for the real Phase 1 datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from hypergan_exp.data.checksums import sha256_file

MANIFEST_COLUMNS = (
    "dataset",
    "sample_id",
    "source_unit_id",
    "source_relpath",
    "target_relpath",
    "source_sha256",
    "target_sha256",
    "width",
    "height",
    "channels",
    "stratum",
    "partition",
    "fold",
    "is_original",
)


def _hash_order(namespace: str, value: str) -> str:
    return hashlib.sha256(f"{namespace}|{value}".encode()).hexdigest()


def _image_info(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def _manifest_hash(frame: pd.DataFrame) -> str:
    rows = frame.loc[:, MANIFEST_COLUMNS].to_dict(orient="records")
    material = "".join(
        json.dumps(row, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
        for row in rows
    )
    return hashlib.sha256(material.encode()).hexdigest()


def _write(frame: pd.DataFrame, target: Path) -> dict[str, Any]:
    if target.exists() or target.with_suffix(".csv").exists():
        raise FileExistsError(f"manifest output already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    ordered = frame.sort_values("sample_id").reset_index(drop=True)
    ordered.loc[:, MANIFEST_COLUMNS].to_parquet(target, index=False)
    ordered.loc[:, MANIFEST_COLUMNS].to_csv(target.with_suffix(".csv"), index=False)
    return {
        "path": str(target),
        "sha256": _manifest_hash(ordered),
        "parquet_sha256": sha256_file(target),
        "rows": len(ordered),
        "partitions": {
            str(key): int(value)
            for key, value in ordered["partition"].value_counts().sort_index().items()
        },
    }


def prepare_div2k(root: Path, output: Path) -> dict[str, Any]:
    image_root = root / "DIV2K_train_HR"
    paths = sorted(image_root.glob("*.png"))
    ids = [path.stem for path in paths]
    if len(paths) != 800 or ids != [f"{index:04d}" for index in range(1, 801)]:
        raise ValueError("DIV2K training archive must contain IDs 0001 through 0800")
    ordered_ids = sorted(
        ids, key=lambda value: _hash_order("hypergan-div2k-dev-v1", value)
    )
    train_ids = set(ordered_ids[:720])
    rows = []
    for path in paths:
        width, height = _image_info(path)
        digest = sha256_file(path)
        relative = path.relative_to(root).as_posix()
        rows.append(
            {
                "dataset": "div2k",
                "sample_id": path.stem,
                "source_unit_id": path.stem,
                "source_relpath": relative,
                "target_relpath": relative,
                "source_sha256": digest,
                "target_sha256": digest,
                "width": width,
                "height": height,
                "channels": 3,
                "stratum": "natural_image",
                "partition": "train" if path.stem in train_ids else "validation",
                "fold": -1,
                "is_original": True,
            }
        )
    report = _write(pd.DataFrame(rows), output)
    report.update(
        {
            "dataset": "div2k",
            "source_units": 800,
            "split_rule": "SHA256(hypergan-div2k-dev-v1|image_id), first 720 train",
        }
    )
    return report


def _jsrt_fold_map(strata: dict[str, str]) -> dict[str, int]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for source_id, stratum in strata.items():
        grouped[stratum].append(source_id)
    folds: dict[str, int] = {}
    for _stratum, ids in sorted(grouped.items()):
        ordered = sorted(
            ids,
            key=lambda value: _hash_order("hypergan-jsrt-folds-v1", value),
        )
        for index, source_id in enumerate(ordered):
            folds[source_id] = index % 5
    return folds


def _read_jsrt_metadata(path: Path) -> pd.DataFrame:
    metadata = pd.read_csv(path)
    required = {"study_id", "state"}
    if not required.issubset(metadata.columns):
        raise ValueError(
            f"JSRT metadata lacks columns: {sorted(required - set(metadata))}"
        )
    metadata["source_unit_id"] = metadata["study_id"].str.replace(
        ".png", "", regex=False
    )
    metadata["stratum"] = metadata["state"].fillna("normal").str.lower()
    metadata.loc[metadata["source_unit_id"].str.startswith("JPCNN"), "stratum"] = (
        "normal"
    )
    allowed = {"normal", "benign", "malignant"}
    if not set(metadata["stratum"]).issubset(allowed):
        raise ValueError("JSRT metadata contains an unknown clinical stratum")
    return metadata


def prepare_jsrt(root: Path, metadata_path: Path, output_dir: Path) -> dict[str, Any]:
    source_root = root / "JSRT" / "JSRT"
    target_root = root / "BSE_JSRT" / "BSE_JSRT"
    source_paths = {path.stem: path for path in sorted(source_root.glob("*.png"))}
    target_paths = {path.stem: path for path in sorted(target_root.glob("*.png"))}
    paired_ids = sorted(set(source_paths) & set(target_paths))
    metadata = _read_jsrt_metadata(metadata_path)
    metadata_by_id = metadata.set_index("source_unit_id")
    expected_ids = set(metadata_by_id.index)
    unpaired_original_sources = sorted(expected_ids - set(paired_ids))
    untracked_sources = sorted(set(paired_ids) - expected_ids)
    if untracked_sources:
        raise ValueError(f"paired JSRT IDs absent from metadata: {untracked_sources}")
    if len(paired_ids) != 241:
        raise ValueError(
            f"expected 241 public paired JSRT sources, found {len(paired_ids)}"
        )

    strata = {
        source_id: str(metadata_by_id.loc[source_id, "stratum"])
        for source_id in paired_ids
    }
    folds = _jsrt_fold_map(strata)
    base_rows = []
    for source_id in paired_ids:
        source = source_paths[source_id]
        target = target_paths[source_id]
        source_size = _image_info(source)
        target_size = _image_info(target)
        if source_size != target_size:
            raise ValueError(f"JSRT pair has mismatched dimensions: {source_id}")
        base_rows.append(
            {
                "dataset": "jsrt_bone",
                "sample_id": source_id,
                "source_unit_id": source_id,
                "source_relpath": source.relative_to(root).as_posix(),
                "target_relpath": target.relative_to(root).as_posix(),
                "source_sha256": sha256_file(source),
                "target_sha256": sha256_file(target),
                "width": source_size[0],
                "height": source_size[1],
                "channels": 1,
                "stratum": strata[source_id],
                "partition": "",
                "fold": folds[source_id],
                "is_original": True,
            }
        )

    manifests = []
    for outer_fold in range(5):
        rows = []
        validation_fold = (outer_fold + 1) % 5
        for base in base_rows:
            fold = int(base["fold"])
            partition = (
                "test"
                if fold == outer_fold
                else "validation"
                if fold == validation_fold
                else "train"
            )
            rows.append({**base, "partition": partition})
        manifests.append(
            _write(
                pd.DataFrame(rows),
                output_dir / f"grouped_outer_fold{outer_fold}.parquet",
            )
        )

    counts = {
        key: int(value) for key, value in pd.Series(strata).value_counts().items()
    }
    return {
        "dataset": "jsrt_bone",
        "source_units": len(paired_ids),
        "metadata_source_units": len(expected_ids),
        "unpaired_original_source_units": unpaired_original_sources,
        "untracked_source_units": untracked_sources,
        "strata": counts,
        "manifests": manifests,
        "split_rule": (
            "stratum-wise SHA256(hypergan-jsrt-folds-v1|source_id), "
            "cyclic five-fold"
        ),
        "paired_cohort_complete": len(paired_ids) == 241,
        "confirmatory_eligible": len(paired_ids) == 241 and not untracked_sources,
        "eligibility_basis": (
            "The public co-registered JSRT/BSE-JSRT cohort is defined as 241 "
            "pairs (148 nodule, 93 normal), not all 247 original JSRT images."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("div2k", "jsrt_bone"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if args.report.exists():
        raise FileExistsError(f"report already exists: {args.report}")
    if args.dataset == "div2k":
        report = prepare_div2k(args.root, args.output)
    else:
        if args.metadata is None:
            raise ValueError("--metadata is required for JSRT")
        report = prepare_jsrt(args.root, args.metadata, args.output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
