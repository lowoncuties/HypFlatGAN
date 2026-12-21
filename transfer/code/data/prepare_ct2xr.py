"""Prepare the ct2xr-projections radiograph set: radiograph -> soft-tissue component (bone suppression).

One row per patient (the first by row order), two patient-level splits with disjoint test sets, and a test
ladder of quantum noise. The images are 8-bit and synthetic; the detector constants are assumptions.
"""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from . import degradations as dg
from .prep_common import rng_for, save_png, two_disjoint_splits, write_manifest, write_report

DATASET = "ct2xr_bone"
NAMESPACE = "wch-ct2xr-split-v1"
SPLIT_SEED = 20261124
N_TEST, N_VALIDATION = 250, 250
DOSE_FRACTIONS = (0.3, 0.1, 0.03, 0.01, 0.003)
REPLICATES = 2
PHOTONS_FULL_DOSE = 1.0e5
MAX_LINE_INTEGRAL = 4.0


def _decode(cell) -> np.ndarray:
    payload = cell["bytes"] if isinstance(cell, dict) else cell
    with Image.open(io.BytesIO(payload)) as image:
        return np.array(image.convert("L"), dtype=np.uint8)


COLUMNS = {"radiograph": "translated", "soft": "soft_translated", "volume": "volume_name"}


def patient_of(volume_name: str) -> str:
    """The first two tokens of the volume name identify the patient (dataset card: group by them)."""
    tokens = volume_name.split("_")
    if len(tokens) < 4:
        raise ValueError(f"unexpected volume name: {volume_name}")
    return "_".join(tokens[:2])


def _work(args) -> list[dict]:
    file, wanted, out, splits, cols = args
    table = pq.read_table(file, columns=list(cols.values())).to_pandas()
    rows = []
    for _, record in table.iterrows():
        volume = str(record[cols["volume"]])
        if volume not in wanted:
            continue
        patient = patient_of(volume)
        source = _decode(record[cols["radiograph"]])
        target = _decode(record[cols["soft"]])
        if source.shape != target.shape:
            raise ValueError(f"shape mismatch for {volume}: {source.shape} versus {target.shape}")
        unit = f"{patient}"
        target_rel = f"clean/{unit}_soft.png"
        target_sha = save_png(out / "data" / target_rel, target)
        source_rel = f"clean/{unit}_xray.png"
        source_sha = save_png(out / "data" / source_rel, source)
        base = {"dataset": DATASET, "sample_id": unit, "patient_id": patient, "volume_id": volume,
                "target_relpath": target_rel, "target_sha256": target_sha,
                "width": int(source.shape[1]), "height": int(source.shape[0]), "channels": 1}
        rows.append({**base, "source_unit_id": unit, "source_relpath": source_rel, "source_sha256": source_sha,
                     "degradation": "none", "level": "dose_1", "level_value": 1.0, "replicate": 0,
                     "role": "clean"})
        if any(splits[s][patient] == "test" for s in splits):
            for dose in DOSE_FRACTIONS:
                for replicate in range(REPLICATES):
                    rng = rng_for("wch-ct2xr-noise-v1", unit, dose, replicate)
                    noisy = dg.radiograph_quantum_noise(
                        source, dose, rng, photons_full_dose=PHOTONS_FULL_DOSE, max_line_integral=MAX_LINE_INTEGRAL)
                    rel = f"degraded/{unit}_xray_dose{dose:g}_r{replicate}.png"
                    sha = save_png(out / "data" / rel, np.rint(noisy).astype(np.uint8))
                    rows.append({**base, "source_unit_id": f"{unit}__dose{dose:g}_r{replicate}",
                                 "source_relpath": rel, "source_sha256": sha, "degradation": "quantum_noise",
                                 "level": f"dose_{dose:g}", "level_value": float(dose), "replicate": replicate,
                                 "role": "degraded"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    files = sorted((args.raw / "data").glob("train-*.parquet"))
    cols = COLUMNS
    index = pd.concat([pq.read_table(f, columns=[cols["volume"]]).to_pandas() for f in files], ignore_index=True)
    index["patient"] = index[cols["volume"]].map(patient_of)
    first = index.sort_values(["patient", cols["volume"]]).drop_duplicates("patient", keep="first")
    patients = first["patient"].tolist()
    splits = two_disjoint_splits(patients, NAMESPACE, SPLIT_SEED, N_TEST, N_VALIDATION)
    wanted = set(first[cols["volume"]])
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for chunk in pool.map(_work, [(f, wanted, args.out, splits, cols) for f in files]) for r in chunk]
    report = {"dataset": DATASET, "columns": cols, "volume_rule": "first volume name per patient in sorted order", "rows_in_source": int(len(index)), "patients": len(patients),
              "split_rule": "two_disjoint_splits over patients, sha256 order", "namespace": NAMESPACE,
              "split_seed": SPLIT_SEED, "n_test": N_TEST, "n_validation": N_VALIDATION,
              "dose_fractions": DOSE_FRACTIONS, "replicates": REPLICATES,
              "detector_model": {"photons_full_dose": PHOTONS_FULL_DOSE, "max_line_integral": MAX_LINE_INTEGRAL,
                                 "status": "assumption, to be confirmed"}, "manifests": {}}
    for name, assignment in splits.items():
        clean = [dict(r, partition=assignment[r["patient_id"]]) for r in rows if r["role"] == "clean"]
        report["manifests"][f"train_{name}"] = write_manifest(
            [r for r in clean if r["partition"] != "test"], args.out / "manifests" / f"{DATASET}_split{name}_train.parquet")
        test = [dict(r, partition="test") for r in rows if assignment[r["patient_id"]] == "test"]
        report["manifests"][f"test_{name}"] = write_manifest(
            test, args.out / "manifests" / f"{DATASET}_split{name}_test.parquet")
    write_report(args.out / "prepare_report.json", report)
    print(report["manifests"])


if __name__ == "__main__":
    main()
