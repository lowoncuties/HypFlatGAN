"""Degraded test set for the JSRT anchor: the locked test radiographs of the first study under quantum noise.

No training data are touched. Sources are decoded with the loader's own 8-bit rule, degraded with the same
radiograph noise model and constants as the ct2xr set, and written as 8-bit PNG; targets are copied unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import degradations as dg
from .prep_common import rng_for, save_png, write_manifest, write_report
from .prepare_ct2xr import DOSE_FRACTIONS, MAX_LINE_INTEGRAL, PHOTONS_FULL_DOSE, REPLICATES

DATASET = "jsrt_bone"


def _decode_8bit(path: Path) -> np.ndarray:
    """The 8-bit view used by the first study's loader for one-channel images (16-bit codes mapped linearly)."""
    with Image.open(path) as image:
        raw = np.array(image, copy=True)
        if raw.dtype == np.uint16:
            return ((raw.astype(np.uint32) + np.uint32(128)) // np.uint32(257)).astype(np.uint8)
        return np.array(image.convert("L"), dtype=np.uint8, copy=True)


def _work(args) -> list[dict]:
    record, locked, out = args
    unit = record["source_unit_id"]
    target_rel = f"target/{unit}.png"
    (out / "data" / target_rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(locked / "data" / record["target_relpath"], out / "data" / target_rel)
    target_sha = hashlib.sha256((out / "data" / target_rel).read_bytes()).hexdigest()
    if target_sha != record["target_sha256"]:
        raise ValueError(f"target checksum mismatch for {unit}")
    source = _decode_8bit(locked / "data" / record["source_relpath"])
    base = {"dataset": DATASET, "sample_id": unit, "patient_id": unit, "target_relpath": target_rel,
            "target_sha256": target_sha, "width": int(source.shape[1]), "height": int(source.shape[0]),
            "channels": 1, "partition": "test"}
    rel = f"clean/{unit}.png"
    rows = [{**base, "source_unit_id": unit, "source_relpath": rel,
             "source_sha256": save_png(out / "data" / rel, source), "degradation": "none", "level": "dose_1",
             "level_value": 1.0, "replicate": 0}]
    for dose in DOSE_FRACTIONS:
        for replicate in range(REPLICATES):
            rng = rng_for("wch-jsrt-noise-v1", unit, dose, replicate)
            noisy = dg.radiograph_quantum_noise(source, dose, rng, photons_full_dose=PHOTONS_FULL_DOSE,
                                                max_line_integral=MAX_LINE_INTEGRAL)
            rel = f"degraded/{unit}_dose{dose:g}_r{replicate}.png"
            rows.append({**base, "source_unit_id": f"{unit}__dose{dose:g}_r{replicate}", "source_relpath": rel,
                         "source_sha256": save_png(out / "data" / rel, np.rint(noisy).astype(np.uint8)),
                         "degradation": "quantum_noise", "level": f"dose_{dose:g}", "level_value": float(dose),
                         "replicate": replicate})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--locked", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    frame = pd.read_parquet(args.locked / "manifest.parquet")
    frame = frame[(frame["dataset"] == DATASET) & (frame["partition"] == "test")]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for chunk in pool.map(_work, [(rec, args.locked, args.out) for rec in frame.to_dict("records")])
                for r in chunk]
    report = {"dataset": DATASET, "test_images": int(len(frame)), "dose_fractions": DOSE_FRACTIONS,
              "replicates": REPLICATES, "detector_model": {"photons_full_dose": PHOTONS_FULL_DOSE,
                                                           "max_line_integral": MAX_LINE_INTEGRAL},
              "manifest": write_manifest(rows, args.out / "manifests" / "jsrt_bone_anchor_test.parquet")}
    write_report(args.out / "prepare_report.json", report)
    print(report["manifest"])


if __name__ == "__main__":
    main()
