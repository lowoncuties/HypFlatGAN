"""Prepare the paired image series of the Mayo low-dose CT collection: low-dose image -> full-dose image.

One dataset per body part. Fixed HU windows give the 8-bit model view. Two patient-level splits with disjoint
test sets. Test ladder: the inserted-noise residual (low dose minus full dose) scaled by alpha, which maps to an
equivalent dose fraction (see data.degradations). Replicate 1 uses the residual with its sign reversed.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pydicom

from . import degradations as dg
from .prep_common import save_png, to_uint8, two_disjoint_splits, window_to_unit, write_manifest, write_report

SETTINGS = {
    "ABDOMEN": {"dataset": "mayo_ldct_abdomen", "window": (-160.0, 240.0), "provided_dose_fraction": 0.25},
    "CHEST": {"dataset": "mayo_ldct_chest", "window": (-1350.0, 150.0), "provided_dose_fraction": 0.10},
}
NAMESPACE = "wch-mayo-split-v1"
SPLIT_SEED = 20261124
N_TEST, N_VALIDATION = 8, 4
ALPHAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
TEST_SLICE_STRIDE = 4


def _series(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """HU volume sorted along z, and the z positions."""
    slices = []
    for path in sorted(folder.glob("*.dcm")):
        ds = pydicom.dcmread(path)
        hu = ds.pixel_array.astype(np.float64) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        slices.append((float(ds.ImagePositionPatient[2]), hu))
    slices.sort(key=lambda item: item[0])
    return np.stack([s[1] for s in slices]), np.array([s[0] for s in slices])


def _work(args) -> list[dict]:
    body, patient, folder, out, is_test = args
    setting = SETTINGS[body]
    low_w, high_w = setting["window"]
    full, z_full = _series(folder / "Full_Dose_Images")
    low, z_low = _series(folder / "Low_Dose_Images")
    if full.shape != low.shape or not np.allclose(z_full, z_low, atol=1e-3):
        raise ValueError(f"series of {patient} are not aligned: {full.shape} {low.shape}")
    rows = []
    for s in range(full.shape[0]):
        stem = f"{patient}_s{s:04d}"
        target_rel = f"full/{stem}.png"
        target_sha = save_png(out / "data" / target_rel, to_uint8(window_to_unit(full[s], low_w, high_w)))
        source_rel = f"low/{stem}.png"
        source_sha = save_png(out / "data" / source_rel, to_uint8(window_to_unit(low[s], low_w, high_w)))
        base = {"dataset": setting["dataset"], "sample_id": stem, "patient_id": patient, "slice_index": s,
                "z_mm": float(z_full[s]), "target_relpath": target_rel, "target_sha256": target_sha,
                "width": int(full.shape[2]), "height": int(full.shape[1]), "channels": 1}
        d0 = setting["provided_dose_fraction"]
        rows.append({**base, "source_unit_id": stem, "source_relpath": source_rel, "source_sha256": source_sha,
                     "degradation": "dose_reduction", "level": "alpha_1", "level_value": d0, "replicate": 0,
                     "role": "pair", "alpha": 1.0})
        if not is_test or s % TEST_SLICE_STRIDE:
            continue
        for alpha in ALPHAS:
            for replicate, sign in ((0, 1.0), (1, -1.0)):
                if (alpha == 0.0 and replicate == 1) or (alpha == 1.0 and replicate == 0):
                    continue                                   # same image twice, or the pair row itself
                image = dg.ct_scale_residual(full[s], low[s], sign * alpha)
                rel = f"degraded/{stem}_a{alpha:g}_r{replicate}.png"
                sha = save_png(out / "data" / rel, to_uint8(window_to_unit(image, low_w, high_w)))
                rows.append({**base, "source_unit_id": f"{stem}__a{alpha:g}_r{replicate}", "source_relpath": rel,
                             "source_sha256": sha, "degradation": "dose_reduction_residual_scaling",
                             "level": f"alpha_{alpha:g}",
                             "level_value": float(dg.dose_fraction_for_residual_scale(alpha, d0)),
                             "replicate": replicate, "role": "ladder", "alpha": float(alpha)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--body", required=True, choices=sorted(SETTINGS))
    parser.add_argument("--workers", type=int, default=25)
    args = parser.parse_args()
    setting = SETTINGS[args.body]
    folders = {p.name: p for p in sorted((args.raw / args.body).iterdir()) if p.is_dir()}
    splits = two_disjoint_splits(list(folders), f"{NAMESPACE}|{args.body}", SPLIT_SEED, N_TEST, N_VALIDATION)
    jobs = [(args.body, pid, folder, args.out, any(splits[n][pid] == "test" for n in splits))
            for pid, folder in folders.items()]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for chunk in pool.map(_work, jobs) for r in chunk]
    report = {**setting, "patients": len(folders), "split_rule": "two_disjoint_splits over patients, sha256 order",
              "namespace": f"{NAMESPACE}|{args.body}", "split_seed": SPLIT_SEED, "n_test": N_TEST,
              "n_validation": N_VALIDATION, "alphas": ALPHAS, "test_slice_stride": TEST_SLICE_STRIDE,
              "dose_fractions": {f"{a:g}": dg.dose_fraction_for_residual_scale(a, setting["provided_dose_fraction"])
                                 for a in ALPHAS},
              "replicate_1": "residual with reversed sign", "manifests": {}}
    for name, assignment in splits.items():
        train = [dict(r, partition=assignment[r["patient_id"]]) for r in rows
                 if r["role"] == "pair" and assignment[r["patient_id"]] != "test"]
        report["manifests"][f"train_{name}"] = write_manifest(
            train, args.out / "manifests" / f"{setting['dataset']}_split{name}_train.parquet")
        test = [dict(r, partition="test") for r in rows if assignment[r["patient_id"]] == "test"
                and (r["role"] == "ladder" or (r["role"] == "pair" and r["slice_index"] % TEST_SLICE_STRIDE == 0))]
        report["manifests"][f"test_{name}"] = write_manifest(
            test, args.out / "manifests" / f"{setting['dataset']}_split{name}_test.parquet")
    write_report(args.out / "prepare_report.json", report)
    print(report["manifests"])


if __name__ == "__main__":
    main()
