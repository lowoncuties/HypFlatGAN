"""Failure-mode indicators from stored test predictions (post hoc; runs on the evaluation server, CPU).

For every task, arm, training seed and level of the primary noise axis (noise realization 0),
it computes per test image or slice:
  - sat_pred / sat_target: fraction of pixels <= 1/255 or >= 254/255;
  - psnr_pred and psnr_input (noisy condition vs target) -> below_identity = psnr_pred < psnr_input;
  - hf_gain: mean squared Laplacian of the prediction / that of the target.
Inputs are regenerated with the evaluator's own corruption function and checked against the
recorded corrupted-input hashes; predictions are loaded with their recorded hashes.
Sampling: all images for DIV2K and JSRT; for LoDoPaB-CT and fastMRI five evenly spaced slices
per patient or volume (fixed rule). Output: one CSV row per (task, arm, seed, slice, level).

Usage: PYTHONPATH=src python analysis/failure_modes_extract.py OUT.csv [workers]
"""
from __future__ import annotations

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

EVAL = Path(os.environ.get("HYPERGAN_SHARED_ROOT", Path(__file__).resolve().parents[1] / "shared")) / "evaluation" / "original_comparison"
PREFIX = {"div2k": "div2k", "jsrt_bone": "jsrt_bone", "lodopab_ct_exploratory": "lodopab_ct", "fastmri": "fastmri"}
SEEDS = {"div2k": (1001, 1002, 1003), "jsrt_bone": (1001, 1002, 1003),
         "lodopab_ct_exploratory": (1001, 1002, 1003), "fastmri": (2001, 2002, 2003, 2004, 2005)}
AXIS = {"div2k": "gaussian", "jsrt_bone": "gaussian", "lodopab_ct_exploratory": "gaussian", "fastmri": "rician"}
CHANNELS = {"div2k": 3, "jsrt_bone": 1, "lodopab_ct_exploratory": 1, "fastmri": 1}
LO, HI = 1 / 255, 254 / 255


def run_dir(ds, arm, seed):
    return EVAL / f"{PREFIX[ds]}_{arm}_m7_generator_confirmatory_{'fold0_' if ds == 'jsrt_bone' else ''}seed{seed}"


def array_sha256(a):
    a = np.ascontiguousarray(a); h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def psnr(p, t):
    mse = float(np.mean((p.astype(np.float64) - t.astype(np.float64)) ** 2))
    return 10 * np.log10(1 / mse) if mse > 0 else float("inf")


def hf(a):
    a = a.astype(np.float64)
    if a.ndim == 3:
        return float(np.mean([np.mean(ndimage.laplace(a[..., k]) ** 2) for k in range(a.shape[-1])]))
    return float(np.mean(ndimage.laplace(a) ** 2))


def job(args):
    ds, arm, seed = args
    from hypergan_exp.data.real import _decode_verified
    from hypergan_exp.evaluation.corruptions import apply_corruption, fastmri_rician_cases, paper_corruption_cases
    from hypergan_exp.evaluation.predictions import load_prediction as _load_prediction

    settings = json.loads((run_dir(ds, arm, seed) / "artifacts/evaluation_settings.json").read_text())
    test = pd.read_parquet(settings["manifest_path"]).set_index("source_unit_id", drop=False)
    root = Path(settings["data_root"])
    man = pd.read_parquet(run_dir(ds, arm, seed) / "artifacts/prediction_manifest.parquet")
    axis = AXIS[ds]
    man = man[(man.corruption_axis == axis) & (man.replicate == 0)]
    # Fixed slice sampling for slice-level tasks.
    if ds in ("lodopab_ct_exploratory", "fastmri"):
        keep = []
        for _, g in man[man.severity_order == 0].groupby("independent_unit_id"):
            ids = sorted(g.source_unit_id.astype(str))
            idx = np.unique(np.linspace(0, len(ids) - 1, 5).round().astype(int))
            keep += [ids[i] for i in idx]
        man = man[man.source_unit_id.astype(str).isin(keep)]
    if ds == "lodopab_ct_exploratory":
        from hypergan_exp.data.lodopab_real import MemoryCachedLodopabDataset
        cached = MemoryCachedLodopabDataset(root=root, manifest=settings["manifest_path"], partition="test",
                                            decode_workers=4, allow_locked_test=True)
        pos = {s: i for i, s in enumerate(cached.source_ids)}
    cases = fastmri_rician_cases() if axis == "rician" else paper_corruption_cases()
    case_by_order = {c.severity_order: c for c in cases if c.axis == axis}
    rows = []
    for sid, g in man.groupby("source_unit_id"):
        sid = str(sid)
        if ds == "lodopab_ct_exploratory":
            src_u8, tgt_u8 = cached.sources[pos[sid]], cached.targets[pos[sid]]
        else:
            rec = test.loc[sid]
            src_u8 = _decode_verified(root / str(rec["source_relpath"]), CHANNELS[ds], str(rec["source_sha256"]))
            tgt_u8 = _decode_verified(root / str(rec["target_relpath"]), CHANNELS[ds], str(rec["target_sha256"]))
        src = src_u8.astype(np.float32) / np.float32(255); tgt = tgt_u8.astype(np.float32) / np.float32(255)
        hf_t = hf(np.squeeze(tgt)); sat_t = float(np.mean((tgt <= LO) | (tgt >= HI)))
        for r in g.itertuples():
            order = int(r.severity_order)
            if order == 0:
                cond = src
            else:
                parts = str(r.key_material).split("|")
                res = apply_corruption(src, case_by_order[order], dataset=parts[0], protocol_version=parts[1],
                                       source_unit_id=sid, replicate=0)
                if array_sha256(res.image) != r.corrupted_input_array_sha256:
                    raise ValueError(f"corrupted input hash mismatch {ds} {sid} {order}")
                cond = res.image
            pred = _load_prediction(run_dir(ds, arm, seed) / "artifacts" / r.prediction_artifact_relpath,
                                    expected_sha256=str(r.prediction_artifact_sha256))
            rows.append(dict(task=ds, arm=arm, seed=seed, unit=str(r.independent_unit_id), slice=sid,
                             severity_order=order, sigma=float(r.severity_8bit),
                             sat_pred=float(np.mean((pred <= LO) | (pred >= HI))), sat_target=sat_t,
                             psnr_pred=psnr(pred, tgt), psnr_input=psnr(cond, tgt),
                             hf_gain=hf(np.squeeze(pred)) / hf_t))
    return rows


def main():
    out = Path(sys.argv[1]); workers = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    jobs = [(ds, arm, s) for ds in SEEDS for s in SEEDS[ds] for arm in ("ee", "he")]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, part in enumerate(pool.map(job, jobs)):
            rows += part
            print(f"done {jobs[i]} rows={len(part)}", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
