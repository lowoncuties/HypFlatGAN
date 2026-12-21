"""Post hoc (r2 sensitivity, item 5): identity PSNR at the strongest level of each secondary corruption.

Runs on the evaluation server, CPU only (CUDA_VISIBLE_DEVICES empty, JAX_PLATFORMS=cpu). For JSRT,
LoDoPaB-CT and DIV2K it regenerates the corrupted input (replicate 0) at the strongest level of
Poisson, speckle, brightness brightening/darkening and contrast increase/decrease with the evaluator's
own corruption function. Each input is checked against the recorded corrupted-input hash of the
original H/E seed-1001 run and of the follow-up C0 seed-1001 run, which must agree. It also extracts
slice-level prediction PSNR of the original H/E and E/E runs at those levels; follow-up arms have
slice-level metrics locally.
Sampling as failure_modes_extract.py: all images for JSRT and DIV2K; five evenly spaced slices per
patient for LoDoPaB-CT.

Usage: PYTHONPATH=third_party/hyperjax/src:src python analysis/r2_sensitivity/server_secondary_inputs.py OUTDIR [workers]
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

EVAL = Path(os.environ.get("HYPERGAN_SHARED_ROOT", Path(__file__).resolve().parents[2] / "shared")) / "evaluation" / "original_comparison"
FOLLOW = Path(os.environ.get("HYPERGAN_SHARED_ROOT", Path(__file__).resolve().parents[2] / "shared")) / "evaluation" / "followup"
PREFIX = {"div2k": "div2k", "jsrt_bone": "jsrt_bone", "lodopab_ct_exploratory": "lodopab_ct"}
FOLLOW_RUN = {"jsrt_bone": "jsrt_bone_he_followup_r1c_r0_fold0_seed1001",
              "lodopab_ct_exploratory": "lodopab_ct_exploratory_he_followup_r1c_r0_seed1001",
              "div2k": "div2k_he_followup_r1c_r0_seed1001"}
CHANNELS = {"div2k": 3, "jsrt_bone": 1, "lodopab_ct_exploratory": 1}
STRONGEST = {"poisson": 6, "speckle": 5, "brightness_brightening": 3, "brightness_darkening": 3,
             "contrast_increase": 3, "contrast_decrease": 3}
KEY = ["source_unit_id", "corruption_axis", "severity_order", "replicate"]


def run_dir(ds: str, arm: str, seed: int) -> Path:
    return EVAL / f"{PREFIX[ds]}_{arm}_m7_generator_confirmatory_{'fold0_' if ds == 'jsrt_bone' else ''}seed{seed}"


def array_sha256(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a); h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def psnr(p: np.ndarray, t: np.ndarray) -> float:
    mse = float(np.mean((p.astype(np.float64) - t.astype(np.float64)) ** 2))
    return 10 * np.log10(1 / mse) if mse > 0 else float("inf")


def sampled_slices(man: pd.DataFrame, ds: str) -> set[str] | None:
    if ds != "lodopab_ct_exploratory":
        return None
    keep: list[str] = []
    base = man[(man.corruption_axis == "gaussian") & (man.severity_order == 0) & (man.replicate == 0)]
    for _, g in base.groupby("independent_unit_id"):
        ids = sorted(g.source_unit_id.astype(str))
        idx = np.unique(np.linspace(0, len(ids) - 1, 5).round().astype(int))
        keep += [ids[i] for i in idx]
    return set(keep)


def strongest(man: pd.DataFrame, keep: set[str] | None) -> pd.DataFrame:
    sel = man[(man.replicate == 0) & man.corruption_axis.isin(list(STRONGEST))]
    sel = sel[sel.severity_order == sel.corruption_axis.map(STRONGEST)]
    if keep is not None:
        sel = sel[sel.source_unit_id.astype(str).isin(keep)]
    return sel


def inputs_job(ds: str) -> list[dict]:
    from hypergan_exp.data.real import _decode_verified
    from hypergan_exp.evaluation.corruptions import apply_corruption, paper_corruption_cases

    rd = run_dir(ds, "he", 1001)
    settings = json.loads((rd / "artifacts/evaluation_settings.json").read_text())
    man_c = pd.read_parquet(rd / "artifacts/prediction_manifest.parquet")
    man_f = pd.read_parquet(FOLLOW / FOLLOW_RUN[ds] / "artifacts/prediction_manifest.parquet")
    keep = sampled_slices(man_c, ds)
    sel = strongest(man_c, keep)
    j = sel.merge(strongest(man_f, keep)[KEY + ["corrupted_input_array_sha256"]], on=KEY, suffixes=("", "_follow"),
                  how="left")
    if j.corrupted_input_array_sha256_follow.isna().any() or \
            (j.corrupted_input_array_sha256 != j.corrupted_input_array_sha256_follow).any():
        raise ValueError(f"{ds}: original and follow-up corrupted inputs differ")
    test = pd.read_parquet(settings["manifest_path"]).set_index("source_unit_id", drop=False)
    root = Path(settings["data_root"])
    if ds == "lodopab_ct_exploratory":
        from hypergan_exp.data.lodopab_real import MemoryCachedLodopabDataset
        cached = MemoryCachedLodopabDataset(root=root, manifest=settings["manifest_path"], partition="test",
                                            decode_workers=4, allow_locked_test=True)
        pos = {s: i for i, s in enumerate(cached.source_ids)}
    cases = {(c.axis, c.severity_order): c for c in paper_corruption_cases()}
    rows = []
    for sid, g in j.groupby("source_unit_id"):
        sid = str(sid)
        if ds == "lodopab_ct_exploratory":
            src_u8, tgt_u8 = cached.sources[pos[sid]], cached.targets[pos[sid]]
        else:
            rec = test.loc[sid]
            src_u8 = _decode_verified(root / str(rec["source_relpath"]), CHANNELS[ds], str(rec["source_sha256"]))
            tgt_u8 = _decode_verified(root / str(rec["target_relpath"]), CHANNELS[ds], str(rec["target_sha256"]))
        src = src_u8.astype(np.float32) / np.float32(255); tgt = tgt_u8.astype(np.float32) / np.float32(255)
        for r in g.itertuples():
            parts = str(r.key_material).split("|")
            res = apply_corruption(src, cases[(r.corruption_axis, int(r.severity_order))], dataset=parts[0],
                                   protocol_version=parts[1], source_unit_id=sid, replicate=0)
            if array_sha256(res.image) != r.corrupted_input_array_sha256:
                raise ValueError(f"corrupted input hash mismatch {ds} {sid} {r.corruption_axis}")
            rows.append(dict(task=ds, unit=str(r.independent_unit_id), slice=sid, axis=r.corruption_axis,
                             severity_order=int(r.severity_order), psnr_input=psnr(res.image, tgt),
                             psnr_source=psnr(src, tgt)))
    return rows


def preds_job(args: tuple[str, str, int]) -> list[dict]:
    ds, arm, seed = args
    rd = run_dir(ds, arm, seed)
    man = pd.read_parquet(rd / "artifacts/prediction_manifest.parquet")
    keep = sampled_slices(man, ds)
    tm = pd.read_parquet(rd / "artifacts/test_metrics.parquet")
    sel = strongest(tm, keep)
    return [dict(task=ds, arm=arm, seed=seed, unit=str(r.independent_unit_id), slice=str(r.source_unit_id),
                 axis=r.corruption_axis, severity_order=int(r.severity_order), psnr_pred=float(r.psnr_db))
            for r in sel.itertuples()]


def main() -> None:
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    tasks = list(PREFIX)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        inp = [r for part in pool.map(inputs_job, tasks) for r in part]
        jobs = [(ds, arm, s) for ds in tasks for arm in ("ee", "he") for s in (1001, 1002, 1003)]
        prd = [r for part in pool.map(preds_job, jobs) for r in part]
    pd.DataFrame(inp).to_csv(out / "secondary_inputs.csv", index=False)
    pd.DataFrame(prd).to_csv(out / "secondary_original_preds.csv", index=False)
    print("wrote", len(inp), "input rows and", len(prd), "prediction rows to", out, flush=True)


if __name__ == "__main__":
    main()
