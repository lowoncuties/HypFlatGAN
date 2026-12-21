"""M1 (noise transfer, from the evaluator's stored predictions) and M3 (task statistics). Post hoc, CPU only.

Usage (CPU only; needs checkpoints and data under HYPERGAN_SHARED_ROOT):
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PYTHONPATH=third_party/hyperjax/src:src \
      python analysis/r2_mechanism/scripts/m1_m3_server.py OUTDIR [workers]
Writes subset.json, m1_noise_transfer.csv, m3_task_stats.csv (subset), m3_task_stats_full.csv (secondary: all JSRT
test images and the 5-slice-per-patient LoDoPaB-CT sample), m3_histograms.csv.
The stored predictions are the generators' own outputs on the evaluator's inputs (sha256 checked against the
prediction manifest); the noisy inputs are regenerated with the evaluator's corruption and hash-checked.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from mech_common import SEEDS, SIGMA_ORDER, TASKS, corrupted_inputs, gaussian_manifest, load_prediction, \
    load_test_images, select_subset

BANDS = {"low": (0.0, 0.125), "mid": (0.125, 0.25), "high": (0.25, 1.0)}  # cycles/pixel, DC excluded


def band_powers(d: np.ndarray) -> dict[str, float]:
    f = np.fft.fft2(d)
    p = np.abs(f) ** 2
    fy = np.fft.fftfreq(d.shape[0])[:, None]
    fx = np.fft.fftfreq(d.shape[1])[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (r > lo) & (r < hi) if name == "low" else (r >= lo) & (r < hi)
        out[name] = float(p[m].sum())
    return out


def transfer(p0: np.ndarray, ps: np.ndarray, x0: np.ndarray, xs: np.ndarray, dark: np.ndarray) -> dict:
    dout, din = ps - p0, xs - x0
    g = float(np.linalg.norm(dout) / np.linalg.norm(din))
    bo, bi = band_powers(dout), band_powers(din)
    row = {"gain": g, **{f"band_{k}": bo[k] / bi[k] for k in BANDS},
           "sat_out": float(np.mean((ps <= 1 / 255) | (ps >= 254 / 255))),
           "mean_shift_out_8bit": float(dout.mean() * 255), "mean_shift_in_8bit": float(din.mean() * 255)}
    # Added after pre-registration (descriptive): gain split by dark background (clean input <= 4/255) vs the rest.
    for name, m in (("dark", dark), ("rest", ~dark)):
        row[f"gain_{name}"] = float(np.linalg.norm(dout[m]) / np.linalg.norm(din[m])) if m.sum() > 100 else np.nan
    return row


def m1_job(args) -> list[dict]:
    task, arm, seed, images = args
    pm = gaussian_manifest(task, arm, seed)
    rows = []
    for sid, (src_u8, tgt_u8) in images.items():
        g = pm[pm.source_unit_id.astype(str) == sid]
        inputs = corrupted_inputs(task, src_u8, sid, pm)
        preds = {s: load_prediction(task, arm, seed, g[g.severity_order == o].iloc[0]) for s, o in SIGMA_ORDER.items()}
        x0 = inputs[0][..., 0].astype(np.float64)
        dark = x0 <= 4 / 255
        tgt = (tgt_u8[..., 0] if tgt_u8.ndim == 3 else tgt_u8).astype(np.float64) / 255
        for sigma in (15, 35, 75):
            xs = inputs[sigma][..., 0].astype(np.float64)
            row = dict(task=task, arm=arm, seed=seed, image=sid, sigma=sigma,
                       **transfer(preds[0], preds[sigma], x0, xs, dark),
                       psnr_out=float(10 * np.log10(1 / np.mean((preds[sigma] - tgt) ** 2))),
                       psnr_in=float(10 * np.log10(1 / np.mean((xs - tgt) ** 2))))
            rows.append(row)
    return rows


def local_std(x: np.ndarray, size: int = 5) -> np.ndarray:
    m = ndimage.uniform_filter(x, size)
    m2 = ndimage.uniform_filter(x * x, size)
    return np.sqrt(np.maximum(m2 - m * m, 0))


def m3_row(task: str, sid: str, src_u8: np.ndarray, tgt_u8: np.ndarray, pm: pd.DataFrame | None) -> dict:
    x = (src_u8[..., 0] if src_u8.ndim == 3 else src_u8).astype(np.float64) / 255
    t = (tgt_u8[..., 0] if tgt_u8.ndim == 3 else tgt_u8).astype(np.float64) / 255
    hp = lambda a: a - ndimage.gaussian_filter(a, 2.0)  # noqa: E731
    row = dict(task=task, image=sid, height=x.shape[0], width=x.shape[1],
               mean_8bit=x.mean() * 255, std_8bit=x.std() * 255,
               p1_8bit=np.percentile(x, 1) * 255, p99_8bit=np.percentile(x, 99) * 255,
               frac_dark=float(np.mean(x <= 2 / 255)), frac_bright=float(np.mean(x >= 253 / 255)),
               frac_flat=float(np.mean(local_std(x) < 2 / 255)),
               residual_rms_8bit=float(np.sqrt(np.mean((x - t) ** 2)) * 255),
               hf_rms_source_8bit=float(np.sqrt(np.mean(hp(x) ** 2)) * 255),
               hf_rms_target_8bit=float(np.sqrt(np.mean(hp(t) ** 2)) * 255))
    for sigma in (15, 35, 75):
        row[f"sigma{sigma}_over_std"] = sigma / (x.std() * 255)
        row[f"sigma{sigma}_over_range"] = sigma / max((np.percentile(x, 99) - np.percentile(x, 1)) * 255, 1e-9)
        if pm is not None:
            r = pm[(pm.source_unit_id.astype(str) == sid) & (pm.severity_order == SIGMA_ORDER[sigma])]
            row[f"clip_frac_sigma{sigma}"] = float(r.clipping_fraction.iloc[0]) if len(r) else np.nan
    return row


def main() -> None:
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    subset = {t: select_subset(t) for t in TASKS}
    (out / "subset.json").write_text(json.dumps(subset, indent=1))
    images = {t: load_test_images(t, subset[t]) for t in TASKS}
    print("subset", {t: len(v) for t, v in images.items()}, flush=True)

    # M3 on the subset, with the effective (clipped) noise statistics.
    m3 = []
    for t in TASKS:
        pm = gaussian_manifest(t, "he", 1001)
        for sid, (s, g) in images[t].items():
            row = m3_row(t, sid, s, g, pm)
            inp = corrupted_inputs(t, s, sid, pm)
            for sigma in (15, 35, 75):
                d = (inp[sigma] - inp[0])[..., 0].astype(np.float64) * 255
                row[f"eff_noise_mean_sigma{sigma}"] = float(d.mean()); row[f"eff_noise_std_sigma{sigma}"] = float(d.std())
            m3.append(row)
    pd.DataFrame(m3).to_csv(out / "m3_task_stats.csv", index=False)
    print("m3 subset done", flush=True)

    jobs = [(t, a, s, images[t]) for t in TASKS for a in SEEDS[t] for s in SEEDS[t][a]]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, part in enumerate(pool.map(m1_job, jobs)):
            rows += part
            print("m1 done", jobs[i][:3], len(part), flush=True)
    pd.DataFrame(rows).to_csv(out / "m1_noise_transfer.csv", index=False)

    # Secondary M3 over the full JSRT test set and the 5-slice-per-patient LoDoPaB-CT sample, plus histograms.
    full, hist = [], []
    edges = np.linspace(0, 1, 33)
    for t in TASKS:
        pm = gaussian_manifest(t, "he", 1001)
        base = pm[pm.severity_order == 0]
        if t == "jsrt_bone":
            ids = sorted(base.source_unit_id.astype(str))
        else:
            ids = []
            for _, g in base.groupby("independent_unit_id"):
                s = sorted(g.source_unit_id.astype(str))
                ids += [s[i] for i in np.unique(np.linspace(0, len(s) - 1, 5).round().astype(int))]
        imgs = load_test_images(t, ids)
        counts = np.zeros(32)
        for sid, (s, g) in imgs.items():
            full.append(m3_row(t, sid, s, g, pm))
            counts += np.histogram((s[..., 0] if s.ndim == 3 else s) / 255.0, bins=edges)[0]
        hist += [dict(task=t, bin_lo=edges[i], bin_hi=edges[i + 1], fraction=counts[i] / counts.sum()) for i in range(32)]
        print("m3 full", t, len(ids), flush=True)
    pd.DataFrame(full).to_csv(out / "m3_task_stats_full.csv", index=False)
    pd.DataFrame(hist).to_csv(out / "m3_histograms.csv", index=False)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
