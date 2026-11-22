#!/usr/bin/env python
"""Validation 2: recompute the bias share S with a second, simpler code path.

Plain NumPy from the saved parameters only (generator_ema.npz leaves, in the order
E1..E4, B, D4..D1 (first kernel, first bias/offset, second kernel, second
bias/offset), head kernel, head bias/offset).  It imports neither the project code,
HyperJAX nor the reduced-form module, runs the whole generator free-running in
float64 from the input crops, and builds every convolution from explicit im2col
patches (sliding_window_view) instead of shifted matmuls.  Hyperbolic upsampling
uses the Mobius gyromidpoint in the ball instead of the hyperboloid formula.

Compares S and E with bias_layers.csv of the main analysis.  Run with python -I.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import os
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

C, EPS, M, ALPHA = 0.1, 1e-5, 1.0, 0.1  # curvature, LN epsilon, max radial argument, input scale
BLOCKS = ("E1", "E2", "E3", "E4", "B", "D4", "D3", "D2", "D1")
ROOT = os.environ.get("HYPERGAN_SHARED_ROOT", "shared")
CKPT = "artifacts/checkpoints/step_0100000/generator_ema.npz"
MODELS = {  # (arm, task) -> (variant, run root); seed 1001 for every arm and task
    ("EE", "jsrt_bone"): ("euclidean", f"{ROOT}/post-m4-generator-confirmatory-v2/training/"
                                       "jsrt_bone_ee_m7_generator_confirmatory_fold0_seed1001"),
    ("EE", "lodopab_ct"): ("euclidean", f"{ROOT}/post-m4-generator-confirmatory-v2/training/"
                                        "lodopab_ct_ee_m7_generator_confirmatory_seed1001"),
    ("HE", "jsrt_bone"): ("hyperbolic", f"{ROOT}/post-m4-generator-confirmatory-v2/training/"
                                        "jsrt_bone_he_m7_generator_confirmatory_fold0_seed1001"),
    ("HE", "lodopab_ct"): ("hyperbolic", f"{ROOT}/post-m4-generator-confirmatory-v2/training/"
                                         "lodopab_ct_he_m7_generator_confirmatory_seed1001"),
    ("EE_aug", "jsrt_bone"): ("euclidean", f"{ROOT}/followup_r1/noiseaug_v1/training/"
                                           "jsrt_bone_ee_followup_r1_noiseaug_fold0_seed1001"),
    ("C0", "jsrt_bone"): ("flat", f"{ROOT}/followup_r1/flat_v1/training/jsrt_bone_he_followup_r1c_r0_fold0_seed1001"),
    ("A1", "jsrt_bone"): ("free_bias", f"{ROOT}/followup_r1/flat_v1/training/"
                                       "jsrt_bone_he_followup_r1c_a1freebias_fold0_seed1001"),
    ("HE_aug", "jsrt_bone"): ("hyperbolic", f"{ROOT}/followup_r1/flat_v1/training/"
                                            "jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed1001"),
    ("L0", "lodopab_ct"): ("flat", f"{ROOT}/followup_r1/flat_v1/training/"
                                   "lodopab_ct_exploratory_he_followup_r1c_r0_seed1001"),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_beta(d: int) -> float:  # log B(d/2, 1/2)
    return math.lgamma(d / 2) + math.lgamma(0.5) - math.lgamma(d / 2 + 0.5)


def beta_ratio(n: int, d: int) -> float:
    return math.exp(log_beta(n) - log_beta(d))


# ---- ball maps (curvature -C) -------------------------------------------------


def norm(v):
    return np.sqrt(np.sum(v * v, axis=-1, keepdims=True))


def exp0(t):
    n = norm(t)
    sc = math.sqrt(C)
    return np.where(n > 0, np.tanh(sc * n) / (sc * np.where(n > 0, n, 1)), 1.0) * t


def log0(x):
    n = norm(x)
    sc = math.sqrt(C)
    return np.where(n > 0, np.arctanh(sc * n) / (sc * np.where(n > 0, n, 1)), 1.0) * x


def mobius_add(x, y):
    xy = np.sum(x * y, axis=-1, keepdims=True)
    x2 = np.sum(x * x, axis=-1, keepdims=True)
    y2 = np.sum(y * y, axis=-1, keepdims=True)
    return ((1 + 2 * C * xy + C * y2) * x + (1 - C * x2) * y) / (1 + 2 * C * xy + C * C * x2 * y2)


def mobius_scale(r, v):
    n = norm(v)
    sc = math.sqrt(C)
    safe = np.where(n > 0, n, 1)
    return np.where(n > 0, np.tanh(r * np.arctanh(sc * safe)) / (sc * safe), 0.0) * v


def tangent_midpoint(t1, t2):
    x, y = exp0(t1), exp0(t2)
    return log0(mobius_add(x, mobius_scale(0.5, mobius_add(-x, y))))


# ---- network pieces -------------------------------------------------------------


def im2col(t):  # one crop (h, w, ch) -> (h*w, kh*kw*ch) in (dy, dx, c) order, zero padding
    h, w, ch = t.shape
    win = sliding_window_view(np.pad(t, ((1, 1), (1, 1), (0, 0))), (3, 3), axis=(0, 1))  # (h, w, ch, 3, 3)
    return np.ascontiguousarray(win.transpose(0, 1, 3, 4, 2)).reshape(h * w, 9 * ch)


class Conv:
    """One convolution: response, and running sums for S and E."""

    def __init__(self, name, kernel, p, variant):
        self.name, self.variant = name, variant
        self.kh, _, self.cin, self.k = kernel.shape
        self.Z = kernel.reshape(-1, self.k)
        self.zn = np.sqrt(np.sum(self.Z * self.Z, axis=0))
        self.p = p
        if variant == "euclidean":
            self.b = p
        elif variant == "free_bias":
            self.b = p
        else:
            self.b = -2.0 * self.zn * p
        self.beta = 1.0 if self.kh == 1 else beta_ratio(9 * self.cin, self.cin)
        self.sumsq = np.zeros(self.k)
        self.npix = 0

    def __call__(self, t):  # t (n, h, w, cin) -> pre-normalisation output
        n, h, w, _ = t.shape
        outs = []
        for i in range(n):
            P = im2col(t[i]) if self.kh == 3 else t[i].reshape(h * w, self.cin)
            raw = P @ self.Z
            if self.variant == "euclidean":
                K = raw
            else:
                K = 2.0 * self.beta * raw
            self.sumsq += np.sum(K * K, axis=0)
            self.npix += K.shape[0]
            if self.variant == "hyperbolic":
                qn = self.beta * np.sqrt(np.sum(P * P, axis=1, keepdims=True))
                s = math.sqrt(C) * qn
                rho = 2 * math.sqrt(C) * self.p
                dot = self.beta * raw
                sinh2s_over_qn = np.where(qn > 0, np.sinh(2 * s) / np.where(qn > 0, qn, 1), 2 * math.sqrt(C))
                a = sinh2s_over_qn * dot / self.zn * np.cosh(rho) - np.cosh(2 * s) * np.sinh(rho)
                g = np.sinh(2 * self.zn * np.arcsinh(a))
                gn = norm(g)
                kappa = np.where(gn > 0, np.arcsinh(gn) / np.where(gn > 0, gn, 1), 1.0) / (2 * math.sqrt(C))
                y = kappa * g
            else:
                y = K + self.b
            outs.append(y.reshape(h, w, self.k))
        return np.stack(outs)

    def stats(self):
        ms = self.sumsq / self.npix
        ratio = np.abs(self.b) / np.sqrt(ms)
        return {"S_independent": float(np.median(ratio)), "E_independent": float(np.sum(self.b ** 2) / np.sum(ms))}


def layer_norm(u, scaled):
    cen = u - u.mean(axis=-1, keepdims=True)
    out = cen / np.sqrt(np.mean(cen * cen, axis=-1, keepdims=True) + EPS)
    if scaled:
        out = out * min(1.0, M / (math.sqrt(C) * math.sqrt(u.shape[-1])))
    return out


def upsample(t, geodesic):
    def along(x, axis):
        size = x.shape[axis]
        nxt = np.take(x, list(range(1, size)) + [size - 1], axis=axis)
        mid = tangent_midpoint(x, nxt) if geodesic else 0.5 * (x + nxt)
        stacked = np.stack([x, mid], axis=axis + 1)
        shape = list(x.shape)
        shape[axis] = 2 * size
        return stacked.reshape(shape)

    return along(along(t, 1), 2)  # height, then width


def forward(leaves, image, variant):
    eucl = variant == "euclidean"
    convs = []
    for b, name in enumerate(BLOCKS):
        for j, conv in enumerate(("conv1", "conv2")):
            convs.append(Conv(f"{name}.{conv}", leaves[4 * b + 2 * j], leaves[4 * b + 2 * j + 1], variant))
    convs.append(Conv("head", leaves[36], leaves[37], variant))

    def block(t, b):
        a = np.maximum(layer_norm(convs[2 * b](t), not eucl), 0)
        return np.maximum(layer_norm(convs[2 * b + 1](a), not eucl), 0)

    t = image if eucl else ALPHA * image
    skips = []
    for b in range(4):
        t = block(t, b)
        skips.append(t)
        n, h, w, ch = t.shape
        t = t.reshape(n, h // 2, 2, w // 2, 2, ch).mean(axis=(2, 4))
    t = block(t, 4)
    for i, level in enumerate(range(3, -1, -1)):
        up = upsample(t, geodesic=variant == "hyperbolic")
        skip = skips[level]
        if eucl:
            t = np.concatenate([up, skip], axis=-1)
        else:
            d = up.shape[-1] + skip.shape[-1]
            t = np.concatenate([beta_ratio(d, up.shape[-1]) * up, beta_ratio(d, skip.shape[-1]) * skip], axis=-1)
        t = block(t, 5 + i)
    convs[-1](t)
    return {c.name: c.stats() for c in convs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--main", type=Path, nargs="+", required=True, help="bias_layers.csv files of the main run")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--crops", type=int, default=8, help="smoke tests only")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    main_rows = {}
    for path in args.main:
        with path.open(newline="") as handle:
            for rec in csv.DictReader(handle):
                main_rows[(rec["run_id"], rec["layer"], rec["condition"])] = (float(rec["S"]), float(rec["E"]))
    out_rows, prov = [], {"script_sha256": sha256_file(Path(__file__).resolve()), "numpy": np.__version__,
                          "python": sys.version, "models": {}}
    for (arm, task), (variant, run_root) in MODELS.items():
        t0 = time.perf_counter()
        info = json.loads((args.inputs / f"inputs_{task}.json").read_text())
        npz = args.inputs / f"inputs_{task}.npz"
        assert sha256_file(npz) == info["file_sha256"]
        ckpt = Path(run_root) / CKPT
        with np.load(ckpt) as z:
            keys = sorted(z.keys())
            assert keys == [f"leaf_{i:05d}" for i in range(38)], keys
            leaves = [np.asarray(z[k], np.float64) for k in keys]
        prov["models"][Path(run_root).name] = {"arm": arm, "task": task, "variant": variant,
                                               "checkpoint_sha256": sha256_file(ckpt)}
        run_id = Path(run_root).name
        with np.load(npz) as z:
            images = {c: np.asarray(z[c], np.float64)[: args.crops] for c in ("clean", "gauss75")}
        for cond, image in images.items():
            stats = forward(leaves, image, variant)
            for layer, st in stats.items():
                s_main, e_main = main_rows[(run_id, layer, cond)]
                out_rows.append({"arm": arm, "task": task, "run_id": run_id, "variant": variant, "condition": cond,
                                 "layer": layer, "S_main": s_main, **st, "E_main": e_main,
                                 "S_rel_diff": abs(st["S_independent"] - s_main) / abs(s_main),
                                 "E_rel_diff": abs(st["E_independent"] - e_main) / abs(e_main)})
            worst = max(r["S_rel_diff"] for r in out_rows if r["run_id"] == run_id and r["condition"] == cond)
            print(f"{run_id} {cond}: max S rel diff {worst:.2e} ({time.perf_counter() - t0:.0f}s)", flush=True)
        with (args.output / "independent_check.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(out_rows[0]))
            writer.writeheader()
            writer.writerows(out_rows)
        (args.output / "independent_check_provenance.json").write_text(json.dumps(prov, indent=1))
    for mod in ("jax", "hyperjax", "hypergan_exp", "reduced_form_np"):
        assert mod not in sys.modules, f"{mod} was imported"
    print("done", flush=True)


if __name__ == "__main__":
    main()
