"""M2 (nonlinearity use of the C1 generators) with the forward-pass sanity check. Post hoc, CPU only.

Usage (CPU only), one process per task with that task's code tree and environment:
  CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu PYTHONPATH=third_party/hyperjax/src:src \
      python analysis/r2_mechanism/scripts/m2_server.py TASK OUTDIR [--sanity-images N]
Reads OUTDIR/subset.json (written by m1_m3_server.py). Writes m2_sanity_<task>.csv, m2_layer_stats_<task>.csv and
m2_validation_<task>.json. Aborts (exit 3) if the sanity check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import lax

from mech_common import SEEDS, SIGMA_ORDER, SUBSET_SEED, config_path, corrupted_inputs, gaussian_manifest, \
    load_prediction, load_test_images, run_dir

TILE, OVERLAP, BATCH = 256, 128, 16


def build(task: str, arm: str, seed: int):
    from hypergan_exp.checkpoint import load_pytree
    from hypergan_exp.models.phase1 import build_phase1_models
    from hypergan_exp.models.reduced_form import ReducedPoincareUNet
    from hypergan_exp.phase1_config import load_phase1_config
    from hypergan_exp.seeding import SeedRegistry

    cfg = load_phase1_config(config_path(task, arm, seed))
    seeds = SeedRegistry.for_development_run(cfg.experiment.seed)
    models = build_phase1_models(cfg, seeds.key("model_initialization_seed", "phase1-generator"),
                                 seeds.key("model_initialization_seed", "phase1-discriminator"))
    settings = json.loads((run_dir(task, arm, seed) / "artifacts/evaluation_settings.json").read_text())
    ck = Path(settings["checkpoint_path"])
    if "checkpoint_sha256" in settings:
        if hashlib.sha256(ck.read_bytes()).hexdigest() != settings["checkpoint_sha256"]:
            raise ValueError(f"checkpoint sha mismatch {ck}")
    params = load_pytree(ck, models.generator_params)
    g = cfg.model.generator
    red = ReducedPoincareUNet(curvature=g.curvature, max_radial_argument=g.max_radial_argument,
                              input_tangent_scale=g.input_tangent_scale,
                              layer_norm_epsilon=models.generator_spec.layer_norm_epsilon,
                              radial_scale=g.radial_scale_R, flat_ablation=g.flat_ablation)
    return cfg, models, params, red, ck


def tile_starts(h: int, w: int):
    from hypergan_exp.evaluation.phase1 import _axis_padding
    stride, border = TILE - OVERLAP, OVERLAP // 2
    top, bottom = _axis_padding(h, TILE, stride, border)
    left, right = _axis_padding(w, TILE, stride, border)
    ph, pw = h + top + bottom, w + left + right
    starts = [(y, x) for y in range(0, ph - TILE + 1, stride) for x in range(0, pw - TILE + 1, stride)]
    return (top, bottom, left, right), starts


def pick_tiles(image: np.ndarray, index: int) -> np.ndarray:
    (top, bottom, left, right), starts = tile_starts(image.shape[0], image.shape[1])
    padded = np.pad(image, ((top, bottom), (left, right), (0, 0)), mode="reflect")
    rng = np.random.default_rng(SUBSET_SEED + index)
    chosen = rng.choice(len(starts), size=min(4, len(starts)), replace=False)
    return np.stack([padded[starts[i][0]:starts[i][0] + TILE, starts[i][1]:starts[i][1] + TILE] for i in sorted(chosen)])


def make_stats_fn(red):
    from hypergan_exp.models.reduced_form import _cosh_twice, _sinhc_twice
    from hyperjax.nn.poincare_beta import _dimension_beta_ratio, dimension_beta
    from hyperjax.utils.numerics import sinhc

    c = jnp.float32(red.effective_curvature)
    sqrt_c = jnp.sqrt(c)

    def q(x):
        x = jnp.ravel(x)
        return jnp.stack([jnp.median(x), jnp.percentile(x, 90.0), jnp.max(x)])

    def rel(a, b):
        return jnp.linalg.norm(jnp.ravel(a - b)) / jnp.linalg.norm(jnp.ravel(b))

    def conv_parts(t, kernel, offset):
        kh, kw, ch, _ = kernel.shape
        beta = dimension_beta(kh * kw * ch, dtype=t.dtype) / dimension_beta(ch, dtype=t.dtype)
        dot = beta * lax.conv_general_dilated(t, kernel, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC"))
        knorm = jnp.sqrt(jnp.sum(jnp.square(kernel.reshape(-1, kernel.shape[-1])), axis=0))
        t0 = 2.0 * (dot - knorm * offset)
        box = lax.reduce_window(jnp.sum(jnp.square(t), axis=-1, keepdims=True), 0.0, lax.add, (1, kh, kw, 1),
                                (1, 1, 1, 1), "SAME")
        s2 = c * jnp.square(beta) * box
        oriented = dot / knorm
        rho = 2.0 * sqrt_c * offset
        b = 2.0 * _sinhc_twice(s2) * oriented * jnp.cosh(rho) - _cosh_twice(s2) * (2.0 * offset) * sinhc(rho)
        a_score = sqrt_c * b
        v = 2.0 * knorm * jnp.arcsinh(a_score) / sqrt_c
        a_out = jnp.sinh(sqrt_c * v)
        s_big = jnp.linalg.norm(a_out, axis=-1, keepdims=True)
        t_rep = jnp.arcsinh(s_big) / (2.0 * sqrt_c * s_big) * a_out
        tc = red._conv(t, kernel, offset)
        large = jnp.mean((jnp.abs(rho) > 0.2 * jnp.log(jnp.finfo(jnp.float32).max)).astype(jnp.float32))
        return dict(t0=t0, tc=tc, t_rep=t_rep, v_half=0.5 * v, s=jnp.sqrt(s2), a_score=jnp.abs(a_score),
                    out_arg=jnp.abs(sqrt_c * v), kappa_arg=s_big, large=large)

    def record(p, normed: bool):
        st = dict(s=q(p["s"]), a_score=q(p["a_score"]), out_arg=q(p["out_arg"]), kappa_arg=q(p["kappa_arg"]),
                  d_raw=rel(p["tc"], p["t0"]), d_score=rel(p["v_half"], p["t0"]), rep_err=rel(p["t_rep"], p["tc"]),
                  large=p["large"])
        if normed:
            st["d_norm"] = rel(red._norm(p["tc"]), red._norm(p["t0"]))
        else:
            st["d_sigmoid"] = rel(jax.nn.sigmoid(p["tc"]), jax.nn.sigmoid(p["t0"]))
            st["sat_out"] = jnp.mean(((jax.nn.sigmoid(p["tc"]) <= 1 / 255) | (jax.nn.sigmoid(p["tc"]) >= 254 / 255))
                                     .astype(jnp.float32))
        return st

    def forward(params, image):
        t = red.input_tangent_scale * image
        stats = {}
        encoder = []

        def block(blk, t, name):
            p1 = conv_parts(t, blk.first.kernel, blk.first.offset)
            stats[name + ".first"] = record(p1, True)
            h = jax.nn.relu(red._norm(p1["tc"]))
            p2 = conv_parts(h, blk.second.kernel, blk.second.offset)
            stats[name + ".second"] = record(p2, True)
            return jax.nn.relu(red._norm(p2["tc"]))

        for i, blk in enumerate(params.encoder):
            t = block(blk, t, f"enc{i}")
            encoder.append(t)
            n, h, w, ch = t.shape
            t = t.reshape(n, h // 2, 2, w // 2, 2, ch).mean(axis=(2, 4))
        t = block(params.bottleneck, t, "bottleneck")
        for i, (blk, skip) in enumerate(zip(params.decoder, reversed(encoder), strict=True)):
            up = red._upsample(t)
            total = up.shape[-1] + skip.shape[-1]
            fused = jnp.concatenate([_dimension_beta_ratio(total, up.shape[-1], up.dtype) * up,
                                     _dimension_beta_ratio(total, skip.shape[-1], up.dtype) * skip], axis=-1)
            t = block(blk, fused, f"dec{i}")
        ph = conv_parts(t, params.output_head.kernel, params.output_head.offset)
        stats["head"] = record(ph, False)
        return stats, ph["tc"]

    return jax.jit(forward)


def validate_s(red, params, tile: np.ndarray) -> dict:
    """V: s from the box filter (as in the reduced form) vs explicit 3x3 patches in numpy, on enc0.second."""
    from hyperjax.nn.poincare_beta import dimension_beta
    t = red.input_tangent_scale * jnp.asarray(tile[None])
    blk = params.encoder[0]
    h = np.asarray(jax.nn.relu(red._norm(red._conv(t, blk.first.kernel, blk.first.offset))))[0]  # H W C
    ch = h.shape[-1]
    beta = float(dimension_beta(9 * ch, dtype=jnp.float64) / dimension_beta(ch, dtype=jnp.float64))
    c = red.effective_curvature
    padded = np.pad(h.astype(np.float64), ((1, 1), (1, 1), (0, 0)))
    explicit = np.zeros(h.shape[:2])
    for dy in range(3):
        for dx in range(3):
            explicit += np.sum(padded[dy:dy + h.shape[0], dx:dx + h.shape[1]] ** 2, axis=-1)
    s_explicit = np.sqrt(c) * beta * np.sqrt(explicit)
    box = lax.reduce_window(jnp.sum(jnp.square(jnp.asarray(h[None])), axis=-1, keepdims=True), 0.0, lax.add,
                            (1, 3, 3, 1), (1, 1, 1, 1), "SAME")
    s_box = np.sqrt(c * beta ** 2 * np.asarray(box)[0, ..., 0])
    return dict(layer="enc0.second input", max_abs_diff=float(np.max(np.abs(s_box - s_explicit))),
                max_s=float(s_explicit.max()), median_s=float(np.median(s_explicit)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task"); ap.add_argument("out", type=Path)
    ap.add_argument("--sanity-images", type=int, default=2)
    args = ap.parse_args()
    task, out = args.task, args.out
    from hypergan_exp.evaluation.phase1 import TilingSpec, _tiled_inference

    subset = json.loads((out / "subset.json").read_text())[task]
    images = load_test_images(task, subset)
    cpu = jax.devices("cpu")[0]
    sanity, layer_rows, validation = [], [], {}
    for seed in SEEDS[task]["c1"]:
        t0 = time.time()
        cfg, models, params, red, ck = build(task, "c1", seed)
        params = jax.device_put(params, cpu)
        pm = gaussian_manifest(task, "c1", seed)
        tm = pd.read_parquet(run_dir(task, "c1", seed) / "artifacts/test_metrics.parquet")
        tm = tm[(tm.corruption_axis == "gaussian") & (tm.replicate == 0)].set_index(["source_unit_id", "severity_order"])
        inputs = {sid: corrupted_inputs(task, s, sid, pm) for sid, (s, _) in images.items()}

        # Sanity 1: my reduced apply equals the bundle's generator_apply on a tile.
        tile = pick_tiles(inputs[subset[0]][75], 0)[:1]
        mine = np.asarray(jax.nn.sigmoid(red.apply(params, jnp.asarray(tile))))
        theirs = np.asarray(models.generator_apply(params, jnp.asarray(tile)))
        apply_diff = float(np.max(np.abs(mine - theirs)))
        # Sanity 2: full tiled inference reproduces the evaluator's per-image PSNR and stored prediction.
        compiled = jax.jit(models.generator_apply)
        for sid in subset[:args.sanity_images]:
            tgt = images[sid][1].astype(np.float32) / np.float32(255)
            tgt = tgt[..., None] if tgt.ndim == 2 else tgt
            for sigma in (0, 75):
                ts = time.time()
                pred, _ = _tiled_inference(inputs[sid][sigma], compiled_apply=compiled, model_params=params, device=cpu,
                                           spec=TilingSpec(tile_size=TILE, overlap=OVERLAP, batch_size=BATCH))
                mse = float(np.mean((pred.astype(np.float64) - tgt.astype(np.float64)) ** 2))
                psnr = 10 * np.log10(1 / mse)
                r = pm[(pm.source_unit_id.astype(str) == sid) & (pm.severity_order == SIGMA_ORDER[sigma])].iloc[0]
                stored = load_prediction(task, "c1", seed, r)
                ev = float(tm.loc[(r.source_unit_id, SIGMA_ORDER[sigma])].psnr_db)
                sanity.append(dict(task=task, seed=seed, image=sid, sigma=sigma, psnr_cpu=psnr, psnr_evaluator=ev,
                                   d_psnr=psnr - ev, max_abs_vs_stored=float(np.max(np.abs(pred[..., 0] - stored))),
                                   apply_max_abs=apply_diff, seconds=time.time() - ts))
                print("sanity", sanity[-1], flush=True)
        pd.DataFrame(sanity).to_csv(out / f"m2_sanity_{task}.csv", index=False)
        if any(abs(r["d_psnr"]) > 0.01 for r in sanity) or apply_diff > 1e-5:
            print("SANITY FAILED; stopping before any M2 measure", flush=True)
            sys.exit(3)

        stats_fn = make_stats_fn(red)
        for idx, sid in enumerate(subset):
            for sigma in SIGMA_ORDER:
                tiles = pick_tiles(inputs[sid][sigma], idx)
                stats, _ = stats_fn(params, jnp.asarray(tiles))
                for layer, st in stats.items():
                    row = dict(task=task, seed=seed, image=sid, sigma=sigma, layer=layer)
                    for k, v in st.items():
                        v = np.asarray(v)
                        if v.ndim == 0:
                            row[k] = float(v)
                        else:
                            row.update({f"{k}_median": float(v[0]), f"{k}_p90": float(v[1]), f"{k}_max": float(v[2])})
                    layer_rows.append(row)
            if idx == 0 and not validation:
                validation["s_two_ways"] = validate_s(red, params, pick_tiles(inputs[sid][0], 0)[0])
                print("validation", validation, flush=True)
        pd.DataFrame(layer_rows).to_csv(out / f"m2_layer_stats_{task}.csv", index=False)
        rep = max(r["rep_err"] for r in layer_rows if r["seed"] == seed)
        validation[f"rep_err_max_seed{seed}"] = rep
        print(f"model {task} c1 {seed} done in {time.time() - t0:.0f}s; max replicated-T error {rep:.2e}", flush=True)
        (out / f"m2_validation_{task}.json").write_text(json.dumps(validation, indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
