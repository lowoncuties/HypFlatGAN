#!/usr/bin/env python
"""Size of the learned additive constants (biases) in trained U-Net generators.

Post hoc and descriptive; CPU only; no training.  For every convolution of the
generator (2 per block x 9 blocks + the 1x1 head = 19) and every output channel k,
on the fixed 8-crop training diagnostic batch of the task (clean and Gaussian
sigma = 75/255; see prepare_inputs.py), the pre-normalisation response is split
into a bias-free kernel term K_k(x) and an additive constant b_k:

  variant     arms                 K_k(x)                 b_k
  euclidean   E/E, E/E+aug         conv(W, x)_k           conv bias
  flat        C0, L0 (R = 0)       2 <q, z_k>             -2 |z_k| r_k
  free_bias   A1 (R = 0)           2 <q, z_k>             trained bias
  hyperbolic  H/E, H/E+aug (R = 1) 2 <q, z_k>             -2 |z_k| r_k   (flat-equivalent)

q is the beta-scaled 3x3 HWC patch (beta_{9C}/beta_C) of the layer's
origin-tangent input, which includes the network's own input scaling (0.1).  For
the hyperbolic variant the layer computes T = kappa g(<q,z_k>, |q|, |z_k|, r_k), a
nonlinear function, so K + b is the flat-equivalent response, not the output.

Per layer and condition (N = pixels of the 8 crops):
  S = median_k |b_k| / RMS_pixels(K_k)        (bias share)
  E = sum_k N b_k^2 / sum_k ||K_k||^2         (bias energy fraction)
Secondary (declared before any result): the same after removing the per-pixel
channel mean that the layer norm subtracts (S_centered, E_centered; not for the head).

Layer inputs and outputs come from the implementation that trained each model,
teacher-forced block by block from its own captured block outputs.  Validation 1:
K + b (Euclidean, flat, free bias) or kappa g of the same terms (hyperbolic) must
reproduce the implementation's pre-normalisation output; the maximum relative error
is reported per layer.  Writes only to --output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REDUCED_FORM_SCRIPTS = Path(__file__).resolve().parents[3] / "tests" / "reference"
sys.path.insert(0, str(REDUCED_FORM_SCRIPTS))
import reduced_form_np as rf  # noqa: E402  (validated NumPy reduced form, read-only import)

HYPERJAX_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "hyperjax"
CHECKPOINT = Path("checkpoints/step_0100000/generator_ema.npz")
BLOCKS = ("E1", "E2", "E3", "E4", "B", "D4", "D3", "D2", "D1")
CONDITIONS = ("clean", "gauss75")
BS = 2  # crops per implementation call (memory)
GIT_SCOPE = ("src", "configs", "scripts", "tests", "pyproject.toml", "uv.lock", "EXPERIMENT_PROTOCOL.md")
HYPERJAX_SCOPE = ("src", "pyproject.toml", "uv.lock")

ROOT = os.environ.get("HYPERGAN_SHARED_ROOT", "shared")
ORIG = f"{ROOT}/post-m4-generator-confirmatory-v2/training"
FLAT = f"{ROOT}/followup_r1/flat_v1/training"
AUG = f"{ROOT}/followup_r1/noiseaug_v1/training"
SEEDS = (1001, 1002, 1003)
# arm -> [(task, run-root pattern)]
ARMS = {
    "EE": [("jsrt_bone", ORIG + "/jsrt_bone_ee_m7_generator_confirmatory_fold0_seed{seed}"),
           ("lodopab_ct", ORIG + "/lodopab_ct_ee_m7_generator_confirmatory_seed{seed}")],
    "HE": [("jsrt_bone", ORIG + "/jsrt_bone_he_m7_generator_confirmatory_fold0_seed{seed}"),
           ("lodopab_ct", ORIG + "/lodopab_ct_he_m7_generator_confirmatory_seed{seed}")],
    "EE_aug": [("jsrt_bone", AUG + "/jsrt_bone_ee_followup_r1_noiseaug_fold0_seed{seed}")],
    "C0": [("jsrt_bone", FLAT + "/jsrt_bone_he_followup_r1c_r0_fold0_seed{seed}")],
    "A1": [("jsrt_bone", FLAT + "/jsrt_bone_he_followup_r1c_a1freebias_fold0_seed{seed}")],
    "HE_aug": [("jsrt_bone", FLAT + "/jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed{seed}")],
    "L0": [("lodopab_ct", FLAT + "/lodopab_ct_exploratory_he_followup_r1c_r0_seed{seed}")],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_cpu() -> None:
    if os.environ.get("JAX_PLATFORMS") != "cpu" or os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise RuntimeError("set JAX_PLATFORMS=cpu and CUDA_VISIBLE_DEVICES=''")
    import jax

    if jax.default_backend() != "cpu" or any(d.platform != "cpu" for d in jax.devices()):
        raise RuntimeError("a non-CPU JAX device is visible")


def load_inputs(inputs_dir: Path, task: str) -> dict[str, np.ndarray]:
    info = json.loads((inputs_dir / f"inputs_{task}.json").read_text())
    path = inputs_dir / f"inputs_{task}.npz"
    if sha256_file(path) != info["file_sha256"]:
        raise ValueError(f"input file hash mismatch: {path}")
    with np.load(path) as z:
        return {c: np.asarray(z[c], np.float32) for c in CONDITIONS}


# --------------------------------------------------------------------------
# float64 NumPy decomposition
# --------------------------------------------------------------------------


def conv_same(t: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Cross-correlation, zero SAME padding, HWIO kernel, no bias (float64)."""
    kh, kw, cin, k = kernel.shape
    n, h, w, c = t.shape
    assert c == cin
    ph, pw = (kh - 1) // 2, (kw - 1) // 2
    tp = np.pad(t, ((0, 0), (ph, kh - 1 - ph), (pw, kw - 1 - pw), (0, 0)))
    out = np.zeros((n * h * w, k), np.float64)
    for dy in range(kh):
        for dx in range(kw):
            out += np.ascontiguousarray(tp[:, dy:dy + h, dx:dx + w, :]).reshape(-1, cin) @ kernel[dy, dx]
    return out.reshape(n, h, w, k)


def box_sq(t: np.ndarray, kh: int, kw: int) -> np.ndarray:
    """Sum over the kh x kw window (zero padding) of the squared channel norm."""
    n, h, w, _ = t.shape
    ph, pw = (kh - 1) // 2, (kw - 1) // 2
    sq = np.pad(np.sum(t * t, axis=-1), ((0, 0), (ph, kh - 1 - ph), (pw, kw - 1 - pw)))
    out = np.zeros((n, h, w), np.float64)
    for dy in range(kh):
        for dx in range(kw):
            out += sq[:, dy:dy + h, dx:dx + w]
    return out[..., None]


def column_norms(kernel: np.ndarray) -> np.ndarray:
    return np.linalg.norm(kernel.reshape(-1, kernel.shape[-1]), axis=0)


def log0_ball(x: np.ndarray, c: float) -> np.ndarray:
    return rf.log0(np.asarray(x, np.float64), c)


def bias_stats(K: np.ndarray, b: np.ndarray) -> dict:
    k = K.shape[-1]
    flatK = K.reshape(-1, k)
    n_pix = flatK.shape[0]
    ms = np.mean(flatK * flatK, axis=0)  # mean square per channel over pixels
    rms = np.sqrt(ms)
    absb = np.abs(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(rms > 0, absb / rms, np.inf)
    row = {"out_channels": k, "pixels": n_pix,
           "S": float(np.median(ratio)), "E": float(np.sum(b * b) / np.sum(ms)),
           "ratio_p25": float(np.quantile(ratio, 0.25)), "ratio_p75": float(np.quantile(ratio, 0.75)),
           "ratio_max": float(np.max(ratio)), "frac_ratio_gt1": float(np.mean(ratio > 1)),
           "n_rms_zero": int(np.sum(rms == 0)), "rmsK_median": float(np.median(rms)),
           "absb_median": float(np.median(absb)), "b_mean": float(np.mean(b))}
    if k > 1:
        Kc = flatK - flatK.mean(axis=1, keepdims=True)
        bc = b - b.mean()
        msc = np.mean(Kc * Kc, axis=0)
        rmsc = np.sqrt(msc)
        with np.errstate(divide="ignore", invalid="ignore"):
            rc = np.where(rmsc > 0, np.abs(bc) / rmsc, np.inf)
        row["S_centered"] = float(np.median(rc))
        row["E_centered"] = float(np.sum(bc * bc) / np.sum(msc))
    else:
        row["S_centered"] = row["E_centered"] = float("nan")
    return row


def check(recon: np.ndarray, impl: np.ndarray) -> dict:
    impl = np.asarray(impl, np.float64)
    d = recon - impl
    return {"check_max_abs": float(np.max(np.abs(d))),
            "check_max_rel": float(np.max(np.abs(d)) / np.max(np.abs(impl))),
            "check_rel_l2": float(np.linalg.norm(d) / np.linalg.norm(impl)),
            "impl_max_abs": float(np.max(np.abs(impl)))}


# --------------------------------------------------------------------------
# implementations: teacher-forced per-block recomputation with the training code
# --------------------------------------------------------------------------


def chunked(fn, *arrays):
    parts = None
    for i in range(0, arrays[0].shape[0], BS):
        res = [np.asarray(r) for r in fn(*[a[i:i + BS] for a in arrays])]
        parts = [[r] for r in res] if parts is None else [p + [r] for p, r in zip(parts, res)]
    return [np.concatenate(p) for p in parts]


def impl_beta(cin: int, kh: int, kw: int) -> float:
    """beta_{kh kw C}/beta_C exactly as the training code evaluates it (float32)."""
    import jax
    import jax.numpy as jnp
    from hyperjax.nn.poincare_beta import dimension_beta

    with jax.ensure_compile_time_eval():
        return float(dimension_beta(kh * kw * cin, dtype=jnp.float32) / dimension_beta(cin, dtype=jnp.float32))


class Implementation:
    """Uniform access: capture, block inputs, block terms, head, coordinates."""

    variant: str
    curvature: float | None = None

    def tangent(self, x: np.ndarray) -> np.ndarray:  # implementation coords -> tangent (float64)
        return np.asarray(x, np.float64)


class EuclideanImpl(Implementation):
    variant = "euclidean"

    def __init__(self, models, params):
        import jax
        import jax.numpy as jnp
        from hyperjax.image.unet import (_euclidean_average_pool2d, _euclidean_layer_norm,
                                         _euclidean_origin_aligned_resize2d)
        from hyperjax.nn.euclidean_layers import apply_euclidean_conv2d

        spec = models.generator_spec
        assert spec.activation == "relu" and tuple(spec.features) == (32, 64, 128, 256, 256)
        assert spec.kernel_size in (3, (3, 3)) and spec.pool_size in (2, (2, 2))
        eps = float(spec.layer_norm_epsilon)
        self.eps = eps
        self.params = params
        self.capture = jax.jit(models.generator_capture)

        @jax.jit
        def block(bp, X):
            T1 = apply_euclidean_conv2d(bp.first, X, padding="SAME")
            a1 = jax.nn.relu(_euclidean_layer_norm(T1, eps))
            T2 = apply_euclidean_conv2d(bp.second, a1, padding="SAME")
            return T1, a1, T2, jax.nn.relu(_euclidean_layer_norm(T2, eps))

        self.block = block
        self.first_input = jax.jit(lambda x: x)
        self.pool = jax.jit(lambda z: _euclidean_average_pool2d(z, (2, 2)))
        self.dec_input = jax.jit(lambda prev, skip: jnp.concatenate(
            (_euclidean_origin_aligned_resize2d(prev, skip.shape[1:3]), skip), axis=-1))
        self.head = jax.jit(lambda hp, z: (apply_euclidean_conv2d(hp, z, padding="SAME"),))

    @staticmethod
    def conv_params(p):
        return np.asarray(p.kernel, np.float64), np.asarray(p.bias, np.float64)


class HyperJAXPoincareImpl(Implementation):
    variant = "hyperbolic"

    def __init__(self, models, params):
        import jax
        from hyperjax.image.geodesic_resize import poincare_geodesic_bilinear_resize2d
        from hyperjax.image.skip_fusion import poincare_beta_skip_fusion
        from hyperjax.image.tangent_pooling import poincare_origin_tangent_average_pool2d
        from hyperjax.manifolds.poincare import PoincareBall
        from hyperjax.nn.poincare_conv import poincare_conv2d_hnnpp_tangent_output
        from hyperjax.nn.poincare_tangent import poincare_tangent_layer_norm_coordinates

        spec = models.generator_spec
        c = -spec.bottleneck_curvature
        assert spec.encoder_curvatures == (-c,) * 4 and spec.decoder_curvatures == (-c,) * 4 and c == 0.1
        assert spec.layer_norm_epsilon == 1e-5 and spec.max_radial_argument == 1.0
        assert spec.input_tangent_scale == 0.1 and spec.activation == "relu"
        assert tuple(spec.features) == (32, 64, 128, 256, 256)
        self.curvature = c
        self.params = params
        self.capture = jax.jit(models.generator_capture)
        ball = PoincareBall(-c)
        eps, m, alpha = spec.layer_norm_epsilon, spec.max_radial_argument, spec.input_tangent_scale

        def ln(t):
            return poincare_tangent_layer_norm_coordinates(t, manifold=ball, axes=-1, epsilon=eps,
                                                           max_radial_argument=m)

        @jax.jit
        def block(bp, X):
            T1 = poincare_conv2d_hnnpp_tangent_output(bp.first, X, manifold=ball, padding="SAME")
            a1 = jax.nn.relu(ln(T1))
            T2 = poincare_conv2d_hnnpp_tangent_output(bp.second, a1, manifold=ball, inputs_are_tangent=True,
                                                      padding="SAME")
            return T1, a1, T2, ball.expmap0(jax.nn.relu(ln(T2)))

        self.block = block
        self.first_input = jax.jit(lambda x: ball.expmap0(alpha * x))
        self.pool = jax.jit(lambda z: poincare_origin_tangent_average_pool2d(
            z, manifold=ball, window_size=(2, 2), stride=(2, 2), padding="VALID"))

        @jax.jit
        def dec_input(prev, skip):
            up = poincare_geodesic_bilinear_resize2d(prev, manifold=ball, output_size=skip.shape[1:3])
            return poincare_beta_skip_fusion(up, skip, manifold=ball)

        self.dec_input = dec_input
        self.head = jax.jit(lambda hp, z: (poincare_conv2d_hnnpp_tangent_output(hp, z, manifold=ball,
                                                                               padding="SAME"),))

    def tangent(self, x):  # block inputs/outputs are ball points
        return log0_ball(x, self.curvature)

    @staticmethod
    def conv_params(p):
        return np.asarray(p.kernel, np.float64), np.asarray(p.offset, np.float64)


class ReducedImpl(Implementation):
    """The follow-up reduced-form trainer (R = 0 flat / free bias, R = 1 hyperbolic)."""

    def __init__(self, models, params, config):
        import jax
        import jax.numpy as jnp
        from hyperjax.nn.poincare_beta import _dimension_beta_ratio
        from hypergan_exp.models.reduced_form import ReducedPoincareUNet

        g = config.model.generator
        assert g.implementation == "reduced" and g.geometry == "poincare"
        assert float(g.curvature) == 0.1 and float(g.max_radial_argument) == 1.0
        assert float(g.input_tangent_scale) == 0.1 and g.activation == "relu"
        assert tuple(g.features) == (32, 64, 128, 256, 256)
        ablation = getattr(g, "flat_ablation", "none")
        kwargs = dict(curvature=g.curvature, max_radial_argument=g.max_radial_argument,
                      input_tangent_scale=g.input_tangent_scale,
                      layer_norm_epsilon=models.generator_spec.layer_norm_epsilon, radial_scale=g.radial_scale_R)
        if hasattr(g, "flat_ablation"):
            kwargs["flat_ablation"] = ablation
        red = ReducedPoincareUNet(**kwargs)
        self.reduced = red
        self.R = float(g.radial_scale_R)
        self.flat_ablation = ablation
        if self.R == 0.0:
            self.variant = {"none": "flat", "free_bias": "free_bias"}[ablation]
        elif self.R == 1.0:
            self.variant = "hyperbolic"
            self.curvature = red.effective_curvature
        else:
            raise ValueError(f"unsupported R = {self.R}")
        self.params = params
        self.capture = jax.jit(models.generator_capture)
        self.own_apply = jax.jit(red.apply)  # same object as the trainer builds; checked against capture

        @jax.jit
        def block(bp, t):
            T1 = red._conv(t, bp.first.kernel, bp.first.offset)
            a1 = jax.nn.relu(red._norm(T1))
            T2 = red._conv(a1, bp.second.kernel, bp.second.offset)
            return T1, a1, T2, jax.nn.relu(red._norm(T2))

        def pool(t):
            n, h, w, ch = t.shape
            return t.reshape(n, h // 2, 2, w // 2, 2, ch).mean(axis=(2, 4))

        @jax.jit
        def dec_input(prev, skip):
            up = red._upsample(prev)
            total = up.shape[-1] + skip.shape[-1]
            return jnp.concatenate([_dimension_beta_ratio(total, up.shape[-1], up.dtype) * up,
                                    _dimension_beta_ratio(total, skip.shape[-1], up.dtype) * skip], axis=-1)

        self.block = block
        self.first_input = jax.jit(lambda x: red.input_tangent_scale * x)
        self.pool = jax.jit(pool)
        self.dec_input = dec_input
        self.head = jax.jit(lambda hp, t: (red._conv(t, hp.kernel, hp.offset),))

    @staticmethod
    def conv_params(p):
        return np.asarray(p.kernel, np.float64), np.asarray(p.offset, np.float64)


# --------------------------------------------------------------------------
# analysis of one model
# --------------------------------------------------------------------------


def decompose(impl: Implementation, t_in: np.ndarray, kernel: np.ndarray, p: np.ndarray, out_impl: np.ndarray):
    kh, kw, cin, _ = kernel.shape
    if impl.variant == "euclidean":
        K = conv_same(t_in, kernel)
        b = p
        return K, b, check(K + b, out_impl), "K+b vs conv output"
    beta = impl_beta(cin, kh, kw)
    dot = beta * conv_same(t_in, kernel)
    zn = column_norms(kernel)
    K = 2.0 * dot
    b = p if impl.variant == "free_bias" else -2.0 * zn * p
    if impl.variant in ("flat", "free_bias"):
        return K, b, check(K + b, out_impl), "K+b vs conv output"
    qn = beta * np.sqrt(box_sq(t_in, kh, kw))
    _, T, _ = rf.hnnpp_reduced(dot, qn, zn, p, impl.curvature)
    return K, b, check(T, out_impl), "kappa*g(<q,z>,|q|,|z|,r) vs conv output (K+b is flat-equivalent only)"


def analyse_model(impl: Implementation, x: np.ndarray, base: dict) -> tuple[list[dict], list[dict]]:
    import jax.numpy as jnp

    rows, checks = [], []
    params = impl.params
    blocks_p = [*params.encoder, params.bottleneck, *params.decoder]
    # the implementation's own forward: raw head output and the 9 block outputs
    fields = chunked(lambda xx: (lambda r: (r[1].output, *r[1].encoder, r[1].bottleneck, *r[1].decoder))(
        impl.capture(params, jnp.asarray(xx))), x)
    raw_cap, block_cap = fields[0], fields[1:]
    assert len(block_cap) == 9
    if isinstance(impl, ReducedImpl):
        own = chunked(lambda xx: (impl.own_apply(params, jnp.asarray(xx)),), x)[0]
        checks.append({**base, "quantity": "reduced_instance_raw_vs_trainer_capture",
                       **check(np.asarray(own, np.float64), raw_cap)})
    for bi, name in enumerate(BLOCKS):
        if bi == 0:
            X = chunked(lambda xx: (impl.first_input(jnp.asarray(xx)),), x)[0]
        elif bi <= 4:
            X = chunked(lambda zz: (impl.pool(jnp.asarray(zz)),), block_cap[bi - 1])[0]
        else:
            X = chunked(lambda pp, ss: (impl.dec_input(jnp.asarray(pp), jnp.asarray(ss)),),
                        block_cap[bi - 1], block_cap[8 - bi])[0]
        bp = blocks_p[bi]
        T1, a1, T2, out = chunked(lambda XX: impl.block(bp, jnp.asarray(XX)), X)
        checks.append({**base, "quantity": f"{name}_block_recompute_vs_capture",
                       **check(np.asarray(out, np.float64), block_cap[bi])})
        for conv, t_in, cp, T in (("conv1", impl.tangent(X), bp.first, T1),
                                  ("conv2", np.asarray(a1, np.float64), bp.second, T2)):
            kernel, p = impl.conv_params(cp)
            K, b, chk, what = decompose(impl, t_in, kernel, p, T)
            layer = f"{name}.{conv}"
            cls = "first" if layer == "E1.conv1" else "inner"
            rows.append({**base, "layer": layer, "layer_class": cls, "in_channels": kernel.shape[2],
                         **bias_stats(K, b), **chk, "check": what})
            del K
    hp = params.output_head
    (raw,) = chunked(lambda zz: impl.head(hp, jnp.asarray(zz)), block_cap[8])
    checks.append({**base, "quantity": "head_recompute_vs_capture", **check(np.asarray(raw, np.float64), raw_cap)})
    kernel, p = impl.conv_params(hp)
    K, b, chk, what = decompose(impl, impl.tangent(block_cap[8]), kernel, p, raw)
    rows.append({**base, "layer": "head", "layer_class": "head", "in_channels": kernel.shape[2],
                 **bias_stats(K, b), **chk, "check": what})
    return rows, checks


def load_model(run_root: Path, tree: Path, tree_hash: str, hj_hash: str):
    from hypergan_exp.checkpoint import load_pytree
    from hypergan_exp.config import config_hash
    from hypergan_exp.models.phase1 import build_phase1_models
    from hypergan_exp.phase1_config import load_phase1_config
    from hypergan_exp.seeding import SeedRegistry

    artifacts = run_root / "artifacts"
    status = json.loads((artifacts / "run_status.json").read_text())
    if status.get("status") != "COMPLETED" or status.get("updates") != 100_000:
        raise ValueError(f"run is not a terminal 100k-update run: {run_root}")
    git = json.loads((artifacts / "git_state.json").read_text())
    if Path(git["experiment"]["root"]).resolve() != tree.resolve():
        raise ValueError(f"run {run_root.name} was trained by {git['experiment']['root']}, not {tree}")
    config = load_phase1_config(artifacts / "resolved_config.yaml")
    if config_hash(config) != status.get("config_hash"):
        raise ValueError(f"resolved config hash mismatch: {run_root}")
    seeds = SeedRegistry.for_development_run(config.experiment.seed)
    models = build_phase1_models(config, seeds.key("model_initialization_seed", "phase1-generator"),
                                 seeds.key("model_initialization_seed", "phase1-discriminator"))
    ckpt = artifacts / CHECKPOINT
    params = load_pytree(ckpt, models.generator_params)
    digest = sha256_file(ckpt)
    recorded = (status.get("checkpoint_hashes") or {}).get("generator_ema_sha256")
    meta = {"run_id": run_root.name, "run_root": str(run_root), "checkpoint": str(ckpt),
            "checkpoint_sha256": digest, "checkpoint_sha256_matches_run_status": recorded == digest if recorded else None,
            "config_hash": status.get("config_hash"), "geometry": config.model.generator.geometry,
            "implementation": getattr(config.model.generator, "implementation", "hyperjax"),
            "radial_scale_R": getattr(config.model.generator, "radial_scale_R", None),
            "flat_ablation": getattr(config.model.generator, "flat_ablation", None),
            "gaussian_sigma_max_8bit": config.data.gaussian_sigma_max_8bit,
            "producer_experiment_source_tree_hash": git["experiment"]["source_tree_hash"],
            "producer_hyperjax_source_tree_hash": git["hyperjax"]["source_tree_hash"],
            "imported_tree_hash_matches_producer": git["experiment"]["source_tree_hash"] == tree_hash,
            "imported_hyperjax_hash_matches_producer": git["hyperjax"]["source_tree_hash"] == hj_hash}
    if recorded and recorded != digest:
        raise ValueError(f"checkpoint hash differs from run_status: {ckpt}")
    if config.model.generator.geometry == "euclidean":
        impl = EuclideanImpl(models, params)
    elif meta["implementation"] == "reduced":
        impl = ReducedImpl(models, params, config)
    else:
        impl = HyperJAXPoincareImpl(models, params)
    meta["variant"] = impl.variant
    return impl, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True, choices=list(ARMS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--crops", type=int, default=8, help="smoke tests only")
    args = ap.parse_args()
    require_cpu()
    import jax

    if jax.config.jax_enable_x64:
        raise RuntimeError("x64 must be off: the implementations run in float32 as trained")
    import pandas as pd
    import hypergan_exp
    from hypergan_exp.reporting import source_tree_hash

    tree = Path(os.environ["HYPERGAN_EXPERIMENT_ROOT"]).resolve()
    if not Path(hypergan_exp.__file__).resolve().is_relative_to(tree):
        raise RuntimeError(f"hypergan_exp imported from {hypergan_exp.__file__}, not {tree}")
    tree_hash = source_tree_hash(tree, GIT_SCOPE)
    hj_hash = source_tree_hash(HYPERJAX_ROOT, HYPERJAX_SCOPE)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve()
    prov = {"argv": sys.argv, "jax": jax.__version__, "numpy": np.__version__, "python": sys.version,
            "executable": sys.executable, "tree": str(tree), "tree_source_hash": tree_hash,
            "hyperjax_source_hash": hj_hash,
            "scripts_sha256": {here.name: sha256_file(here),
                               "reduced_form_np.py": sha256_file(REDUCED_FORM_SCRIPTS / "reduced_form_np.py")},
            "env": {k: os.environ.get(k) for k in ("JAX_PLATFORMS", "CUDA_VISIBLE_DEVICES", "PYTHONPATH",
                                                   "XLA_FLAGS", "OMP_NUM_THREADS")},
            "inputs": {}, "runs": {}, "skipped": []}
    rows, checks = [], []

    def flush() -> None:
        if rows:
            pd.DataFrame(rows).to_csv(out / "bias_layers.csv", index=False)
        if checks:
            pd.DataFrame(checks).to_csv(out / "implementation_checks.csv", index=False)
        (out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))

    inputs_cache: dict[str, dict] = {}
    t_start = time.perf_counter()
    for arm in args.arms:
        for task, pattern in ARMS[arm]:
            if task not in inputs_cache:
                inputs_cache[task] = {k: v[: args.crops] for k, v in load_inputs(args.inputs, task).items()}
                prov["inputs"][task] = json.loads((args.inputs / f"inputs_{task}.json").read_text())["array_sha256"]
            for seed in args.seeds:
                run_root = Path(pattern.format(seed=seed))
                status_path = run_root / "artifacts" / "run_status.json"
                completed = status_path.is_file() and json.loads(status_path.read_text()).get("status") == "COMPLETED"
                if not (run_root / "artifacts" / CHECKPOINT).is_file() or not completed:
                    prov["skipped"].append({"arm": arm, "run_root": str(run_root),
                                            "reason": "no step_0100000 generator_ema.npz or run not COMPLETED"})
                    print(f"skip {run_root.name}: no step-100000 checkpoint or run not completed", flush=True)
                    flush()
                    continue
                t0 = time.perf_counter()
                impl, meta = load_model(run_root, tree, tree_hash, hj_hash)
                prov["runs"][meta["run_id"]] = {**meta, "arm": arm, "task": task, "seed": seed}
                for cond in CONDITIONS:
                    base = {"arm": arm, "task": task, "seed": seed, "run_id": meta["run_id"],
                            "variant": impl.variant, "condition": cond}
                    r, c = analyse_model(impl, inputs_cache[task][cond], base)
                    rows.extend(r)
                    checks.extend(c)
                    worst = max(x["check_max_rel"] for x in r)
                    print(f"{meta['run_id']} {cond}: max rel check {worst:.2e}, "
                          f"{time.perf_counter() - t0:.0f}s (total {time.perf_counter() - t_start:.0f}s)", flush=True)
                    flush()
                del impl
                jax.clear_caches()
    flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
