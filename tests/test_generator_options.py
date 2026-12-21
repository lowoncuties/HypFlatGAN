"""Checks of the generator options added in the follow-up study, CPU, float32, under a minute.

    affine normalization   the Euclidean generator with affine layer normalization (learnable per-channel scale and
                           shift) and the identity initialization gives exactly the output of the non-affine E/E
                           generator at initialization, and its new parameters get finite, non-zero gradients;
    R = 2                  the configuration accepts the curvature knob up to R = 2 and rejects values outside [0, 2];
    Euclidean baselines    with every option off the Euclidean control forward equals HyperJAX's E/E forward; the
                           down-scaling factors equal HyperJAX's capped tangent layer normalization; the standard
                           U-Net (affine normalization, residual output) is the identity map at initialization; the
                           calibration's closed-form kernel scales agree with a bisection;
    configurations         every shipped run configuration loads with this code and resolves to itself byte for byte
                           (runs that need a patch, listed in configs/RUNS.csv, are skipped).

Run with `python -m pytest tests` or `python tests/test_generator_options.py`.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hyperjax")
import jax.numpy as jnp  # noqa: E402


from hyperjax.image.unet import (
    EuclideanUNetReferenceSpec,
    apply_euclidean_unet_reference,
    euclidean_unet_reference_parameter_count,
    init_euclidean_unet_reference,
)

from hypergan_exp.models.euclidean_affine import affine_parameter_count, apply_affine, init_affine_params

FEATURES = (32, 64, 128, 256, 256)


def _spec() -> EuclideanUNetReferenceSpec:
    return EuclideanUNetReferenceSpec(input_channels=1, output_channels=1, features=FEATURES)


def test_affine_identity_init_matches_euclidean() -> None:
    spec = _spec()
    base = init_euclidean_unet_reference(jax.random.PRNGKey(0), spec, dtype=jnp.float32)
    image = jax.random.uniform(jax.random.PRNGKey(1), (2, 32, 32, 1), jnp.float32)
    reference = apply_euclidean_unet_reference(base, image, spec=spec)
    params = init_affine_params(base, spec)
    affine = apply_affine(params, image, spec=spec)
    diff = float(jnp.max(jnp.abs(affine - reference)))
    assert diff == 0.0, f"affine identity-init output differs from E/E by {diff}"
    extra = affine_parameter_count(spec) - euclidean_unet_reference_parameter_count(spec)
    assert extra == 2 * sum(int(g.shape[0]) for g in params.gamma)


def test_affine_parameters_get_gradients() -> None:
    spec = _spec()
    params = init_affine_params(init_euclidean_unet_reference(jax.random.PRNGKey(0), spec, dtype=jnp.float32), spec)
    image = jax.random.uniform(jax.random.PRNGKey(2), (2, 32, 32, 1), jnp.float32)
    target = jax.random.uniform(jax.random.PRNGKey(3), (2, 32, 32, 1), jnp.float32)

    def loss(p):
        return jnp.mean(jnp.abs(jax.nn.sigmoid(apply_affine(p, image, spec=spec)) - target))

    grads = jax.grad(loss)(params)
    for name in ("gamma", "beta"):
        leaves = [np.asarray(g) for g in getattr(grads, name)]
        assert all(np.all(np.isfinite(g)) for g in leaves), f"non-finite {name} gradient"
        assert any(np.any(g != 0.0) for g in leaves), f"all-zero {name} gradient"


def test_radial_scale_range() -> None:
    """The knob accepts R = 2 (the R = 2 runs) and rejects values outside [0, 2]."""
    from hypergan_exp.models.reduced_form import ReducedPoincareUNet
    from hypergan_exp.phase1_config import Phase1GeneratorConfig

    meta = {type(m).__name__: m for m in Phase1GeneratorConfig.model_fields["radial_scale_R"].metadata}
    assert getattr(meta.get("Le"), "le", None) == 2.0 and getattr(meta.get("Ge"), "ge", None) == 0.0
    assert "layer_norm_affine" in Phase1GeneratorConfig.model_fields
    kwargs = dict(curvature=0.1, max_radial_argument=1.0, input_tangent_scale=0.1, layer_norm_epsilon=1e-5)
    ReducedPoincareUNet(**kwargs, radial_scale=2.0)
    for bad in (-0.1, 2.5):
        try:
            ReducedPoincareUNet(**kwargs, radial_scale=bad)
        except ValueError:
            continue
        raise AssertionError(f"radial_scale {bad} was accepted")


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "configs" / "runs"


def _build(name: str):
    from hypergan_exp.models.phase1 import build_phase1_models
    from hypergan_exp.phase1_config import load_phase1_config
    from hypergan_exp.seeding import SeedRegistry

    config = load_phase1_config(RUNS / f"{name}.yaml")
    seeds = SeedRegistry.for_development_run(config.experiment.seed)
    return config, build_phase1_models(config, seeds.key("model_initialization_seed", "phase1-generator"),
                                       seeds.key("model_initialization_seed", "phase1-discriminator"))


def _probe() -> jnp.ndarray:
    return jnp.asarray(np.random.default_rng(20261119).uniform(0.0, 1.0, (2, 64, 64, 1)), dtype=jnp.float32)


def test_control_forward_off_equals_hyperjax() -> None:
    from hyperjax.image import unet as U

    from hypergan_exp.models.euclidean_controls import apply_control_with_intermediates

    _, models = _build("jsrt_bone_ee_m7_generator_confirmatory_fold0_seed1001")
    probe = _probe()
    reference = U.apply_euclidean_unet_reference(models.generator_params, probe, spec=models.generator_spec)
    control, _ = apply_control_with_intermediates(models.generator_params, probe, spec=models.generator_spec)
    assert float(jnp.max(jnp.abs(reference - control))) == 0.0


def test_down_scaling_equals_capped_tangent_normalization() -> None:
    from hyperjax.image import unet as U
    from hyperjax.manifolds import PoincareBall
    from hyperjax.nn.poincare_tangent import poincare_tangent_layer_norm_coordinates

    from hypergan_exp.models.euclidean_controls import layer_norm_factor

    rng = np.random.default_rng(1)
    for channels in (32, 64, 128, 256, 512):
        x = jnp.asarray(rng.normal(size=(2, 8, 8, channels)) * 3.0, dtype=jnp.float32)
        euclid = U._euclidean_layer_norm(x, 1e-5) * layer_norm_factor(channels, 0.1, 1.0)
        tangent = poincare_tangent_layer_norm_coordinates(x, manifold=PoincareBall(-0.1), axes=-1, epsilon=1e-5,
                                                          max_radial_argument=1.0)
        assert float(jnp.max(jnp.abs(euclid - tangent))) <= 1e-6, channels


def test_standard_unet_is_identity_at_init() -> None:
    _, models = _build("jsrt_bone_ee_followup_r1c_stdunet_lrx03_fold0_seed1001")
    probe = _probe()
    assert float(jnp.max(jnp.abs(models.generator_apply(models.generator_params, probe) - probe))) == 0.0
    grads = jax.grad(lambda p: jnp.mean(jnp.abs(models.generator_apply(p, probe) - 0.5 * probe)))(
        models.generator_params)
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))
    assert float(jnp.linalg.norm(grads.base.output_head.kernel)) > 0.0


def test_down_scaling_generator_keeps_ee_parameters() -> None:
    _, ee = _build("jsrt_bone_ee_followup_r1c_ee_fold0_seed1004")
    _, ds = _build("jsrt_bone_ee_followup_r1c_eedownscale_fold0_seed1004")
    same = all(bool(jnp.array_equal(a, b)) for a, b in zip(jax.tree_util.tree_leaves(ds.generator_params),
                                                           jax.tree_util.tree_leaves(ee.generator_params)))
    assert same
    assert bool(jnp.all(jnp.isfinite(ds.generator_apply(ds.generator_params, _probe()))))


def test_calibration_closed_form_agrees_with_bisection() -> None:
    from hyperjax.image import unet as U

    from hypergan_exp.models.euclidean_controls import _capture_layer_inputs, calibrate_euclidean_unet

    _, models = _build("jsrt_bone_ee_followup_r1c_eecalib_fold0_seed1001")
    inputs = _probe()  # a synthetic batch here; the runs used 8 real training crops
    _, report = calibrate_euclidean_unet(models.generator_params, inputs, spec=models.generator_spec)
    assert all(layer["finite"] for layer in report["layers"])
    assert max(abs(layer["relative_residual"]) for layer in report["layers"]) < 1e-4
    records = _capture_layer_inputs(models.generator_params, inputs, spec=models.generator_spec, input_scale=1.0,
                                    down_scaling=False, curvature=0.1, max_radial_argument=1.0)
    for label, conv, x in records[:4]:
        target = float(jnp.mean(jnp.sum(jnp.square(x), axis=-1)))

        def gap(s: float) -> float:
            y = U.apply_euclidean_conv2d(conv._replace(kernel=s * conv.kernel), x, padding="SAME")
            return float(jnp.mean(jnp.sum(jnp.square(y), axis=-1))) - target

        lo, hi = 2.0 ** -8, 2.0 ** 8
        for _ in range(60):
            mid = (lo * hi) ** 0.5
            lo, hi = (mid, hi) if gap(mid) < 0 else (lo, mid)
        closed = next(layer["scale"] for layer in report["layers"] if layer["label"] == label)
        assert abs((lo * hi) ** 0.5 - closed) / closed < 1e-4, label


def test_shipped_configurations_resolve_to_themselves() -> None:
    from hypergan_exp.config import resolved_config_yaml
    from hypergan_exp.phase1_config import load_phase1_config

    patched = {r["run_id"] for r in csv.DictReader(open(REPO / "configs" / "RUNS.csv")) if r["patch"]}
    checked = 0
    for path in sorted(RUNS.glob("*.yaml")):
        if path.stem in patched:
            continue
        assert resolved_config_yaml(load_phase1_config(path)) == path.read_text(), path.name
        checked += 1
    assert checked > 100


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
    print("generator option checks passed")
