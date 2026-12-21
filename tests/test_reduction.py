"""Numerical checks of the reduction (Section IV of the paper), CPU, float64, about two minutes.

    Proposition 1   the reduced-form generator equals the HyperJAX HNN++ generator (R = 1), checked
                    twice: against the training code and against an independent NumPy transcription
                    (tests/reference/reduced_form_np.py, which does not import HyperJAX);
    Proposition 2   changing curvature is a rescaling of offsets, input scale and epsilon;
    Proposition 3   F_R -> F~0 as R -> 0 with error O(R^2);
    Corollary 1     every block output stays inside ball radius tanh(sqrt((C-1)/C)) < 0.762.

Random generator parameters at the paper's widths (32, 64, 128, 256, 256), random offsets so
that the bias terms are exercised, random 32x32 inputs. Run with `python -m pytest tests` or
`python tests/test_reduction.py`.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("hyperjax")
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)


from hyperjax.image.unet import (  # noqa: E402
    PoincareUNetReferenceSpec,
    apply_poincare_unet_reference,
    init_poincare_unet_reference,
)

from hypergan_exp.models.reduced_form import ReducedPoincareUNet, reduced_capture_diagnostics  # noqa: E402

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import reduced_form_np  # noqa: E402

FEATURES = (32, 64, 128, 256, 256)
C1, ALPHA, EPS, M = 0.1, 0.1, 1e-5, 1.0


def spec(c: float = C1, alpha: float = ALPHA, eps: float = EPS) -> PoincareUNetReferenceSpec:
    return PoincareUNetReferenceSpec.uniform(
        input_channels=1, output_channels=1, features=FEATURES, curvature=-c, kernel_size=3,
        activation="relu", layer_norm_epsilon=eps, max_radial_argument=M, input_tangent_scale=alpha,
        weight_scale=math.sqrt(2.0), offset_scale=0.0)


def params_and_image(seed: int = 0):
    key_p, key_o, key_x = jax.random.split(jax.random.PRNGKey(seed), 3)
    params = init_poincare_unet_reference(key_p, spec(), dtype=jnp.float64)
    leaves, treedef = jax.tree_util.tree_flatten_with_path(params)
    keys = jax.random.split(key_o, len(leaves))
    new = [0.2 * jax.random.normal(k, v.shape, jnp.float64) if jax.tree_util.keystr(p).endswith(".offset") else v
           for (p, v), k in zip(leaves, keys, strict=True)]
    params = jax.tree_util.tree_unflatten(treedef, new)
    image = jax.random.uniform(key_x, (2, 32, 32, 1), jnp.float64)
    return params, image


def scale_offsets(params, factor: float):
    return jax.tree_util.tree_map_with_path(
        lambda p, v: factor * v if jax.tree_util.keystr(p).endswith(".offset") else v, params)


def reduced(R: float) -> ReducedPoincareUNet:
    return ReducedPoincareUNet(curvature=C1, max_radial_argument=M, input_tangent_scale=ALPHA,
                               layer_norm_epsilon=EPS, radial_scale=R)


def rel(a, b) -> float:
    return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(b))


def test_prop1_reduced_form_equals_hnnpp_generator():
    params, x = params_and_image()
    reference = apply_poincare_unet_reference(params, x, spec=spec())
    assert rel(reduced(1.0).apply(params, x), reference) < 1e-9


def test_prop1_independent_numpy_transcription():
    params, x = params_and_image(4)
    reference = apply_poincare_unet_reference(params, x, spec=spec())
    net = reduced_form_np.net_from_params(params, np.float64)
    run = lambda: reduced_form_np.forward(net, np.asarray(x), c=C1, mode="exact", m=M, eps=EPS, alpha=ALPHA)[0]
    # Fully independent (own beta constants and series kernels): agreement to ~1e-8 relative.
    reduced_form_np.BETA_SOURCE = None
    assert rel(jnp.asarray(run()), reference) < 1e-7
    # With HyperJAX's beta constants injected only the algebra differs: agreement to rounding.
    from hyperjax.nn.poincare_beta import dimension_beta
    reduced_form_np.BETA_SOURCE = lambda kind, n, d, dtype: float(dimension_beta(n, dtype=jnp.float64)
                                                                    / dimension_beta(d, dtype=jnp.float64))
    try:
        assert rel(jnp.asarray(run()), reference) < 1e-11
    finally:
        reduced_form_np.BETA_SOURCE = None


def test_prop2_curvature_is_a_rescaling():
    params, x = params_and_image(1)
    reference = apply_poincare_unet_reference(params, x, spec=spec())
    c2 = 0.05                      # c, c' > m^2 / 32
    gamma = math.sqrt(C1 / c2)
    rescaled = apply_poincare_unet_reference(scale_offsets(params, gamma), x,
                                             spec=spec(c=c2, alpha=gamma * ALPHA, eps=gamma**2 * EPS)) / gamma
    assert rel(rescaled, reference) < 1e-9
    # Control: changing the curvature alone does change the output.
    alone = apply_poincare_unet_reference(params, x, spec=spec(c=c2))
    assert rel(alone, reference) > 1e-3


def test_prop3_flat_limit_is_second_order():
    params, x = params_and_image(2)
    flat = reduced(0.0).apply(params, x)
    radii = (0.08, 0.04, 0.02)
    errors = [rel(reduced(R).apply(params, x), flat) for R in radii]
    ratios = [e / R**2 for e, R in zip(errors, radii, strict=True)]
    assert errors[0] > errors[1] > errors[2] > 0
    assert max(ratios) / min(ratios) < 1.25, ratios


def test_cor1_radius_bound():
    params, x = params_and_image(3)
    _, capture = reduced(1.0).apply_with_intermediates(params, x * 10.0)  # large inputs, worst case
    for feature in capture.encoder + (capture.bottleneck,) + capture.decoder:
        width = feature.shape[-1]
        radius = float(jnp.max(jnp.tanh(math.sqrt(C1) * jnp.linalg.norm(feature, axis=-1))))
        assert radius <= math.tanh(M * math.sqrt((width - 1) / width)) + 1e-12
    assert reduced_capture_diagnostics(capture, C1)["max_normalized_radius"] < 0.762


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
