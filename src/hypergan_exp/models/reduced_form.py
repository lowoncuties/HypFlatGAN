"""Reduced-form Poincare U-Net generator (follow-up R1-C, post hoc).

The H/E generator (HNN++ Poincare U-Net, uniform curvature, tangent layer norm) is
evaluated in origin-tangent coordinates.  Every exp0/log0 pair between operators cancels,
so one HNN++ convolution needs only <q, z_k> (an ordinary convolution) and |q|^2 (a box
sum of squared tangent norms) instead of 9C-dimensional patch points on the ball.  The
derivation and its float64 verification against HyperJAX are in
``article/manuscript_v2/reduced_form/README.md`` (sections 3-4, 6.7-6.8 and 7).

Radial-scale family F_R, R in [0, 1]: curvature c = c1 * R**2 and max_radial_argument
m = m1 * R, where c1 and m1 are the configured R = 1 values.  The parameters, their
initialization and calibration (done at R = 1), the layer-norm epsilon, the input scale
and everything else are unchanged.

* R = 1 is the configured H/E network.
* R = 0 is the exact flat network: 3x3 convolution with kernel 2 (beta_9C / beta_C) Z and
  bias -2 |z_k| r_k, the same non-affine layer norm (scale min(1, m1 / (sqrt(c1) sqrt(C)))),
  ReLU, average pooling, origin-aligned bilinear (mean) upsampling, beta-concatenation and
  a 1x1 head with kernel 2 Z_h and bias -2 |z_h| r_h.  It is evaluated without dividing
  by R.

Numerics follow HyperJAX: even functions of squared norms use series branches near zero
(finite derivatives at zero patches), large offsets use HyperJAX's log-domain branch,
and the tangent reconstruction and layer norm are HyperJAX's own overflow-safe routines.
The layer-norm radial cap depends only on m / sqrt(c) = m1 / sqrt(c1), so it is evaluated
with (c1, m1) for every R.

R1-C Amendment 2 (post hoc ingredient ablation of the R = 0 network; ``flat_ablation``):

* ``free_bias`` (A1): every convolution and the head use T_k = 2 <q, z_k> + b_k with an
  independent trainable bias b_k, stored in the ``offset`` leaf of the parameter tree.
  ``free_bias_parameters`` maps the calibrated F~_0 parameters to b_k = -2 |z_k| r_k, so A1
  equals F~_0 at initialization.
* ``standard_scaling`` (A2): input scale 1 instead of the configured 0.1, and no radial
  factor after the layer norm (1 instead of min(1, m1 / (sqrt(c1) sqrt(C)))); biases stay
  norm-tied.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from hyperjax.image.unet import PoincareUNetReferenceParams, UNetIntermediates
from hyperjax.manifolds import PoincareBall
from hyperjax.nn.poincare_conv import PoincareHNNPPConv2DParams
from hyperjax.nn.poincare_beta import _dimension_beta_ratio, dimension_beta
from hyperjax.nn.poincare_hnnpp import (
    _asinh_exp_scaled,
    _asinh_over_positive_scale,
    _dimensionless_tangent_reconstruction,
    _twice_product_over_positive_scale,
)
from hyperjax.nn.poincare_tangent import poincare_tangent_layer_norm_coordinates
from hyperjax.utils.numerics import sinhc
from jax import Array, lax

_DIMENSION_NUMBERS = ("NHWC", "HWIO", "NHWC")
_SERIES_SQUARED_CUTOFF = 1e-6  # series below |x| = 1e-3


def _even(x2: Array, direct: Callable[[Array], Array], coefficients: tuple[float, ...]) -> Array:
    """f(sqrt(x2)) for an even analytic f, with a series in x2 near zero."""

    small = x2 < _SERIES_SQUARED_CUTOFF
    root = jnp.sqrt(jnp.where(small, jnp.ones_like(x2), x2))
    z = jnp.where(small, x2, jnp.zeros_like(x2))
    series = jnp.full_like(x2, coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        series = series * z + coefficient
    return jnp.where(small, series, direct(root))


def _sinhc_twice(s2: Array) -> Array:  # sinh(2s) / (2s)
    return _even(s2, lambda s: jnp.sinh(2 * s) / (2 * s), (1.0, 4 / 6, 16 / 120, 64 / 5040))


def _cosh_twice(s2: Array) -> Array:  # cosh(2s)
    return _even(s2, lambda s: jnp.cosh(2 * s), (1.0, 4 / 2, 16 / 24, 64 / 720))


def _asinhc_even(g2: Array) -> Array:  # asinh(g) / g
    return _even(g2, lambda g: jnp.arcsinh(g) / g, (1.0, -1 / 6, 3 / 40, -5 / 112))


class ReducedPoincareUNet:
    """Tangent-coordinate forward of the uniform-curvature Phase 1 Poincare U-Net."""

    def __init__(
        self,
        *,
        curvature: float,
        max_radial_argument: float,
        input_tangent_scale: float,
        layer_norm_epsilon: float,
        radial_scale: float,
        flat_ablation: str = "none",
    ):
        if not 0.0 <= radial_scale <= 2.0:  # R1-C Amendment 9: R = 2 allowed
            raise ValueError("radial_scale_R must lie in [0, 2]")
        # R1-C Amendment 6 (A4): free biases and standard scaling together (Euclidean end).
        if flat_ablation not in ("none", "free_bias", "standard_scaling", "free_bias_standard_scaling"):
            raise ValueError(f"unknown flat_ablation {flat_ablation!r}")
        if flat_ablation != "none" and radial_scale != 0.0:
            raise ValueError("flat_ablation applies to the R = 0 network only")
        self.flat_ablation = flat_ablation
        self.curvature = float(curvature)  # c1 (R = 1)
        self.max_radial_argument = float(max_radial_argument)  # m1 (R = 1)
        # A2 replaces the configured input scale by 1.
        self.input_tangent_scale = 1.0 if flat_ablation in ("standard_scaling", "free_bias_standard_scaling") else float(input_tangent_scale)
        self.epsilon = float(layer_norm_epsilon)
        self.radial_scale = float(radial_scale)
        self.flat = self.radial_scale == 0.0
        # c = c1 R^2; at R = 1 this is exactly the configured curvature.
        self.effective_curvature = self.curvature * self.radial_scale**2
        self._norm_manifold = PoincareBall(-self.curvature)

    # -- one HNN++ convolution, returned as the origin-tangent coordinate log0(y) ------
    def _conv(self, tangent: Array, kernel: Array, offset: Array) -> Array:
        kernel_height, kernel_width, channels, _ = kernel.shape
        dtype = tangent.dtype
        beta = dimension_beta(kernel_height * kernel_width * channels, dtype=dtype) / (
            dimension_beta(channels, dtype=dtype)
        )
        dot = beta * lax.conv_general_dilated(
            tangent, kernel, (1, 1), "SAME", dimension_numbers=_DIMENSION_NUMBERS
        )  # <q, z_k>, q = beta-scaled HWC patch, zero padding
        kernel_norm = jnp.sqrt(jnp.sum(jnp.square(kernel.reshape(-1, kernel.shape[-1])), axis=0))
        if self.flat:
            if self.flat_ablation in ("free_bias", "free_bias_standard_scaling"):
                # A1: T_k = 2 <q, z_k> + b_k, b_k an independent parameter (offset leaf).
                return 2.0 * dot + offset
            # R = 0: T_k = 2 <q, z_k> - 2 |z_k| r_k.
            return 2.0 * (dot - kernel_norm * offset)

        c = jnp.asarray(self.effective_curvature, dtype=dtype)
        sqrt_c = jnp.sqrt(c)
        # The init value must be a concrete Python scalar: a traced init value makes this a
        # generic reduce_window, which has no reverse-mode rule (window sum does).
        box = lax.reduce_window(
            jnp.sum(jnp.square(tangent), axis=-1, keepdims=True),
            0.0,
            lax.add,
            (1, kernel_height, kernel_width, 1),
            (1, 1, 1, 1),
            "SAME",
        )
        s2 = c * jnp.square(beta) * box  # s^2, s = sqrt(c)|q|
        sinhc_2s = _sinhc_twice(s2)
        cosh_2s = _cosh_twice(s2)
        oriented = dot / kernel_norm  # <q, z_k / |z_k|>

        doubled_offset = 2.0 * sqrt_c * offset
        limit = jnp.asarray(0.2 * math.log(jnp.finfo(dtype).max), dtype=dtype)
        large = jnp.abs(doubled_offset) > limit

        # Ordinary offsets: B = A / sqrt(c), A = sinh(2s) cos(theta) cosh(rho) - cosh(2s) sinh(rho).
        rho = jnp.where(large, jnp.zeros_like(doubled_offset), doubled_offset)
        r = jnp.where(large, jnp.zeros_like(offset), offset)
        b = 2.0 * sinhc_2s * oriented * jnp.cosh(rho) - cosh_2s * (2.0 * r) * sinhc(rho)
        signed_distance = _asinh_over_positive_scale(sqrt_c * b, b, sqrt_c)
        direct_scores = _twice_product_over_positive_scale(
            kernel_norm, signed_distance, jnp.ones_like(sqrt_c)
        )

        # Large offsets: asinh(A) from its signed log magnitude (HyperJAX policy).
        rho_large = jnp.where(large, doubled_offset, jnp.zeros_like(doubled_offset))
        log_scale = lax.stop_gradient(jnp.abs(rho_large))
        scaled_cosh = 0.5 * (jnp.exp(rho_large - log_scale) + jnp.exp(-rho_large - log_scale))
        scaled_sinh = 0.5 * (jnp.exp(rho_large - log_scale) - jnp.exp(-rho_large - log_scale))
        scaled_argument = 2.0 * sqrt_c * sinhc_2s * oriented * scaled_cosh - cosh_2s * scaled_sinh
        large_scores = _twice_product_over_positive_scale(
            kernel_norm, _asinh_exp_scaled(scaled_argument, log_scale), sqrt_c
        )
        scores = jnp.where(large, large_scores, direct_scores)
        return _dimensionless_tangent_reconstruction(scores, sqrt_c)

    def _norm(self, tangent: Array) -> Array:
        return poincare_tangent_layer_norm_coordinates(
            tangent,
            manifold=self._norm_manifold,
            axes=-1,
            epsilon=self.epsilon,
            # A2: no radial factor after the normalization (HyperJAX: None means factor 1).
            max_radial_argument=None if self.flat_ablation in ("standard_scaling", "free_bias_standard_scaling") else self.max_radial_argument,
        )

    def _block(self, block, tangent: Array) -> Array:
        first = jax.nn.relu(self._norm(self._conv(tangent, block.first.kernel, block.first.offset)))
        return jax.nn.relu(self._norm(self._conv(first, block.second.kernel, block.second.offset)))

    def _midpoint(self, left: Array, right: Array) -> Array:
        if self.flat:
            return 0.5 * (left + right)
        c = jnp.asarray(self.effective_curvature, dtype=left.dtype)
        left_sq = c * jnp.sum(jnp.square(left), axis=-1, keepdims=True)
        right_sq = c * jnp.sum(jnp.square(right), axis=-1, keepdims=True)
        left_sinhc = _sinhc_twice(left_sq)
        right_sinhc = _sinhc_twice(right_sq)
        # Lorentzian inner product of the hyperboloid lifts, then the normalized sum.
        lorentz = _cosh_twice(left_sq) * _cosh_twice(right_sq) - 4.0 * c * left_sinhc * right_sinhc * jnp.sum(
            left * right, axis=-1, keepdims=True
        )
        mid = 2.0 * (left_sinhc * left + right_sinhc * right) / jnp.sqrt(2.0 + 2.0 * lorentz)
        return 0.5 * _asinhc_even(c * jnp.sum(jnp.square(mid), axis=-1, keepdims=True)) * mid

    def _upsample(self, tangent: Array) -> Array:
        def along(values: Array, axis: int) -> Array:
            size = values.shape[axis]
            index = jnp.asarray(list(range(1, size)) + [size - 1])
            following = jnp.take(values, index, axis=axis)
            stacked = jnp.stack([values, self._midpoint(values, following)], axis=axis + 1)
            shape = list(values.shape)
            shape[axis] = 2 * size
            return stacked.reshape(shape)

        return along(along(tangent, 1), 2)

    def apply_with_intermediates(
        self, params: PoincareUNetReferenceParams, image: Array
    ) -> tuple[Array, UNetIntermediates]:
        tangent = self.input_tangent_scale * image
        encoder = []
        for block in params.encoder:
            tangent = self._block(block, tangent)
            encoder.append(tangent)
            n, h, w, ch = tangent.shape
            tangent = tangent.reshape(n, h // 2, 2, w // 2, 2, ch).mean(axis=(2, 4))
        bottleneck = self._block(params.bottleneck, tangent)
        tangent = bottleneck
        decoder = []
        skips = []
        for block, skip in zip(params.decoder, reversed(encoder), strict=True):
            up = self._upsample(tangent)
            total = up.shape[-1] + skip.shape[-1]
            fused = jnp.concatenate(
                [
                    _dimension_beta_ratio(total, up.shape[-1], up.dtype) * up,
                    _dimension_beta_ratio(total, skip.shape[-1], up.dtype) * skip,
                ],
                axis=-1,
            )
            skips.append(skip)
            tangent = self._block(block, fused)
            decoder.append(tangent)
        head = params.output_head
        raw = self._conv(tangent, head.kernel, head.offset)
        return raw, UNetIntermediates(
            encoder=tuple(encoder),
            bottleneck=bottleneck,
            decoder=tuple(decoder),
            skip_transfer=tuple(skips),
            output=raw,
        )

    def apply(self, params: PoincareUNetReferenceParams, image: Array) -> Array:
        return self.apply_with_intermediates(params, image)[0]


def free_bias_parameters(params: PoincareUNetReferenceParams) -> PoincareUNetReferenceParams:
    """A1 initialization: replace every offset r_k by the F~_0 bias b_k = -2 |z_k| r_k."""

    def convert(layer: PoincareHNNPPConv2DParams) -> PoincareHNNPPConv2DParams:
        kernel_norm = jnp.sqrt(jnp.sum(jnp.square(layer.kernel.reshape(-1, layer.kernel.shape[-1])), axis=0))
        return PoincareHNNPPConv2DParams(layer.kernel, -2.0 * kernel_norm * layer.offset)

    return jax.tree_util.tree_map(
        convert, params, is_leaf=lambda node: isinstance(node, PoincareHNNPPConv2DParams)
    )


def reduced_capture_diagnostics(capture: UNetIntermediates, effective_curvature: float) -> dict[str, float | bool]:
    """Ball-equivalent radius diagnostics of tangent features: sqrt(c)|x| = tanh(sqrt(c)|t|)."""

    features = capture.encoder + (capture.bottleneck,) + capture.decoder + capture.skip_transfer
    sqrt_c = math.sqrt(effective_curvature)
    radii = [jnp.tanh(sqrt_c * jnp.linalg.norm(feature, axis=-1)) for feature in features]
    return {
        "all_features_finite": all(bool(jnp.all(jnp.isfinite(feature))) for feature in features),
        "all_features_in_ball": all(bool(jnp.all(value < 1.0)) for value in radii),
        "max_normalized_radius": max(float(jnp.max(value)) for value in radii),
        "mean_normalized_radius": float(jnp.mean(jnp.concatenate([value.reshape(-1) for value in radii]))),
    }
