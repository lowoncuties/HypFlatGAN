"""Functions of the pinned HypTorch commit that the study uses and that have no row in its validation ledgers.

HypTorch's ledgers (docs/validation/*.md at the pinned commit) cover the convolution and image operations, the
U-Nets and the PatchGAN with two independent validations.  The numerics, the beta constants, the tangent
layer normalization and the private HNN++ helpers are listed there as "in progress".  Each is validated here
twice: V1 against a 50-digit evaluation of its definition (mpmath), V2 against a second, differently derived
evaluation (a series, SciPy, or NumPy).
"""

import math
from fractions import Fraction

import mpmath as mp
import numpy as np
import pytest
import torch

from hyptorch import PoincareBall
from hyptorch.nn.beta import _beta_ratio
from hyptorch.nn.hnnpp import _asinh_exp_scaled, _asinh_over_positive_scale, _tangent_reconstruction, _twice_product_over_positive_scale
from hyptorch.nn.tangent import poincare_tangent_layer_norm_coordinates
from hyptorch.numerics import sinhc

mp.mp.dps = 50
PAIRS = [(9, 1), (288, 32), (576, 64), (1152, 128), (2304, 256), (4608, 512), (96, 32), (192, 64), (384, 128), (512, 256), (32, 32)]


def _beta_fraction(n: int) -> Fraction:
    """B(n/2, 1/2) divided by B(1/2, 1/2) = pi (odd n) or by B(1, 1/2) = 2 (even n), from B(a + 1, 1/2) = B(a, 1/2) a / (a + 1/2)."""

    value = Fraction(1)
    for k in range(2 - n % 2, n, 2):  # a = k / 2
        value *= Fraction(k, k + 1)
    return value


@pytest.mark.parametrize("n,m", PAIRS)
def test_beta_ratio(n, m):
    """B(n/2, 1/2) / B(m/2, 1/2): V1 in 50 digits; V2 exactly, by the recurrence of the beta function.

    (SciPy's ``betaln`` is not used as a reference: it is off by 1e-12 for the larger arguments.)
    """

    value = _beta_ratio(n, m)
    v1 = mp.beta(mp.mpf(n) / 2, mp.mpf(1) / 2) / mp.beta(mp.mpf(m) / 2, mp.mpf(1) / 2)
    assert n % 2 == m % 2
    v2 = float(_beta_fraction(n) / _beta_fraction(m))
    assert abs(value / float(v1) - 1.0) <= 1e-14
    assert abs(value / v2 - 1.0) <= 1e-14


def test_sinhc():
    """sinh(x) / x: V1 in 50 digits, V2 by the power series and by the product over cosh."""

    x = torch.tensor([0.0, 1e-12, 1e-6, 1e-3, 0.1, 1.0, 5.0, -3.0, 30.0], dtype=torch.float64)
    value = sinhc(x).numpy()
    v1 = np.array([float(mp.sinh(mp.mpf(float(v))) / mp.mpf(float(v))) if v != 0 else 1.0 for v in x])
    assert np.max(np.abs(value / v1 - 1.0)) <= 1e-14
    small = x.numpy()[np.abs(x.numpy()) <= 1.0]
    series = sum(small ** (2 * k) / math.factorial(2 * k + 1) for k in range(12))
    assert np.max(np.abs(sinhc(torch.from_numpy(small)).numpy() / series - 1.0)) <= 1e-14
    # second derivation: sinh(x)/x = prod_k cosh(x / 2^k)
    product = np.prod([np.cosh(small / 2.0**k) for k in range(1, 60)], axis=0)
    assert np.max(np.abs(sinhc(torch.from_numpy(small)).numpy() / product - 1.0)) <= 1e-13


@pytest.mark.parametrize("channels,bound", [(8, 1.0), (32, 1.0), (256, 1.0), (32, None), (12, 0.5)])
def test_tangent_layer_norm_coordinates(channels, bound):
    """(x - mean) / sqrt(var + eps) times min(1, m / (sqrt(c) sqrt(C))): V1 in 50 digits, V2 with torch.layer_norm."""

    c, eps = 0.1, 1e-5
    generator = torch.Generator().manual_seed(channels)
    x = 3.0 * torch.randn((2, channels, 3, 2), generator=generator, dtype=torch.float64)
    x[0, :, 0, 0] = 0.0  # an all-zero pixel
    value = poincare_tangent_layer_norm_coordinates(x, manifold=PoincareBall(curvature=-c), eps=eps, max_radial_argument=bound, dim=1)
    factor = 1.0 if bound is None else min(1.0, bound / (math.sqrt(c) * math.sqrt(channels)))
    # V1: one pixel at a time in mpmath
    for n, i, j in ((0, 0, 0), (0, 1, 1), (1, 2, 0)):
        pixel = [mp.mpf(float(v)) for v in x[n, :, i, j]]
        mean = sum(pixel) / channels
        variance = sum((v - mean) ** 2 for v in pixel) / channels
        expected = np.array([float((v - mean) / mp.sqrt(variance + mp.mpf(eps)) * factor) for v in pixel])
        assert np.max(np.abs(value[n, :, i, j].numpy() - expected)) <= 1e-13
    # V2: PyTorch's own layer normalization over the channel axis
    reference = torch.nn.functional.layer_norm(x.movedim(1, -1), (channels,), eps=eps).movedim(-1, 1) * factor
    assert torch.max(torch.abs(value - reference)) <= 1e-12


def test_hnnpp_score_helpers():
    """asinh(a)/s, 2 l n / d and asinh(e^L v): V1 in 50 digits, V2 by direct NumPy evaluation where it is finite."""

    a = torch.tensor([0.0, 1e-9, 1e-3, 0.5, -2.0, 50.0, -1e6], dtype=torch.float64)
    scale = torch.tensor(0.3, dtype=torch.float64)
    value = _asinh_over_positive_scale(a, a / scale, scale).numpy()
    v1 = np.array([float(mp.asinh(mp.mpf(float(v))) / mp.mpf("0.3")) for v in a])
    assert np.max(np.abs(value - v1) / np.maximum(np.abs(v1), 1e-300)) <= 1e-14
    assert np.allclose(value, np.arcsinh(a.numpy()) / np.float64(0.3), rtol=1e-13, atol=0)

    left = torch.tensor([0.0, 1e-200, 2.0, 1e150, 3.0], dtype=torch.float64)
    numerator = torch.tensor([1.0, -1e-150, -0.25, 1e150, 0.0], dtype=torch.float64)
    denominator = torch.tensor(1e-3, dtype=torch.float64)
    value = _twice_product_over_positive_scale(left, numerator, denominator).numpy()
    v1 = np.array([float(2 * mp.mpf(float(l)) * mp.mpf(float(n)) / mp.mpf("1e-3")) for l, n in zip(left, numerator, strict=True)])
    assert np.all(np.abs(value - v1) <= 1e-13 * np.abs(v1))
    finite = np.array([0, 2, 4])
    assert np.allclose(value[finite], (2.0 * left.numpy() * numerator.numpy() / 1e-3)[finite], rtol=1e-14, atol=0)

    scaled = torch.tensor([0.0, 1e-5, -0.7, 3.0, -2.0], dtype=torch.float64)
    for log_scale in (0.0, 5.0, 300.0, 900.0):
        value = _asinh_exp_scaled(scaled, torch.full_like(scaled, log_scale)).numpy()
        v1 = np.array([float(mp.asinh(mp.exp(mp.mpf(log_scale)) * mp.mpf(float(v)))) for v in scaled])
        assert np.max(np.abs(value - v1) / np.maximum(np.abs(v1), 1e-300)) <= 1e-13
        if log_scale <= 300.0:
            assert np.allclose(value, np.arcsinh(np.exp(log_scale) * scaled.numpy()), rtol=1e-13, atol=0)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 40.0, 400.0])
def test_tangent_reconstruction(scale):
    """log0 of the point with signed hyperplane distances v (HNN++ Eq. (7)): V1 in 50 digits, V2 through the ball in NumPy."""

    c = 0.1
    sqrt_c = torch.tensor(math.sqrt(c), dtype=torch.float64)
    generator = torch.Generator().manual_seed(3)
    scores = scale * torch.randn((4, 6), generator=generator, dtype=torch.float64)
    scores[0] = 0.0
    value = _tangent_reconstruction(scores, sqrt_c).numpy()
    # Large scores put the point within e^-800 of the boundary, so the oracle works with 1200 digits.
    with mp.workdps(1200):
        root = mp.sqrt(mp.mpf(c))
        for row in range(4):
            w = [mp.sinh(root * mp.mpf(float(v))) / root for v in scores[row]]
            norm_w_sq = sum(v * v for v in w)
            y = [v / (1 + mp.sqrt(1 + mp.mpf(c) * norm_w_sq)) for v in w]
            norm_y = mp.sqrt(sum(v * v for v in y))
            expected = np.array([float(mp.atanh(root * norm_y) * v / (root * norm_y)) if norm_y > 0 else 0.0 for v in y])
            assert np.max(np.abs(value[row] - expected)) <= 1e-12 * max(1.0, float(np.max(np.abs(expected))))
    if scale <= 1.0:  # the plain formulas are finite here
        v = scores.numpy()
        w = np.sinh(math.sqrt(c) * v) / math.sqrt(c)
        y = w / (1.0 + np.sqrt(1.0 + c * np.sum(w * w, axis=-1, keepdims=True)))
        norm = np.linalg.norm(y, axis=-1, keepdims=True)
        safe = np.where(norm > 0, norm, 1.0)
        expected = np.where(norm > 0, np.arctanh(math.sqrt(c) * safe) * y / (math.sqrt(c) * safe), 0.0)
        assert np.max(np.abs(value - expected)) <= 1e-12
