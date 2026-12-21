"""Each degradation function is checked twice, by independent routes.

V1: first principles (analytic moments, scaling laws) against Monte Carlo of the function itself.
V2: an independent re-derivation or reference implementation (binomial thinning, image-domain noise,
    explicit loops, the existing fastMRI primitives).
"""

import numpy as np

from data import degradations as dg

N = 400_000


def _rel(a, b):
    return abs(a - b) / abs(b)


# ----------------------------------------------------------------------------- CT


def test_ct_dose_mapping_inverse_and_limits():
    for d0 in (0.25, 0.10):
        assert dg.dose_fraction_for_residual_scale(1.0, d0) == d0
        assert dg.dose_fraction_for_residual_scale(0.0, d0) == 1.0
        for d in (0.5, 0.25, 0.1, 0.05, 0.02):
            a = dg.residual_scale_for_dose_fraction(d, d0)
            assert _rel(dg.dose_fraction_for_residual_scale(a, d0), d) < 1e-12


def test_ct_v1_scaled_residual_matches_direct_poisson_at_mapped_dose():
    """V1: the variance of full + alpha*residual equals that of a direct acquisition at the mapped dose."""
    rng = np.random.default_rng(1)
    n0, p, d0 = 2.0e5, 3.0, 0.25
    quantum_var = np.exp(p) / n0
    full = dg.poisson_line_integrals(np.full(N, p), n0, 1.0, rng)
    # noise insertion to the provided dose d0 (zero-mean, variance (1/d0 - 1) * quantum variance)
    low0 = full + rng.normal(0.0, np.sqrt((1 / d0 - 1) * quantum_var), N)
    for alpha in (0.5, 1.0, 1.5, 2.5):
        d = dg.dose_fraction_for_residual_scale(alpha, d0)
        scaled = dg.ct_scale_residual(full, low0, alpha)
        direct = dg.poisson_line_integrals(np.full(N, p), n0, d, rng)
        assert _rel(scaled.var(), direct.var()) < 0.02, (alpha, scaled.var(), direct.var())
        assert _rel(scaled.var(), quantum_var / d) < 0.02


def test_ct_v2_thinning_residual_has_the_predicted_scale():
    """V2: an acquisition at dose d is a binomial thinning of the full-dose counts.

    The residual between the thinned and the full-dose line integrals must have variance
    (1/d - 1) * exp(p) / N0, and its standard deviation must scale between doses as the mapping says.
    """
    rng = np.random.default_rng(2)
    n0, p = 2.0e5, 2.0
    counts_full = rng.poisson(n0 * np.exp(-p), N)
    p_full = -np.log(counts_full / n0)
    std = {}
    for d in (0.25, 0.10, 0.05):
        counts = rng.binomial(counts_full, d)
        residual = -np.log(counts / (d * n0)) - p_full
        assert _rel(residual.var(), (1 / d - 1) * np.exp(p) / n0) < 0.02
        std[d] = residual.std()
    for d in (0.10, 0.05):
        assert _rel(std[d] / std[0.25], dg.residual_scale_for_dose_fraction(d, 0.25)) < 0.01


def test_poisson_line_integrals_v1_moments():
    rng = np.random.default_rng(3)
    for p, n0, d in ((0.5, 1e4, 1.0), (3.0, 1e5, 0.25), (4.0, 2e5, 0.1)):
        x = dg.poisson_line_integrals(np.full(N, p), n0, d, rng)
        lam = d * n0 * np.exp(-p)
        assert abs(x.mean() - p) < 3.0 / lam + 4 * np.sqrt(1 / lam / N)   # second-order bias is 1/(2*lam)
        assert _rel(x.var(), 1 / lam + 1 / (2 * lam**2)) < 0.02


def test_poisson_line_integrals_v2_equals_thinning_in_distribution():
    rng = np.random.default_rng(4)
    p, n0, d = 2.5, 5e4, 0.2
    a = dg.poisson_line_integrals(np.full(N, p), n0, d, rng)
    counts = rng.binomial(rng.poisson(n0 * np.exp(-p), N), d)
    b = -np.log(np.maximum(counts, 1) / (d * n0))
    assert abs(a.mean() - b.mean()) < 5 * np.sqrt(2 * a.var() / N)
    assert _rel(a.var(), b.var()) < 0.02
    qs = np.linspace(0.01, 0.99, 25)
    assert np.max(np.abs(np.quantile(a, qs) - np.quantile(b, qs))) < 0.05 * a.std()


# ----------------------------------------------------------------------------- MRI


def test_mri_v1_noise_variance_in_kspace_and_image_and_rayleigh_magnitude():
    rng = np.random.default_rng(5)
    sigma = 0.7
    k = dg.add_complex_noise(np.zeros((512, 512), dtype=np.complex128), sigma, rng)
    assert _rel(k.real.std(), sigma) < 0.01 and _rel(k.imag.std(), sigma) < 0.01
    image = dg.ifft2c(k)
    assert _rel(image.real.std(), sigma) < 0.01 and _rel(image.imag.std(), sigma) < 0.01
    magnitude = np.abs(image)
    assert _rel(magnitude.mean(), sigma * np.sqrt(np.pi / 2)) < 0.01
    assert _rel(magnitude.var(), (2 - np.pi / 2) * sigma**2) < 0.02


def test_mri_v2_image_domain_noise_is_equivalent_and_energy_is_preserved():
    """V2: noise drawn in the image and transformed to k-space has the same statistics (unitary transform)."""
    rng = np.random.default_rng(6)
    sigma = 1.3
    image_noise = sigma * (rng.standard_normal((256, 256)) + 1j * rng.standard_normal((256, 256)))
    k = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image_noise), norm="ortho"))
    assert _rel(k.real.std(), sigma) < 0.02 and _rel(k.imag.std(), sigma) < 0.02
    back = dg.ifft2c(k)
    assert np.allclose(back, image_noise, atol=1e-10)
    assert _rel(np.sum(np.abs(k) ** 2), np.sum(np.abs(image_noise) ** 2)) < 1e-12


def test_mri_noise_factor_twice():
    rng = np.random.default_rng(7)
    sigma = 0.4
    native = sigma * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    for factor in (1.0, np.sqrt(2.0), 2.0, 4.0):
        added = dg.added_sigma_for_noise_factor(sigma, factor)
        assert _rel(np.hypot(sigma, added), factor * sigma) < 1e-12          # V2: quadrature sum
        total = dg.add_complex_noise(native, added, rng)
        assert _rel(total.real.std(), factor * sigma) < 0.01                  # V1: Monte Carlo


def test_mri_sigma_from_repetitions_twice():
    rng = np.random.default_rng(8)
    sigma = 0.25
    signal = rng.standard_normal((300, 300)) * 5 + 1j * rng.standard_normal((300, 300)) * 5
    first = dg.add_complex_noise(signal, sigma, rng)
    second = dg.add_complex_noise(signal, sigma, rng)
    estimate = dg.sigma_from_repetitions(first, second)
    assert _rel(estimate, sigma) < 0.02                                       # V1: known sigma
    diff = first - second
    plain = np.sqrt(0.5 * (diff.real.var() + diff.imag.var()) / 2.0)
    assert _rel(estimate, plain) < 0.02                                       # V2: moment estimator
    second[:10, :10] += 50.0                                                  # residual signal in 0.1% of samples
    assert _rel(dg.sigma_from_repetitions(first, second), sigma) < 0.03


def _matrix_idft2c(kspace):
    """Independent reference: the centered orthonormal inverse DFT written as two matrix products."""
    def matrix(n):
        index = np.arange(n) - n // 2
        return np.exp(2j * np.pi * np.outer(index, index) / n) / np.sqrt(n)
    rows, cols = kspace.shape
    return matrix(rows) @ kspace @ matrix(cols).T


def test_ifft2c_and_rss_against_references():
    rng = np.random.default_rng(9)
    k = rng.standard_normal((4, 64, 80)) + 1j * rng.standard_normal((4, 64, 80))
    images = dg.ifft2c(k)
    for coil in range(4):
        assert np.allclose(images[coil], _matrix_idft2c(k[coil]), atol=1e-10)      # V1: definition as matrices
    assert _rel(np.sum(np.abs(images) ** 2), np.sum(np.abs(k) ** 2)) < 1e-12        # V2: Parseval (unitary)
    loop = np.zeros((64, 80))
    for coil in range(4):
        loop += images[coil].real ** 2 + images[coil].imag ** 2
    assert np.allclose(dg.root_sum_of_squares(images), np.sqrt(loop))


def test_float32_use_matches_float64_reference():
    """The float32 outputs are the float64 reference cast at the end: same draws, differences at rounding level."""
    full = np.linspace(-100.0, 200.0, 4096).reshape(64, 64)
    low = full + np.random.default_rng(12).normal(0.0, 20.0, full.shape)
    a64 = dg.ct_scale_residual(full, low, 1.5)
    a32 = dg.ct_scale_residual(full, low, 1.5, dtype=np.float32)
    assert a32.dtype == np.float32 and np.max(np.abs(a32 - a64)) < 1e-4
    values = np.linspace(0.0, 255.0, 4096).reshape(64, 64)
    kw = dict(photons_full_dose=1.0e5, max_line_integral=4.0)
    r64 = dg.radiograph_quantum_noise(values, 0.1, np.random.default_rng(13), **kw)
    r32 = dg.radiograph_quantum_noise(values, 0.1, np.random.default_rng(13), dtype=np.float32, **kw)
    assert r32.dtype == np.float32 and np.max(np.abs(r32 - r64)) < 1e-4
    k = np.random.default_rng(14).standard_normal((32, 32)) + 1j * np.random.default_rng(15).standard_normal((32, 32))
    n64 = dg.add_complex_noise(k, 0.3, np.random.default_rng(16))
    n32 = dg.add_complex_noise(k, 0.3, np.random.default_rng(16), dtype=np.float32)
    assert n32.dtype == np.complex64 and np.max(np.abs(n32 - n64)) < 1e-5


# ----------------------------------------------------------------------------- radiographs


def test_radiograph_v1_variance_dose_scaling_and_no_noise_limit():
    rng = np.random.default_rng(10)
    kw = dict(photons_full_dose=2.0e4, max_line_integral=4.0)
    for v in (20.0, 128.0, 230.0):
        variances = {}
        for d in (1.0, 0.25, 0.1):
            x = dg.radiograph_quantum_noise(np.full(N, v), d, rng, **kw)
            predicted = float(dg.radiograph_noise_variance(np.array(v), d, **kw))
            interior = (x > 0) & (x < 255)
            if interior.mean() > 0.999:                       # clipping would bias the comparison
                assert _rel(x.var(), predicted) < 0.03, (v, d, x.var(), predicted)
                # the logarithm of Poisson counts is biased upward by 1/(2*lambda) to second order
                lam = d * kw["photons_full_dose"] * np.exp(-kw["max_line_integral"] * v / 255.0)
                bias = (255.0 / kw["max_line_integral"]) / (2.0 * lam)
                assert abs(x.mean() - v - bias) < 5 * np.sqrt(predicted / N) + 0.2 * bias + 0.01
                variances[d] = x.var()
        if 1.0 in variances and 0.25 in variances:
            assert _rel(variances[0.25] / variances[1.0], 4.0) < 0.04      # variance is proportional to 1/dose
    clean = np.linspace(0, 255, 256)
    out = dg.radiograph_quantum_noise(clean, 1.0, rng, photons_full_dose=1e15, max_line_integral=4.0)
    assert np.max(np.abs(out - clean)) < 1e-3


def test_radiograph_v2_explicit_thinning_reference():
    """V2: explicit loop over pixels with binomial thinning of full-dose counts."""
    rng = np.random.default_rng(11)
    n0, pmax, d = 5.0e4, 4.0, 0.2
    values = np.array([30.0, 100.0, 180.0])
    reference = np.empty((3, 100_000))
    for i, v in enumerate(values):
        p = pmax * v / 255.0
        counts_full = rng.poisson(n0 * np.exp(-p), reference.shape[1])
        counts = rng.binomial(counts_full, d)
        reference[i] = np.clip(-np.log(np.maximum(counts, 1) / (d * n0)) * 255.0 / pmax, 0, 255)
    ours = np.stack([
        dg.radiograph_quantum_noise(np.full(100_000, v), d, rng, photons_full_dose=n0, max_line_integral=pmax)
        for v in values
    ])
    for i in range(3):
        assert abs(ours[i].mean() - reference[i].mean()) < 5 * np.sqrt(2 * ours[i].var() / 100_000)
        assert _rel(ours[i].var(), reference[i].var()) < 0.03


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, function in tests:
        function()
        print("ok", name)
    print(len(tests), "tests passed")
