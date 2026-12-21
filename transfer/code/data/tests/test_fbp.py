"""Two independent checks of the filtered back-projection (`data.fbp`), and of the first study's operator.

V1: first principles. The line integrals of uniform disks are known in closed form; their reconstruction must
    return the densities at the right places. The filter must multiply a pure frequency by H(nu).
V2: independent re-derivation. The filter as an explicit convolution with the kernel summed term by term (no FFT),
    and the back-projection with explicit loops over pixels and angles.
The operator of the first study (ODL with ASTRA) is checked the same two ways where `odl` is installed.
"""

import numpy as np
import pytest

from data import fbp


def _grid(geometry):
    return np.meshgrid(geometry["x0"], geometry["x1"], indexing="ij")


def test_fbp_v1_recovers_analytic_disks_at_their_places():
    geometry = fbp.parallel_geometry((128, 128), 0.13, 360, 183)
    disks = (((0.05, -0.03), 0.035, 0.30), ((-0.06, 0.04), 0.022, 0.50))     # centre (x0, x1), radius, density
    sinogram = sum(fbp.disk_sinogram(geometry, *disk) for disk in disks)
    image = fbp.fbp(sinogram, geometry)
    x0, x1 = _grid(geometry)
    distance = [np.hypot(x0 - c[0], x1 - c[1]) for c, _, _ in disks]
    for d, (_, radius, density) in zip(distance, disks):
        assert abs(image[d < 0.6 * radius].mean() / density - 1.0) < 0.01
    outside = (distance[0] > 1.5 * disks[0][1]) & (distance[1] > 1.5 * disks[1][1])
    assert abs(image[outside].mean()) < 0.01 * 0.30 and np.abs(image[outside]).max() < 0.05 * 0.30
    # the first array axis is x0 and the second x1: the denser disk lies at negative x0 and positive x1
    i, j = np.unravel_index(np.argmax(image), image.shape)
    assert geometry["x0"][i] < 0.0 < geometry["x1"][j]
    # linear in the data
    assert np.allclose(fbp.fbp(2.5 * sinogram, geometry), 2.5 * image)


def test_filter_v1_multiplies_a_pure_frequency_by_the_hann_ramp():
    n, ds, c = 65, 0.01, 0.641
    m = np.arange(n)
    nu_max = 0.5 / ds
    for k in (33, 40, 51, 54, 60):                        # frequencies (k - n/2) / (n * ds) of the grid
        nu = (k - n / 2) / (n * ds)
        wave = np.cos(2.0 * np.pi * nu * m * ds)
        expected = nu * np.cos(np.pi * nu / (2.0 * c * nu_max)) ** 2 if nu <= c * nu_max else 0.0
        filtered = fbp.filter_projections(wave[None, :], ds, c, padding=False)[0]
        assert np.allclose(filtered, expected * wave, atol=1e-9 * nu_max)
    assert (55 - n / 2) / (n * ds) > c * nu_max           # the loop crossed the cut-off
    # the grid holds no zero frequency: its two lowest frequencies are +-1 / (2 n ds), with a non-zero response
    ramp = fbp.hann_ramp(n, ds, 1.0)
    lowest = 0.5 / (n * ds) * np.cos(np.pi / (2 * n)) ** 2
    assert np.isclose(ramp[n // 2], lowest) and np.isclose(ramp[n // 2 + 1], lowest) and lowest > 0.0
    assert np.all(ramp[1:] > 0.0)                         # the window removes the largest frequency (k = 0) only


def test_fbp_v2_explicit_kernel_convolution_and_pixel_loops():
    rng = np.random.default_rng(0)
    geometry = fbp.parallel_geometry((9, 11), 0.13, 12, 15)
    sinogram = rng.standard_normal((12, 15))
    n_detector, ds, c = 15, geometry["ds"], 0.641
    n = 2 * n_detector - 1
    left = (n - n_detector) // 2
    # kernel h[m] = (1/n) * sum_k H(nu_k) * exp(2 pi i nu_k m ds), summed term by term
    nu = [(k - n / 2) / (n * ds) for k in range(n)]
    nu_max = max(abs(v) for v in nu)

    def response(v):
        r = abs(v) / nu_max
        return abs(v) * np.cos(np.pi * r / (2 * c)) ** 2 if r <= c else 0.0

    def kernel(m):
        return sum(response(v) * np.exp(2j * np.pi * v * m * ds) for v in nu).real / n

    filtered = np.zeros_like(sinogram)
    for a in range(sinogram.shape[0]):
        for j in range(n_detector):
            filtered[a, j] = sum(sinogram[a, i] * kernel((j + left) - (i + left)) for i in range(n_detector))
    assert np.allclose(filtered, fbp.filter_projections(sinogram, ds, c), atol=1e-9 * np.abs(filtered).max())
    # back-projection with explicit loops and hand-written linear interpolation
    image = np.zeros((9, 11))
    s = geometry["s"]
    for a, theta in enumerate(geometry["angles"]):
        for i, x0 in enumerate(geometry["x0"]):
            for j, x1 in enumerate(geometry["x1"]):
                t = (x0 * np.cos(theta) + x1 * np.sin(theta) - s[0]) / ds
                if 0.0 <= t <= n_detector - 1:
                    lower = min(int(np.floor(t)), n_detector - 2)
                    w = t - lower
                    image[i, j] += ((1 - w) * filtered[a, lower] + w * filtered[a, lower + 1]) * geometry["dtheta"]
    assert np.allclose(image, fbp.fbp(sinogram, geometry), atol=1e-9 * np.abs(image).max())


def test_lodopab_geometry_matches_the_dataset_description():
    geometry = fbp.lodopab_geometry()
    assert len(geometry["angles"]) == 1000 and len(geometry["s"]) == 513
    assert len(geometry["x0"]) == 362 and len(geometry["x1"]) == 362
    assert np.isclose(geometry["x0"][0], -0.13 + 0.13 / 362) and np.isclose(geometry["x1"][-1], 0.13 - 0.13 / 362)
    assert np.isclose(geometry["s"][0] - geometry["ds"] / 2, -0.13 * np.sqrt(2)) and np.isclose(geometry["s"][256], 0.0)
    assert np.isclose(geometry["angles"][0], np.pi / 2000) and geometry["angles"][-1] < np.pi


# ----------------------------------------------------------------------------- the first study's operator


def _first_study_operator():
    pytest.importorskip("odl")
    pytest.importorskip("astra")
    from data.prepare_lodopab_external import first_study_fbp_operator

    return first_study_fbp_operator()


def test_first_study_operator_v1_recovers_analytic_disks():
    operator = _first_study_operator()
    geometry = fbp.lodopab_geometry()
    disks = (((0.05, -0.03), 0.035, 0.30), ((-0.06, 0.04), 0.022, 0.50))
    sinogram = sum(fbp.disk_sinogram(geometry, *disk) for disk in disks)
    image = np.asarray(operator(sinogram.astype(np.float32)), dtype=np.float64)
    x0, x1 = _grid(geometry)
    for centre, radius, density in disks:
        d = np.hypot(x0 - centre[0], x1 - centre[1])
        assert abs(image[d < 0.6 * radius].mean() / density - 1.0) < 0.01
    i, j = np.unravel_index(np.argmax(image), image.shape)
    assert geometry["x0"][i] < 0.0 < geometry["x1"][j]


def test_first_study_operator_v2_agrees_with_the_numpy_operator():
    operator = _first_study_operator()
    geometry = fbp.lodopab_geometry()
    rng = np.random.default_rng(1)
    smooth = fbp.disk_sinogram(geometry, (0.02, 0.03), 0.08, 0.2) + fbp.disk_sinogram(geometry, (-0.03, -0.05), 0.03, 0.3)
    noisy = smooth + 0.002 * rng.standard_normal(smooth.shape)
    ours = fbp.fbp(noisy, geometry)
    theirs = np.asarray(operator(noisy.astype(np.float32)), dtype=np.float64)
    assert abs(np.mean(ours - theirs)) < 2e-4
    assert 10.0 * np.log10(1.0 / np.mean((ours - theirs) ** 2)) > 50.0
