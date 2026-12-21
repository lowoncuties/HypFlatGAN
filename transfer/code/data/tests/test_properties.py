"""Two independent checks of each property function."""

import itertools

import numpy as np

from data import properties as pr


def _brute_delta(dist: np.ndarray) -> float:
    """Definition with explicit loops: max over x, y, z of min((x|z), (z|y)) - (x|y), Gromov products at point 0."""
    n = dist.shape[0]
    gp = lambda a, b: 0.5 * (dist[a, 0] + dist[b, 0] - dist[a, b])
    worst = 0.0
    for x, y, z in itertools.product(range(n), repeat=3):
        worst = max(worst, min(gp(x, z), gp(z, y)) - gp(x, y))
    return 2.0 * worst / dist.max()


def test_delta_v1_tree_metric_is_zero():
    """V1: a tree metric is 0-hyperbolic. Star tree with leaves at different depths, path distances."""
    depth = np.array([0.0, 1.0, 2.5, 0.7, 3.1, 1.9, 4.0])
    dist = depth[:, None] + depth[None, :]
    np.fill_diagonal(dist, 0.0)
    assert pr.gromov_delta_relative_from_distances(dist) < 1e-12


def test_delta_v2_matches_brute_force_and_known_square():
    rng = np.random.default_rng(0)
    points = rng.standard_normal((14, 5))
    squared = np.sum(points**2, axis=1)
    dist = np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2 * points @ points.T, 0))
    assert abs(pr.gromov_delta_relative(points) - _brute_delta(dist)) < 1e-9
    # unit square with the l1 path metric (a 4-cycle): delta at a corner is 1, the diameter is 2
    cycle = np.array([[0, 1, 2, 1], [1, 0, 1, 2], [2, 1, 0, 1], [1, 2, 1, 0]], dtype=float)
    assert abs(pr.gromov_delta_relative_from_distances(cycle) - 1.0) < 1e-12
    assert abs(_brute_delta(cycle) - 1.0) < 1e-12


def test_spectrum_v1_parseval_and_v2_single_frequency():
    rng = np.random.default_rng(1)
    image = rng.standard_normal((128, 128))
    freq, power = pr.radial_power_spectrum(image)
    # V1: white noise has a flat spectrum equal to its variance
    assert abs(power.mean() / image.var() - 1.0) < 0.05
    assert abs(pr.spectral_slope(freq, power)) < 0.15
    # V2: a pure cosine at 16 cycles per 128 pixels puts its power at radius 16 (frequency 1/8)
    y = np.arange(128)[:, None] * np.ones((1, 128))
    wave = np.cos(2 * np.pi * 16 * y / 128)
    f2, p2 = pr.radial_power_spectrum(wave)
    assert abs(f2[np.argmax(p2)] - 1 / 8) < 1e-12
    shares = pr.band_shares(f2, p2)
    assert shares[1] > 0.99 and shares[0] < 0.01 and shares[2] < 0.01


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_"):
            function(); print("ok", name)
