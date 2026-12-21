"""Filtered back-projection for a 2-D parallel-beam geometry (NumPy, float64).

Used for the external CT test set: the input image is the filtered back-projection of the provided LoDoPaB-CT
observation with the first study's settings (Hann filter, frequency scaling 0.641, zero-padded filtering).

Definition (the standard inversion formula, discretized as in the first study's operator):

    f(x) = sum over angles of  dtheta * q_theta(x . u_theta),      u_theta = (cos theta, sin theta),
    q_theta = inverse transform of  H(nu) * transform of p_theta,  H(nu) = |nu| * w(|nu| / nu_max),
    w(r) = cos^2(pi * r / (2 * c)) for r <= c, 0 above,            c = frequency scaling,

with nu in cycles per unit length. The transform of the zero-padded projection (n = 2 * bins - 1 samples of
spacing ds) is taken on the frequency grid nu_k = (k - n/2) / (n * ds), k = 0..n-1, which is the grid of the
first study's operator: for odd n it lies half a step off the DFT grid, so it holds no zero frequency (where the
ramp would remove the mean of every projection) and its largest frequency nu_max is 1 / (2 * ds). Angles are
the midpoints of a uniform partition of [0, pi), detector cells the midpoints of a uniform partition of
[-rho, rho] (rho = half the image diagonal); the first array axis of the image runs along x_0 and the second along
x_1, both increasing with the index; interpolation along the detector is linear.
"""

from __future__ import annotations

import numpy as np

# LoDoPaB-CT (Leuschner et al., Sci. Data 8:109, 2021): 362 x 362 pixels on 26 cm x 26 cm, 1000 angles, 513 bins
LODOPAB_IMAGE_SHAPE = (362, 362)
LODOPAB_HALF_SIDE = 0.13
LODOPAB_OBSERVATION_SHAPE = (1000, 513)
HANN_FREQUENCY_SCALING = 0.641


def parallel_geometry(image_shape: tuple[int, int], half_side: float, n_angles: int, n_detector: int) -> dict:
    """Angles, detector positions and pixel-centre coordinates of the geometry described in the module text."""
    rho = float(half_side * np.sqrt(2.0))
    ds = 2.0 * rho / n_detector
    return {
        "angles": (np.arange(n_angles) + 0.5) * np.pi / n_angles,
        "dtheta": np.pi / n_angles,
        "ds": ds,
        "s": -rho + (np.arange(n_detector) + 0.5) * ds,
        "x0": -half_side + (np.arange(image_shape[0]) + 0.5) * 2.0 * half_side / image_shape[0],
        "x1": -half_side + (np.arange(image_shape[1]) + 0.5) * 2.0 * half_side / image_shape[1],
    }


def hann_ramp(n: int, ds: float, frequency_scaling: float) -> np.ndarray:
    """H(nu_k) on the grid nu_k = (k - n/2) / (n * ds), k = 0..n-1, of n samples with spacing ds."""
    if not 0.0 < frequency_scaling <= 1.0:
        raise ValueError("the frequency scaling must lie in (0, 1]")
    nu = np.abs(np.arange(n) - n / 2.0) / (n * ds)
    relative = nu / nu.max()
    window = np.cos(relative * np.pi / (2.0 * frequency_scaling)) ** 2
    return np.where(relative <= frequency_scaling, nu * window, 0.0)


def filter_projections(sinogram: np.ndarray, ds: float, frequency_scaling: float = HANN_FREQUENCY_SCALING,
                       padding: bool = True) -> np.ndarray:
    """Hann-windowed ramp filter along the detector axis (last axis); zero-padded to 2n - 1 samples if `padding`."""
    p = np.asarray(sinogram, dtype=np.float64)
    n_detector = p.shape[-1]
    n = 2 * n_detector - 1 if padding else n_detector
    left = (n - n_detector) // 2
    padded = np.zeros(p.shape[:-1] + (n,))
    padded[..., left:left + n_detector] = p
    # multiplying sample m by exp(i * pi * m) moves the DFT to the frequencies (k - n/2) / (n * ds)
    carrier = np.exp(1j * np.pi * np.arange(n))
    spectrum = np.fft.fft(padded * carrier, axis=-1) * hann_ramp(n, ds, frequency_scaling)
    filtered = (np.fft.ifft(spectrum, axis=-1) * np.conj(carrier)).real
    return filtered[..., left:left + n_detector]


def back_project(filtered: np.ndarray, geometry: dict) -> np.ndarray:
    """Sum over angles of dtheta * q_theta(x . u_theta), linear interpolation, zero outside the detector."""
    q = np.asarray(filtered, dtype=np.float64)
    x0, x1, s = geometry["x0"], geometry["x1"], geometry["s"]
    if q.shape != (len(geometry["angles"]), len(s)):
        raise ValueError("the projections do not match the geometry")
    image = np.zeros((len(x0), len(x1)))
    for row, theta in zip(q, geometry["angles"]):
        position = x0[:, None] * np.cos(theta) + x1[None, :] * np.sin(theta)
        image += np.interp(position.ravel(), s, row, left=0.0, right=0.0).reshape(image.shape)
    return image * geometry["dtheta"]


def fbp(sinogram: np.ndarray, geometry: dict, frequency_scaling: float = HANN_FREQUENCY_SCALING,
        padding: bool = True) -> np.ndarray:
    """Filtered back-projection of one sinogram (angles x detector) on the image grid of `geometry`."""
    return back_project(filter_projections(sinogram, geometry["ds"], frequency_scaling, padding), geometry)


def lodopab_geometry() -> dict:
    return parallel_geometry(LODOPAB_IMAGE_SHAPE, LODOPAB_HALF_SIDE, *LODOPAB_OBSERVATION_SHAPE)


def disk_sinogram(geometry: dict, centre: tuple[float, float], radius: float, density: float) -> np.ndarray:
    """Exact line integrals of a uniform disk (for tests): 2 * density * sqrt(r^2 - t^2) at distance t."""
    shift = centre[0] * np.cos(geometry["angles"]) + centre[1] * np.sin(geometry["angles"])
    t = geometry["s"][None, :] - shift[:, None]
    return 2.0 * density * np.sqrt(np.maximum(radius**2 - t**2, 0.0))
