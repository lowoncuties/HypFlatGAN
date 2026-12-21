"""Test-time degradations, one physical model per modality.

All functions are pure NumPy, framework-neutral, and take the random generator as an argument. They compute in
float64 (the reference). The functions that produce images or k-space accept `dtype`; with `dtype=np.float32`
the float64 result is cast at the end (complex64 for k-space), so both precisions use the same random draws.

CT
    Dose reduction is quantum noise in the measurements. With N0 photons per ray at full dose and line
    integral p, the counts are Poisson with mean d*N0*exp(-p) at dose fraction d, and the estimated line
    integral is -log(counts / (d*N0)). To first order its variance is exp(p) / (d*N0).
    Noise insertion that lowers the dose from 1 to d therefore adds zero-mean noise with (1/d - 1) times the
    quantum variance at full dose. Filtered back-projection is linear, so the image residual
    (low-dose image minus full-dose image) scales with sqrt(1/d - 1). Scaling the residual of a provided dose d0
    by alpha gives the dose fraction d with 1/d - 1 = alpha^2 * (1/d0 - 1).
    This residual scaling is an image-domain approximation: it keeps the texture of the validated
    projection-domain noise, and ignores electronic noise and photon starvation at very low dose.

MRI
    Thermal noise is complex Gaussian and white in k-space, independent in the real and imaginary parts.
    Noise that is `factor` times the native level is reached by adding independent noise of standard deviation
    sigma_native * sqrt(factor^2 - 1) per part. With an orthonormal FFT the same standard deviation holds per
    part in the image.

Radiographs
    Quantum noise is Poisson in the detected intensity, before the logarithm. A pixel value v in [0, v_max]
    is read as a line integral p = p_max * v / v_max (bone and thick tissue bright). Counts are Poisson with
    mean d*N0*exp(-p); the noisy value is v_max * (-log(counts / (d*N0))) / p_max, clipped to the range.
    N0 and p_max are detector-model assumptions and are recorded with every use.
"""

from __future__ import annotations

import numpy as np

# ----------------------------------------------------------------------------- CT


def dose_fraction_for_residual_scale(alpha: float, provided_dose_fraction: float) -> float:
    """Dose fraction reached when the residual of the provided dose is scaled by alpha."""
    if not 0.0 < provided_dose_fraction < 1.0:
        raise ValueError("the provided dose fraction must lie strictly between 0 and 1")
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")
    return 1.0 / (1.0 + alpha**2 * (1.0 / provided_dose_fraction - 1.0))


def residual_scale_for_dose_fraction(dose_fraction: float, provided_dose_fraction: float) -> float:
    """Inverse of dose_fraction_for_residual_scale."""
    if not 0.0 < provided_dose_fraction < 1.0 or not 0.0 < dose_fraction <= 1.0:
        raise ValueError("dose fractions must lie in (0, 1]")
    return float(np.sqrt((1.0 / dose_fraction - 1.0) / (1.0 / provided_dose_fraction - 1.0)))


def _cast(array: np.ndarray, dtype) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError("dtype must be float64 or float32")
    if np.iscomplexobj(array):
        return array.astype(np.complex128 if dtype == np.float64 else np.complex64, copy=False)
    return array.astype(dtype, copy=False)


def ct_scale_residual(full_dose: np.ndarray, low_dose: np.ndarray, alpha: float, dtype=np.float64) -> np.ndarray:
    """Full-dose image plus alpha times the inserted-noise residual (no clipping)."""
    full = np.asarray(full_dose, dtype=np.float64)
    low = np.asarray(low_dose, dtype=np.float64)
    if full.shape != low.shape:
        raise ValueError("full-dose and low-dose images must have the same shape")
    return _cast(full + float(alpha) * (low - full), dtype)


def poisson_line_integrals(
    line_integrals: np.ndarray, photons_full_dose: float, dose_fraction: float, rng: np.random.Generator
) -> np.ndarray:
    """Noisy line integrals at a dose fraction from noise-free ones (projection domain)."""
    if photons_full_dose <= 0.0 or not 0.0 < dose_fraction <= 1.0:
        raise ValueError("photons must be positive and the dose fraction in (0, 1]")
    p = np.asarray(line_integrals, dtype=np.float64)
    blank = dose_fraction * photons_full_dose
    counts = rng.poisson(blank * np.exp(-p)).astype(np.float64)
    return -np.log(np.maximum(counts, 1.0) / blank)


# ----------------------------------------------------------------------------- MRI


def added_sigma_for_noise_factor(sigma_native: float, factor: float) -> float:
    """Standard deviation per part of the noise to add so that the total is `factor` times the native one."""
    if sigma_native < 0.0 or factor < 1.0:
        raise ValueError("sigma must be non-negative and the factor at least 1")
    return float(sigma_native * np.sqrt(factor**2 - 1.0))


def add_complex_noise(kspace: np.ndarray, sigma: float, rng: np.random.Generator, dtype=np.float64) -> np.ndarray:
    """Add white complex Gaussian noise with standard deviation sigma in each of the real and imaginary parts."""
    k = np.asarray(kspace)
    if not np.iscomplexobj(k):
        raise ValueError("k-space must be complex")
    if sigma < 0.0:
        raise ValueError("sigma must be non-negative")
    noise = rng.standard_normal(k.shape) + 1j * rng.standard_normal(k.shape)
    return _cast(k.astype(np.complex128) + sigma * noise, dtype)


def sigma_from_repetitions(first: np.ndarray, second: np.ndarray) -> float:
    """Noise standard deviation per part from two repetitions of the same acquisition.

    The difference of two repetitions cancels the signal; each part of it has variance 2*sigma^2.
    The median absolute deviation makes the estimate robust to residual signal (motion, drift).
    """
    diff = np.asarray(first) - np.asarray(second)
    parts = np.concatenate([diff.real.ravel(), diff.imag.ravel()])
    mad = np.median(np.abs(parts - np.median(parts)))
    return float(1.4826 * mad / np.sqrt(2.0))


def ifft2c(kspace: np.ndarray) -> np.ndarray:
    """Centered orthonormal inverse FFT over the last two axes (complex image)."""
    k = np.asarray(kspace)
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )


def root_sum_of_squares(images: np.ndarray, coil_axis: int = 0) -> np.ndarray:
    """Magnitude image from complex coil images."""
    return np.sqrt(np.sum(np.abs(np.asarray(images)) ** 2, axis=coil_axis))


# ----------------------------------------------------------------------------- radiographs


def radiograph_quantum_noise(
    values: np.ndarray,
    dose_fraction: float,
    rng: np.random.Generator,
    *,
    photons_full_dose: float,
    max_line_integral: float,
    value_max: float = 255.0,
    dtype=np.float64,
) -> np.ndarray:
    """Radiograph at a dose fraction: Poisson noise in the intensity domain, before the logarithm.

    Returns values in [0, value_max]; rounding to integers is left to the caller.
    """
    if photons_full_dose <= 0.0 or max_line_integral <= 0.0 or value_max <= 0.0:
        raise ValueError("detector-model constants must be positive")
    if not 0.0 < dose_fraction <= 1.0:
        raise ValueError("the dose fraction must lie in (0, 1]")
    v = np.asarray(values, dtype=np.float64)
    if v.min() < 0.0 or v.max() > value_max:
        raise ValueError("values lie outside [0, value_max]")
    p = max_line_integral * v / value_max
    noisy = poisson_line_integrals(p, photons_full_dose, dose_fraction, rng)
    return _cast(np.clip(noisy * value_max / max_line_integral, 0.0, value_max), dtype)


def radiograph_noise_variance(
    values: np.ndarray, dose_fraction: float, *, photons_full_dose: float, max_line_integral: float,
    value_max: float = 255.0,
) -> np.ndarray:
    """First-order variance of radiograph_quantum_noise, in squared value units (no clipping)."""
    v = np.asarray(values, dtype=np.float64)
    p = max_line_integral * v / value_max
    return (value_max / max_line_integral) ** 2 * np.exp(p) / (dose_fraction * photons_full_dose)
