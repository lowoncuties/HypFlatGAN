"""Functions of the three external test sets (NumPy only; each has two independent checks in tests/).

LoDoPaB-CT
    The images are attenuation values mu divided by MU_MAX. The dataset paper (Leuschner et al., Sci. Data
    8:109, 2021) converts HU to attenuation by mu = HU * (MU_WATER - MU_AIR) / 1000 + MU_WATER with
    MU_WATER = 20 / m and MU_AIR = 0.02 / m, and normalizes by MU_MAX = 81.35858 / m (3071 HU).
    `lodopab_to_hu` inverts this.

fastMRI knee
    Reference: magnitude of the centered orthonormal inverse FFT of the fully sampled k-space, central crop.
    Noise level: white complex noise of standard deviation s per part in k-space has standard deviation s per
    part in the image (orthonormal transform, every position filled), so the level is set directly in image
    units: s = factor * relative_noise * scale, with `scale` the intensity scale of the volume and
    `relative_noise` the noise of one M4Raw repetition divided by the M4Raw intensity scale.

M4Raw noise of one repetition
    k-space noise of standard deviation sigma_c per part in coil c, present on a fraction f of the k-space
    positions (the corners are not measured), gives image noise of variance f * sigma_c^2 per part in coil c.
    The value used is the root mean square over the coils, sqrt(f * mean_c sigma_c^2): the noise per part of
    one coil image, which is also the noise of the root-sum-of-squares image where the coils carry equal noise.

SZCH-X-Rays
    Radiograph and soft-tissue image of a pair carry the same file name in two folders.
"""

from __future__ import annotations

import numpy as np

from . import degradations as dg

# ----------------------------------------------------------------------------- LoDoPaB-CT

MU_WATER = 20.0        # 1 / m
MU_AIR = 0.02          # 1 / m
MU_MAX = 81.35858      # 1 / m; normalized value 1


def lodopab_to_hu(normalized: np.ndarray) -> np.ndarray:
    """HU of normalized LoDoPaB-CT values (float64): (x * MU_MAX - MU_WATER) * 1000 / (MU_WATER - MU_AIR)."""
    x = np.asarray(normalized, dtype=np.float64)
    return (x * MU_MAX - MU_WATER) * 1000.0 / (MU_WATER - MU_AIR)


# ----------------------------------------------------------------------------- fastMRI knee and M4Raw noise


def centre_crop(array: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Central crop of the last two axes: rows (h - ch) // 2 onward, columns (w - cw) // 2 onward."""
    value = np.asarray(array)
    height, width = value.shape[-2:]
    crop_height, crop_width = shape
    if crop_height <= 0 or crop_width <= 0 or crop_height > height or crop_width > width:
        raise ValueError("the crop must be positive and fit into the image")
    top, left = (height - crop_height) // 2, (width - crop_width) // 2
    return value[..., top:top + crop_height, left:left + crop_width]


def magnitude_image(kspace: np.ndarray, crop: tuple[int, int]) -> np.ndarray:
    """|centered orthonormal inverse FFT| of single-coil k-space (last two axes), central crop, float64."""
    k = np.asarray(kspace)
    if not np.iscomplexobj(k):
        raise ValueError("k-space must be complex")
    return centre_crop(np.abs(dg.ifft2c(k.astype(np.complex128))), crop)


def image_noise_per_part(sigma_per_coil, measured_fraction: float) -> float:
    """Image-domain noise per part of one repetition: sqrt(f * mean over coils of sigma_c^2)."""
    sigma = np.asarray(sigma_per_coil, dtype=np.float64)
    if sigma.ndim != 1 or sigma.size == 0 or np.any(sigma < 0.0):
        raise ValueError("one non-negative standard deviation per coil is required")
    if not 0.0 < measured_fraction <= 1.0:
        raise ValueError("the measured fraction must lie in (0, 1]")
    return float(np.sqrt(measured_fraction * np.mean(sigma**2)))


def kspace_sigma_for_level(factor: float, relative_noise: float, scale: float) -> float:
    """Standard deviation per part of the k-space noise of a level: factor * relative_noise * scale."""
    if factor <= 0.0 or relative_noise <= 0.0 or scale <= 0.0:
        raise ValueError("factor, relative noise and scale must be positive")
    return float(factor * relative_noise * scale)


# ----------------------------------------------------------------------------- SZCH-X-Rays


def pair_by_name(first: list[str], second: list[str]) -> list[str]:
    """The common names of two folders, sorted; an error if a name is repeated or has no partner."""
    if len(set(first)) != len(first) or len(set(second)) != len(second):
        raise ValueError("a file name is repeated")
    if set(first) != set(second):
        alone = sorted(set(first) ^ set(second))
        raise ValueError(f"{len(alone)} files have no partner, for example {alone[:3]}")
    return sorted(first)
