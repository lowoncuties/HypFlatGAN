"""Image metrics of the first study (NumPy and SciPy), unchanged.

Inputs are float32 images ``(H, W, C)`` in ``[0, 1]``; scalar reductions are in float64.  SSIM uses an
11-pixel Gaussian window with sigma 1.5 and reflected borders; MS-SSIM uses five scales with the usual
weights and 2x2 mean downsampling; the gradient error uses the 3x3 Sobel kernel divided by 8.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class MetricSpec:
    data_range: float = 1.0
    ssim_window_size: int = 11
    ssim_gaussian_sigma: float = 1.5
    ssim_k1: float = 0.01
    ssim_k2: float = 0.03
    boundary_mode: str = "reflect"
    ms_ssim_weights: tuple[float, ...] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
    sobel_kernel: str = "scipy-3x3-sobel-divided-by-8"


def ssim_components(prediction: np.ndarray, target: np.ndarray, spec: MetricSpec) -> tuple[float, float]:
    truncate = ((spec.ssim_window_size - 1) / 2) / spec.ssim_gaussian_sigma
    sigma = (spec.ssim_gaussian_sigma, spec.ssim_gaussian_sigma, 0.0)
    kwargs = {"sigma": sigma, "mode": spec.boundary_mode, "truncate": truncate}
    mean_x = ndimage.gaussian_filter(prediction, **kwargs)
    mean_y = ndimage.gaussian_filter(target, **kwargs)
    mean_x_sq = mean_x * mean_x
    mean_y_sq = mean_y * mean_y
    mean_xy = mean_x * mean_y
    variance_x = np.maximum(ndimage.gaussian_filter(prediction * prediction, **kwargs) - mean_x_sq, 0.0)
    variance_y = np.maximum(ndimage.gaussian_filter(target * target, **kwargs) - mean_y_sq, 0.0)
    covariance = ndimage.gaussian_filter(prediction * target, **kwargs) - mean_xy
    c1 = (spec.ssim_k1 * spec.data_range) ** 2
    c2 = (spec.ssim_k2 * spec.data_range) ** 2
    luminance = (2.0 * mean_xy + c1) / (mean_x_sq + mean_y_sq + c1)
    contrast_structure = (2.0 * covariance + c2) / (variance_x + variance_y + c2)
    return (
        float(np.mean(luminance * contrast_structure, dtype=np.float64)),
        float(np.mean(contrast_structure, dtype=np.float64)),
    )


def downsample_two(image: np.ndarray) -> np.ndarray:
    pad_height = image.shape[0] % 2
    pad_width = image.shape[1] % 2
    if pad_height or pad_width:
        image = np.pad(image, ((0, pad_height), (0, pad_width), (0, 0)), mode="reflect")
    return (image[0::2, 0::2] + image[1::2, 0::2] + image[0::2, 1::2] + image[1::2, 1::2]) * np.float32(0.25)


def ms_ssim(prediction: np.ndarray, target: np.ndarray, spec: MetricSpec) -> float:
    values: list[float] = []
    contrasts: list[float] = []
    current_prediction, current_target = prediction, target
    for level in range(len(spec.ms_ssim_weights)):
        ssim, contrast = ssim_components(current_prediction, current_target, spec)
        values.append(ssim)
        contrasts.append(contrast)
        if level + 1 < len(spec.ms_ssim_weights):
            current_prediction = downsample_two(current_prediction)
            current_target = downsample_two(current_target)
    product = 1.0
    for contrast, weight in zip(contrasts[:-1], spec.ms_ssim_weights[:-1], strict=True):
        product *= max(contrast, 1e-12) ** weight
    product *= max(values[-1], 1e-12) ** spec.ms_ssim_weights[-1]
    return float(product)


def psnr_db(prediction: np.ndarray, target: np.ndarray, data_range: float = 1.0) -> float:
    difference = prediction - target
    mse = float(np.mean(difference * difference, dtype=np.float64))
    return math.inf if mse == 0.0 else 10.0 * math.log10(data_range**2 / mse)


def image_metrics(prediction: np.ndarray, target: np.ndarray, spec: MetricSpec = MetricSpec()) -> dict[str, float | bool]:
    difference = prediction - target
    mse = float(np.mean(difference * difference, dtype=np.float64))
    perfect = mse == 0.0
    psnr = math.inf if perfect else 10.0 * math.log10(spec.data_range**2 / mse)
    ssim, _ = ssim_components(prediction, target, spec)
    prediction_dx = ndimage.sobel(prediction, axis=1, mode=spec.boundary_mode) / 8.0
    prediction_dy = ndimage.sobel(prediction, axis=0, mode=spec.boundary_mode) / 8.0
    target_dx = ndimage.sobel(target, axis=1, mode=spec.boundary_mode) / 8.0
    target_dy = ndimage.sobel(target, axis=0, mode=spec.boundary_mode) / 8.0
    prediction_gradient = np.hypot(prediction_dx, prediction_dy)
    target_gradient = np.hypot(target_dx, target_dy)
    return {
        "mse": mse,
        "mae": float(np.mean(np.abs(difference), dtype=np.float64)),
        "psnr_db": psnr,
        "psnr_is_infinite": perfect,
        "ssim": ssim,
        "ms_ssim": ms_ssim(prediction, target, spec),
        "sobel_magnitude_mae": float(np.mean(np.abs(prediction_gradient - target_gradient), dtype=np.float64)),
    }
