"""Prospectively frozen preprocessing primitives for fastMRI knee replication."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MASK_NAMESPACE = "hypergan-fastmri-knee-mask-v1"
SPLIT_NAMESPACE = "hypergan-fastmri-knee-volume-split-v1"
MASK_ROOT_SEED = 271828
ACCELERATION = 4
CENTER_FRACTION = 0.08
CROP_SHAPE = (320, 320)
ACQUISITION = "CORPD_FBK"
NORMALIZATION_LOWER = 0.0
NORMALIZATION_UPPER_PERCENTILE = 99.5
NORMALIZATION_SAMPLE_STRIDE = 16


def _seed(*parts: object) -> int:
    material = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def deterministic_cartesian_mask(
    width: int,
    *,
    volume_id: str,
    slice_index: int,
    acceleration: int = ACCELERATION,
    center_fraction: float = CENTER_FRACTION,
    root_seed: int = MASK_ROOT_SEED,
) -> np.ndarray:
    """Create the fixed fastMRI-style random 1-D Cartesian sampling mask."""

    if width <= 0 or not volume_id or slice_index < 0:
        raise ValueError("width, volume_id, and slice_index must be valid")
    if acceleration <= 1:
        raise ValueError("acceleration must exceed one")
    if not 0.0 < center_fraction < 1.0:
        raise ValueError("center_fraction must lie strictly between zero and one")
    low_frequency_lines = max(1, int(round(width * center_fraction)))
    if low_frequency_lines >= width:
        raise ValueError("center fraction leaves no accelerated outer k-space")
    expected_lines = width / acceleration
    probability = (expected_lines - low_frequency_lines) / (
        width - low_frequency_lines
    )
    if not 0.0 <= probability <= 1.0:
        raise ValueError("mask parameters imply an invalid sampling probability")

    rng = np.random.Generator(
        np.random.PCG64(
            _seed(
                MASK_NAMESPACE,
                root_seed,
                volume_id,
                slice_index,
                width,
                acceleration,
                center_fraction,
            )
        )
    )
    mask = rng.uniform(size=width) < probability
    start = (width - low_frequency_lines + 1) // 2
    mask[start : start + low_frequency_lines] = True
    return mask


def ifft2c_magnitude(kspace: np.ndarray) -> np.ndarray:
    """Apply the centered orthonormal inverse FFT and return magnitude."""

    array = np.asarray(kspace)
    if array.ndim != 2 or not np.iscomplexobj(array):
        raise ValueError("single-coil k-space must be one complex 2-D array")
    image = np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(array, axes=(-2, -1)), norm="ortho"),
        axes=(-2, -1),
    )
    magnitude = np.abs(image).astype(np.float32)
    if not np.isfinite(magnitude).all():
        raise FloatingPointError("zero-filled reconstruction is non-finite")
    return magnitude


def center_crop(array: np.ndarray, shape: tuple[int, int] = CROP_SHAPE) -> np.ndarray:
    """Center-crop the final two dimensions without padding."""

    value = np.asarray(array)
    if value.ndim < 2:
        raise ValueError("center crop requires at least two dimensions")
    crop_height, crop_width = shape
    height, width = value.shape[-2:]
    if crop_height <= 0 or crop_width <= 0:
        raise ValueError("crop dimensions must be positive")
    if crop_height > height or crop_width > width:
        raise ValueError("center crop cannot exceed the source dimensions")
    top = (height - crop_height) // 2
    left = (width - crop_width) // 2
    return value[..., top : top + crop_height, left : left + crop_width]


def zero_filled_input(
    kspace: np.ndarray,
    *,
    volume_id: str,
    slice_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the 320-square zero-filled magnitude input and its 1-D mask."""

    array = np.asarray(kspace)
    if array.ndim != 2:
        raise ValueError("one slice of single-coil k-space is required")
    mask = deterministic_cartesian_mask(
        int(array.shape[-1]), volume_id=volume_id, slice_index=slice_index
    )
    masked = array * mask[np.newaxis, :]
    return center_crop(ifft2c_magnitude(masked)), mask


def quantize_pair(
    source: np.ndarray,
    target: np.ndarray,
    *,
    lower: float,
    upper: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one training-only global scale to a paired source and target."""

    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError("normalization limits must be finite and increasing")
    source_array = np.asarray(source, dtype=np.float32)
    target_array = np.asarray(target, dtype=np.float32)
    if source_array.shape != target_array.shape:
        raise ValueError("fastMRI source and target must have identical shapes")
    if not np.isfinite(source_array).all() or not np.isfinite(target_array).all():
        raise FloatingPointError("fastMRI pair contains non-finite values")
    scale = np.float32(255.0 / (upper - lower))

    def convert(value: np.ndarray) -> np.ndarray:
        scaled = (value - np.float32(lower)) * scale
        return np.rint(np.clip(scaled, 0.0, 255.0)).astype(np.uint8)

    return convert(source_array), convert(target_array)


def normalization_sample(
    target: np.ndarray, *, stride: int = NORMALIZATION_SAMPLE_STRIDE
) -> np.ndarray:
    """Return the prospectively fixed training-only target sampling grid."""

    array = np.asarray(target, dtype=np.float32)
    if array.shape != CROP_SHAPE:
        raise ValueError(f"normalization target must have shape {CROP_SHAPE}")
    if stride <= 0:
        raise ValueError("normalization sampling stride must be positive")
    if not np.isfinite(array).all():
        raise FloatingPointError("normalization target contains non-finite values")
    if np.any(array < 0.0):
        raise ValueError("magnitude target contains negative values")
    return np.ascontiguousarray(array[0::stride, 0::stride].reshape(-1))


def normalization_upper(samples: np.ndarray) -> float:
    """Compute the frozen linear 99.5th-percentile training upper bound."""

    values = np.asarray(samples, dtype=np.float32).reshape(-1)
    if values.size == 0:
        raise ValueError("normalization sample cannot be empty")
    if not np.isfinite(values).all():
        raise FloatingPointError("normalization sample contains non-finite values")
    if np.any(values < 0.0):
        raise ValueError("magnitude normalization sample contains negative values")
    upper = float(
        np.quantile(values, NORMALIZATION_UPPER_PERCENTILE / 100.0, method="linear")
    )
    if not np.isfinite(upper) or upper <= NORMALIZATION_LOWER:
        raise ValueError("normalization upper bound must be finite and positive")
    return upper


def assign_volume_partitions(
    volume_ids: tuple[str, ...], *, validation_fraction: float = 0.10
) -> dict[str, str]:
    """Split complete volumes deterministically before slice derivation."""

    if len(set(volume_ids)) != len(volume_ids) or not volume_ids:
        raise ValueError("volume identifiers must be nonempty and unique")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation fraction must lie strictly between zero and one")
    ordered = sorted(
        volume_ids,
        key=lambda value: hashlib.sha256(
            f"{SPLIT_NAMESPACE}|{value}".encode("utf-8")
        ).hexdigest(),
    )
    validation_count = max(1, int(round(len(ordered) * validation_fraction)))
    if validation_count >= len(ordered):
        raise ValueError("at least one training volume must remain")
    validation = set(ordered[:validation_count])
    return {
        volume_id: "validation" if volume_id in validation else "train"
        for volume_id in volume_ids
    }


def hdf5_acquisition(path: str | Path) -> str:
    """Read only the acquisition attribute from one extracted HDF5 volume."""

    import h5py  # Imported lazily; data preparation uses the pinned CT extra.

    with h5py.File(Path(path), "r") as handle:
        raw = handle.attrs.get("acquisition")
    if isinstance(raw, bytes):
        return raw.decode("utf-8")
    return str(raw)
