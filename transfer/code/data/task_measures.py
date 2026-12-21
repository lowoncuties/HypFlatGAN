"""Task-relevant measures of the pilot (protocol, section 5): the functions that need no segmentation model.

- `dice`: overlap of two masks (CT and MRI: structure masks of a fixed public model on the restored volume against
  the masks of the same model on the reference volume).
- `bone_coefficient`, `bone_score`: radiographs. The error (output - reference) is regressed on the bone image,
  both with their image means removed; the score is one minus the absolute coefficient, so 1 means that no bone
  signal is left in the output and 0 that all of it is left (or that as much was removed again from the
  soft-tissue image).
- `codes_to_hu`: the 8-bit view of a CT image mapped back to HU inside its window.
- `slices_to_ras`: a stack of axial slices in the order of the DICOM files as an array with an affine in the
  RAS convention of NIfTI.
"""

from __future__ import annotations

import numpy as np


def dice(first: np.ndarray, second: np.ndarray) -> float:
    """2 |A and B| / (|A| + |B|) of two boolean masks; NaN if both are empty."""
    a, b = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("the masks differ in shape")
    total = int(a.sum()) + int(b.sum())
    return float("nan") if total == 0 else 2.0 * int(np.logical_and(a, b).sum()) / total


def bone_coefficient(output: np.ndarray, reference: np.ndarray, bone: np.ndarray) -> float:
    """Least-squares coefficient of (output - reference) on the bone image, both with their means removed."""
    error = np.asarray(output, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    b = np.asarray(bone, dtype=np.float64)
    if error.shape != b.shape:
        raise ValueError("the images differ in shape")
    error = error - error.mean()
    b = b - b.mean()
    power = float(np.sum(b * b))
    if power == 0.0:
        raise ValueError("the bone image is constant")
    return float(np.sum(error * b) / power)


def bone_score(output: np.ndarray, reference: np.ndarray, bone: np.ndarray) -> float:
    """One minus the absolute bone coefficient (higher is better)."""
    return 1.0 - abs(bone_coefficient(output, reference, bone))


def codes_to_hu(codes: np.ndarray, low: float, high: float) -> np.ndarray:
    """HU of 8-bit codes inside the window [low, high]: low + codes / 255 * (high - low)."""
    return low + np.asarray(codes, dtype=np.float64) / 255.0 * (high - low)


def slices_to_ras(volume: np.ndarray, pixel_spacing: tuple[float, float], position_first: tuple[float, float, float],
                  slice_spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Axial slices (slice, row, column) with rows along +y and columns along +x of the DICOM patient system
    (x to the patient's left, y to the back, z to the head; slices in increasing z), as (array, affine) for NIfTI.

    The array is indexed (column, row, slice); the affine maps an index to millimetres in RAS (x to the right,
    y to the front): x_ras = -(x_first + column * dx), y_ras = -(y_first + row * dy), z = z_first + slice * dz.
    `pixel_spacing` is (row spacing dy, column spacing dx) as in the DICOM attribute.
    """
    dy, dx = float(pixel_spacing[0]), float(pixel_spacing[1])
    x0, y0, z0 = (float(v) for v in position_first)
    affine = np.array([[-dx, 0.0, 0.0, -x0], [0.0, -dy, 0.0, -y0], [0.0, 0.0, float(slice_spacing), z0],
                       [0.0, 0.0, 0.0, 1.0]])
    return np.transpose(np.asarray(volume), (2, 1, 0)), affine
