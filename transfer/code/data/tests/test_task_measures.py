"""Two independent checks of each function of `data.task_measures`.

V1: first principles (the definition on cases with a known answer).
V2: an independent re-derivation (counts with explicit loops, a generic least-squares solver, interpolation,
    point-by-point coordinates).
"""

import numpy as np
import pytest

from data import task_measures as tm
from data.prep_common import to_uint8, window_to_unit

# ----------------------------------------------------------------------------- Dice


def test_dice_v1_cases_with_known_overlap():
    a = np.zeros((4, 6, 5), dtype=bool)
    b = np.zeros_like(a)
    a[:2] = True                    # 60 voxels
    b[1:3] = True                   # 60 voxels, 30 shared
    assert tm.dice(a, a) == 1.0 and tm.dice(a, ~a) == 0.0
    assert tm.dice(a, b) == 0.5 and tm.dice(b, a) == 0.5
    assert tm.dice(a, np.zeros_like(a)) == 0.0 and np.isnan(tm.dice(np.zeros_like(a), np.zeros_like(a)))
    c = np.zeros_like(a)
    c[0, :3] = True                 # 15 voxels inside a
    assert abs(tm.dice(a, c) - 2 * 15 / 75) < 1e-15
    with pytest.raises(ValueError):
        tm.dice(a, a[:2])


def test_dice_v2_from_counts_with_explicit_loops():
    """V2: Dice = 2 TP / (2 TP + FP + FN), the F1 score, counted voxel by voxel."""
    rng = np.random.default_rng(0)
    for _ in range(5):
        a, b = rng.random((5, 7, 3)) < 0.4, rng.random((5, 7, 3)) < 0.3
        tp = fp = fn = 0
        for x, y in zip(a.ravel().tolist(), b.ravel().tolist()):
            tp += x and y
            fp += (not x) and y
            fn += x and (not y)
        assert abs(tm.dice(a, b) - 2 * tp / (2 * tp + fp + fn)) < 1e-15
        assert tm.dice(a.astype(np.uint8), b.astype(np.uint8)) == tm.dice(a, b)


# ----------------------------------------------------------------------------- radiographs: bone coefficient


def test_bone_v1_known_share_of_bone_left_in_the_output():
    rng = np.random.default_rng(1)
    reference = rng.uniform(0, 200, (40, 50))
    bone = rng.uniform(0, 40, (40, 50))
    other = rng.standard_normal((40, 50))
    centred = bone - bone.mean()
    other -= other.mean()
    other -= np.sum(other * centred) / np.sum(centred * centred) * centred       # exactly orthogonal to the bone image
    for share in (0.0, 0.25, 1.0, -0.4, 1.7):
        output = reference + share * bone + 3.0 * other + 7.0                    # a constant offset must not matter
        assert abs(tm.bone_coefficient(output, reference, bone) - share) < 1e-12
        assert abs(tm.bone_score(output, reference, bone) - (1.0 - abs(share))) < 1e-12
    assert tm.bone_score(reference, reference, bone) == 1.0
    assert abs(tm.bone_score(reference + bone, reference, bone)) < 1e-12          # the radiograph itself scores 0
    with pytest.raises(ValueError):
        tm.bone_coefficient(reference, reference, np.full((40, 50), 3.0))
    with pytest.raises(ValueError):
        tm.bone_coefficient(reference, reference, bone[:10])


def test_bone_v2_slope_of_a_generic_least_squares_fit_with_intercept():
    rng = np.random.default_rng(2)
    reference = rng.uniform(0, 255, (30, 30))
    bone = rng.uniform(0, 60, (30, 30))
    output = reference + 0.37 * bone + rng.normal(0, 5, (30, 30)) + 11.0
    design = np.column_stack([bone.ravel(), np.ones(bone.size)])
    slope = np.linalg.lstsq(design, (output - reference).ravel(), rcond=None)[0][0]
    assert abs(tm.bone_coefficient(output, reference, bone) - slope) < 1e-10
    assert abs(tm.bone_coefficient(output, reference, bone) - np.polyfit(bone.ravel(), (output - reference).ravel(), 1)[0]) < 1e-10
    # zero-mean noise that is independent of the bone image leaves the coefficient near the share of bone
    assert abs(tm.bone_coefficient(output, reference, bone) - 0.37) < 0.05


# ----------------------------------------------------------------------------- CT: 8-bit view back to HU


def test_codes_to_hu_v1_inverts_the_window_view_to_within_half_a_code():
    low, high = -1350.0, 150.0
    hu = np.linspace(low, high, 4001)
    back = tm.codes_to_hu(to_uint8(window_to_unit(hu, low, high)), low, high)
    assert np.abs(back - hu).max() <= (high - low) / 510.0 + 1e-9
    assert tm.codes_to_hu(np.array([0, 255], dtype=np.uint8), low, high).tolist() == [low, high]
    outside = tm.codes_to_hu(to_uint8(window_to_unit(np.array([-3000.0, 2000.0]), low, high)), low, high)
    assert outside.tolist() == [low, high]                        # values outside the window are clipped by the view


def test_codes_to_hu_v2_linear_interpolation_between_the_window_ends():
    codes = np.arange(256, dtype=np.uint8)
    for low, high in ((-160.0, 240.0), (-1350.0, 150.0)):
        assert np.allclose(tm.codes_to_hu(codes, low, high), np.interp(codes, [0, 255], [low, high]), atol=1e-9)
        assert np.allclose(np.diff(tm.codes_to_hu(codes, low, high)), (high - low) / 255.0)


# ----------------------------------------------------------------------------- CT: slices to an array with an affine


def test_slices_to_ras_v1_corner_voxels_land_at_their_patient_coordinates():
    volume = np.arange(4 * 3 * 5).reshape(4, 3, 5)                # slices, rows, columns
    array, affine = tm.slices_to_ras(volume, (0.8, 0.7), (-100.0, -200.0, 50.0), 2.5)
    assert array.shape == (5, 3, 4) and array[4, 2, 3] == volume[3, 2, 4] and array[1, 0, 2] == volume[2, 0, 1]
    # DICOM (x to the left, y to the back): voxel (slice k, row r, column c) lies at
    # (x0 + c * dx, y0 + r * dy, z0 + k * dz); in RAS the first two coordinates change sign
    for k, r, c in ((0, 0, 0), (3, 2, 4), (1, 2, 0)):
        lps = np.array([-100.0 + c * 0.7, -200.0 + r * 0.8, 50.0 + k * 2.5])
        ras = affine @ np.array([c, r, k, 1.0])
        assert np.allclose(ras[:3], [-lps[0], -lps[1], lps[2]])
    assert np.allclose(np.abs(np.linalg.det(affine[:3, :3])), 0.8 * 0.7 * 2.5)


def test_slices_to_ras_v2_orientation_codes_of_nibabel():
    nib = pytest.importorskip("nibabel")
    volume = np.zeros((6, 4, 5), dtype=np.float32)
    array, affine = tm.slices_to_ras(volume, (1.0, 1.0), (0.0, 0.0, 0.0), 3.0)
    # columns run to the patient's left, rows to the back, slices to the head
    assert nib.aff2axcodes(affine) == ("L", "P", "S")
    assert np.allclose(nib.affines.voxel_sizes(affine), [1.0, 1.0, 3.0])
    assert nib.Nifti1Image(array, affine).shape == (5, 4, 6)
