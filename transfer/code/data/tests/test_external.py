"""Two independent checks of each function of the external test sets (`data.external`), and the preparers on
small synthetic sources.

V1: first principles (physical anchor points, definitions, Monte Carlo of the function itself).
V2: an independent re-derivation (a second formula, an explicit transform matrix, explicit loops).
"""

import hashlib
import sys

import numpy as np
import pytest
from PIL import Image

from data import degradations as dg
from data import external as ex
from data.prep_common import to_uint8

# ----------------------------------------------------------------------------- LoDoPaB-CT: HU conversion


def test_hu_v1_air_water_and_the_normalization_constant():
    """V1: air is -1000 HU, water 0 HU, and the normalized value 1 is the 3071 HU stated by the dataset paper."""
    assert abs(ex.lodopab_to_hu(ex.MU_AIR / ex.MU_MAX) + 1000.0) < 1e-9
    assert abs(ex.lodopab_to_hu(ex.MU_WATER / ex.MU_MAX)) < 1e-9
    assert abs(ex.lodopab_to_hu(1.0) - 3071.0) < 0.05
    x = np.linspace(-0.1, 1.2, 7)
    assert np.allclose(np.diff(ex.lodopab_to_hu(x)), np.diff(x) * ex.MU_MAX * 1000.0 / (ex.MU_WATER - ex.MU_AIR))
    assert ex.lodopab_to_hu(np.float32(0.25)).dtype == np.float64


def test_hu_v2_inverse_of_the_forward_relation_and_the_range_of_the_protocol():
    """V2: the forward relation of the paper, mu = HU * (mu_water - mu_air) / 1000 + mu_water, is inverted."""
    hu = np.array([-1000.0, -500.0, 0.0, 40.0, 400.0, 3071.0])
    normalized = (hu * (20.0 - 0.02) / 1000.0 + 20.0) / 81.35858
    assert np.allclose(ex.lodopab_to_hu(normalized), hu, atol=1e-9)
    # the line through two points fitted numerically gives the same map
    slope, intercept = np.polyfit([0.02 / 81.35858, 20.0 / 81.35858], [-1000.0, 0.0], 1)
    x = np.random.default_rng(0).uniform(0.0, 1.0, 50)
    assert np.allclose(ex.lodopab_to_hu(x), slope * x + intercept, atol=1e-6)
    # protocol, section 2.2: the normalized range [0, 0.45] is about -1001 to 831 HU
    assert round(float(ex.lodopab_to_hu(0.0))) == -1001 and round(float(ex.lodopab_to_hu(0.45))) == 831


# ----------------------------------------------------------------------------- fastMRI: crop and reference image


def _fft2c(image):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image, axes=(-2, -1)), norm="ortho"), axes=(-2, -1))


def test_centre_crop_v1_definition_and_v2_symmetric_margins():
    array = np.arange(3 * 10 * 14).reshape(3, 10, 14)
    crop = ex.centre_crop(array, (4, 6))
    assert crop.shape == (3, 4, 6) and np.array_equal(crop, array[:, 3:7, 4:10])        # V1: rows 3..6, columns 4..9
    # V2: with even sizes the margins removed on both sides are equal; found by locating the crop in the image
    marked = np.zeros((10, 14), dtype=int)
    marked[3:7, 4:10] = 1
    assert ex.centre_crop(marked, (4, 6)).all() and marked.sum() == 24
    rows, cols = np.nonzero(marked)
    assert rows.min() == 10 - 1 - rows.max() and cols.min() == 14 - 1 - cols.max()
    assert np.array_equal(ex.centre_crop(array, (10, 14)), array)
    for bad in ((11, 4), (4, 15), (0, 4)):
        with pytest.raises(ValueError):
            ex.centre_crop(array, bad)


def test_magnitude_image_v1_inverts_the_forward_transform():
    rng = np.random.default_rng(1)
    image = rng.uniform(0.0, 2.0, (3, 24, 20)) * np.exp(1j * rng.uniform(0, 2 * np.pi, (3, 24, 20)))
    recovered = ex.magnitude_image(_fft2c(image).astype(np.complex64), (12, 8))
    assert recovered.dtype == np.float64 and recovered.shape == (3, 12, 8)
    assert np.allclose(recovered, np.abs(image)[:, 6:18, 6:14], atol=1e-5)
    with pytest.raises(ValueError):
        ex.magnitude_image(np.ones((4, 4)), (2, 2))


def test_magnitude_image_v2_explicit_transform_matrix():
    """V2: the centered orthonormal inverse transform written as explicit matrices, without numpy.fft."""
    rng = np.random.default_rng(2)
    n0, n1 = 8, 6
    kspace = rng.standard_normal((n0, n1)) + 1j * rng.standard_normal((n0, n1))

    def matrix(n):          # image index x and k-space index k both counted from the centre n // 2
        index = np.arange(n) - n // 2
        return np.exp(2j * np.pi * np.outer(index, index) / n) / np.sqrt(n)

    image = matrix(n0) @ kspace @ matrix(n1).T
    assert np.allclose(ex.magnitude_image(kspace, (4, 4)), np.abs(image)[2:6, 1:5], atol=1e-12)


# ----------------------------------------------------------------------------- M4Raw: noise of one repetition


def test_image_noise_v1_monte_carlo_with_unmeasured_corners():
    rng = np.random.default_rng(3)
    n, sigma = 64, np.array([1.0, 1.4, 0.7, 1.1])
    yy, xx = np.indices((n, n)) - n // 2
    measured = np.hypot(yy, xx) < 0.45 * n                       # the corners of k-space are not measured
    fraction = float(measured.mean())
    parts = []
    for _ in range(40):
        noise = np.stack([s * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) for s in sigma])
        image = dg.ifft2c(noise * measured)
        parts.append(np.concatenate([image.real.ravel(), image.imag.ravel()]))
    measured_sigma = float(np.sqrt(np.mean(np.concatenate(parts) ** 2)))
    assert abs(measured_sigma / ex.image_noise_per_part(sigma, fraction) - 1.0) < 0.01
    for bad in (([1.0, -1.0], 0.5), ([1.0], 0.0), ([1.0], 1.5), ([], 0.5)):
        with pytest.raises(ValueError):
            ex.image_noise_per_part(*bad)


def test_image_noise_v2_variance_through_the_transform_matrix():
    """V2: var(Re image_x) = sigma^2 * sum over measured k of |F_xk|^2, with F the explicit 2-D transform."""
    n = 8
    index = np.arange(n) - n // 2
    one = np.exp(2j * np.pi * np.outer(index, index) / n) / np.sqrt(n)
    full = np.kron(one, one)                                      # (pixels, k-space positions)
    measured = (np.abs(index)[:, None] + np.abs(index)[None, :] < 6).ravel()
    sigma = np.array([0.8, 1.3])
    variance = np.mean([s**2 * (np.abs(full[:, measured]) ** 2).sum(axis=1) for s in sigma], axis=0)   # per pixel
    assert np.allclose(variance, variance[0])                     # the same at every pixel
    assert abs(np.sqrt(variance[0]) - ex.image_noise_per_part(sigma, float(measured.mean()))) < 1e-12
    assert ex.image_noise_per_part([2.0, 2.0, 2.0], 1.0) == 2.0


# ----------------------------------------------------------------------------- fastMRI: noise level of a level


def test_level_noise_v1_image_noise_equals_the_set_value():
    """V1: with every k-space position filled, the image noise per part equals the k-space value, crop or not."""
    rng = np.random.default_rng(4)
    scale, relative = 3.0e-4, 0.031
    clean = np.full((64, 48), 0.8 * scale) * np.exp(1j * 0.3)
    kspace = _fft2c(clean)
    for factor in (1.0, 1.5, 3.0):
        sigma = ex.kspace_sigma_for_level(factor, relative, scale)
        assert sigma == factor * relative * scale
        noisy = dg.ifft2c(dg.add_complex_noise(kspace, sigma, rng))
        difference = ex.centre_crop(noisy - clean, (32, 32))
        assert abs(difference.real.std() / sigma - 1.0) < 0.05 and abs(difference.imag.std() / sigma - 1.0) < 0.05
        # the magnitude image at high signal carries the same noise
        magnitude = ex.magnitude_image(dg.add_complex_noise(kspace, sigma, rng), (32, 32))
        assert abs((magnitude - 0.8 * scale).std() / sigma - 1.0) < 0.06
    for bad in ((0.0, 0.03, 1.0), (1.0, 0.0, 1.0), (1.0, 0.03, 0.0)):
        with pytest.raises(ValueError):
            ex.kspace_sigma_for_level(*bad)


def test_level_noise_v2_grey_levels_of_the_files_scale_with_the_factor():
    """V2: in the 8-bit view the noise of level f is 255 * f * relative grey levels (plus rounding)."""
    rng = np.random.default_rng(5)
    scale, relative = 2.0, 0.03
    clean = np.full((96, 96), 0.5 * scale, dtype=complex)
    kspace = _fft2c(clean)
    measured = {}
    for factor in (1.0, 2.0, 3.0):
        sigma = ex.kspace_sigma_for_level(factor, relative, scale)
        codes = to_uint8(ex.magnitude_image(dg.add_complex_noise(kspace, sigma, rng), (96, 96)) / scale)
        measured[factor] = float(codes.astype(np.float64).std())
        expected = np.sqrt((255.0 * factor * relative) ** 2 + 1.0 / 12.0)
        assert abs(measured[factor] / expected - 1.0) < 0.05
    assert abs(measured[3.0] / measured[1.0] - 3.0) < 0.2 and abs(measured[2.0] / measured[1.0] - 2.0) < 0.15


# ----------------------------------------------------------------------------- SZCH: pairs


def test_pairs_v1_definition():
    assert ex.pair_by_name(["9.png", "10.png", "2.png"], ["2.png", "9.png", "10.png"]) == ["10.png", "2.png", "9.png"]
    assert ex.pair_by_name([], []) == []
    with pytest.raises(ValueError):
        ex.pair_by_name(["1.png", "2.png"], ["1.png"])
    with pytest.raises(ValueError):
        ex.pair_by_name(["1.png"], ["1.png", "3.png"])
    with pytest.raises(ValueError):
        ex.pair_by_name(["1.png", "1.png"], ["1.png", "1.png"])


def test_pairs_v2_independent_matching_with_a_dictionary():
    rng = np.random.default_rng(6)
    for _ in range(20):
        names = [f"{v}.png" for v in rng.choice(1000, size=30, replace=False)]
        first, second = list(rng.permutation(names)), list(rng.permutation(names))
        partner = {name: name for name in second}
        expected = sorted(name for name in first if name in partner)
        assert ex.pair_by_name(first, second) == expected and len(expected) == 30
        with pytest.raises(ValueError):
            ex.pair_by_name(first[:-1], second)


# ----------------------------------------------------------------------------- the preparers on synthetic sources


def _run(module, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prog"] + [str(a) for a in argv])
    module.main()


def test_szch_preparer_on_synthetic_pairs(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    from data import prepare_szch

    rng = np.random.default_rng(7)
    raw, out = tmp_path / "raw", tmp_path / "out"
    images = {}
    for name in ("7.png", "12.png", "300.png"):
        yy, xx = np.indices((128, 128))
        anatomy = 60 + 80 * np.exp(-((yy - rng.uniform(30, 100)) ** 2 + (xx - rng.uniform(30, 100)) ** 2) / 900.0)
        bone = 25 * (np.sin(xx / rng.uniform(3, 6)) > 0.6)
        images[name] = (np.clip(anatomy + bone, 0, 255).astype(np.uint8), np.clip(anatomy, 0, 255).astype(np.uint8))
        for folder, array in zip(("CXR", "BS"), images[name]):
            (raw / folder).mkdir(parents=True, exist_ok=True)
            Image.fromarray(array, mode="L").save(raw / folder / name)
    _run(prepare_szch, ["--raw", raw, "--out", out, "--workers", 1], monkeypatch)
    frame = pd.read_parquet(out / "manifests" / "szch_des_test.parquet")
    assert len(frame) == 3 * 11 and frame["patient_id"].nunique() == 3 and set(frame["partition"]) == {"test"}
    assert sorted(frame["level"].unique()) == ["dose_0.003", "dose_0.01", "dose_0.03", "dose_0.1", "dose_0.3", "dose_1"]
    assert frame.groupby("level").size().drop("dose_1").eq(6).all() and (frame["level"] == "dose_1").sum() == 3
    for record in frame.to_dict("records"):
        for rel, sha in ((record["source_relpath"], record["source_sha256"]),
                         (record["target_relpath"], record["target_sha256"])):
            assert hashlib.sha256((out / "data" / rel).read_bytes()).hexdigest() == sha
    clean = frame[frame["level"] == "dose_1"].set_index("source_file")
    for name, (radiograph, soft) in images.items():
        assert np.array_equal(np.array(Image.open(out / "data" / clean.loc[name, "source_relpath"])), radiograph)
        assert np.array_equal(np.array(Image.open(out / "data" / clean.loc[name, "target_relpath"])), soft)
    assert clean.loc["7.png", "patient_id"] == "szch_0007"
    # harder levels are noisier, and the two realizations differ
    row = lambda level, replicate: frame[(frame["source_file"] == "7.png") & (frame["level"] == level)
                                         & (frame["replicate"] == replicate)].iloc[0]
    load = lambda r: np.array(Image.open(out / "data" / r["source_relpath"])).astype(float)
    error = [np.mean((load(row(level, 0)) - images["7.png"][0]) ** 2) for level in ("dose_0.3", "dose_0.03", "dose_0.003")]
    assert error[0] < error[1] < error[2]
    assert not np.array_equal(load(row("dose_0.03", 0)), load(row("dose_0.03", 1)))
    import json

    report = json.loads((out / "prepare_report.json").read_text())
    assert report["pairs"] == 3 and report["checks"]["pairs_whose_own_soft_image_is_the_most_similar"] == 3
    assert report["manifest"]["sha256"] == hashlib.sha256((out / "manifests" / "szch_des_test.parquet").read_bytes()).hexdigest()


def test_fastmri_preparer_on_synthetic_volumes(tmp_path, monkeypatch):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    h5py = pytest.importorskip("h5py")
    import json

    from data import prepare_fastmri_external as pf

    rng = np.random.default_rng(8)
    m4raw, raw, out = tmp_path / "m4raw", tmp_path / "fastmri", tmp_path / "out"
    (m4raw / "multicoil_train").mkdir(parents=True)
    (raw / "singlecoil_val").mkdir(parents=True)
    n, sigma_native, m4raw_scale = 32, 0.5, 40.0
    yy, xx = np.indices((n, n)) - n // 2
    measured = np.hypot(yy, xx) < 0.48 * n
    for subject in ("s1", "s2"):
        signal = _fft2c(rng.uniform(5, 30, (3, 4, n, n))) * measured
        for repetition in (1, 2):
            noise = sigma_native * (rng.standard_normal(signal.shape) + 1j * rng.standard_normal(signal.shape)) * measured
            with h5py.File(m4raw / "multicoil_train" / f"{subject}_T1{repetition:02d}.h5", "w") as handle:
                handle["kspace"] = (signal + noise).astype(np.complex64)
    expected_relative = sigma_native * np.sqrt(measured.mean()) / m4raw_scale
    report_path = tmp_path / "m4raw_report.json"
    report_path.write_text(json.dumps({"scale": m4raw_scale}))
    volumes = {}
    for name, acquisition in (("fileA", "CORPD_FBK"), ("fileB", "CORPDFS_FBK"), ("fileC", "CORPD_FBK")):
        image = rng.uniform(0.5, 1.0, (2, 40, 36)) * 1e-4
        image[:, :4, :] = 0.0
        kspace = _fft2c(image.astype(complex))
        volumes[name] = image
        with h5py.File(raw / "singlecoil_val" / f"{name}.h5", "w") as handle:
            handle["kspace"] = kspace.astype(np.complex64)
            handle["reconstruction_esc"] = ex.centre_crop(np.abs(image), (16, 16)).astype(np.float32)
            handle.attrs["acquisition"] = acquisition
            handle.attrs["patient_id"] = "same-patient" if name != "fileB" else "other"
    monkeypatch.setattr(pf, "CROP", (16, 16))
    _run(pf, ["--raw", raw, "--m4raw-raw", m4raw, "--m4raw-report", report_path, "--out", out, "--workers", 1], monkeypatch)
    report = json.loads((out / "prepare_report.json").read_text())
    assert report["volumes"] == 2 and report["slices"] == 4 and report["acquisitions_in_archive"] == {"CORPDFS_FBK": 1, "CORPD_FBK": 2}
    assert abs(report["m4raw_noise_reference"]["relative_noise_median"] / expected_relative - 1.0) < 0.05
    assert report["patient_attribute"] == {"volumes_with_the_attribute": 2, "distinct_values": 1}
    assert report["checks"]["largest_difference_from_provided_reconstruction_over_scale"] < 1e-4
    frame = pd.read_parquet(out / "manifests" / "fastmri_knee_external_test.parquet")
    assert len(frame) == 4 * 5 * 2 and set(frame["patient_id"]) == {"fileA", "fileC"}
    assert sorted(frame["level"].unique()) == ["noise_x1", "noise_x1.25", "noise_x1.5", "noise_x2", "noise_x3"]
    assert frame.groupby(["level", "replicate"]).size().eq(4).all()
    one = frame[(frame["sample_id"] == "fileA_s01")]
    scale = float(one["scale"].iloc[0])
    reference = ex.centre_crop(volumes["fileA"][1], (16, 16))
    assert abs(scale - np.percentile(ex.centre_crop(volumes["fileA"], (16, 16)), 99.5)) < 1e-6 * scale
    target = np.array(Image.open(out / "data" / one["target_relpath"].iloc[0]))
    assert np.array_equal(target, to_uint8(reference / scale))
    sigma = one.set_index(["level", "replicate"])["sigma_kspace"]
    assert abs(sigma[("noise_x3", 0)] / sigma[("noise_x1", 0)] - 3.0) < 1e-9
    assert abs(sigma[("noise_x1", 0)] / (report["m4raw_noise_reference"]["relative_noise_median"] * scale) - 1.0) < 1e-9
    for record in frame.to_dict("records"):
        assert hashlib.sha256((out / "data" / record["source_relpath"]).read_bytes()).hexdigest() == record["source_sha256"]
