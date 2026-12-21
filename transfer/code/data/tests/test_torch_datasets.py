"""The wrappers return the files unchanged, as float32 in [0, 1], and their crops are deterministic."""

import hashlib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from PIL import Image

from data.torch_datasets import PairedImageDataset


def _write(path, array):
    Image.fromarray(array, mode="L").save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(tmp_path, n=3, size=40):
    rng = np.random.default_rng(0)
    rows, arrays = [], []
    for i in range(n):
        source = rng.integers(0, 256, (size, size), dtype=np.uint8)
        target = rng.integers(0, 256, (size, size), dtype=np.uint8)
        rows.append({"source_unit_id": f"u{i}", "patient_id": f"p{i}", "source_relpath": f"s{i}.png",
                     "target_relpath": f"t{i}.png", "source_sha256": _write(tmp_path / f"s{i}.png", source),
                     "target_sha256": _write(tmp_path / f"t{i}.png", target), "degradation": "quantum_noise",
                     "level": "dose_0.1", "level_value": 0.1, "replicate": 1})
        arrays.append((source, target))
    return rows, arrays


def test_whole_images_are_returned_exactly(tmp_path):
    rows, arrays = _rows(tmp_path)
    dataset = PairedImageDataset(rows, tmp_path, verify_checksums=True)
    assert len(dataset) == 3
    for i, (source, target) in enumerate(arrays):
        item = dataset[i]
        assert item["source"].dtype == torch.float32 and item["source"].shape == (1, 40, 40)
        assert torch.equal((item["source"] * 255).round().to(torch.uint8)[0], torch.from_numpy(source))
        assert torch.equal((item["target"] * 255).round().to(torch.uint8)[0], torch.from_numpy(target))
        assert item["level"] == "dose_0.1" and item["replicate"] == 1 and item["patient_id"] == f"p{i}"
        assert 0.0 <= float(item["source"].min()) and float(item["source"].max()) <= 1.0


def test_crops_are_aligned_deterministic_and_change_with_the_epoch(tmp_path):
    rows, arrays = _rows(tmp_path)
    dataset = PairedImageDataset(rows, tmp_path, crop_size=16, flips=True, seed=7)
    first, again = dataset[1], dataset[1]
    assert first["source"].shape == (1, 16, 16)
    assert torch.equal(first["source"], again["source"]) and torch.equal(first["target"], again["target"])
    # the same window and flips are applied to source and target: undo them by matching against the full images
    source, target = arrays[1]
    crop = (first["source"] * 255).round().to(torch.uint8)[0].numpy()
    crop_t = (first["target"] * 255).round().to(torch.uint8)[0].numpy()
    found = False
    for fy in (False, True):
        for fx in (False, True):
            a = crop[::-1] if fy else crop
            a = a[:, ::-1] if fx else a
            b = crop_t[::-1] if fy else crop_t
            b = b[:, ::-1] if fx else b
            for top in range(25):
                for left in range(25):
                    if np.array_equal(source[top:top + 16, left:left + 16], a):
                        assert np.array_equal(target[top:top + 16, left:left + 16], b)
                        found = True
    assert found
    dataset.set_epoch(1)
    assert not torch.equal(dataset[1]["source"], first["source"])


def test_checksum_mismatch_is_detected(tmp_path):
    rows, _ = _rows(tmp_path)
    rows[0]["source_sha256"] = "0" * 64
    dataset = PairedImageDataset(rows, tmp_path, verify_checksums=True)
    with pytest.raises(ValueError):
        dataset[0]


# ----------------------------------------------------------------------------- 16-bit reference images (JSRT)


def _write16(path, array):
    Image.fromarray(array).save(path, format="PNG")            # uint16 array -> 16-bit grey PNG
    with Image.open(path) as image:
        assert np.array(image).dtype == np.uint16
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_uint16_rule_v1_is_exact_rounding_of_the_linear_map():
    """V1, first principles: (v + 128) div 257 is v * 255 / 65535 rounded to nearest, for every 16-bit code."""
    from fractions import Fraction

    from data.torch_datasets import uint16_to_uint8

    codes = np.arange(65536, dtype=np.uint16)
    out = uint16_to_uint8(codes)
    assert out.dtype == np.uint8 and out[0] == 0 and out[-1] == 255
    exact = [int(Fraction(int(v) * 255, 65535) + Fraction(1, 2)) for v in range(65536)]      # floor(x + 1/2)
    assert out.tolist() == exact
    assert all(Fraction(int(v) * 255, 65535).denominator != 2 for v in range(0, 65536, 97))  # no tie to break
    # every 8-bit code k has the 16-bit code 257 * k as its exact image, and the map is monotone
    assert np.array_equal(uint16_to_uint8((np.arange(256) * 257).astype(np.uint16)), np.arange(256))
    assert np.all(np.diff(out.astype(int)) >= 0)
    counts = np.bincount(out, minlength=256)
    assert counts[0] == 129 and counts[255] == 129 and np.all(counts[1:255] == 257)
    with pytest.raises(ValueError):
        uint16_to_uint8(np.zeros(3, dtype=np.uint8))


def test_uint16_rule_v2_float_route_through_a_16_bit_file(tmp_path):
    """V2, independent re-derivation: the float route rint(v / 257), on every code read back from a 16-bit PNG."""
    from data.torch_datasets import load_gray_uint8, uint16_to_uint8

    codes = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    assert np.array_equal(uint16_to_uint8(codes), np.rint(codes.astype(np.float64) / 257.0).astype(np.uint8))
    digest = _write16(tmp_path / "ramp16.png", codes)
    loaded = load_gray_uint8(tmp_path / "ramp16.png", digest)
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, np.rint(codes.astype(np.float64) / 257.0).astype(np.uint8))


def test_uint16_reader_equals_the_decoder_that_prepared_the_jsrt_anchor(tmp_path):
    """The reader and the decoder of `prepare_jsrt_anchor` (the first study's rule) agree on a 16-bit file."""
    prepare_jsrt_anchor = pytest.importorskip("data.prepare_jsrt_anchor", exc_type=ImportError)   # needs pandas
    from data.torch_datasets import load_gray_uint8

    codes = np.random.default_rng(5).integers(0, 65536, (64, 64), dtype=np.uint16)
    _write16(tmp_path / "x16.png", codes)
    assert np.array_equal(load_gray_uint8(tmp_path / "x16.png"), prepare_jsrt_anchor._decode_8bit(tmp_path / "x16.png"))


def test_dataset_reads_16_bit_references_and_still_checks_the_file_bytes(tmp_path):
    rng = np.random.default_rng(3)
    source = rng.integers(0, 256, (40, 40), dtype=np.uint8)
    target16 = rng.integers(0, 65536, (40, 40), dtype=np.uint16)
    row = {"source_unit_id": "u0", "patient_id": "p0", "source_relpath": "s.png", "target_relpath": "t.png",
           "source_sha256": _write(tmp_path / "s.png", source), "target_sha256": _write16(tmp_path / "t.png", target16),
           "degradation": "none", "level": "dose_1", "level_value": 1.0, "replicate": 0}
    item = PairedImageDataset([row], tmp_path, verify_checksums=True)[0]
    expected = ((target16.astype(np.int64) + 128) // 257).astype(np.float32) / 255.0
    assert item["target"].dtype == torch.float32 and item["target"].shape == (1, 40, 40)
    assert torch.equal(item["target"][0], torch.from_numpy(expected))
    assert torch.equal((item["source"] * 255).round().to(torch.uint8)[0], torch.from_numpy(source))
    assert 0.0 <= float(item["target"].min()) and float(item["target"].max()) <= 1.0
    crop = PairedImageDataset([row], tmp_path, crop_size=16, flips=True, seed=1)[0]
    assert crop["target"].shape == (1, 16, 16) and crop["source"].shape == (1, 16, 16)
    bad = dict(row, target_sha256="0" * 64)
    with pytest.raises(ValueError):
        PairedImageDataset([bad], tmp_path, verify_checksums=True)[0]
