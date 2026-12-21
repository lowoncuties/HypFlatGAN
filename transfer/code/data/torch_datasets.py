"""Thin PyTorch Dataset wrappers over the prepared manifests.

The data on disk are 8-bit PNG pairs. A wrapper returns float32 tensors in [0, 1] with shape (1, H, W).
Nothing here changes the data: degradation levels of the test sets are already files (one manifest row per
image, level and realization), so every model sees identical inputs.

One exception to "8-bit on disk": the reference images of the JSRT anchor (`jsrt_bone_anchor`) are the first
study's 16-bit PNG files, kept byte-identical so that their checksums stay those of the first study. They are
read with the first study's 8-bit rule, (v + 128) div 257 (`uint16_to_uint8`).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .prep_common import rng_for

LEVEL_FIELDS = ("degradation", "level", "level_value", "replicate")


def read_manifest(path: str | Path, partition: str | None = None, dataset: str | None = None) -> list[dict]:
    """Manifest rows as dictionaries, in the manifest's order (sorted by source_unit_id)."""
    import pandas as pd

    frame = pd.read_parquet(path)
    if dataset is not None:
        frame = frame[frame["dataset"] == dataset]
    if partition is not None:
        frame = frame[frame["partition"] == partition]
    if frame.empty:
        raise ValueError(f"no rows for dataset={dataset!r}, partition={partition!r} in {path}")
    return frame.to_dict("records")


def uint16_to_uint8(codes: np.ndarray) -> np.ndarray:
    """The first study's 8-bit view of 16-bit grey codes: (v + 128) div 257.

    65535 = 255 * 257, so this is v * 255 / 65535 rounded to the nearest integer (a tie cannot occur).
    """
    codes = np.asarray(codes)
    if codes.dtype != np.uint16:
        raise ValueError("16-bit unsigned codes are required")
    return ((codes.astype(np.uint32) + np.uint32(128)) // np.uint32(257)).astype(np.uint8)


def load_gray_uint8(path: Path, expected_sha256: str | None = None) -> np.ndarray:
    """One-channel image as 8-bit codes. The checksum is that of the file bytes, before any conversion.

    8-bit files are returned unchanged; 16-bit files are mapped by `uint16_to_uint8`.
    """
    payload = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"checksum mismatch for {path}")
    import io

    with Image.open(io.BytesIO(payload)) as image:
        array = np.array(image, copy=True)
    if array.ndim == 2 and array.dtype == np.uint16:
        return uint16_to_uint8(array)
    if array.dtype != np.uint8 or array.ndim != 2:
        raise ValueError(f"an 8-bit or 16-bit one-channel image is required: {path}")
    return array


class PairedImageDataset(Dataset):
    """(source, target) pairs of one partition; optional seeded random crop and flips for training.

    `crop_size=None` returns whole images (evaluation). With a crop size, the crop and the flips of item `index`
    in epoch `epoch` are a deterministic function of (seed, epoch, index); call `set_epoch` once per epoch.
    """

    def __init__(self, rows: list[dict], image_root: str | Path, *, crop_size: int | None = None,
                 flips: bool = False, seed: int = 0, verify_checksums: bool = False) -> None:
        if not rows:
            raise ValueError("no rows")
        self.rows = rows
        self.root = Path(image_root)
        self.crop_size = crop_size
        self.flips = flips
        self.seed = seed
        self.verify = verify_checksums
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def _pair(self, row: dict) -> tuple[np.ndarray, np.ndarray]:
        source = load_gray_uint8(self.root / row["source_relpath"], row["source_sha256"] if self.verify else None)
        target = load_gray_uint8(self.root / row["target_relpath"], row["target_sha256"] if self.verify else None)
        if source.shape != target.shape:
            raise ValueError(f"source and target differ in shape: {row['source_unit_id']}")
        return source, target

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        source, target = self._pair(row)
        if self.crop_size is not None:
            rng = rng_for("wch-train-crop-v1", self.seed, self.epoch, index)
            height, width = source.shape
            size = self.crop_size
            if height < size or width < size:
                raise ValueError("image smaller than the crop")
            top = int(rng.integers(height - size + 1))
            left = int(rng.integers(width - size + 1))
            source, target = source[top:top + size, left:left + size], target[top:top + size, left:left + size]
            if self.flips:
                if rng.integers(2):
                    source, target = source[:, ::-1], target[:, ::-1]
                if rng.integers(2):
                    source, target = source[::-1, :], target[::-1, :]
        to_tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(torch.float32).div_(255.0).unsqueeze(0)
        item = {"source": to_tensor(source), "target": to_tensor(target), "index": index,
                "source_unit_id": row["source_unit_id"], "patient_id": str(row.get("patient_id"))}
        for field in LEVEL_FIELDS:
            if field in row and row[field] is not None:
                item[field] = row[field]
        return item


def training_dataset(manifest: str | Path, image_root: str | Path, *, crop_size: int = 256, flips: bool = True,
                  seed: int = 0) -> PairedImageDataset:
    return PairedImageDataset(read_manifest(manifest, "train"), image_root, crop_size=crop_size, flips=flips,
                              seed=seed)


def degraded_test_dataset(manifest: str | Path, image_root: str | Path, *, verify_checksums: bool = True) -> PairedImageDataset:
    """All rows of a degraded test manifest: one item per image, level and realization."""
    return PairedImageDataset(read_manifest(manifest, "test"), image_root, verify_checksums=verify_checksums)
