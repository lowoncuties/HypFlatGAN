"""Decode an archived prediction after verifying its original file digest."""

from pathlib import Path

import numpy as np
from PIL import Image

from hypergan_exp.data.checksums import sha256_file


def load_prediction(path: Path, *, expected_sha256: str) -> np.ndarray:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"prediction hash mismatch: {path}")
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {"prediction"}:
                raise ValueError(f"invalid saved prediction archive: {path}")
            array = np.asarray(archive["prediction"], dtype=np.float32)
    else:
        with Image.open(path) as image:
            raw = np.array(image, copy=True)
        if raw.ndim == 2:
            raw = raw[..., None]
        denominator = np.float32(65535.0 if raw.dtype == np.uint16 else 255.0)
        array = raw.astype(np.float32) / denominator
    if (
        array.ndim != 3
        or array.shape[-1] not in {1, 3}
        or not bool(np.all(np.isfinite(array)))
        or float(array.min()) < 0.0
        or float(array.max()) > 1.0
    ):
        raise ValueError(f"invalid saved prediction: {path}")
    return array
