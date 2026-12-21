"""Training batches, built exactly as in the first study.

Every referenced image is decoded once, checked against its SHA-256, and kept in memory as 8-bit.  The batch
of an update is a pure function of the update index and two seeds:

* the images: ``PCG64(H("data-order", data_order_seed, step))`` draws ``batch_size`` indices with replacement
  from the images sorted by ``source_unit_id``;
* for each position: ``PCG64(H("augmentation", augmentation_seed, step, position, source_unit_id))`` draws,
  in this order, the crop row, the crop column, a horizontal flip, a vertical flip and a number of quarter
  turns.  With ``quarter_turns=False`` (pilot protocol: crops with flips) the number of quarter turns is
  drawn and not applied, so crops and flips are the same in both settings.

``H`` is the first 8 bytes of the SHA-256 of the fields joined by ``|`` after the prefix
``hypergan-real-loader-v1``.  Because a batch does not depend on earlier batches, a resumed run continues
with the batches an uninterrupted run would have used.
"""

from __future__ import annotations

import hashlib
import io
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .seeding import stable_digest

REQUIRED_COLUMNS = ("dataset", "source_unit_id", "source_relpath", "target_relpath", "partition", "source_sha256", "target_sha256")


def _rng(*parts: object) -> np.random.Generator:
    seed = int.from_bytes(stable_digest("hypergan-real-loader-v1", *parts)[:8], "big")
    return np.random.Generator(np.random.PCG64(seed))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_verified(path: Path, expected_sha256: str) -> np.ndarray:
    """One-channel 8-bit image ``(H, W, 1)``; 16-bit files map linearly, ``(v + 128) // 257``."""

    payload = path.read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"image checksum mismatch for {path}: expected {expected_sha256}, found {actual}")
    with Image.open(io.BytesIO(payload)) as image:
        raw = np.array(image, copy=True)
        if raw.dtype == np.uint16:
            array = ((raw.astype(np.uint32) + np.uint32(128)) // np.uint32(257)).astype(np.uint8)
        else:
            array = np.array(image.convert("L"), dtype=np.uint8, copy=True)
    if array.ndim != 2:
        raise ValueError(f"decoded image is not one-channel: {path}: {array.shape}")
    return array[..., None]


def unit_interval_nchw(images_uint8: np.ndarray) -> np.ndarray:
    """uint8 ``(N, H, W, C)`` to float32 ``(N, C, H, W)`` in ``[0, 1]``, by IEEE float32 division."""

    return np.ascontiguousarray(np.moveaxis(images_uint8.astype(np.float32) / np.float32(255.0), -1, 1))


@dataclass(frozen=True)
class Batch:
    step: int
    source: np.ndarray  # uint8, (N, H, W, 1)
    target: np.ndarray
    source_unit_ids: tuple[str, ...]
    crop_yx: tuple[tuple[int, int], ...]
    transforms: tuple[tuple[bool, bool, int], ...]


class PairedImages:
    """The image pairs of one partition of a manifest, decoded once."""

    def __init__(self, *, root: str | Path, manifest: str | Path, dataset: str, partition: str, decode_workers: int = 8) -> None:
        self.root = Path(root).resolve()
        self.manifest_path = Path(manifest).resolve()
        frame = pd.read_parquet(self.manifest_path)
        missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"manifest lacks columns: {missing}")
        frame = frame[(frame["dataset"] == dataset) & (frame["partition"] == partition)]
        if frame.empty:
            raise ValueError(f"manifest has no {dataset}/{partition} records")
        if frame["source_unit_id"].duplicated().any():
            raise ValueError("manifest repeats a source unit")
        self.frame = frame.sort_values("source_unit_id").reset_index(drop=True)
        self.source_ids = tuple(str(value) for value in self.frame["source_unit_id"])
        source_paths = [self.root / value for value in self.frame["source_relpath"]]
        target_paths = [self.root / value for value in self.frame["target_relpath"]]
        expected: dict[Path, str] = {}
        for path, digest in zip(source_paths + target_paths, list(self.frame["source_sha256"]) + list(self.frame["target_sha256"]), strict=True):
            if expected.setdefault(path, str(digest)) != str(digest):
                raise ValueError(f"manifest assigns conflicting hashes to {path}")
        paths = list(expected)
        absent = [str(path) for path in paths if not path.is_file()]
        if absent:
            raise FileNotFoundError(f"manifest references missing files: {absent[:3]}")
        with ThreadPoolExecutor(max_workers=decode_workers) as executor:
            arrays = list(executor.map(lambda path: decode_verified(path, expected[path]), paths))
        cache = dict(zip(paths, arrays, strict=True))
        self.sources = tuple(cache[path] for path in source_paths)
        self.targets = tuple(cache[path] for path in target_paths)
        for source_id, source, target in zip(self.source_ids, self.sources, self.targets, strict=True):
            if source.shape != target.shape:
                raise ValueError(f"paired images differ in shape for {source_id}")
        self.verified_file_count = len(paths)

    @property
    def count(self) -> int:
        return len(self.source_ids)

    def build_batch(self, *, step: int, batch_size: int, crop_size: int, data_order_seed: int, augmentation_seed: int,
                    quarter_turns: bool = True) -> Batch:
        indices = _rng("data-order", data_order_seed, step).integers(0, self.count, size=batch_size)
        source_batch = np.empty((batch_size, crop_size, crop_size, 1), dtype=np.uint8)
        target_batch = np.empty_like(source_batch)
        ids, crop_yx, transforms = [], [], []
        for position, raw_index in enumerate(indices):
            index = int(raw_index)
            source, target = self.sources[index], self.targets[index]
            height, width = source.shape[:2]
            if height < crop_size or width < crop_size:
                raise ValueError(f"source {self.source_ids[index]} is smaller than the crop size")
            rng = _rng("augmentation", augmentation_seed, step, position, self.source_ids[index])
            y = int(rng.integers(0, height - crop_size + 1))
            x = int(rng.integers(0, width - crop_size + 1))
            horizontal = bool(rng.integers(0, 2))
            vertical = bool(rng.integers(0, 2))
            drawn_turns = int(rng.integers(0, 4))
            turns = drawn_turns if quarter_turns else 0
            source_crop = source[y : y + crop_size, x : x + crop_size]
            target_crop = target[y : y + crop_size, x : x + crop_size]
            if horizontal:
                source_crop, target_crop = source_crop[:, ::-1], target_crop[:, ::-1]
            if vertical:
                source_crop, target_crop = source_crop[::-1], target_crop[::-1]
            if turns:
                source_crop, target_crop = np.rot90(source_crop, turns), np.rot90(target_crop, turns)
            source_batch[position], target_batch[position] = source_crop, target_crop
            ids.append(self.source_ids[index])
            crop_yx.append((y, x))
            transforms.append((horizontal, vertical, turns))
        return Batch(step, source_batch, target_batch, tuple(ids), tuple(crop_yx), tuple(transforms))


class BatchStream:
    """Builds the batches of ``start_step .. start_step + steps - 1`` in a background thread, in order."""

    def __init__(self, images: PairedImages, *, start_step: int, steps: int, batch_size: int, crop_size: int,
                 data_order_seed: int, augmentation_seed: int, prefetch: int = 32, quarter_turns: bool = True) -> None:
        self._queue: queue.Queue = queue.Queue(maxsize=prefetch)
        self._arguments = dict(batch_size=batch_size, crop_size=crop_size, data_order_seed=data_order_seed, augmentation_seed=augmentation_seed,
                               quarter_turns=quarter_turns)
        self._images, self._range = images, range(start_step, start_step + steps)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._produce, daemon=True)
        self._thread.start()

    def _put(self, item: object) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _produce(self) -> None:
        try:
            for step in self._range:
                if not self._put(self._images.build_batch(step=step, **self._arguments)):
                    return
        except BaseException as error:  # handed to the consumer
            self._put(error)
        finally:
            self._put(None)

    def __iter__(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self) -> None:
        self._stop.set()
