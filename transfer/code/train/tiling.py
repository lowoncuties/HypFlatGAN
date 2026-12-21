"""Whole-image inference by overlapping tiles, as in the first study.

The image is padded by reflection (64 pixels on the top and left; on the bottom and right up to the next
size the 128-pixel stride covers), cut into 256-pixel tiles with 128 pixels overlap, and the tile outputs are
blended with a separable sin^2 window whose weights are positive everywhere.  The result is cropped back and
clipped to ``[0, 1]``.  ``apply`` maps a float32 batch ``(N, 256, 256, C)`` to an array of the same shape;
the last batch of an image is filled up by repeating its last tile, so every call has the same batch size.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TilingSpec:
    tile_size: int = 256
    overlap: int = 128
    batch_size: int = 8

    def validate(self) -> None:
        if self.overlap <= 0 or self.overlap >= self.tile_size or self.overlap % 2:
            raise ValueError("the overlap must be even, positive and smaller than the tile size")
        if self.batch_size <= 0:
            raise ValueError("the tile batch size must be positive")


def axis_padding(length: int, tile_size: int, stride: int, border: int) -> tuple[int, int]:
    tiled = max(tile_size, length + 2 * border)
    remainder = (tiled - tile_size) % stride
    if remainder:
        tiled += stride - remainder
    return border, tiled - length - border


def tile_window(tile_size: int) -> np.ndarray:
    position = np.arange(tile_size, dtype=np.float32) + np.float32(0.5)
    one_dimensional = np.sin(np.pi * position / np.float32(tile_size)) ** 2
    return (one_dimensional[:, None] * one_dimensional[None, :])[..., None]


def tiled_inference(image: np.ndarray, apply: Callable[[np.ndarray], np.ndarray], spec: TilingSpec = TilingSpec()) -> tuple[np.ndarray, dict[str, int]]:
    if image.ndim != 3 or image.dtype != np.float32:
        raise ValueError("tiled inference expects one HWC float32 image")
    height, width, channels = image.shape
    stride = spec.tile_size - spec.overlap
    border = spec.overlap // 2
    top, bottom = axis_padding(height, spec.tile_size, stride, border)
    left, right = axis_padding(width, spec.tile_size, stride, border)
    padded = np.pad(image, ((top, bottom), (left, right), (0, 0)), mode="reflect")
    starts = tuple(
        (y, x)
        for y in range(0, padded.shape[0] - spec.tile_size + 1, stride)
        for x in range(0, padded.shape[1] - spec.tile_size + 1, stride)
    )
    window = tile_window(spec.tile_size)
    numerator = np.zeros(padded.shape, dtype=np.float32)
    denominator = np.zeros(padded.shape[:2] + (1,), dtype=np.float32)
    for offset in range(0, len(starts), spec.batch_size):
        current = starts[offset : offset + spec.batch_size]
        valid = len(current)
        batch = np.empty((spec.batch_size, spec.tile_size, spec.tile_size, channels), dtype=np.float32)
        for index, (y, x) in enumerate(current):
            batch[index] = padded[y : y + spec.tile_size, x : x + spec.tile_size]
        if valid < spec.batch_size:
            batch[valid:] = batch[valid - 1]
        prediction = np.asarray(apply(batch), dtype=np.float32)[:valid]
        if not np.all(np.isfinite(prediction)):
            raise FloatingPointError("the model produced a non-finite evaluation tile")
        for index, (y, x) in enumerate(current):
            numerator[y : y + spec.tile_size, x : x + spec.tile_size] += prediction[index] * window
            denominator[y : y + spec.tile_size, x : x + spec.tile_size] += window
    if float(denominator.min()) <= 0.0:
        raise RuntimeError("the tiles did not cover the image")
    blended = numerator / denominator
    cropped = blended[top : top + height, left : left + width]
    return np.clip(cropped, 0.0, 1.0), {
        "height": height,
        "width": width,
        "channels": channels,
        "tile_count": len(starts),
        "padded_height": int(padded.shape[0]),
        "padded_width": int(padded.shape[1]),
    }
