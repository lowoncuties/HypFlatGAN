"""Shared helpers for the pilot data preparation: fixed 8-bit views, checksums, splits and manifests."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

MANIFEST_COLUMNS = [
    "dataset", "sample_id", "source_unit_id", "patient_id", "source_relpath", "target_relpath",
    "source_sha256", "target_sha256", "width", "height", "channels", "partition",
    "degradation", "level", "level_value", "replicate",
]


def stable_int(*parts: object) -> int:
    material = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def rng_for(*parts: object) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(stable_int(*parts)))


def to_uint8(unit_interval: np.ndarray) -> np.ndarray:
    """Fixed model view: clip to [0, 1], scale to 0..255 and round half to even."""
    return np.rint(np.clip(unit_interval, 0.0, 1.0) * 255.0).astype(np.uint8)


def window_to_unit(values: np.ndarray, low: float, high: float) -> np.ndarray:
    return (np.asarray(values, dtype=np.float64) - low) / (high - low)


def save_png(path: Path, image_uint8: np.ndarray) -> str:
    """Write an 8-bit grey PNG and return the SHA-256 of the file bytes."""
    if image_uint8.dtype != np.uint8 or image_uint8.ndim != 2:
        raise ValueError("an 8-bit 2-D image is required")
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    Image.fromarray(image_uint8, mode="L").save(buffer, format="PNG", compress_level=3)
    payload = buffer.getvalue()
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def order_by_hash(identifiers: list[str], namespace: str, seed: int) -> list[str]:
    """Deterministic pseudo-random order of independent units."""
    return sorted(set(identifiers), key=lambda u: hashlib.sha256(f"{namespace}|{seed}|{u}".encode()).hexdigest())


def two_disjoint_splits(identifiers: list[str], namespace: str, seed: int, n_test: int, n_validation: int):
    """Two splits (A, B) from one hash order, with disjoint test sets and disjoint validation sets.

    Order o. A: test o[0:t], validation o[t:t+v]. B: test o[t+v:2t+v], validation o[2t+v:2t+2v].
    Everything else is training in the respective split.
    """
    order = order_by_hash(identifiers, namespace, seed)
    t, v = n_test, n_validation
    if 2 * (t + v) > len(order):
        raise ValueError("not enough independent units for two disjoint splits")
    blocks = {"A": (order[:t], order[t:t + v]), "B": (order[t + v:2 * t + v], order[2 * t + v:2 * (t + v)])}
    splits = {}
    for name, (test, validation) in blocks.items():
        held = set(test) | set(validation)
        splits[name] = {u: "test" if u in test else "validation" if u in validation else "train" for u in order}
        assert sum(1 for u in order if u not in held) == len(order) - t - v
    return splits


def write_manifest(rows: list[dict], path: Path) -> dict:
    import pandas as pd

    frame = pd.DataFrame(rows)
    for column in MANIFEST_COLUMNS:
        if column not in frame.columns:
            frame[column] = None
    extra = [c for c in frame.columns if c not in MANIFEST_COLUMNS]
    frame = frame[MANIFEST_COLUMNS + extra].sort_values("source_unit_id").reset_index(drop=True)
    if frame["source_unit_id"].duplicated().any():
        raise ValueError("a source unit is repeated")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "rows": int(len(frame)), "sha256": digest,
            "partitions": frame["partition"].value_counts().to_dict(),
            "patients": int(frame["patient_id"].nunique())}


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
