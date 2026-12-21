"""A small synthetic prepared dataset in the format of ``code/data/README.md`` (tests and local checks only).

``write_dataset(root, name, ...)`` writes 8-bit PNG pairs and the two manifests of split A.  The target is a
smooth random image; the trained-level input adds noise of ``sigma`` grey levels; the test manifest holds, per
test image, the trained level, the easier levels and two realizations of every harder level, with the level
names the analysis script expects for the modality.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

LEVELS = {
    "CT": {"trained": ("alpha_1", 1.0), "harder": (("alpha_1.5", 1.5), ("alpha_2", 2.0), ("alpha_3", 3.0)), "easier": (("alpha_0.5", 0.5), ("alpha_0", 0.0))},
    "MRI": {"trained": ("noise_x1", 1.0), "harder": (("noise_x1.25", 1.25), ("noise_x1.5", 1.5), ("noise_x2", 2.0), ("noise_x3", 3.0)), "easier": (("noise_x0.71", 0.71),)},
    "XR": {"trained": ("dose_1", 1.0), "harder": (("dose_0.3", 1.8), ("dose_0.1", 3.2), ("dose_0.03", 5.8), ("dose_0.01", 10.0), ("dose_0.003", 18.0)), "easier": ()},
}


def _png(array: np.ndarray, path: Path, sixteen_bit: bool = False) -> str:
    buffer = io.BytesIO()
    if sixteen_bit:
        Image.fromarray((array.astype(np.uint16) * 257)).save(buffer, format="PNG")
    else:
        Image.fromarray(array, mode="L").save(buffer, format="PNG")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def _smooth(rng: np.random.Generator, size: int) -> np.ndarray:
    coarse = rng.uniform(40.0, 215.0, size=(size // 8 + 1, size // 8 + 1))
    image = np.kron(coarse, np.ones((8, 8)))[:size, :size]
    return image + 6.0 * np.sin(np.arange(size)[:, None] / 3.0) * np.cos(np.arange(size)[None, :] / 5.0)


def write_dataset(root: Path, name: str, *, modality: str = "CT", size: int = 64, train: int = 6, validation: int = 3, test_units: int = 3,
                  images_per_unit: int = 2, sigma: float = 6.0, seed: int = 0, dataset_column: str | None = None,
                  sixteen_bit_targets: bool = False) -> dict[str, Path]:
    """Write the dataset under ``root/<name>``; returns the paths of its image root and manifests."""

    rng = np.random.default_rng(seed)
    base, levels = Path(root) / name, LEVELS[modality]
    dataset = dataset_column or name
    rows: dict[str, list[dict]] = {"train": [], "test": []}

    def pair(sample: str, unit: str, partition: str, level: str, factor: float, replicate: int, target: np.ndarray, target_rel: str, target_hash: str):
        noise = rng.normal(0.0, sigma, target.shape)
        source = np.clip(np.rint(target + factor * noise), 0, 255).astype(np.uint8)
        suffix = "" if (level == levels["trained"][0] and partition != "test") else f"__{level}_r{replicate}"
        source_rel = f"input/{sample}{suffix}.png"
        return {"dataset": dataset, "sample_id": sample, "source_unit_id": sample + suffix, "patient_id": unit, "source_relpath": source_rel,
                "target_relpath": target_rel, "source_sha256": _png(source, base / "data" / source_rel), "target_sha256": target_hash,
                "width": size, "height": size, "channels": 1, "partition": partition, "degradation": "synthetic", "level": level,
                "level_value": float(factor), "replicate": replicate}

    for partition, count in (("train", train), ("validation", validation)):
        for index in range(count):
            sample = f"{partition}_{index:03d}"
            target = np.clip(np.rint(_smooth(rng, size)), 0, 255).astype(np.uint8)
            target_rel = f"target/{sample}.png"
            digest = _png(target, base / "data" / target_rel)
            rows["train"].append(pair(sample, f"p_{partition}_{index:03d}", partition, levels["trained"][0], 1.0, 0, target, target_rel, digest))
    for unit in range(test_units):
        for image in range(images_per_unit):
            sample = f"test_{unit:02d}_i{image}"
            target = np.clip(np.rint(_smooth(rng, size)), 0, 255).astype(np.uint8)
            target_rel = f"target/{sample}.png"
            digest = _png(target, base / "data" / target_rel, sixteen_bit=sixteen_bit_targets)
            plan = [(levels["trained"], 1)] + [(level, 2) for level in levels["harder"]] + [(level, 1) for level in levels["easier"]]
            for (level, factor), replicates in plan:
                for replicate in range(replicates):
                    rows["test"].append(pair(sample, f"unit{unit:02d}", "test", level, factor, replicate, target, target_rel, digest))
    paths = {"root": base / "data"}
    for key, suffix in (("train", "train"), ("test", "test")):
        frame = pd.DataFrame(rows[key]).sort_values("source_unit_id").reset_index(drop=True)
        path = base / "manifests" / f"{name}_splitA_{suffix}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        paths[key] = path
    return paths
