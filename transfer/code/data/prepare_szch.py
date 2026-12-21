"""External radiograph test set from SZCH-X-Rays: 75 real dual-energy chest pairs (test only).

Input: the radiograph (folder CXR) under the radiograph noise ladder of the ct2xr set, with the same detector
constants. Reference: the dual-energy soft-tissue image (folder BS). The unit is the pair; whether a patient
appears in more than one pair is not known. The images are 8-bit, so nothing is rescaled.
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from . import degradations as dg
from .external import pair_by_name
from .prep_common import rng_for, save_png, write_manifest, write_report
from .prepare_ct2xr import DOSE_FRACTIONS, MAX_LINE_INTEGRAL, PHOTONS_FULL_DOSE, REPLICATES

DATASET = "szch_des"
SOURCE = {"repository": "https://huggingface.co/datasets/diaoquesang/SZCH-X-Rays",
          "revision": "f48b9a25b06fa4bbe654770e023338cf7cb3b2dd", "file": "SZCH-X-Rays_testset.zip",
          "file_sha256": "b6cabb8aa41c095ee57e37e2d8268117f915b818f841517f9f052132da63b7dc",
          "licence": "CC BY-NC 4.0 (dataset card)"}
RADIOGRAPH_FOLDER, SOFT_FOLDER = "CXR", "BS"
CHECK_RANGE = (32, 160)          # clean grey levels over which the noise of a file is compared with the model


def _read_8bit(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode != "L":
            raise ValueError(f"an 8-bit grey image is required: {path}")
        return np.array(image, dtype=np.uint8)


def _small(image: np.ndarray, size: int = 64) -> np.ndarray:
    """Block mean to size x size, mean removed and normalized (for the pairing check)."""
    h, w = image.shape
    block = image[:h - h % size, :w - w % size].astype(np.float64)
    block = block.reshape(size, block.shape[0] // size, size, block.shape[1] // size).mean(axis=(1, 3))
    block -= block.mean()
    return (block / np.linalg.norm(block)).ravel()


def _work(args) -> tuple[list[dict], dict]:
    name, raw, out = args
    unit = f"szch_{int(Path(name).stem):04d}"
    source = _read_8bit(raw / RADIOGRAPH_FOLDER / name)
    target = _read_8bit(raw / SOFT_FOLDER / name)
    if source.shape != target.shape:
        raise ValueError(f"radiograph and soft-tissue image differ in shape: {name}")
    target_rel = f"target/{unit}.png"
    base = {"dataset": DATASET, "sample_id": unit, "patient_id": unit, "source_file": name,
            "raw_source_sha256": hashlib.sha256((raw / RADIOGRAPH_FOLDER / name).read_bytes()).hexdigest(),
            "raw_target_sha256": hashlib.sha256((raw / SOFT_FOLDER / name).read_bytes()).hexdigest(),
            "target_relpath": target_rel, "target_sha256": save_png(out / "data" / target_rel, target),
            "width": int(source.shape[1]), "height": int(source.shape[0]), "channels": 1, "partition": "test"}
    rel = f"clean/{unit}.png"
    rows = [{**base, "source_unit_id": unit, "source_relpath": rel,
             "source_sha256": save_png(out / "data" / rel, source), "degradation": "none", "level": "dose_1",
             "level_value": 1.0, "replicate": 0}]
    inside = (source >= CHECK_RANGE[0]) & (source <= CHECK_RANGE[1])
    noise = {}
    for dose in DOSE_FRACTIONS:
        for replicate in range(REPLICATES):
            rng = rng_for("wch-szch-noise-v1", unit, dose, replicate)
            noisy = np.rint(dg.radiograph_quantum_noise(source, dose, rng, photons_full_dose=PHOTONS_FULL_DOSE,
                                                        max_line_integral=MAX_LINE_INTEGRAL)).astype(np.uint8)
            rel = f"degraded/{unit}_dose{dose:g}_r{replicate}.png"
            rows.append({**base, "source_unit_id": f"{unit}__dose{dose:g}_r{replicate}", "source_relpath": rel,
                         "source_sha256": save_png(out / "data" / rel, noisy), "degradation": "quantum_noise",
                         "level": f"dose_{dose:g}", "level_value": float(dose), "replicate": replicate})
            if replicate == 0 and inside.any():
                measured = float(np.mean((noisy[inside].astype(np.float64) - source[inside]) ** 2))
                model = float(np.mean(dg.radiograph_noise_variance(
                    source[inside], dose, photons_full_dose=PHOTONS_FULL_DOSE, max_line_integral=MAX_LINE_INTEGRAL)))
                noise[f"{dose:g}"] = (measured, model + 1.0 / 12.0)          # 1/12: rounding to integers
    facts = {"unit": unit, "radiograph": _small(source), "soft": _small(target), "noise": noise,
             "mean_radiograph_minus_soft": float(source.astype(np.float64).mean() - target.mean())}
    return rows, facts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path, help="folder holding CXR/ and BS/")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    names = pair_by_name(sorted(p.name for p in (args.raw / RADIOGRAPH_FOLDER).glob("*.png")),
                         sorted(p.name for p in (args.raw / SOFT_FOLDER).glob("*.png")))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(_work, [(name, args.raw, args.out) for name in names]))
    rows = [r for chunk, _ in results for r in chunk]
    facts = [f for _, f in results]
    # pairing check on the image content: the soft-tissue image of a pair must be the one most similar to its
    # radiograph among all soft-tissue images
    similarity = np.array([f["radiograph"] for f in facts]) @ np.array([f["soft"] for f in facts]).T
    own_is_best = int(np.sum(np.argmax(similarity, axis=1) == np.arange(len(facts))))
    noise = {dose: float(np.mean([f["noise"][dose][0] for f in facts if dose in f["noise"]])
                         / np.mean([f["noise"][dose][1] for f in facts if dose in f["noise"]]))
             for dose in (f"{d:g}" for d in DOSE_FRACTIONS)}
    sizes = sorted({(r["width"], r["height"]) for r in rows})
    report = {"dataset": DATASET, "source": SOURCE, "pairs": len(names), "image_sizes": sizes,
              "unit": "pair (one pair per patient is not verified)",
              "input": f"{RADIOGRAPH_FOLDER}/<name>.png under the radiograph noise ladder",
              "reference": f"{SOFT_FOLDER}/<name>.png (dual-energy soft-tissue image)",
              "dose_fractions": DOSE_FRACTIONS, "replicates": REPLICATES,
              "detector_model": {"photons_full_dose": PHOTONS_FULL_DOSE, "max_line_integral": MAX_LINE_INTEGRAL},
              "checks": {
                  "pairs_whose_own_soft_image_is_the_most_similar": own_is_best,
                  "own_pair_correlation_min_median": [float(np.min(np.diag(similarity))),
                                                      float(np.median(np.diag(similarity)))],
                  "best_other_correlation_max": float(np.max(similarity - 2.0 * np.eye(len(facts)))),
                  "noise_variance_measured_over_model": noise,
                  "noise_check_grey_range": list(CHECK_RANGE),
                  "mean_radiograph_minus_soft_min_median_max": [
                      float(np.min([f["mean_radiograph_minus_soft"] for f in facts])),
                      float(np.median([f["mean_radiograph_minus_soft"] for f in facts])),
                      float(np.max([f["mean_radiograph_minus_soft"] for f in facts]))]},
              "manifest": write_manifest(rows, args.out / "manifests" / f"{DATASET}_test.parquet")}
    report["checks"]["passed"] = bool(own_is_best == len(names) and all(0.9 < v < 1.1 for v in noise.values())
                                      and len(sizes) == 1)
    write_report(args.out / "prepare_report.json", report)
    print(report["manifest"], report["checks"])


if __name__ == "__main__":
    main()
