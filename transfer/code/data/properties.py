"""Image properties of a prepared dataset, measured on its training partition before any training.

All values are in the 8-bit model view that the networks see.
- Intensity: mean, standard deviation, 1st/50th/99th percentile, occupied range (p99 - p1) of the targets.
- Spectrum: radially averaged power spectrum of the mean-removed target; log-log slope between 1/32 and 1/4
  cycles per pixel; share of power in the bands [1/16, 1/8), [1/8, 1/4) and [1/4, 1/2].
- Input degradation: standard deviation of source - target, its band shares, and the overlap of its spectrum
  with the target spectrum (cosine similarity of the two radial power spectra above 1/32 cycles per pixel).
- Hierarchy: relative Gromov delta of 8 x 8 target patches under the Euclidean distance, following the estimator
  of Khrulkov et al. (CVPR 2020): delta from the Gromov products at a fixed base point, divided by half the
  diameter; mean and standard deviation over batches of patches.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .prep_common import order_by_hash, rng_for

BANDS = ((1 / 16, 1 / 8), (1 / 8, 1 / 4), (1 / 4, 1 / 2 + 1e-9))


def radial_power_spectrum(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radial frequencies (cycles per pixel) and mean power per integer radius, for a square crop."""
    x = np.asarray(image, dtype=np.float64)
    n = min(x.shape)
    x = x[:n, :n] - x[:n, :n].mean()
    power = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2 / x.size
    yy, xx = np.indices((n, n))
    radius = np.hypot(yy - n // 2, xx - n // 2).astype(int)
    total = np.bincount(radius.ravel(), weights=power.ravel())
    count = np.bincount(radius.ravel())
    keep = np.arange(1, n // 2)
    return keep / n, total[keep] / count[keep]


def band_shares(freq: np.ndarray, power: np.ndarray) -> list[float]:
    weight = power * freq                              # ring area grows with radius
    whole = weight.sum()
    return [float(weight[(freq >= lo) & (freq < hi)].sum() / whole) for lo, hi in BANDS]


def spectral_slope(freq: np.ndarray, power: np.ndarray) -> float:
    use = (freq >= 1 / 32) & (freq <= 1 / 4) & (power > 0)
    return float(np.polyfit(np.log(freq[use]), np.log(power[use]), 1)[0])


def gromov_delta_relative(points: np.ndarray) -> float:
    """Relative delta-hyperbolicity (2*delta/diameter) of a finite metric space given as points in R^d."""
    x = np.asarray(points, dtype=np.float64)
    squared = np.sum(x * x, axis=1)
    dist = np.sqrt(np.maximum(squared[:, None] + squared[None, :] - 2.0 * x @ x.T, 0.0))
    return gromov_delta_relative_from_distances(dist)


def gromov_delta_relative_from_distances(dist: np.ndarray) -> float:
    base = dist[0]
    products = 0.5 * (base[:, None] + base[None, :] - dist)       # Gromov products at the base point 0
    worst = 0.0
    for i in range(products.shape[0]):                             # (max, min) matrix product, one row at a time
        row = np.minimum(products[i][:, None], products).max(axis=0)
        worst = max(worst, float((row - products[i]).max()))
    return 2.0 * worst / float(dist.max())


def measure(prepared: Path, manifest: Path, n_images: int, seed: int) -> dict:
    import pandas as pd

    frame = pd.read_parquet(manifest)
    frame = frame[frame["partition"] == "train"]
    order = order_by_hash(frame["source_unit_id"].tolist(), "wch-properties-v1", seed)[:n_images]
    frame = frame.set_index("source_unit_id").loc[order]
    targets, residuals = [], []
    for _, row in frame.iterrows():
        target = np.array(Image.open(prepared / "data" / row["target_relpath"]), dtype=np.float64)
        source = np.array(Image.open(prepared / "data" / row["source_relpath"]), dtype=np.float64)
        targets.append(target)
        residuals.append(source - target)
    pixels = np.concatenate([t.ravel()[::7] for t in targets])
    out = {"dataset": str(frame["dataset"].iloc[0]), "images_measured": len(targets),
           "image_height": int(targets[0].shape[0]), "image_width": int(targets[0].shape[1]),
           "target_mean": float(pixels.mean()), "target_std": float(pixels.std())}
    p1, p50, p99 = np.percentile(pixels, [1, 50, 99])
    out.update(target_p1=float(p1), target_p50=float(p50), target_p99=float(p99), target_range_p1_p99=float(p99 - p1))
    spectra = [radial_power_spectrum(t) for t in targets]
    slopes = [spectral_slope(f, p) for f, p in spectra]
    shares = np.array([band_shares(f, p) for f, p in spectra]).mean(axis=0)
    out.update(target_spectral_slope=float(np.mean(slopes)), target_share_1_16_1_8=float(shares[0]),
               target_share_1_8_1_4=float(shares[1]), target_share_1_4_1_2=float(shares[2]))
    out["input_residual_std"] = float(np.sqrt(np.mean([np.mean(r * r) for r in residuals])))
    out["input_residual_over_range"] = out["input_residual_std"] / out["target_range_p1_p99"]
    if out["input_residual_std"] > 0:
        res_spectra = [radial_power_spectrum(r) for r in residuals]
        res_shares = np.array([band_shares(f, p) for f, p in res_spectra]).mean(axis=0)
        out.update(residual_share_1_16_1_8=float(res_shares[0]), residual_share_1_8_1_4=float(res_shares[1]),
                   residual_share_1_4_1_2=float(res_shares[2]))
        overlaps = []
        for (f, pt), (_, pr) in zip(spectra, res_spectra):
            use = f >= 1 / 32
            a, b = pt[use] * f[use], pr[use] * f[use]
            overlaps.append(float(a @ b / np.sqrt((a @ a) * (b @ b))))
        out["residual_target_spectral_overlap"] = float(np.mean(overlaps))
    deltas = []
    for batch in range(5):
        rng = rng_for("wch-properties-patches-v1", seed, batch)
        patches = []
        for _ in range(1000):
            t = targets[int(rng.integers(len(targets)))]
            y, x = int(rng.integers(t.shape[0] - 8)), int(rng.integers(t.shape[1] - 8))
            patches.append(t[y:y + 8, x:x + 8].ravel())
        deltas.append(gromov_delta_relative(np.array(patches)))
    out.update(delta_rel_patches_mean=float(np.mean(deltas)), delta_rel_patches_std=float(np.std(deltas)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--images", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = measure(args.prepared, args.manifest, args.images, args.seed)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
