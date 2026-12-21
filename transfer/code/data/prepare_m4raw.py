"""Prepare M4Raw (0.3 T brain, repeated acquisitions): one repetition -> average of the repetitions.

Input: root-sum-of-squares image of one repetition. Target: mean of the root-sum-of-squares images of all
repetitions of that contrast. One fixed intensity scale (a percentile of the training targets of split A).
Split A is the official one (train, validation and test archives); split B reorders the subjects.
Test ladder: the mean of two repetitions (less noise than trained on), one repetition (as trained), and one
repetition with added k-space noise at multiples of the native level, estimated per coil from repetitions.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from . import degradations as dg
from .prep_common import order_by_hash, rng_for, save_png, to_uint8, write_manifest, write_report

DATASET = "m4raw_denoise"
NAMESPACE = "wch-m4raw-split-v1"
SPLIT_SEED = 20261124
B_TEST, B_VALIDATION = 25, 30
NOISE_FACTORS = (1.25, 1.5, 2.0, 3.0)
REPLICATES = 2
SCALE_PERCENTILE = 99.5
NAME = re.compile(r"^(?P<subject>[^_]+)_(?P<contrast>T1|T2|FLAIR)(?P<rep>\d\d)\.h5$")


def _groups(raw: Path) -> dict:
    groups: dict = defaultdict(dict)
    for official, folder in (("train", "multicoil_train"), ("validation", "multicoil_val"), ("test", "multicoil_test")):
        for path in sorted((raw / folder).glob("*.h5")):
            match = NAME.match(path.name)
            if match:
                groups[(match["subject"], match["contrast"], official)][int(match["rep"])] = path
    return groups


def _load(paths: dict) -> tuple[np.ndarray, np.ndarray]:
    """k-space of each repetition (rep, slice, coil, y, x) and their root-sum-of-squares images."""
    kspace = np.stack([h5py.File(paths[r], "r")["kspace"][:] for r in sorted(paths)]).astype(np.complex128)
    images = dg.root_sum_of_squares(dg.ifft2c(kspace), coil_axis=2)
    return kspace, images


def _target_sample(args) -> np.ndarray:
    _, paths = args
    _, images = _load(paths)
    return images.mean(axis=0).ravel()[::16].astype(np.float32)


def _work(args) -> list[dict]:
    (subject, contrast, official), paths, out, scale, is_test = args
    kspace, images = _load(paths)
    reps = sorted(paths)
    target = images.mean(axis=0)
    rows = []
    sigma = None
    if is_test:
        sampled = np.abs(kspace[0]).sum(axis=(0, 1)) > 0            # measured k-space positions
        sigma = [dg.sigma_from_repetitions(kspace[0][:, c][:, sampled], kspace[1][:, c][:, sampled])
                 for c in range(kspace.shape[2])]
    for s in range(target.shape[0]):
        stem = f"{subject}_{contrast}_s{s:02d}"
        target_rel = f"target/{stem}.png"
        target_sha = save_png(out / "data" / target_rel, to_uint8(target[s] / scale))
        base = {"dataset": DATASET, "sample_id": stem, "patient_id": subject, "contrast": contrast,
                "official_partition": official, "repetitions": len(reps), "target_relpath": target_rel,
                "target_sha256": target_sha, "width": int(target.shape[2]), "height": int(target.shape[1]),
                "channels": 1}
        for i, rep in enumerate(reps):
            rel = f"single/{stem}_rep{rep:02d}.png"
            sha = save_png(out / "data" / rel, to_uint8(images[i, s] / scale))
            rows.append({**base, "source_unit_id": f"{stem}_rep{rep:02d}", "source_relpath": rel,
                         "source_sha256": sha, "degradation": "none", "level": "noise_x1", "level_value": 1.0,
                         "replicate": 0, "role": "single", "repetition": rep})
        if not is_test:
            continue
        if len(reps) >= 3:      # with two repetitions their mean is the target itself
            rel = f"degraded/{stem}_avg2.png"
            sha = save_png(out / "data" / rel, to_uint8(images[:2, s].mean(axis=0) / scale))
            rows.append({**base, "source_unit_id": f"{stem}__avg2", "source_relpath": rel, "source_sha256": sha,
                         "degradation": "real_noise_two_repetitions", "level": "noise_x0.71",
                         "level_value": float(1 / np.sqrt(2)), "replicate": 0, "role": "ladder",
                         "repetition": -1})
        for factor in NOISE_FACTORS:
            for replicate in range(REPLICATES):
                rng = rng_for("wch-m4raw-noise-v1", stem, factor, replicate)
                noisy = kspace[0, s].copy()
                for c in range(noisy.shape[0]):
                    extra = dg.added_sigma_for_noise_factor(sigma[c], factor)
                    noisy[c] = np.where(sampled, dg.add_complex_noise(noisy[c], extra, rng), noisy[c])
                image = dg.root_sum_of_squares(dg.ifft2c(noisy), coil_axis=0)
                rel = f"degraded/{stem}_x{factor:g}_r{replicate}.png"
                sha = save_png(out / "data" / rel, to_uint8(image / scale))
                rows.append({**base, "source_unit_id": f"{stem}__x{factor:g}_r{replicate}", "source_relpath": rel,
                             "source_sha256": sha, "degradation": "kspace_noise", "level": f"noise_x{factor:g}",
                             "level_value": float(factor), "replicate": replicate, "role": "ladder",
                             "repetition": reps[0], "sigma_native_mean": float(np.mean(sigma))})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    groups = _groups(args.raw)
    official = {subject: part for (subject, _, part) in groups}
    pool_b = order_by_hash([s for s, p in official.items() if p != "test"], NAMESPACE, SPLIT_SEED)
    split_b = {s: "train" for s in official}
    split_b.update({s: "test" for s in pool_b[:B_TEST]})
    split_b.update({s: "validation" for s in pool_b[B_TEST:B_TEST + B_VALIDATION]})
    splits = {"A": official, "B": split_b}
    items = sorted(groups.items())
    with ProcessPoolExecutor(args.workers) as pool:
        train_a = [it for it in items if it[0][2] == "train"][::8]
        sample = np.concatenate(list(pool.map(_target_sample, train_a)))
        scale = float(np.percentile(sample, SCALE_PERCENTILE))
        jobs = [(key, paths, args.out, scale, any(splits[n][key[0]] == "test" for n in splits))
                for key, paths in items]
        rows = [r for chunk in pool.map(_work, jobs) for r in chunk]
    report = {"dataset": DATASET, "subjects": len(official), "volumes": len(items), "scale": scale,
              "scale_rule": f"{SCALE_PERCENTILE}th percentile of every 16th target pixel of every 8th "
                            "subject-contrast in the official training archive",
              "target_rule": "mean over repetitions of root-sum-of-squares magnitude images",
              "split_A": "official archives", "split_B": {"namespace": NAMESPACE, "seed": SPLIT_SEED,
                                                           "n_test": B_TEST, "n_validation": B_VALIDATION},
              "noise_factors": NOISE_FACTORS, "replicates": REPLICATES, "manifests": {}}
    for name, assignment in splits.items():
        train = [dict(r, partition=assignment[r["patient_id"]]) for r in rows
                 if r["role"] == "single" and assignment[r["patient_id"]] != "test"]
        report["manifests"][f"train_{name}"] = write_manifest(
            train, args.out / "manifests" / f"{DATASET}_split{name}_train.parquet")
        test = [dict(r, partition="test") for r in rows if assignment[r["patient_id"]] == "test"
                and (r["role"] == "ladder" or (r["role"] == "single" and r["repetition"] == 1))]
        report["manifests"][f"test_{name}"] = write_manifest(
            test, args.out / "manifests" / f"{DATASET}_split{name}_test.parquet")
    write_report(args.out / "prepare_report.json", report)
    print(report["manifests"], "scale", scale)


if __name__ == "__main__":
    main()
