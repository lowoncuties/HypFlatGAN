"""External MRI test set from the fastMRI knee single-coil validation archive (test only; paired with M4Raw).

Volumes of acquisition type CORPD_FBK. Reference: magnitude of the inverse Fourier transform of the fully sampled
k-space, central 320 x 320 crop, divided by the 99.5th percentile of the volume. Inputs: complex white noise added
to the k-space. Level x1 has the image-domain noise of a single M4Raw repetition relative to the M4Raw intensity
scale (median over the M4Raw training volumes, noise from `sigma_from_repetitions`); the harder levels are 1.25,
1.5, 2 and 3 times that standard deviation; two realizations of every level. The unit is the volume. The noise
of the measured data stays in and is not counted.

The fastMRI data and everything derived from them stay on the server; the report holds counts and hashes only.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import degradations as dg
from .external import image_noise_per_part, kspace_sigma_for_level, magnitude_image
from .prep_common import rng_for, save_png, to_uint8, write_manifest, write_report

DATASET = "fastmri_knee_external"
ACQUISITION = "CORPD_FBK"
CROP = (320, 320)
SCALE_PERCENTILE = 99.5
NOISE_FACTORS = (1.0, 1.25, 1.5, 2.0, 3.0)
REPLICATES = 2
M4RAW_NAME = re.compile(r"^(?P<subject>[^_]+)_(?P<contrast>T1|T2|FLAIR)(?P<rep>\d\d)\.h5$")
HIGH_SIGNAL = 0.3            # share of the scale above which the measured noise of the files is compared


def m4raw_training_volumes(raw: Path) -> dict:
    """(subject, contrast) -> {repetition: file} for the official training archive."""
    groups: dict = defaultdict(dict)
    for path in sorted((raw / "multicoil_train").glob("*.h5")):
        match = M4RAW_NAME.match(path.name)
        if match:
            groups[(match["subject"], match["contrast"])][int(match["rep"])] = path
    return groups


def _m4raw_noise(args) -> dict:
    """Noise per part of one repetition of one M4Raw volume, in image units (as in `prepare_m4raw`, per coil)."""
    (subject, contrast), paths = args
    import h5py

    first, second = (h5py.File(paths[r], "r")["kspace"][:].astype(np.complex128) for r in sorted(paths)[:2])
    sampled = np.abs(first).sum(axis=(0, 1)) > 0                     # measured k-space positions
    sigma = [dg.sigma_from_repetitions(first[:, c][:, sampled], second[:, c][:, sampled])
             for c in range(first.shape[1])]
    fraction = float(sampled.mean())
    return {"subject": subject, "contrast": contrast, "sigma_per_coil": sigma, "measured_fraction": fraction,
            "image_noise": image_noise_per_part(sigma, fraction)}


def _acquisition(path: Path) -> tuple[str, str]:
    import h5py

    with h5py.File(path, "r") as handle:
        text = lambda v: v.decode("utf-8") if isinstance(v, bytes) else str(v)
        return text(handle.attrs.get("acquisition")), text(handle.attrs.get("patient_id", ""))


def _work(args) -> tuple[list[dict], dict]:
    path, patient_attribute, relative_noise, out = args
    import h5py

    volume = path.stem
    with h5py.File(path, "r") as handle:
        kspace = handle["kspace"][:].astype(np.complex128)
        provided = handle["reconstruction_esc"][:].astype(np.float64) if "reconstruction_esc" in handle else None
    reference = magnitude_image(kspace, CROP)
    scale = float(np.percentile(reference, SCALE_PERCENTILE))
    facts = {"volume": volume, "slices": int(reference.shape[0]), "kspace_shape": list(kspace.shape[1:]),
             "scale": scale, "patient_attribute": patient_attribute}
    if provided is not None and provided.shape == reference.shape:
        facts["largest_difference_from_provided_reconstruction_over_scale"] = float(
            np.abs(reference - provided).max() / scale)
    rows = []
    ratios = []
    for s in range(reference.shape[0]):
        stem = f"{volume}_s{s:02d}"
        target_rel = f"reference/{stem}.png"
        base = {"dataset": DATASET, "sample_id": stem, "patient_id": volume, "slice_index": s,
                "acquisition": ACQUISITION, "source_patient_attribute": patient_attribute, "scale": scale,
                "target_relpath": target_rel,
                "target_sha256": save_png(out / "data" / target_rel, to_uint8(reference[s] / scale)),
                "width": CROP[1], "height": CROP[0], "channels": 1, "partition": "test"}
        for factor in NOISE_FACTORS:
            sigma = kspace_sigma_for_level(factor, relative_noise, scale)
            images = []
            for replicate in range(REPLICATES):
                rng = rng_for("wch-fastmri-noise-v1", volume, s, factor, replicate)
                image = magnitude_image(dg.add_complex_noise(kspace[s], sigma, rng), CROP)
                images.append(image)
                rel = f"degraded/{stem}_x{factor:g}_r{replicate}.png"
                rows.append({**base, "source_unit_id": f"{stem}__x{factor:g}_r{replicate}", "source_relpath": rel,
                             "source_sha256": save_png(out / "data" / rel, to_uint8(image / scale)),
                             "degradation": "kspace_noise", "level": f"noise_x{factor:g}",
                             "level_value": float(factor), "replicate": replicate, "sigma_kspace": sigma})
            if factor == 1.0:           # noise of the two realizations where the signal is high, against the target
                high = reference[s] > HIGH_SIGNAL * scale
                if high.sum() > 100:
                    ratios.append(float(np.std((images[0] - images[1])[high]) / np.sqrt(2.0) / sigma))
    facts["measured_noise_over_set_noise_x1"] = float(np.median(ratios)) if ratios else None
    return rows, facts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path, help="folder holding singlecoil_val/*.h5")
    parser.add_argument("--m4raw-raw", required=True, type=Path)
    parser.add_argument("--m4raw-report", required=True, type=Path, help="prepare_report.json of m4raw_denoise")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=14)
    args = parser.parse_args()
    m4raw_scale = float(json.loads(args.m4raw_report.read_text())["scale"])
    groups = m4raw_training_volumes(args.m4raw_raw)
    files = sorted((args.raw / "singlecoil_val").glob("*.h5"))
    with ProcessPoolExecutor(args.workers) as pool:
        noise = list(pool.map(_m4raw_noise, sorted(groups.items())))
        relative = np.array([n["image_noise"] / m4raw_scale for n in noise])
        relative_noise = float(np.median(relative))
        kinds = list(pool.map(_acquisition, files))
        kept = [(path, patient) for path, (acquisition, patient) in zip(files, kinds) if acquisition == ACQUISITION]
        results = list(pool.map(_work, [(path, patient, relative_noise, args.out) for path, patient in kept]))
    rows = [r for chunk, _ in results for r in chunk]
    facts = [f for _, f in results]
    spread = np.array([max(n["sigma_per_coil"]) / min(n["sigma_per_coil"]) for n in noise])
    parity = [f["largest_difference_from_provided_reconstruction_over_scale"] for f in facts
              if "largest_difference_from_provided_reconstruction_over_scale" in f]
    measured = [f["measured_noise_over_set_noise_x1"] for f in facts if f["measured_noise_over_set_noise_x1"]]
    patients = [f["patient_attribute"] for f in facts if f["patient_attribute"]]
    report = {
        "dataset": DATASET, "source": "fastMRI knee, single-coil validation archive (knee_singlecoil_val.tar.xz)",
        "acquisition": ACQUISITION, "files_in_archive": len(files),
        "acquisitions_in_archive": {k: int(sum(1 for a, _ in kinds if a == k)) for k in sorted({a for a, _ in kinds})},
        "volumes": len(facts), "slices": int(sum(f["slices"] for f in facts)), "crop": list(CROP),
        "scale_rule": f"{SCALE_PERCENTILE}th percentile of the reference magnitude of the volume (all slices, cropped)",
        "kspace_shapes": {str(k): int(sum(1 for f in facts if tuple(f["kspace_shape"]) == k))
                          for k in sorted({tuple(f["kspace_shape"]) for f in facts})},
        "noise_factors": NOISE_FACTORS, "replicates": REPLICATES,
        "unit": "volume",
        "patient_attribute": {"volumes_with_the_attribute": len(patients), "distinct_values": len(set(patients))},
        "m4raw_noise_reference": {
            "volumes": len(noise), "by_contrast": {c: int(sum(1 for n in noise if n["contrast"] == c))
                                                   for c in sorted({n["contrast"] for n in noise})},
            "m4raw_scale": m4raw_scale,
            "definition": "sqrt(measured_fraction * mean over coils of sigma_c^2) / m4raw_scale per volume; "
                          "sigma_c from sigma_from_repetitions on the first two repetitions at measured positions",
            "relative_noise_median": relative_noise,
            "relative_noise_min_q1_q3_max": [float(v) for v in np.percentile(relative, [0, 25, 75, 100])],
            "relative_noise_median_by_contrast": {
                c: float(np.median([n["image_noise"] / m4raw_scale for n in noise if n["contrast"] == c]))
                for c in sorted({n["contrast"] for n in noise})},
            "measured_fraction_min_max": [float(min(n["measured_fraction"] for n in noise)),
                                          float(max(n["measured_fraction"] for n in noise))],
            "largest_over_smallest_coil_sigma_median_max": [float(np.median(spread)), float(spread.max())],
            "noise_x1_in_grey_levels": 255.0 * relative_noise},
        "checks": {
            "largest_difference_from_provided_reconstruction_over_scale": float(max(parity)) if parity else None,
            "volumes_compared_with_provided_reconstruction": len(parity),
            "measured_noise_over_set_noise_x1_min_median_max": [float(np.min(measured)), float(np.median(measured)),
                                                               float(np.max(measured))] if measured else None},
        "manifest": write_manifest(rows, args.out / "manifests" / f"{DATASET}_test.parquet")}
    report["checks"]["passed"] = bool(
        len(facts) > 0 and parity and max(parity) < 1e-3 and measured and 0.9 < float(np.median(measured)) < 1.1)
    write_report(args.out / "prepare_report.json", report)
    print(report["manifest"], report["m4raw_noise_reference"], report["checks"])


if __name__ == "__main__":
    main()
