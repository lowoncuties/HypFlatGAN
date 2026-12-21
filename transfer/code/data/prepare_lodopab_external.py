"""External CT test set from the test part of LoDoPaB-CT (test only; paired with the Mayo chest network).

Reference: the ground-truth slice, converted to HU by the linear relation of the dataset paper, in the chest
window. Input: filtered back-projection of the provided observation with the first study's operator (ODL with the
ASTRA CPU backend, Hann filter, frequency scaling 0.641, zero-padded filtering), same conversion and window.
Levels by residual scaling as for the Mayo sets: reference + alpha * (input - reference) in HU, with alpha = 1 the
provided observation and replicate 1 the residual with its sign reversed. The unit is the patient.

Needs `odl` and `astra-toolbox` at the first study's versions (0.8.1 and 2.5.0). `data.fbp` is an independent
NumPy implementation of the same operator; the preparer compares the two on one slice of every shard.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import degradations as dg
from . import fbp as numpy_fbp
from .external import lodopab_to_hu
from .prep_common import save_png, to_uint8, window_to_unit, write_manifest, write_report

DATASET = "lodopab_ct_external"
SOURCE = {"record": "Zenodo 3384092 (LoDoPaB-CT)", "licence": "CC BY 4.0",
          "files": ["observation_test.zip", "ground_truth_test.zip", "patient_ids_rand_test.csv"]}
WINDOW = (-1350.0, 150.0)                        # the chest window of the Mayo chest set
ALPHAS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
N_SAMPLES, N_PATIENTS, SAMPLES_PER_SHARD = 3553, 60, 128
FILTER_TYPE, FREQUENCY_SCALING = "Hann", numpy_fbp.HANN_FREQUENCY_SCALING
_OPERATOR = None


def first_study_fbp_operator(backend: str = "astra_cpu"):
    """The filtered back-projection operator of the first study (its `_build_fbp`, unchanged)."""
    import odl

    half = numpy_fbp.LODOPAB_HALF_SIDE
    domain = odl.uniform_discr((-half, -half), (half, half), numpy_fbp.LODOPAB_IMAGE_SHAPE, dtype=np.float32)
    geometry = odl.tomo.parallel_beam_geometry(domain, num_angles=numpy_fbp.LODOPAB_OBSERVATION_SHAPE[0],
                                               det_shape=(numpy_fbp.LODOPAB_OBSERVATION_SHAPE[1],))
    ray_transform = odl.tomo.RayTransform(domain, geometry, impl=backend)
    return odl.tomo.fbp_op(ray_transform, padding=True, filter_type=FILTER_TYPE,
                           frequency_scaling=FREQUENCY_SCALING)


def patient_ids(path: Path) -> list[int]:
    with path.open(newline="", encoding="utf-8") as stream:
        values = [int(row[0]) for row in csv.reader(stream)]
    if len(values) != N_SAMPLES or len(set(values)) != N_PATIENTS:
        raise ValueError("unexpected patient list of the test part")
    return values


def _psnr(a: np.ndarray, b: np.ndarray, peak: float) -> float:
    return float(10.0 * np.log10(peak**2 / np.mean((a - b) ** 2)))


def _work(args) -> tuple[list[dict], dict]:
    shard, raw, out, patients = args
    import h5py

    global _OPERATOR
    if _OPERATOR is None:
        _OPERATOR = first_study_fbp_operator()
    low_w, high_w = WINDOW
    rows = []
    facts = {"shard": shard, "samples": 0, "residual_hu_sum": 0.0, "residual_hu_sq_sum": 0.0, "pixels": 0,
             "psnr_window_sum": 0.0}
    with h5py.File(raw / f"observation_test_{shard:03d}.hdf5", "r") as observation_file, \
            h5py.File(raw / f"ground_truth_test_{shard:03d}.hdf5", "r") as target_file:
        observations, targets = observation_file["data"], target_file["data"]
        valid = min(SAMPLES_PER_SHARD, N_SAMPLES - shard * SAMPLES_PER_SHARD)
        if observations.shape != (valid, *numpy_fbp.LODOPAB_OBSERVATION_SHAPE) or \
                targets.shape[0] < valid or targets.shape[1:] != numpy_fbp.LODOPAB_IMAGE_SHAPE:
            raise ValueError(f"unexpected array shapes in shard {shard}")
        for local in range(valid):
            index = shard * SAMPLES_PER_SHARD + local
            observation = np.asarray(observations[local], dtype=np.float32)
            reconstruction = np.asarray(_OPERATOR(observation), dtype=np.float32)        # as in the first study
            if not (np.isfinite(observation).all() and np.isfinite(reconstruction).all()):
                raise FloatingPointError(f"non-finite values in test sample {index}")
            full = lodopab_to_hu(targets[local])
            low = lodopab_to_hu(reconstruction)
            if local == 0:                                 # independent NumPy operator on one slice per shard
                independent = numpy_fbp.fbp(observation, numpy_fbp.lodopab_geometry())
                facts["parity_psnr_db"] = _psnr(independent, reconstruction.astype(np.float64), 1.0)
                facts["parity_mean_difference_hu"] = float(np.mean(lodopab_to_hu(independent) - low))
                view = lambda hu: to_uint8(window_to_unit(hu, low_w, high_w)).astype(np.int16)
                facts["parity_share_of_equal_8bit_codes"] = float(np.mean(view(lodopab_to_hu(independent)) == view(low)))
                facts["parity_largest_8bit_difference"] = int(np.abs(view(lodopab_to_hu(independent)) - view(low)).max())
            patient = f"P{patients[index]:03d}"
            stem = f"{patient}_t{index:05d}"
            target_rel = f"reference/{stem}.png"
            target_8bit = to_uint8(window_to_unit(full, low_w, high_w))
            source_8bit = to_uint8(window_to_unit(low, low_w, high_w))
            base = {"dataset": DATASET, "sample_id": f"test-{index:05d}", "patient_id": patient,
                    "sample_index": index, "target_relpath": target_rel,
                    "target_sha256": save_png(out / "data" / target_rel, target_8bit),
                    "width": int(full.shape[1]), "height": int(full.shape[0]), "channels": 1, "partition": "test"}
            source_rel = f"fbp/{stem}.png"
            rows.append({**base, "source_unit_id": stem, "source_relpath": source_rel,
                         "source_sha256": save_png(out / "data" / source_rel, source_8bit),
                         "degradation": "fbp_of_provided_observation", "level": "alpha_1", "level_value": 1.0,
                         "replicate": 0, "role": "pair", "alpha": 1.0})
            for alpha in ALPHAS:
                for replicate, sign in ((0, 1.0), (1, -1.0)):
                    if (alpha == 0.0 and replicate == 1) or (alpha == 1.0 and replicate == 0):
                        continue                               # same image twice, or the pair row itself
                    image = dg.ct_scale_residual(full, low, sign * alpha)
                    rel = f"degraded/{stem}_a{alpha:g}_r{replicate}.png"
                    rows.append({**base, "source_unit_id": f"{stem}__a{alpha:g}_r{replicate}", "source_relpath": rel,
                                 "source_sha256": save_png(out / "data" / rel,
                                                           to_uint8(window_to_unit(image, low_w, high_w))),
                                 "degradation": "residual_scaling", "level": f"alpha_{alpha:g}",
                                 "level_value": float(alpha), "replicate": replicate, "role": "ladder",
                                 "alpha": float(alpha)})
            residual = low - full
            facts["samples"] += 1
            facts["residual_hu_sum"] += float(residual.sum())
            facts["residual_hu_sq_sum"] += float((residual**2).sum())
            facts["pixels"] += residual.size
            facts["psnr_window_sum"] += _psnr(source_8bit.astype(np.float64), target_8bit.astype(np.float64), 255.0)
    return rows, facts


def compare_with_first_study(observations: Path, reconstructions: Path, samples: int = 16) -> dict:
    """The operator built here against arrays stored by the first study (training part, never the test part)."""
    import h5py

    operator = first_study_fbp_operator()
    largest, equal = 0.0, 0
    with h5py.File(observations, "r") as observation_file, h5py.File(reconstructions, "r") as stored_file:
        for index in range(samples):
            mine = np.asarray(operator(np.asarray(observation_file["data"][index], dtype=np.float32)), dtype=np.float32)
            stored = np.asarray(stored_file["data"][index], dtype=np.float32)
            largest = max(largest, float(np.abs(mine - stored).max()))
            equal += int(np.array_equal(mine, stored))
    return {"observations": str(observations), "stored_reconstructions": str(reconstructions), "samples": samples,
            "largest_absolute_difference": largest, "bit_identical_samples": equal}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, type=Path, help="folder with the extracted test shards and the patient list")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--first-study-observations", type=Path, default=None)
    parser.add_argument("--first-study-reconstructions", type=Path, default=None)
    args = parser.parse_args()
    import astra
    import odl

    patients = patient_ids(args.raw / "patient_ids_rand_test.csv")
    shards = (N_SAMPLES + SAMPLES_PER_SHARD - 1) // SAMPLES_PER_SHARD
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(_work, [(shard, args.raw, args.out, patients) for shard in range(shards)]))
    rows = [r for chunk, _ in results for r in chunk]
    facts = [f for _, f in results]
    pixels = sum(f["pixels"] for f in facts)
    mean_residual = sum(f["residual_hu_sum"] for f in facts) / pixels
    rms_residual = float(np.sqrt(sum(f["residual_hu_sq_sum"] for f in facts) / pixels))
    parity = [f["parity_psnr_db"] for f in facts]
    report = {"dataset": DATASET, "source": SOURCE, "samples": sum(f["samples"] for f in facts),
              "patients": len(set(patients)), "patient_numbers": [min(patients), max(patients)],
              "window_hu": WINDOW, "hu_conversion": "(x * 81.35858 - 20) * 1000 / (20 - 0.02)",
              "hu_of_normalized_0_and_0p45": [float(lodopab_to_hu(0.0)), float(lodopab_to_hu(0.45))],
              "fbp": {"operator": "odl.tomo.fbp_op, padding=True", "backend": "astra_cpu", "filter_type": FILTER_TYPE,
                      "frequency_scaling": FREQUENCY_SCALING, "odl": odl.__version__, "astra-toolbox": astra.__version__,
                      "numpy": np.__version__},
              "alphas": ALPHAS, "level_value": "the residual scale alpha (the source provides no dose fraction)",
              "replicate_1": "residual with reversed sign",
              "checks": {
                  "independent_numpy_fbp_one_slice_per_shard": {
                      "slices": len(parity), "psnr_db_min_median": [float(np.min(parity)), float(np.median(parity))],
                      "largest_mean_difference_hu": float(max(abs(f["parity_mean_difference_hu"]) for f in facts)),
                      "share_of_equal_8bit_codes_min": float(min(f["parity_share_of_equal_8bit_codes"] for f in facts)),
                      "largest_8bit_difference": int(max(f["parity_largest_8bit_difference"] for f in facts))},
                  "residual_input_minus_reference_hu": {"mean": float(mean_residual), "root_mean_square": rms_residual},
                  "mean_psnr_of_the_input_in_the_window_db": float(sum(f["psnr_window_sum"] for f in facts)
                                                                 / sum(f["samples"] for f in facts))},
              "manifest": write_manifest(rows, args.out / "manifests" / f"{DATASET}_test.parquet")}
    if args.first_study_observations and args.first_study_reconstructions:
        report["checks"]["operator_against_first_study_arrays"] = compare_with_first_study(
            args.first_study_observations, args.first_study_reconstructions)
    report["checks"]["passed"] = bool(
        report["samples"] == N_SAMPLES and report["manifest"]["patients"] == N_PATIENTS
        and min(parity) > 50.0
        and report["checks"].get("operator_against_first_study_arrays", {}).get("largest_absolute_difference", 0.0) < 1e-4)
    write_report(args.out / "prepare_report.json", report)
    print(report["manifest"], report["checks"])


if __name__ == "__main__":
    main()
