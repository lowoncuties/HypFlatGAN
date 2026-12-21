"""Frozen analysis of the pilot (protocol_pilot_v1.md, sections 5 to 10).

Ten arms per dataset, five seeds, four training datasets: 200 planned runs. Primary question: the
parameterization (contrasts Q1, Q2, QU, N, M). M is the primary mechanism test: the effect of the scaling in the
U-Net with channel-wise layer normalization minus its effect in the same U-Net with instance normalization
(QU minus N). MN, the effect in NAFNet minus the effect in the instance-normalization U-Net, is supporting.
Curvature (Q3) is secondary; its stated expectation is no difference beyond the margin, after the first paper's
paired replication on low-dose CT did not confirm a curvature benefit.

One command regenerates every table of the pilot from the evaluated runs:

    python analyse_pilot.py analyse --runs RUNS --out OUT --predictions predictions_v1.csv
                                    [--predictions-addendum predictions_v1_addendum1.csv]

It refuses to write any table until every planned run is evaluated or recorded as invalid, until every planned
evaluation item is present or recorded as not available, and unless every dataset that was run has its
predictions (the fixed file, or the addendum for a dataset prepared after fixing). Other commands:

    python analyse_pilot.py selftest          # checks of every statistic and of the whole chain on synthetic tables
    python analyse_pilot.py plan --out FILE   # the planned runs, as a registry with status "planned"
    python analyse_pilot.py predict --properties dataset_properties.csv --out FILE [--datasets NAME ...]
                                              # predicted signs from the measured properties by the fixed rule

Inputs under RUNS (written by the trainer, the evaluator and the queue; formats in section 10 of the protocol):

    run_registry.csv              train_dataset, arm, seed, status (completed | invalid), reason
    evaluation_registry.csv       item, status (available | not_available), reason
    <train_dataset>/<arm>/seed<seed>/run.json
    <train_dataset>/<arm>/seed<seed>/metrics__<test_set>.csv[.gz]   one row per test image, level and realization
    <train_dataset>/<arm>/seed<seed>/task__<test_set>.csv           optional item: task-relevant measure per unit
    <train_dataset>/<arm>/seed<seed>/diagnostics.csv                optional item: stored explanation quantities
    lr_selection.csv              optional item: learning-rate tuning runs
    timing_benchmark.csv          optional item: time per arm on an otherwise idle GPU

Dependencies: Python 3.10+, NumPy, pandas. No random numbers other than the seeded bootstrap.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

# ------------------------------------------------------------------------------------------------ fixed design

PROTOCOL = "protocol_pilot_v1"
SEEDS = (4001, 4002, 4003, 4004, 4005)
# Arms 1 to 10. "nafnet": NAFNet at width 32 (channel-wise layer normalization with gain and shift). "lnunet" and
# "innorm": one U-Net body with normalization over the channels at each pixel, where the scaling is predicted to
# act, and with instance normalization, where it is predicted to change nothing. "r0" and "r1reduced": the flat
# and the hyperbolic network.
ARMS = ("nafnet", "nafnetscal", "nafnetaug", "nafnetscalaug", "lnunet", "lnunetscal", "innorm", "innormscal",
        "r0", "r1reduced")
UPDATE_BUDGET = 100_000
BOOTSTRAP_RESAMPLES = 10_000
ALPHA = 0.05
MARGIN_STANDARD_TEST_DB = 0.20
COST_TOLERANCE = 0.02
MIN_SEEDS_FOR_INTERVAL = 3

_CT = {"trained": "alpha_1", "harder": ("alpha_1.5", "alpha_2", "alpha_3"), "easier": ("alpha_0.5", "alpha_0")}
_MR = {"trained": "noise_x1", "harder": ("noise_x1.25", "noise_x1.5", "noise_x2", "noise_x3"),
       "easier": ("noise_x0.71",)}
_XR = {"trained": "dose_1", "harder": ("dose_0.3", "dose_0.1", "dose_0.03", "dose_0.01", "dose_0.003"),
       "easier": ()}

# Training datasets with their internal test set (split A). Manifest hashes are those of the preparation reports.
DATASETS = {
    "mayo_ldct_abdomen": {"modality": "CT", "units": 8, "rows": 3443, **_CT,
                          "test_manifest_sha256": "c3fd9b352246042cf02263d6d85fffe5e9b3b63603353f47f0dfe0ae46278eb7",
                          "train_manifest_sha256": "6617d52cb0673258ed992f4011a5ff92744c7801136de4cc276b562819b4a163"},
    # prepared after the protocol was fixed: its hashes are recorded by Addendum 1 (all runs must agree)
    "mayo_ldct_chest": {"modality": "CT", "units": 8, **_CT,
                        "test_manifest_sha256": None, "train_manifest_sha256": None},
    "m4raw_denoise": {"modality": "MRI", "units": 25, "rows": 13500, **_MR,
                      "test_manifest_sha256": "2cea132ab11e03505ccea23004bd7efcf5c2edb1f32c376eef87d9906823da14",
                      "train_manifest_sha256": "b4de587b64f12f15d4b4e784f27b3c4762f400b473f9bd602b04617b97cf4884"},
    "ct2xr_bone": {"modality": "XR", "units": 250, "rows": 2750, **_XR,
                   "test_manifest_sha256": "291c746f7edd2c1f0fe40916b91425493d0efc88c34fc5cbcf6c8673dd85fcef",
                   "train_manifest_sha256": "b7234fdc399c857ab2a1a4b3c6d1feb3a9ae5b350280a24b139cc69d89a0c2df"},
}
# External test sets: no network is trained on them. Hashes of sets prepared after the protocol are added by a
# dated addendum; None means "all runs must agree, the value is reported".
EXTERNAL = {
    "jsrt_bone_anchor": {"train_dataset": "ct2xr_bone", "units": 50, "rows": 550, **_XR,
                         "test_manifest_sha256": "775239d9a0718fc54a851dda5f03a816e7b93d8f00ceb8f245cb137a2ad4ac10"},
    "szch_des": {"train_dataset": "ct2xr_bone", "units": None, **_XR, "test_manifest_sha256": None},
    "lodopab_ct_external": {"train_dataset": "mayo_ldct_chest", "units": None, **_CT, "test_manifest_sha256": None},
    "fastmri_knee_external": {"train_dataset": "m4raw_denoise", "units": None, "trained": "noise_x1",
                              "harder": _MR["harder"], "easier": (), "test_manifest_sha256": None},
}
MODALITY_DATASETS = {"CT": ("mayo_ldct_abdomen", "mayo_ldct_chest"), "MRI": ("m4raw_denoise",), "XR": ("ct2xr_bone",)}

# Contrast: terms (first arm, reference arm, weight). The value of a term is the benefit of its first arm over
# its reference arm; a positive contrast always means "better" for the first arm of its first term.
CONTRASTS = {
    "Q1": (("nafnetscal", "nafnet", 1.0),),               # feature scale in NAFNet
    "Q2": (("nafnetscalaug", "nafnetaug", 1.0),),         # the same on top of augmentation
    "QU": (("lnunetscal", "lnunet", 1.0),),               # feature scale in the U-Net with channel-wise normalization
    "N": (("innormscal", "innorm", 1.0),),                # predicted null: the same U-Net with instance normalization
    "M": (("lnunetscal", "lnunet", 1.0), ("innormscal", "innorm", -1.0)),   # mechanism inside one U-Net: QU minus N
    "MN": (("nafnetscal", "nafnet", 1.0), ("innormscal", "innorm", -1.0)),  # supporting: Q1 minus N
    "Q3": (("r1reduced", "r0", 1.0),),                    # curvature: secondary, expected null
    "D1": (("nafnetaug", "nafnetscal", 1.0),),            # which remedy protects more (descriptive)
    "D2": (("nafnetaug", "nafnet", 1.0),),                # effect of the augmentation; reference for Q1 and Q2
    "D3": (("r1reduced", "lnunet", 1.0),),                # hyperbolic network against the first paper's Euclidean
                                                          # generator; reference for QU and Q3
    "D4": (("r0", "lnunetscal", 1.0),),                   # what the flat network adds to the scaled U-Net (descriptive)
    "D5": (("lnunet", "innorm", 1.0),),                   # the two unscaled U-Nets (descriptive)
}
CLAIM_CONTRASTS = ("Q1", "Q2")                 # primary outcome (a): robustness at no cost
GUARDED_CONTRASTS = ("Q1", "Q2", "QU")         # a "yes" also needs a higher absolute PSNR under shift
PRIMARY_CONTRASTS = ("Q1", "Q2", "QU", "N", "M")          # the primary family
SUPPORTING_CONTRASTS = ("MN",)                 # tested in the secondary family also on the primary measure
CURVATURE_CONTRAST = "Q3"
TESTED_CONTRASTS = ("Q1", "Q2", "QU", "N", "M", "MN", "Q3")
NULL_CONTRASTS = ("N", "Q3")                   # contrasts whose stated expectation is "no difference"
# Margin of a "no" or "null" verdict on loss_psnr: max(MARGIN_DB, half the reference effect), the reference
# counting only if its bootstrap interval lies above 0.
MARGIN_DB = 0.20
MARGIN_REFERENCE = {"Q1": "D2", "Q2": "D2", "QU": "D3", "N": "QU", "Q3": "D3"}
PRIMARY_MEASURE = "loss_psnr"
SECONDARY_MEASURES = ("abs_psnr_harder", "loss_ssim", "loss_ms_ssim")
# measure -> True if lower is better (the benefit of the first arm is then reference minus first)
MEASURES = {"loss_psnr": True, "loss_ssim": True, "loss_ms_ssim": True, "abs_psnr_harder": False,
            "abs_ssim_harder": False, "abs_ms_ssim_harder": False, "psnr_trained": False, "ssim_trained": False,
            "ms_ssim_trained": False, "psnr_hardest": False, "ssim_hardest": False, "task_harder": False,
            "task_trained": False}
METRIC_COLUMNS = ("psnr_db", "ssim", "ms_ssim")
KEY_COLUMNS = ("source_unit_id", "patient_id", "level", "replicate")
OPTIONAL_ITEMS = tuple([f"external:{name}" for name in EXTERNAL]
                       + [f"task:{name}" for name in list(DATASETS) + list(EXTERNAL)]
                       + ["lr_selection", "timing_benchmark", "diagnostics"])
PREDICTIONS_SHA256 = "9cc95f5432038a84955396101cf888c2280fedf586d4499e49aa05d8e8a8bc16"

# Prediction rule (section 8). The explanations below were proposed in the first paper for a curvature benefit
# on low-dose CT that its paired replication did not confirm. For Q3 they are kept as "revival patterns": what
# would have to be seen for an explanation to be taken up again. A threshold is the geometric mean of the
# property on the first paper's two tasks (JSRT and LoDoPaB-CT), measured with the same property script.
ANCHORS = {
    "jsrt_bone": {"input_residual_over_range": 0.0269128, "target_share_1_8_1_4": 0.00343786,
                  "delta_rel_patches_mean": 0.158348},
    "lodopab_ct_exploratory": {"input_residual_over_range": 0.0522688, "target_share_1_8_1_4": 0.025627,
                               "delta_rel_patches_mean": 0.31375},
}
PROPERTY_EXPLANATIONS = {            # explanation -> (property, side of the threshold on which curvature should help)
    "intensity_range": ("input_residual_over_range", "above"),
    "noise_scale_texture": ("target_share_1_8_1_4", "above"),
    "hierarchy": ("delta_rel_patches_mean", "below"),
}
EXPECTATION = "expectation"                    # the protocol's own prediction for a contrast
REVIVAL_EXPLANATIONS = ("intensity_range", "noise_scale_texture", "input_noise", "hierarchy")
EXPLANATIONS = (EXPECTATION,) + REVIVAL_EXPLANATIONS
NOISY_TRAINING_INPUT = {"mayo_ldct_abdomen": True, "mayo_ldct_chest": True, "m4raw_denoise": True,
                        "ct2xr_bone": False}
ZERO_MEAN_TEST_NOISE = {"mayo_ldct_abdomen": True, "mayo_ldct_chest": True, "m4raw_denoise": False,
                        "ct2xr_bone": True}       # magnitude MRI noise has a floor (root-sum-of-squares)
AUGMENTATION_SIGMA_MAX = 25.0        # arms 3 and 4: Gaussian noise with sigma up to 25 grey levels
WHITE_SHARE_MIN = 0.5                # share of noise power above 1/4 cycles per pixel (white noise: 0.75)
BORDERLINE_FACTOR = 1.10
RADIOGRAPH_PHOTONS, RADIOGRAPH_MAX_LINE_INTEGRAL = 1.0e5, 4.0
LR_FAMILIES = {"F": ("nafnet", "nafnetscal"), "FA": ("nafnetaug", "nafnetscalaug"), "L": ("lnunet", "lnunetscal"),
               "U": ("innorm", "innormscal"), "H": ("r0", "r1reduced")}
# Learning-rate tuning (section 6): one tuning run per dataset, arm and candidate multiplier of the first study's
# rate; if the selected candidate is at the edge, one further candidate for both arms of the family.
LR_CANDIDATES = (0.3, 1.0, 3.0)
LR_EXTENSION = {0.3: 0.1, 3.0: 10.0}
T975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622,
        10: 2.2281}


class Refusal(Exception):
    """The inputs are incomplete or inconsistent; nothing is written."""


def planned_runs() -> list[tuple[str, str, int]]:
    return [(d, a, s) for d in DATASETS for a in ARMS for s in SEEDS]


def plan_table() -> pd.DataFrame:
    """The run registry before the queue starts: one row per planned run, status "planned"."""
    return pd.DataFrame([{"train_dataset": d, "arm": a, "seed": s, "status": "planned", "reason": ""}
                         for d, a, s in planned_runs()])


def run_dir(root: Path, dataset: str, arm: str, seed: int) -> Path:
    return root / dataset / arm / f"seed{seed}"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------ statistics


def benjamini_hochberg(p_values: list[float]) -> list[float]:
    """Benjamini-Hochberg adjusted p-values, in the order given."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return []
    order = np.argsort(p, kind="mergesort")
    scaled = p[order] * m / np.arange(1, m + 1)
    adjusted = np.minimum(np.minimum.accumulate(scaled[::-1])[::-1], 1.0)
    out = np.empty(m)
    out[order] = adjusted
    return out.tolist()


def midranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..n with ties given their mean rank."""
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    ranks = np.empty(v.size)
    i = 0
    while i < v.size:
        j = i
        while j + 1 < v.size and v[order[j + 1]] == v[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def wilcoxon_signed_rank(differences: np.ndarray, exact_p: bool = True) -> dict:
    """Exact two-sided Wilcoxon signed-rank test (zeros dropped, mean ranks for ties).

    The null distribution is the exact distribution of the sum of positive ranks under independent sign flips,
    built by dynamic programming on twice the ranks (integers also with ties). With exact_p=False only the
    rank sums and the rank-biserial correlation are computed (contrasts that are not tested).
    """
    x = np.asarray(differences, dtype=np.float64)
    x = x[np.isfinite(x)]
    x = x[x != 0.0]
    n = x.size
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "w_minus": 0.0, "p": 1.0 if exact_p else float("nan"), "rank_biserial": 0.0}
    ranks = midranks(np.abs(x))
    doubled = np.rint(2.0 * ranks).astype(np.int64)
    total = int(doubled.sum())
    w_plus2 = int(doubled[x > 0].sum())
    w_plus, w_minus = w_plus2 / 2.0, (total - w_plus2) / 2.0
    p = float("nan")
    if exact_p:
        distribution = np.zeros(total + 1)
        distribution[0] = 1.0
        for r in doubled:                                # each rank is included with probability one half
            shifted = np.zeros_like(distribution)
            shifted[r:] = distribution[:total + 1 - r]
            distribution = 0.5 * (distribution + shifted)
        lower = float(distribution[:w_plus2 + 1].sum())
        upper = float(distribution[w_plus2:].sum())
        p = float(min(1.0, 2.0 * min(lower, upper)))
    return {"n": int(n), "w_plus": w_plus, "w_minus": w_minus, "p": p,
            "rank_biserial": float((w_plus - w_minus) / (w_plus + w_minus))}


_COUNTS: dict = {}


def bootstrap_counts(label: str, n_u: int, n_s: int, resamples: int) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial resampling counts for units and seeds, seeded from the label and the table shape.

    All contrasts and measures of one test set with the same shape share one set of resamples.
    """
    key = (label, n_u, n_s, resamples)
    if key not in _COUNTS:
        material = f"{PROTOCOL}|bootstrap|{label}|{n_u}|{n_s}|{resamples}".encode()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(material).digest()[:8], "big")))
        counts_u = rng.multinomial(n_u, np.full(n_u, 1.0 / n_u), size=resamples).astype(np.float64)
        counts_s = rng.multinomial(n_s, np.full(n_s, 1.0 / n_s), size=resamples).astype(np.float64)
        if len(_COUNTS) > 64:
            _COUNTS.clear()
        _COUNTS[key] = (counts_u, counts_s)
    return _COUNTS[key]


def crossed_bootstrap(table: np.ndarray, label: str, resamples: int = BOOTSTRAP_RESAMPLES) -> tuple[float, float]:
    """Percentile 95% interval of the mean of a (units x seeds) table, resampling units and seeds independently.

    The mean over a crossed resample equals c_u' T c_s / (n_u n_s) with multinomial counts c_u and c_s.
    """
    t = np.asarray(table, dtype=np.float64)
    n_u, n_s = t.shape
    counts_u, counts_s = bootstrap_counts(label, n_u, n_s, resamples)
    means = np.einsum("bu,us,bs->b", counts_u, t, counts_s, optimize=True) / (n_u * n_s)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def seed_level_interval(seed_means: np.ndarray) -> tuple[float, float]:
    """95% t interval of the mean over seeds (seeds as a random sample of training runs)."""
    m = np.asarray(seed_means, dtype=np.float64)
    k = m.size
    if k < MIN_SEEDS_FOR_INTERVAL:
        return float("nan"), float("nan")
    half = T975[k - 1] * m.std(ddof=1) / math.sqrt(k)
    return float(m.mean() - half), float(m.mean() + half)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = midranks(np.asarray(a, dtype=np.float64)), midranks(np.asarray(b, dtype=np.float64))
    if ra.std() == 0.0 or rb.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def contrast_statistics(table: np.ndarray, label: str, tested: bool = True) -> dict:
    """All statistics of one paired contrast from its (units x seeds) table of benefits."""
    t = np.asarray(table, dtype=np.float64)
    n_u, n_s = t.shape
    unit_means = t.mean(axis=1)
    boot = crossed_bootstrap(t, label) if n_s >= 1 and n_u >= 2 else (float("nan"), float("nan"))
    seed = seed_level_interval(t.mean(axis=0))
    test = wilcoxon_signed_rank(unit_means, exact_p=tested)
    sd = float(unit_means.std(ddof=1)) if n_u > 1 else float("nan")
    return {"estimate": float(t.mean()), "boot_low": boot[0], "boot_high": boot[1], "seed_low": seed[0],
            "seed_high": seed[1], "n_units": int(n_u), "n_seeds": int(n_s), "p": test["p"],
            "w_plus": test["w_plus"], "w_minus": test["w_minus"], "rank_biserial": test["rank_biserial"],
            "standardized_difference": float(unit_means.mean() / sd) if sd and sd > 0 else float("nan"),
            "share_units_positive": float(np.mean(unit_means > 0))}


def verdict(row: dict, delta: float | None) -> str:
    """"yes", "no" or "undecided" (section 7 of the protocol). `row` needs the intervals and p_adjusted."""
    intervals = [row["boot_low"], row["boot_high"], row["seed_low"], row["seed_high"]]
    if any(not np.isfinite(v) for v in intervals):
        return "undecided"
    if row["boot_low"] > 0 and row["seed_low"] > 0 and row["p_adjusted"] < ALPHA:
        return "yes"
    if (delta is not None and row["boot_high"] < delta and row["seed_high"] < delta
            and row["boot_low"] <= 0 and row["seed_low"] <= 0):
        return "no"
    return "undecided"


def null_verdict(row: dict, delta: float | None) -> str:
    """Verdict of a predicted null: "null" (both intervals inside +-delta), "effect" or "undecided"."""
    intervals = [row["boot_low"], row["boot_high"], row["seed_low"], row["seed_high"]]
    if delta is None or any(not np.isfinite(v) for v in intervals):
        return "undecided"
    if all(-delta < v < delta for v in intervals):
        return "null"
    same_side = (row["boot_low"] > 0 and row["seed_low"] > 0) or (row["boot_high"] < 0 and row["seed_high"] < 0)
    if same_side and row["p_adjusted"] < ALPHA:
        return "effect"
    return "undecided"


def null_class(row: dict) -> str:
    """Outcome of a contrast with a predicted null: "null", "benefit", "harm" or "undecided"."""
    if row.get("null_verdict") == "null":
        return "null"
    if row.get("null_verdict") == "effect":
        return "benefit" if row["estimate"] > 0 else "harm"
    return "undecided"


def score_prediction(prediction: dict, observed: dict) -> tuple[str, str]:
    """(observed outcome, result) of one prediction row.

    The protocol's expectations are "confirmed", "not confirmed" or "undecided". The cells of a revival pattern
    (what an explanation of a curvature benefit would need) are "met", "not met" or "undecided".
    """
    sign, expected = prediction["sign"], prediction["explanation"] == EXPECTATION
    if prediction["contrast"] in NULL_CONTRASTS:
        outcome = null_class(observed)
        if outcome == "undecided":
            return outcome, "undecided"
        if expected:                                            # the stated expectation is "no difference"
            return outcome, "confirmed" if outcome == "null" else "not confirmed"
        agrees = outcome == "benefit" if sign == "+" else outcome in ("null", "harm")
        return outcome, "met" if agrees else "not met"
    outcome = observed["verdict"]
    if outcome in ("undecided", ""):
        return outcome, "undecided"
    agrees = (sign == "+" and outcome == "yes") or (sign == "0" and outcome == "no")
    return outcome, "confirmed" if agrees else "not confirmed"


# ------------------------------------------------------------------------------------------------ reading


def _read_csv(path: Path) -> pd.DataFrame:
    for candidate in (path, Path(str(path) + ".gz")):
        if candidate.is_file():
            return pd.read_csv(candidate, dtype={"source_unit_id": str, "patient_id": str, "level": str})
    raise FileNotFoundError(path)


def _exists(path: Path) -> bool:
    return path.is_file() or Path(str(path) + ".gz").is_file()


def read_registries(root: Path) -> tuple[dict, dict, list[str]]:
    problems: list[str] = []
    runs: dict = {}
    path = root / "run_registry.csv"
    if not path.is_file():
        return {}, {}, [f"missing {path}"]
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for record in frame.to_dict("records"):
        key = (record.get("train_dataset"), record.get("arm"), int(record.get("seed") or 0))
        if key in runs:
            problems.append(f"run listed twice in the registry: {key}")
        runs[key] = record
    for key in planned_runs():
        record = runs.get(key)
        if record is None:
            problems.append(f"planned run not in the registry: {key}")
        elif record.get("status") not in ("completed", "invalid"):
            problems.append(f"run neither completed nor recorded as invalid: {key} (status {record.get('status')!r})")
        elif record["status"] == "invalid" and not str(record.get("reason", "")).strip():
            problems.append(f"run recorded as invalid without a reason: {key}")
    for key in runs:
        if key not in set(planned_runs()):
            problems.append(f"run in the registry that is not planned: {key}")
    items: dict = {}
    path = root / "evaluation_registry.csv"
    if not path.is_file():
        problems.append(f"missing {path}")
    else:
        for record in pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records"):
            items[record.get("item")] = record
        for item in OPTIONAL_ITEMS:
            record = items.get(item)
            if record is None:
                problems.append(f"evaluation item not in the registry: {item}")
            elif record.get("status") not in ("available", "not_available"):
                problems.append(f"evaluation item with unknown status: {item}")
            elif record["status"] == "not_available" and not str(record.get("reason", "")).strip():
                problems.append(f"evaluation item recorded as not available without a reason: {item}")
    return runs, items, problems


def check_metrics(frame: pd.DataFrame, spec: dict, where: str) -> list[str]:
    problems = []
    needed = list(KEY_COLUMNS) + list(METRIC_COLUMNS) + [f"{c}_input" for c in METRIC_COLUMNS]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        return [f"{where}: missing columns {missing}"]
    levels = set(frame["level"])
    expected = {spec["trained"], *spec["harder"], *spec["easier"]}
    if levels != expected:
        problems.append(f"{where}: levels {sorted(levels)} differ from the planned {sorted(expected)}")
    if frame["source_unit_id"].duplicated().any():
        problems.append(f"{where}: a test row appears twice")
    if spec.get("units") is not None and frame["patient_id"].nunique() != spec["units"]:
        problems.append(f"{where}: {frame['patient_id'].nunique()} units, planned {spec['units']}")
    if spec.get("rows") is not None and len(frame) != spec["rows"]:
        problems.append(f"{where}: {len(frame)} rows, the fixed test manifest has {spec['rows']}")
    main = frame[frame["level"].isin([spec["trained"], *spec["harder"]])]
    for column in list(METRIC_COLUMNS) + ["psnr_db_input"]:
        if not np.isfinite(main[column].to_numpy(dtype=np.float64)).all():
            problems.append(f"{where}: non-finite {column} at the trained or a harder level")
    return problems


def load_everything(root: Path) -> dict:
    """Read and check all inputs. Raises Refusal with the full list of problems."""
    runs, items, problems = read_registries(root)
    if problems:
        raise Refusal("\n".join(problems))
    data = {"runs": {}, "metrics": {}, "task": {}, "diagnostics": {}, "items": items, "registry": runs,
            "manifests_seen": {}}
    key_sets: dict = {}
    for key in planned_runs():
        dataset, arm, seed = key
        if runs[key]["status"] != "completed":
            continue
        folder = run_dir(root, dataset, arm, seed)
        record_path = folder / "run.json"
        if not record_path.is_file():
            problems.append(f"completed run without run.json: {key}")
            continue
        record = json.loads(record_path.read_text())
        data["runs"][key] = record
        if int(record.get("updates_done", -1)) != UPDATE_BUDGET:
            problems.append(f"{key}: updates_done is {record.get('updates_done')}, planned {UPDATE_BUDGET}")
        if (record.get("train_dataset"), record.get("arm"), int(record.get("seed", -1))) != key:
            problems.append(f"{key}: run.json describes another run")
        fixed = DATASETS[dataset]["train_manifest_sha256"]
        seen = data["manifests_seen"].setdefault(f"train:{dataset}", record.get("train_manifest_sha256"))
        if record.get("train_manifest_sha256") != (fixed if fixed is not None else seen) or not seen:
            problems.append(f"{key}: training manifest differs from the fixed one or from that of the other runs")
        tests = [(dataset, DATASETS[dataset], True)]
        tests += [(name, spec, False) for name, spec in EXTERNAL.items() if spec["train_dataset"] == dataset]
        for test_set, spec, internal in tests:
            if not internal and items[f"external:{test_set}"]["status"] != "available":
                continue
            path = folder / f"metrics__{test_set}.csv"
            if not _exists(path):
                problems.append(f"{key}: missing {path.name}")
                continue
            frame = _read_csv(path)
            where = f"{key} {test_set}"
            issues = check_metrics(frame, spec, where)
            problems += issues
            if issues:
                continue
            recorded = (record.get("test_manifest_sha256") or {}).get(test_set)
            if spec["test_manifest_sha256"] is not None and recorded != spec["test_manifest_sha256"]:
                problems.append(f"{where}: test manifest differs from the fixed one")
            reference = key_sets.setdefault(test_set, (frozenset(map(tuple, frame[list(KEY_COLUMNS)].to_numpy())),
                                                       recorded, key))
            if frozenset(map(tuple, frame[list(KEY_COLUMNS)].to_numpy())) != reference[0] or recorded != reference[1]:
                problems.append(f"{where}: test rows or manifest hash differ from those of run {reference[2]}")
            data["metrics"][(key, test_set)] = frame
            data["manifests_seen"][f"test:{test_set}"] = reference[1]
            if items[f"task:{test_set}"]["status"] == "available":
                task_path = folder / f"task__{test_set}.csv"
                if not _exists(task_path):
                    problems.append(f"{key}: missing {task_path.name}")
                else:
                    data["task"][(key, test_set)] = _read_csv(task_path)
        if items["diagnostics"]["status"] == "available":
            path = folder / "diagnostics.csv"
            if not _exists(path):
                problems.append(f"{key}: missing diagnostics.csv")
            else:
                data["diagnostics"][key] = pd.read_csv(path, dtype={"site": str, "band": str, "quantity": str})
    for item in ("lr_selection", "timing_benchmark"):
        if items[item]["status"] == "available":
            path = root / f"{item}.csv"
            if not path.is_file():
                problems.append(f"missing {path}")
            else:
                data[item] = pd.read_csv(path)
    if problems:
        raise Refusal("\n".join(problems))
    return data


# ------------------------------------------------------------------------------------------------ measures


def unit_level_table(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Mean per unit and level over its images and realizations (non-finite values are left out)."""
    clean = frame[["patient_id", "level", *columns]].replace([np.inf, -np.inf], np.nan)
    return clean.groupby(["patient_id", "level"], sort=True)[list(columns)].mean()


def run_measures(frame: pd.DataFrame, spec: dict, task: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    """Unit-level measures of one run on one test set, and its run-level summary."""
    columns = METRIC_COLUMNS + tuple(f"{c}_input" for c in METRIC_COLUMNS)
    per_level = unit_level_table(frame, columns)
    wide = per_level.unstack("level")
    units = wide.index
    out = pd.DataFrame(index=units)
    trained, harder, hardest = spec["trained"], list(spec["harder"]), spec["harder"][-1]
    for column, short in zip(METRIC_COLUMNS, ("psnr", "ssim", "ms_ssim")):
        at_trained = wide[(column, trained)]
        over_harder = wide[column][harder].mean(axis=1)                 # equal weight per harder level
        out[f"{short}_trained"] = at_trained
        out[f"abs_{short}_harder"] = over_harder
        out[f"loss_{short}"] = at_trained - over_harder
        out[f"{short}_hardest"] = wide[(column, hardest)]
        out[f"{short}_input_trained"] = wide[(f"{column}_input", trained)]
        out[f"{short}_input_harder"] = wide[f"{column}_input"][harder].mean(axis=1)
    if task is not None:
        t = task.groupby(["patient_id", "level"])["value"].mean().unstack("level")
        out["task_trained"] = t[trained].reindex(units)
        out["task_harder"] = t[harder].mean(axis=1).reindex(units)
    worst = frame[frame["level"] == hardest]
    worse_than_input = (worst["psnr_db"] < worst["psnr_db_input"]).groupby(worst["patient_id"]).mean()
    out["collapsed"] = (worse_than_input.reindex(units) > 0.5).astype(float)
    summary = {name: float(out[name].mean()) for name in out.columns}
    summary["valid_by_identity_rule"] = bool(summary["psnr_trained"] > summary["psnr_input_trained"])
    summary["units"] = int(len(units))
    level_means = per_level.groupby("level").mean()                    # mean over units, per level
    summary["levels"] = {level: {c: float(level_means.loc[level, c]) for c in columns} for level in level_means.index}
    return out, summary


def benefit_table(measures: dict, test_set: str, dataset: str, terms: tuple, measure: str,
                  valid: set) -> tuple[np.ndarray, list[int]]:
    """(units x seeds) table of a contrast: the weighted sum of the benefits of its terms.

    A term (first, reference, weight) contributes weight times the benefit of `first` over `reference`
    (reference minus first where lower is better). Only seeds that are valid in every arm of the contrast enter.
    """
    arms = sorted({arm for first, reference, _ in terms for arm in (first, reference)})
    seeds = [s for s in SEEDS if all((dataset, arm, s) in valid and ((dataset, arm, s), test_set) in measures
                                     for arm in arms)]
    columns = []
    for seed in seeds:
        index = measures[((dataset, arms[0], seed), test_set)].index
        total = np.zeros(len(index))
        for first, reference, weight in terms:
            a = measures[((dataset, first, seed), test_set)][measure].reindex(index)
            b = measures[((dataset, reference, seed), test_set)][measure].reindex(index)
            total += weight * (b - a if MEASURES[measure] else a - b).to_numpy(dtype=np.float64)
        columns.append(total)
    if not columns:
        return np.zeros((0, 0)), seeds
    return np.column_stack(columns), seeds


def describe(terms: tuple) -> str:
    return " ".join(f"{'+' if weight > 0 else '-'}({first} over {reference})" for first, reference, weight in terms)


def family_of(contrast: str, measure: str, internal: bool) -> str:
    """Benjamini-Hochberg family of a contrast on a measure, on an internal or an external test set."""
    if internal and measure == PRIMARY_MEASURE and contrast in PRIMARY_CONTRASTS:
        return "primary"
    if internal and measure == PRIMARY_MEASURE and contrast == CURVATURE_CONTRAST:
        return "curvature"
    if contrast in TESTED_CONTRASTS and (
            (internal and measure in SECONDARY_MEASURES + ("task_harder",))
            or (internal and measure == PRIMARY_MEASURE and contrast in SUPPORTING_CONTRASTS)
            or (not internal and measure == PRIMARY_MEASURE)):
        return "secondary"
    return "descriptive"


# ------------------------------------------------------------------------------------------------ analysis


def analyse(root: Path, out: Path, predictions_path: Path | None, check_predictions_hash: bool = True,
            addendum_path: Path | None = None) -> dict:
    data = load_everything(root)
    # A dataset all of whose runs are recorded as invalid was not run (dropped before the start by an addendum);
    # it is left out of the rules and listed. A dataset that was run but has no valid pair blocks "holds".
    not_run = [d for d in DATASETS if all(data["registry"][(d, a, s)]["status"] == "invalid"
                                          for a in ARMS for s in SEEDS)]
    predictions = None
    if predictions_path is not None:
        predictions = load_predictions(predictions_path, addendum_path, check_predictions_hash)
        # a dataset prepared after the protocol was fixed takes its predictions from the addendum
        missing = [d for d in DATASETS if d not in not_run and d not in set(predictions["dataset"])]
        if missing:
            raise Refusal("no predictions (fixed file or addendum) for a dataset that was run: " + ", ".join(missing))
    elif check_predictions_hash:
        raise Refusal("the fixed predictions file is required (--predictions)")

    # ---- runs, validity
    measures, run_rows, level_rows = {}, [], []
    summaries = {}
    for (key, test_set), frame in data["metrics"].items():
        spec = DATASETS.get(test_set) or EXTERNAL[test_set]
        unit_table, summary = run_measures(frame, spec, data["task"].get((key, test_set)))
        measures[(key, test_set)] = unit_table
        summaries[(key, test_set)] = summary
        for level, values in summary["levels"].items():
            level_rows.append({"train_dataset": key[0], "test_set": test_set, "arm": key[1], "seed": key[2],
                               "level": level, **values})
    valid = set()
    for key in planned_runs():
        dataset, arm, seed = key
        record = data["registry"][key]
        row = {"train_dataset": dataset, "arm": arm, "seed": seed, "registry_status": record["status"],
               "reason": record.get("reason", "")}
        if record["status"] == "completed":
            summary = summaries[(key, dataset)]
            row.update(psnr_trained=summary["psnr_trained"], psnr_identity_trained=summary["psnr_input_trained"],
                       loss_psnr=summary["loss_psnr"], abs_psnr_harder=summary["abs_psnr_harder"],
                       share_units_collapsed=summary["collapsed"],
                       valid=summary["valid_by_identity_rule"])
            if summary["valid_by_identity_rule"]:
                valid.add(key)
            else:
                row["reason"] = "does not beat the identity map at the trained level"
        else:
            row["valid"] = False
        run_rows.append(row)
    t1 = pd.DataFrame(run_rows)

    # ---- measures by arm (mean and spread over seeds)
    arm_rows = []
    for (key, test_set), summary in summaries.items():
        if key in valid:
            arm_rows.append({"train_dataset": key[0], "test_set": test_set, "arm": key[1], "seed": key[2],
                             **{k: v for k, v in summary.items() if isinstance(v, float)}})
    by_seed = pd.DataFrame(arm_rows)
    numeric = [c for c in by_seed.columns if c not in ("train_dataset", "test_set", "arm", "seed")]
    grouped = by_seed.groupby(["train_dataset", "test_set", "arm"], sort=False)
    t2 = grouped[numeric].mean().add_suffix("__mean").join(grouped[numeric].std(ddof=1).add_suffix("__sd_seeds"))
    t2 = t2.join(grouped["seed"].count().rename("valid_seeds")).reset_index()
    t7 = pd.DataFrame(level_rows)
    t7 = t7[[tuple(r) in valid for r in t7[["train_dataset", "arm", "seed"]].itertuples(index=False)]]
    t7 = t7.groupby(["train_dataset", "test_set", "arm", "level"], sort=False).mean(numeric_only=True)
    t7 = t7.drop(columns=["seed"]).reset_index()

    # ---- contrasts
    rows = []
    test_sets = [(d, d) for d in DATASETS] + [(spec["train_dataset"], name) for name, spec in EXTERNAL.items()
                                               if data["items"][f"external:{name}"]["status"] == "available"]
    for dataset, test_set in test_sets:
        internal = dataset == test_set
        for contrast, terms in CONTRASTS.items():
            for measure in MEASURES:
                if measure.startswith("task") and data["items"][f"task:{test_set}"]["status"] != "available":
                    continue
                table, seeds = benefit_table(measures, test_set, dataset, terms, measure, valid)
                row = {"train_dataset": dataset, "test_set": test_set, "contrast": contrast,
                       "definition": describe(terms), "measure": measure, "paired_seeds": " ".join(map(str, seeds))}
                row["family"] = family_of(contrast, measure, internal)
                if table.size == 0 or table.shape[1] == 0:
                    row.update(estimate=float("nan"), n_units=0, n_seeds=0, p=float("nan"))
                else:
                    row.update(contrast_statistics(table, test_set, tested=row["family"] != "descriptive"))
                rows.append(row)
    t3 = pd.DataFrame(rows)
    t3["p_adjusted"] = np.nan
    for family in ("primary", "curvature", "secondary"):
        member = (t3["family"] == family) & t3["p"].notna()
        t3.loc[member, "p_adjusted"] = benjamini_hochberg(t3.loc[member, "p"].tolist())
        t3.loc[t3["family"] == family, "family_size"] = int(member.sum())
    # margin per test set and contrast (loss_psnr only): max(MARGIN_DB, half the reference effect), the reference
    # counting only if its bootstrap interval lies above 0
    deltas = {}
    for _, test_set in test_sets:
        for contrast, reference in MARGIN_REFERENCE.items():
            ref = t3[(t3["test_set"] == test_set) & (t3["contrast"] == reference)
                     & (t3["measure"] == PRIMARY_MEASURE)].iloc[0]
            reliable = np.isfinite(ref.get("boot_low", np.nan)) and ref["boot_low"] > 0
            deltas[(test_set, contrast)] = max(MARGIN_DB, 0.5 * ref["estimate"]) if reliable else MARGIN_DB
    verdicts, nulls, margins = [], [], []
    for record in t3.to_dict("records"):
        delta = deltas.get((record["test_set"], record["contrast"])) if record["measure"] == PRIMARY_MEASURE else None
        margins.append(delta)
        if record["family"] == "descriptive" or not np.isfinite(record.get("p_adjusted", np.nan)):
            verdicts.append("")
            nulls.append("")
            continue
        verdicts.append(verdict(record, delta))
        nulls.append(null_verdict(record, delta) if record["contrast"] in NULL_CONTRASTS else "")
    t3["verdict"] = verdicts
    t3["null_verdict"] = nulls
    t3["delta"] = margins

    def cell(dataset: str, contrast: str, measure: str, test_set: str | None = None) -> dict:
        test_set = test_set or dataset
        hit = t3[(t3["test_set"] == test_set) & (t3["contrast"] == contrast) & (t3["measure"] == measure)]
        return hit.iloc[0].to_dict()

    # ---- primary outcome (a): robustness at no cost
    def guarded(dataset: str, contrast: str) -> tuple[str, bool]:
        """Verdict of a robustness contrast: a "yes" counts only with a higher absolute PSNR under shift."""
        v = cell(dataset, contrast, PRIMARY_MEASURE)["verdict"]
        absolute = cell(dataset, contrast, "abs_psnr_harder")
        gain = bool(np.isfinite(absolute.get("boot_low", np.nan)) and absolute["boot_low"] > 0)
        return ("undecided" if (v == "yes" and not gain) else v), gain

    claim_rows, dataset_verdict = [], {}
    for contrast in CLAIM_CONTRASTS:
        for dataset in DATASETS:
            if dataset in not_run:
                claim_rows.append({"contrast": contrast, "train_dataset": dataset, "primary_verdict": "not run"})
                continue
            primary = cell(dataset, contrast, PRIMARY_MEASURE)
            absolute = cell(dataset, contrast, "abs_psnr_harder")
            standard = cell(dataset, contrast, "psnr_trained")
            v = primary["verdict"]
            claim_verdict, gain = guarded(dataset, contrast)
            finite = all(np.isfinite(standard.get(k, np.nan)) for k in ("boot_low", "seed_low", "boot_high", "seed_high"))
            met = bool(finite and standard["boot_low"] > -MARGIN_STANDARD_TEST_DB
                       and standard["seed_low"] > -MARGIN_STANDARD_TEST_DB)
            violated = bool(finite and standard["estimate"] < -MARGIN_STANDARD_TEST_DB and standard["boot_high"] < 0
                            and standard["seed_high"] < 0)
            dataset_verdict[(contrast, dataset)] = (claim_verdict, met, violated)
            claim_rows.append({"contrast": contrast, "train_dataset": dataset, "primary_verdict": v,
                               "absolute_gain_under_shift": gain, "verdict_for_claim": claim_verdict,
                               "loss_estimate_db": primary["estimate"], "absolute_estimate_db": absolute["estimate"],
                               "standard_test_estimate_db": standard["estimate"], "standard_test_met": met,
                               "standard_test_violated": violated})
    def by_modality(values: dict, good: str, bad: str) -> dict:
        """A modality is `good` if a dataset is and none is `bad`; `bad` if one is and none is `good`."""
        result = {}
        for name, members in MODALITY_DATASETS.items():
            vs = [values[d] for d in members if d not in not_run]
            if good in vs and bad not in vs:
                result[name] = good
            elif bad in vs and good not in vs:
                result[name] = bad
            else:
                result[name] = "undecided"
        return result

    modality = {}
    for contrast in CLAIM_CONTRASTS:
        per_dataset = {d: dataset_verdict[(contrast, d)][0] for d in DATASETS if d not in not_run}
        for name, value in by_modality(per_dataset, "yes", "no").items():
            modality[(contrast, name)] = value
    count = lambda contrast, value: sum(1 for m in MODALITY_DATASETS if modality[(contrast, m)] == value)
    standard_met = all(v[1] for v in dataset_verdict.values())
    standard_violated = any(v[2] for v in dataset_verdict.values())
    cost = cost_condition(data)
    if all(count(c, "yes") >= 2 for c in CLAIM_CONTRASTS) and standard_met and cost["met"] is True:
        outcome = "holds"
    elif any(count(c, "no") >= 2 for c in CLAIM_CONTRASTS) or standard_violated:
        outcome = "fails"
    else:
        outcome = "partly"

    # ---- primary outcome (b), the mechanism inside one U-Net body: an effect where additive terms survive the
    # normalization (QU), none where they do not (N), and a difference between the two (M). MN is supporting.
    mechanism_rows, mechanism_dataset = [], {}
    for dataset in DATASETS:
        if dataset in not_run:
            mechanism_rows.append({"train_dataset": dataset, "mechanism": "not run"})
            continue
        acts, _ = guarded(dataset, "QU")
        null = cell(dataset, "N", PRIMARY_MEASURE)
        interaction = cell(dataset, "M", PRIMARY_MEASURE)
        supporting = cell(dataset, "MN", PRIMARY_MEASURE)
        if acts == "yes" and null["null_verdict"] == "null" and interaction["verdict"] == "yes":
            status = "supported"
        elif null["null_verdict"] == "effect" or acts == "no":
            status = "contradicted"
        else:
            status = "undecided"
        mechanism_dataset[dataset] = status
        mechanism_rows.append({"train_dataset": dataset, "mechanism": status, "QU_verdict": acts,
                               "QU_estimate_db": cell(dataset, "QU", PRIMARY_MEASURE)["estimate"],
                               "N_null_verdict": null["null_verdict"], "N_estimate_db": null["estimate"],
                               "N_margin_db": null["delta"], "M_verdict": interaction["verdict"],
                               "M_estimate_db": interaction["estimate"],
                               "supporting_MN_verdict": supporting["verdict"],
                               "supporting_MN_estimate_db": supporting["estimate"]})
    mechanism_modality = by_modality(mechanism_dataset, "supported", "contradicted")
    if sum(v == "supported" for v in mechanism_modality.values()) >= 2:
        mechanism_outcome = "holds"
    elif sum(v == "contradicted" for v in mechanism_modality.values()) >= 2:
        mechanism_outcome = "fails"
    else:
        mechanism_outcome = "partly"
    curvature = {d: null_class(cell(d, CURVATURE_CONTRAST, PRIMARY_MEASURE)) for d in DATASETS if d not in not_run}
    claim = {"outcome": outcome, "datasets_not_run": not_run,
             "mechanism_outcome": mechanism_outcome, "mechanism_by_modality": mechanism_modality,
             "curvature_by_dataset": curvature,
             "modality_verdicts": {f"{c}|{m}": v for (c, m), v in modality.items()},
             "standard_test_met_everywhere": standard_met, "standard_test_violated_somewhere": standard_violated,
             "cost": cost, "deltas": {f"{t}|{c}": v for (t, c), v in deltas.items()}}

    # ---- predictions
    t5 = None
    if predictions is not None:
        scored = []
        for record in predictions.to_dict("records"):
            observed = cell(record["dataset"], record["contrast"], PRIMARY_MEASURE)
            if record["contrast"] in GUARDED_CONTRASTS:
                observed["verdict"] = guarded(record["dataset"], record["contrast"])[0]
            v, result = score_prediction(record, observed)
            scored.append({**record, "observed_verdict": v, "estimate_db": observed["estimate"],
                           "boot_low": observed.get("boot_low"), "boot_high": observed.get("boot_high"),
                           "seed_low": observed.get("seed_low"), "seed_high": observed.get("seed_high"),
                           "margin_db": observed.get("delta"), "result": result})
        t5 = pd.DataFrame(scored)

    tables = {"T1_runs": t1, "T2_measures_by_arm": t2, "T3_contrasts": t3, "T4_claim": pd.DataFrame(claim_rows),
              "T4b_mechanism": pd.DataFrame(mechanism_rows), "T7_levels": t7,
              "T6_compute": compute_report(data, valid)}
    if t5 is not None:
        tables["T5_predictions"] = t5
        counts = t5.groupby(["explanation", "result"]).size().unstack(fill_value=0)
        # an explanation is revived only if every cell of its pattern is met and a benefit was seen where it says so
        revived = {}
        for explanation in REVIVAL_EXPLANATIONS:
            cells = t5[(t5["explanation"] == explanation) & (t5["contrast"] == CURVATURE_CONTRAST)]
            revived[explanation] = bool(len(cells) and (cells["result"] == "met").all() and (cells["sign"] == "+").any())
        counts["revived"] = [revived.get(e, "") for e in counts.index]
        tables["T5b_predictions_by_explanation"] = counts.reset_index()
    if data["diagnostics"]:
        tables.update(diagnostics_tables(data, valid, summaries))
    if "lr_selection" in data:
        tables["T9_lr_selection"] = lr_selection_table(data)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    manifest = {"protocol": PROTOCOL, "script_sha256": sha256_file(Path(__file__)),
                "predictions_sha256": sha256_file(predictions_path) if predictions_path else None,
                "predictions_addendum_sha256": sha256_file(addendum_path) if addendum_path else None,
                "manifests_seen": data["manifests_seen"],
                "numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0],
                "claim": claim, "valid_runs": len(valid), "planned_runs": len(planned_runs()),
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "tables": {name: hashlib.sha256((out / f"{name}.csv").read_bytes()).hexdigest() for name in tables}}
    (out / "analysis_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    return {"tables": tables, "claim": claim, "valid": valid}


def cost_condition(data: dict) -> dict:
    """No added cost: equal parameter counts, and time within the tolerance on the timing benchmark."""
    result = {"parameters_equal": None, "time_within_tolerance": None, "met": None, "details": []}
    counts = {}
    for (dataset, arm, _), record in data["runs"].items():
        counts.setdefault((dataset, arm), set()).add(record.get("n_parameters_generator"))
    equal = True
    for dataset in DATASETS:
        for first, reference, _ in (CONTRASTS[c][0] for c in CLAIM_CONTRASTS):
            a, b = counts.get((dataset, first), set()), counts.get((dataset, reference), set())
            if not a or not b or None in a | b:
                continue
            if a != b or len(a) != 1:
                equal = False
                result["details"].append(f"parameter counts differ: {dataset} {first} {sorted(a)} {reference} {sorted(b)}")
    result["parameters_equal"] = equal
    if "timing_benchmark" in data:
        bench = data["timing_benchmark"]
        within = True
        for (dataset, gpu), group in bench.groupby(["train_dataset", "gpu_model"]):
            median = group.groupby("arm")[["train_seconds_per_1000_updates", "inference_seconds_per_image"]].median()
            for first, reference, _ in (CONTRASTS[c][0] for c in CLAIM_CONTRASTS):
                if first in median.index and reference in median.index:
                    ratio = median.loc[first] / median.loc[reference]
                    if (np.abs(ratio - 1.0) > COST_TOLERANCE).any():
                        within = False
                        result["details"].append(f"time ratio outside tolerance: {dataset} {gpu} {first}/{reference} "
                                                 f"{ratio.round(4).to_dict()}")
        result["time_within_tolerance"] = within
        result["met"] = bool(equal and within)
    return result


def compute_report(data: dict, valid: set) -> pd.DataFrame:
    rows = []
    for (dataset, arm, seed), record in data["runs"].items():
        rows.append({"train_dataset": dataset, "arm": arm, "seed": seed,
                     "n_parameters_generator": record.get("n_parameters_generator"),
                     "train_gpu_hours": record.get("train_gpu_hours"),
                     "evaluation_gpu_hours": record.get("evaluation_gpu_hours"),
                     "inference_seconds_per_image": record.get("inference_seconds_per_image"),
                     "peak_memory_gb": record.get("peak_memory_gb"), "gpu_model": record.get("gpu_model"),
                     "learning_rate_multiplier": record.get("learning_rate_multiplier")})
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(["train_dataset", "arm"], sort=False)
    report = grouped.agg(runs=("seed", "count"), n_parameters_generator=("n_parameters_generator", "max"),
                         train_gpu_hours_mean=("train_gpu_hours", "mean"),
                         train_gpu_hours_total=("train_gpu_hours", "sum"),
                         evaluation_gpu_hours_total=("evaluation_gpu_hours", "sum"),
                         inference_seconds_per_image_mean=("inference_seconds_per_image", "mean"),
                         peak_memory_gb_max=("peak_memory_gb", "max"),
                         gpu_models=("gpu_model", lambda s: " ".join(sorted(set(map(str, s))))),
                         learning_rate_multipliers=("learning_rate_multiplier",
                                                    lambda s: " ".join(sorted(set(map(str, s)))))).reset_index()
    if "lr_selection" in data:
        tuning = data["lr_selection"].groupby(["train_dataset", "arm"])["gpu_hours"].agg(["sum", "count"])
        tuning.columns = ["lr_tuning_gpu_hours", "lr_tuning_runs"]
        report = report.merge(tuning.reset_index(), on=["train_dataset", "arm"], how="left")
    return report


def selected_multiplier(group: pd.DataFrame) -> float:
    """The candidate with the highest validation PSNR averaged over the arms of the family (ties: the smaller)."""
    mean = group.groupby("multiplier")["validation_psnr_db"].mean()
    best = mean.max()
    return float(min(m for m, v in mean.items() if v == best))


def lr_selection_table(data: dict) -> pd.DataFrame:
    frame = data["lr_selection"]
    rows = []
    for dataset in DATASETS:
        for family, arms in LR_FAMILIES.items():
            group = frame[(frame["train_dataset"] == dataset) & (frame["arm"].isin(arms))]
            if group.empty:
                continue
            chosen = selected_multiplier(group)
            used = {float(r.get("learning_rate_multiplier", "nan")) for (d, a, _), r in data["runs"].items()
                    if d == dataset and a in arms}
            own_best = {arm: float(g.set_index("multiplier")["validation_psnr_db"].idxmax())
                        for arm, g in group.groupby("arm")}
            # the planned candidates: the three multipliers, and one more if the best of the three is at the edge
            tried = {arm: sorted(float(m) for m in g["multiplier"]) for arm, g in group.groupby("arm")}
            planned = list(LR_CANDIDATES)
            core = group[group["multiplier"].isin(LR_CANDIDATES)]
            if not core.empty and selected_multiplier(core) in LR_EXTENSION:
                planned.append(LR_EXTENSION[selected_multiplier(core)])
            rows.append({"train_dataset": dataset, "family": family, "arms": " ".join(arms),
                         "selected_multiplier": chosen,
                         "multipliers_used_by_runs": " ".join(f"{u:g}" for u in sorted(used)),
                         "runs_use_selected": used == {chosen}, "tuning_runs": int(len(group)),
                         "tuning_as_planned": set(tried) == set(arms) and all(v == sorted(planned)
                                                                              for v in tried.values()),
                         "tuning_gpu_hours": float(group["gpu_hours"].sum()),
                         "best_multiplier_per_arm": json.dumps(own_best, sort_keys=True),
                         "arms_agree": len(set(own_best.values())) == 1})
    return pd.DataFrame(rows)


def diagnostics_tables(data: dict, valid: set, summaries: dict) -> dict:
    """Stored explanation quantities: means per arm, planned contrasts over seeds, and the planned association."""
    frames = []
    for key, frame in data["diagnostics"].items():
        if key in valid:
            frames.append(frame.assign(train_dataset=key[0], arm=key[1], seed=key[2]))
    if not frames:
        return {}
    full = pd.concat(frames, ignore_index=True)
    full["band"] = full["band"].fillna("")
    full["site"] = full["site"].fillna("")
    index = ["train_dataset", "arm", "checkpoint", "quantity", "site", "band"]
    grouped = full.groupby(index, sort=False)["value"]
    t8 = grouped.agg(mean="mean", sd_seeds=lambda s: s.std(ddof=1), seeds="count").reset_index()
    final = full[full["checkpoint"] == full["checkpoint"].max()]
    rows = []
    for dataset in DATASETS:
        for contrast in ("Q1", "Q2", "QU", "N", "Q3"):
            first, reference, _ = CONTRASTS[contrast][0]
            part = final[(final["train_dataset"] == dataset) & (final["quantity"] == "noise_gain")
                         & (final["site"] == "end_to_end")]
            for band, group in part.groupby("band"):
                wide = group.pivot_table(index="seed", columns="arm", values="value")
                if first not in wide or reference not in wide:
                    continue
                difference = (wide[reference] - wide[first]).dropna().to_numpy()    # positive: first arm passes less
                low, high = seed_level_interval(difference)
                rows.append({"train_dataset": dataset, "contrast": contrast, "quantity": "noise_gain",
                             "band": band, "reduction_mean": float(difference.mean()) if difference.size else np.nan,
                             "seed_low": low, "seed_high": high, "seeds": int(difference.size)})
    t8b = pd.DataFrame(rows)
    rows = []
    for dataset in DATASETS:
        gain = final[(final["train_dataset"] == dataset) & (final["quantity"] == "noise_gain")
                     & (final["site"] == "end_to_end") & (final["band"] == "total")]
        pairs = [(r.arm, r.value, summaries[((dataset, r.arm, r.seed), dataset)]["loss_psnr"])
                 for r in gain.itertuples()]
        if len(pairs) < 4:
            continue
        frame = pd.DataFrame(pairs, columns=["arm", "gain", "loss"])
        centred = frame[["gain", "loss"]] - frame.groupby("arm")[["gain", "loss"]].transform("mean")
        rows.append({"train_dataset": dataset, "runs": len(frame),
                     "spearman_gain_loss": spearman(frame["gain"], frame["loss"]),
                     "spearman_within_arm": spearman(centred["gain"], centred["loss"])})
    return {"T8_diagnostics": t8, "T8b_noise_gain_contrasts": t8b, "T8c_noise_gain_and_loss": pd.DataFrame(rows)}


# ------------------------------------------------------------------------------------------------ predictions


def thresholds() -> dict:
    return {name: math.sqrt(ANCHORS["jsrt_bone"][prop] * ANCHORS["lodopab_ct_exploratory"][prop])
            for name, (prop, _) in PROPERTY_EXPLANATIONS.items()}


def property_sign(explanation: str, value: float) -> tuple[str, bool]:
    """Predicted sign of the curvature contrast under a property explanation, and whether it is borderline."""
    _, side = PROPERTY_EXPLANATIONS[explanation]
    tau = thresholds()[explanation]
    helps = value > tau if side == "above" else value < tau
    borderline = max(value / tau, tau / value) < BORDERLINE_FACTOR
    return ("+" if helps else "0"), bool(borderline)


def level_factor(level: str) -> float:
    return float(level.split("_")[-1].lstrip("x"))


def augmentation_covers(dataset: str, row: dict) -> tuple[bool, dict]:
    """Whether the Gaussian augmentation of arms 3 and 4 covers the unseen harder levels of a dataset.

    Covered means: zero-mean test noise, near-white, and a mean amplitude over the harder levels inside the
    augmentation range. Noise datasets use the measured input residual (spectrum and standard deviation, scaled
    by the level factors); the radiograph dataset uses the first-order standard deviation of the fixed detector
    model at the median target grey level, and is white by construction.
    """
    spec = DATASETS[dataset]
    if NOISY_TRAINING_INPUT[dataset]:
        white = float(row["residual_share_1_4_1_2"]) >= WHITE_SHARE_MIN
        amplitude = float(np.mean([level_factor(lv) for lv in spec["harder"]])) * float(row["input_residual_std"])
    else:
        white = True
        p = RADIOGRAPH_MAX_LINE_INTEGRAL * float(row["target_p50"]) / 255.0
        sigma = [(255.0 / RADIOGRAPH_MAX_LINE_INTEGRAL) * math.sqrt(math.exp(p) / (level_factor(lv) * RADIOGRAPH_PHOTONS))
                 for lv in spec["harder"]]
        amplitude = float(np.mean(sigma))
    zero_mean = ZERO_MEAN_TEST_NOISE[dataset]
    covered = bool(zero_mean and white and amplitude <= AUGMENTATION_SIGMA_MAX)
    return covered, {"zero_mean": zero_mean, "near_white": bool(white), "amplitude": amplitude}


def expected_rows() -> set:
    """The (contrast, explanation) pairs a complete set of predictions holds for one dataset."""
    return {(c, EXPECTATION) for c in TESTED_CONTRASTS} | {(CURVATURE_CONTRAST, e) for e in REVIVAL_EXPLANATIONS}


def predict(properties: pd.DataFrame, datasets: list[str] | None = None) -> pd.DataFrame:
    """Predictions for every dataset in the table, from the measured properties.

    For each tested contrast: the protocol's expectation. For the curvature contrast in addition: the sign each
    of the first paper's explanations would need (revival pattern).
    """
    table = properties.set_index("dataset")
    for anchor, values in ANCHORS.items():                       # the reference tasks in the table are the fixed ones
        for prop, fixed in values.items():
            if anchor not in table.index or not math.isclose(float(table.loc[anchor, prop]), fixed, rel_tol=2e-6):
                raise Refusal(f"reference task {anchor}: {prop} differs from the value fixed with the protocol")
    tau = thresholds()
    rows = []
    for dataset in DATASETS:
        if dataset not in table.index or (datasets and dataset not in datasets):
            continue
        row = table.loc[dataset].to_dict()
        covered, detail = augmentation_covers(dataset, row)
        common = {"dataset": dataset, "explanation": EXPECTATION, "role": "expected", "property": "", "value": "",
                  "threshold": "", "borderline": ""}
        rows.append({**common, "contrast": "Q1", "sign": "+",
                     "basis": "additive terms survive the normalization: the scaling acts"})
        rows.append({**common, "contrast": "Q2", "sign": "0" if covered else "+",
                     "basis": "augmentation covers the unseen levels" if covered else
                              "augmentation does not cover the unseen levels",
                     "property": "zero_mean;near_white;mean_amplitude",
                     "value": f"{int(detail['zero_mean'])};{int(detail['near_white'])};{detail['amplitude']:.6g}",
                     "threshold": f"1;1;{AUGMENTATION_SIGMA_MAX:g}"})
        rows.append({**common, "contrast": "QU", "sign": "+",
                     "basis": "convolution biases survive the channel-wise normalization: the scaling acts"})
        rows.append({**common, "contrast": "N", "sign": "0",
                     "basis": "the next normalization absorbs the scaling: no difference expected"})
        rows.append({**common, "contrast": "M", "sign": "+",
                     "basis": "one U-Net body: the scaling helps where additive terms survive, not where they do not"})
        rows.append({**common, "contrast": "MN", "sign": "+",
                     "basis": "supporting: the effect in NAFNet exceeds the effect in the instance-normalization U-Net"})
        rows.append({**common, "contrast": "Q3", "sign": "0",
                     "basis": "curvature benefit not confirmed in the first paper's replication: "
                              "no difference beyond the margin"})
        revival = {**common, "contrast": "Q3", "role": "revival pattern"}
        for explanation in REVIVAL_EXPLANATIONS:
            if explanation in PROPERTY_EXPLANATIONS:
                prop, side = PROPERTY_EXPLANATIONS[explanation]
                sign, borderline = property_sign(explanation, float(row[prop]))
                rows.append({**revival, "explanation": explanation, "sign": sign,
                             "basis": f"benefit {side} the threshold", "property": prop,
                             "value": f"{float(row[prop]):.6g}", "threshold": f"{tau[explanation]:.6g}",
                             "borderline": str(borderline)})
            else:
                noisy = NOISY_TRAINING_INPUT[dataset]
                rows.append({**revival, "explanation": explanation, "sign": "+" if noisy else "0",
                             "basis": "training inputs are noisy" if noisy else "training inputs are not noisy",
                             "property": "task type"})
    columns = ["dataset", "contrast", "explanation", "role", "sign", "basis", "property", "value", "threshold",
               "borderline"]
    frame = pd.DataFrame(rows, columns=columns)
    frame["c"] = frame["contrast"].map({c: i for i, c in enumerate(TESTED_CONTRASTS)})
    frame["e"] = frame["explanation"].map({e: i for i, e in enumerate(EXPLANATIONS)})
    return frame.sort_values(["dataset", "c", "e"]).drop(columns=["c", "e"]).reset_index(drop=True)


def check_predictions(frame: pd.DataFrame, where: str) -> list[str]:
    """Every row must follow the fixed rule (the sign recomputed from the recorded value), and be complete."""
    problems = []
    for record in frame.to_dict("records"):
        contrast, explanation, sign = record["contrast"], record["explanation"], record["sign"]
        wrong = False
        if record["dataset"] not in DATASETS or (contrast, explanation) not in expected_rows() \
                or sign not in ("+", "0") or record.get("role") != ("expected" if explanation == EXPECTATION
                                                                    else "revival pattern"):
            problems.append(f"{where}: unknown entry {record}")
            continue
        if explanation in PROPERTY_EXPLANATIONS:
            wrong = property_sign(explanation, float(record["value"]))[0] != sign
        elif explanation == "input_noise":
            wrong = sign != ("+" if NOISY_TRAINING_INPUT[record["dataset"]] else "0")
        elif contrast in ("Q1", "QU", "M", "MN"):
            wrong = sign != "+"
        elif contrast in NULL_CONTRASTS:
            wrong = sign != "0"
        elif contrast == "Q2":
            zero_mean, white, amplitude = str(record["value"]).split(";")
            covered = zero_mean == "1" and white == "1" and float(amplitude) <= AUGMENTATION_SIGMA_MAX
            wrong = sign != ("0" if covered else "+") or (zero_mean == "1") != ZERO_MEAN_TEST_NOISE[record["dataset"]]
        if wrong:
            problems.append(f"{where}: sign does not follow the rule: {record}")
    for dataset, group in frame.groupby("dataset"):
        pairs = list(zip(group["contrast"], group["explanation"]))
        if set(pairs) != expected_rows() or len(pairs) != len(expected_rows()):
            problems.append(f"{where}: predictions for {dataset} are incomplete or repeated")
    return problems


def load_predictions(path: Path, addendum: Path | None, check_hash: bool) -> pd.DataFrame:
    if not path.is_file():
        raise Refusal(f"missing predictions file {path}")
    if check_hash and sha256_file(path) != PREDICTIONS_SHA256:
        raise Refusal("the predictions file is not the one fixed with the protocol")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    problems = check_predictions(frame, path.name)
    if addendum is not None:
        extra = pd.read_csv(addendum, dtype=str, keep_default_na=False)
        problems += check_predictions(extra, addendum.name)
        if set(extra["dataset"]) & set(frame["dataset"]):
            problems.append(f"{addendum.name}: an addendum cannot restate a dataset of the fixed predictions")
        frame = pd.concat([frame, extra], ignore_index=True)
    if problems:
        raise Refusal("\n".join(problems))
    return frame


# ------------------------------------------------------------------------------------------------ self-test


def _synthetic_tree(root: Path, effects: dict, *, noise: float = 0.05, trained_penalty: dict | None = None,
                    images_per_unit: int = 2, extras: bool = False) -> None:
    """Synthetic metric tables for the whole design with known benefits (dB) on the harder levels.

    effects[(dataset, arm)] is added to the PSNR of every harder level; trained_penalty[(dataset, arm)] is
    subtracted at the trained level. Unit and seed effects are shared by all arms (paired design).
    With extras, every optional item is written too: a task measure that gains 0.01 per dB of benefit, a noise
    gain that falls by 0.2 per dB of benefit, and tuning runs whose best candidate is the multiplier 1.
    """
    trained_penalty = trained_penalty or {}
    registry, items = [], []
    for dataset, spec in DATASETS.items():
        tests = {dataset: spec, **{n: s for n, s in EXTERNAL.items() if s["train_dataset"] == dataset}}
        for arm in ARMS:
            for seed in SEEDS:
                folder = run_dir(root, dataset, arm, seed)
                folder.mkdir(parents=True, exist_ok=True)
                hashes = {}
                for test_set, tspec in tests.items():
                    n_units = tspec.get("units") or 12
                    unit_effect = np.random.Generator(np.random.PCG64(hash_int(test_set))).normal(0.0, 1.0, n_units)
                    seed_effect = np.random.Generator(np.random.PCG64(hash_int(f"{test_set}|{seed}"))).normal(0, 0.1)
                    rng = np.random.Generator(np.random.PCG64(hash_int(f"{test_set}|{arm}|{seed}")))
                    levels = [(tspec["trained"], 0, 1)] + [(lv, i + 1, 2) for i, lv in enumerate(tspec["harder"])]
                    levels += [(lv, -1, 1) for lv in tspec["easier"]]
                    parts = []
                    for level, step, replicates in levels:
                        u, image, replicate = (a.ravel() for a in np.meshgrid(
                            np.arange(n_units), np.arange(images_per_unit), np.arange(replicates), indexing="ij"))
                        psnr = 34.0 + unit_effect[u] + seed_effect - 2.0 * max(step, 0) + 0.5 * (step < 0)
                        psnr = psnr + (effects.get((dataset, arm), 0.0) if step > 0 else 0.0)
                        psnr = psnr - (trained_penalty.get((dataset, arm), 0.0) if step == 0 else 0.0)
                        psnr = psnr + rng.normal(0.0, noise, psnr.size)
                        identity = 30.0 + unit_effect[u] - 4.0 * max(step, 0) + 2.0 * (step < 0)
                        ssim = 1.0 / (1.0 + np.exp(-(psnr - 28.0) / 4.0))
                        parts.append(pd.DataFrame({
                            "source_unit_id": [f"u{a:03d}_i{b}__{level}_r{c}" for a, b, c in zip(u, image, replicate)],
                            "patient_id": [f"u{a:03d}" for a in u], "level": level, "replicate": replicate,
                            "psnr_db": psnr, "ssim": ssim, "ms_ssim": np.minimum(1.0, ssim + 0.02),
                            "psnr_db_input": identity,
                            "ssim_input": 1.0 / (1.0 + np.exp(-(identity - 28.0) / 4.0)),
                            "ms_ssim_input": 1.0 / (1.0 + np.exp(-(identity - 27.0) / 4.0))}))
                    pd.concat(parts, ignore_index=True).to_csv(folder / f"metrics__{test_set}.csv", index=False)
                    hashes[test_set] = tspec["test_manifest_sha256"] or "synthetic"
                    if extras:
                        task_rng = np.random.Generator(np.random.PCG64(hash_int(f"task|{test_set}|{arm}|{seed}")))
                        task = [{"patient_id": f"u{a:03d}", "level": level,
                                 "value": 0.9 - 0.02 * step + 0.001 * unit_effect[a] + task_rng.normal(0.0, 0.002)
                                          + (0.01 * effects.get((dataset, arm), 0.0) if step > 0 else 0.0)}
                                for level, step, _ in levels if step >= 0 for a in range(n_units)]
                        pd.DataFrame(task).to_csv(folder / f"task__{test_set}.csv", index=False)
                if extras:
                    stored_rng = np.random.Generator(np.random.PCG64(hash_int(f"stored|{dataset}|{arm}|{seed}")))
                    passed = 1.0 - 0.2 * effects.get((dataset, arm), 0.0)
                    stored = [{"checkpoint": update, "quantity": "noise_gain", "site": "end_to_end", "band": band,
                               "value": share * (passed if update else 1.0) + stored_rng.normal(0.0, 0.005)}
                              for update in (0, UPDATE_BUDGET) for band, share in (("total", 1.0), ("1/4-1/2", 0.4))]
                    stored.append({"checkpoint": UPDATE_BUDGET, "quantity": "activation_rms",
                                   "site": "encoder.0.first", "band": "", "value": 1.0})
                    pd.DataFrame(stored).to_csv(folder / "diagnostics.csv", index=False)
                (folder / "run.json").write_text(json.dumps({
                    "train_dataset": dataset, "arm": arm, "seed": seed, "updates_done": UPDATE_BUDGET,
                    "train_manifest_sha256": spec["train_manifest_sha256"] or "synthetic", "test_manifest_sha256": hashes,
                    "n_parameters_generator": 1000, "train_gpu_hours": 3.0, "evaluation_gpu_hours": 0.3,
                    "inference_seconds_per_image": 0.05, "peak_memory_gb": 12.0, "gpu_model": "synthetic",
                    "learning_rate_multiplier": 1.0}))
                registry.append({"train_dataset": dataset, "arm": arm, "seed": seed, "status": "completed",
                                 "reason": ""})
    for item in OPTIONAL_ITEMS:
        available = extras or item.startswith("external:") or item == "timing_benchmark"
        items.append({"item": item, "status": "available" if available else "not_available",
                      "reason": "" if available else "not part of the synthetic test"})
    pd.DataFrame(registry).to_csv(root / "run_registry.csv", index=False)
    pd.DataFrame(items).to_csv(root / "evaluation_registry.csv", index=False)
    if extras:
        tuning = [{"train_dataset": d, "arm": a, "multiplier": m, "validation_psnr_db": 30.0 + bonus, "gpu_hours": 0.5}
                  for d in DATASETS for a in ARMS for m, bonus in zip(LR_CANDIDATES, (0.0, 0.5, 0.2))]
        pd.DataFrame(tuning).to_csv(root / "lr_selection.csv", index=False)
    bench = [{"train_dataset": d, "gpu_model": "synthetic", "arm": a, "repeat": r,
              "train_seconds_per_1000_updates": 100.0, "inference_seconds_per_image": 0.05}
             for d in DATASETS for a in ARMS for r in range(3)]
    pd.DataFrame(bench).to_csv(root / "timing_benchmark.csv", index=False)


def hash_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:6], "big")


def _set_registry(root: Path, key: tuple, status: str, reason: str) -> None:
    frame = pd.read_csv(root / "run_registry.csv", dtype=str, keep_default_na=False)
    hit = (frame["train_dataset"] == key[0]) & (frame["arm"] == key[1]) & (frame["seed"] == str(key[2]))
    frame.loc[hit, ["status", "reason"]] = [status, reason]
    frame.to_csv(root / "run_registry.csv", index=False)


def selftest() -> None:
    done = []
    real_rows = {name: spec.pop("rows", None) for name, spec in {**DATASETS, **EXTERNAL}.items()}

    def ok(name: str, condition: bool) -> None:
        if not condition:
            raise AssertionError(name)
        done.append(name)

    # -- Benjamini-Hochberg against a hand-computed case and its defining properties
    adjusted = benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    ok("bh hand case", np.allclose(adjusted, [0.02, 0.04, 0.04, 0.02]))
    ok("bh monotone and bounded", benjamini_hochberg([0.5, 0.9, 0.99]) == sorted(benjamini_hochberg([0.5, 0.9, 0.99]))
       and max(benjamini_hochberg([0.9, 0.99])) <= 1.0)
    ok("bh single test unchanged", benjamini_hochberg([0.03]) == [0.03])

    # -- Wilcoxon: closed forms, and the exact distribution by brute force (with ties)
    ok("wilcoxon all positive n=8", abs(wilcoxon_signed_rank(np.arange(1, 9.0))["p"] - 2 / 256) < 1e-15)
    ok("wilcoxon one small negative n=8",
       abs(wilcoxon_signed_rank(np.array([-1.0, 2, 3, 4, 5, 6, 7, 8]))["p"] - 4 / 256) < 1e-15)
    rng = np.random.default_rng(7)
    for trial in range(6):
        x = np.round(rng.normal(0.3, 1.0, 9), 1 if trial % 2 else 3)        # one decimal gives ties
        x = x[x != 0]
        ranks = midranks(np.abs(x))
        observed = ranks[x > 0].sum()
        sums = np.array([sum(r for r, s in zip(ranks, signs) if s) for signs in
                         itertools.product((0, 1), repeat=x.size)])
        brute = min(1.0, 2 * min(np.mean(sums <= observed + 1e-9), np.mean(sums >= observed - 1e-9)))
        ok(f"wilcoxon brute force {trial}", abs(wilcoxon_signed_rank(x)["p"] - brute) < 1e-12)
    ok("wilcoxon zeros dropped", wilcoxon_signed_rank(np.array([0.0, 0.0, 1.0, 2.0, 3.0]))["n"] == 3)
    ok("rank biserial", abs(wilcoxon_signed_rank(np.array([1.0, 2, 3, -4]))["rank_biserial"] - 0.2) < 1e-12)
    ok("midranks", midranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0])

    # -- crossed bootstrap: the count formula against explicit resampling, and a known interval
    table = rng.normal(0.0, 1.0, (7, 4))
    counts_u = rng.multinomial(7, np.full(7, 1 / 7), size=50)
    counts_s = rng.multinomial(4, np.full(4, 1 / 4), size=50)
    explicit = [table[np.repeat(np.arange(7), cu)][:, np.repeat(np.arange(4), cs)].mean()
                for cu, cs in zip(counts_u, counts_s)]
    formula = np.einsum("bu,us,bs->b", counts_u.astype(float), table, counts_s.astype(float)) / 28
    ok("bootstrap count formula", np.allclose(explicit, formula))
    wide = rng.normal(1.0, 1.0, (400, 1)) @ np.ones((1, 5))                 # no seed variance: sd of the mean 0.05
    low, high = crossed_bootstrap(wide, "selftest")
    ok("bootstrap interval width", abs((high - low) - 2 * 1.96 * wide[:, 0].std() / 20) < 0.02)
    ok("bootstrap reproducible", crossed_bootstrap(wide, "selftest") == (low, high))
    ok("bootstrap label changes the draw", crossed_bootstrap(wide, "other") != (low, high))
    covered = 0
    for trial in range(200):                                                 # coverage with unit and seed variance
        r = np.random.default_rng(1000 + trial)
        sample = 0.5 + r.normal(0, 1.0, (30, 1)) + r.normal(0, 0.2, (1, 5)) + r.normal(0, 0.3, (30, 5))
        l, h = crossed_bootstrap(sample, f"coverage{trial}", resamples=1000)
        covered += l <= 0.5 <= h
    ok("bootstrap coverage between 0.88 and 0.99", 0.88 <= covered / 200 <= 0.99)

    # -- seed-level interval against the closed form for five values
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    low, high = seed_level_interval(values)
    ok("seed interval", abs(low - (3 - 2.7764 * math.sqrt(2.5 / 5))) < 1e-9 and abs(high + low - 6) < 1e-9)
    ok("seed interval needs three seeds", all(np.isnan(seed_level_interval(values[:2]))))
    ok("spearman", abs(spearman(np.array([1.0, 2, 3, 4]), np.array([10.0, 20, 40, 30])) - 0.8) < 1e-12)

    # -- verdict rule
    base = {"boot_low": 0.2, "boot_high": 0.9, "seed_low": 0.1, "seed_high": 1.0, "p_adjusted": 0.01}
    ok("verdict yes", verdict(base, 0.5) == "yes")
    ok("verdict needs the test", verdict({**base, "p_adjusted": 0.2}, 0.5) == "undecided")
    ok("verdict needs both intervals", verdict({**base, "seed_low": -0.1}, 0.5) == "undecided")
    null = {"boot_low": -0.1, "boot_high": 0.2, "seed_low": -0.2, "seed_high": 0.3, "p_adjusted": 0.8}
    ok("verdict no", verdict(null, 0.5) == "no")
    ok("verdict no needs delta", verdict(null, None) == "undecided" and verdict(null, 0.25) == "undecided")
    ok("null verdict", null_verdict(null, 0.5) == "null" and null_verdict(null, 0.25) == "undecided"
       and null_verdict(base, 0.5) == "effect" and null_verdict({**base, "p_adjusted": 0.3}, 0.5) == "undecided"
       and null_verdict({**base, "boot_high": 0.4, "seed_high": 0.45}, 0.5) == "null"       # inside the margin
       and null_verdict({"boot_low": -0.9, "boot_high": -0.2, "seed_low": -1.0, "seed_high": -0.1,
                         "p_adjusted": 0.01}, 0.5) == "effect")

    # -- the whole chain on synthetic tables with known effects
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "runs", Path(tmp) / "out"
        effects = {}
        for dataset in DATASETS:
            effects[(dataset, "nafnetscal")] = 1.0                                   # Q1: +1.0 dB everywhere
            effects[(dataset, "lnunetscal")] = 0.9                                   # QU: +0.9 dB everywhere
            effects[(dataset, "r0")] = effects[(dataset, "r1reduced")] = 1.2         # Q3: 0; D3: 1.2, margin 0.6
            effects[(dataset, "nafnetaug")] = 0.8                                    # D2: 0.8, margin 0.4
            effects[(dataset, "nafnetscalaug")] = 0.8 + (0.6 if DATASETS[dataset]["modality"] == "CT" else 0.0)
            # "innormscal" has no effect: the predicted null
        _synthetic_tree(root, effects)
        result = analyse(root, out, None, check_predictions_hash=False)
        t3 = result["tables"]["T3_contrasts"]
        pick = lambda d, c, m=PRIMARY_MEASURE, t=None: t3[(t3["test_set"] == (t or d)) & (t3["contrast"] == c)
                                                          & (t3["measure"] == m)].iloc[0]
        for dataset in DATASETS:
            ct = DATASETS[dataset]["modality"] == "CT"
            ok(f"Q1 recovered {dataset}", abs(pick(dataset, "Q1")["estimate"] - 1.0) < 0.03
               and pick(dataset, "Q1")["verdict"] == "yes")
            ok(f"Q2 recovered {dataset}", abs(pick(dataset, "Q2")["estimate"] - (0.6 if ct else 0.0)) < 0.03
               and pick(dataset, "Q2")["verdict"] == ("yes" if ct else "no"))
            ok(f"Q3 null {dataset}", abs(pick(dataset, "Q3")["estimate"]) < 0.03 and pick(dataset, "Q3")["verdict"] == "no")
            ok(f"margins {dataset}", abs(result["claim"]["deltas"][f"{dataset}|Q3"] - 0.6) < 0.03
               and abs(result["claim"]["deltas"][f"{dataset}|QU"] - 0.6) < 0.03
               and abs(result["claim"]["deltas"][f"{dataset}|Q1"] - 0.4) < 0.03
               and abs(result["claim"]["deltas"][f"{dataset}|N"] - 0.45) < 0.03)
            ok(f"scaling in the layer-normalized U-Net {dataset}", abs(pick(dataset, "QU")["estimate"] - 0.9) < 0.03
               and pick(dataset, "QU")["verdict"] == "yes" and pick(dataset, "QU")["family"] == "primary")
            ok(f"predicted null {dataset}", abs(pick(dataset, "N")["estimate"]) < 0.03
               and pick(dataset, "N")["null_verdict"] == "null")
            ok(f"mechanism contrast inside the U-Net {dataset}", abs(pick(dataset, "M")["estimate"] - 0.9) < 0.04
               and pick(dataset, "M")["verdict"] == "yes" and int(pick(dataset, "M")["n_seeds"]) == 5)
            ok(f"supporting contrast {dataset}", abs(pick(dataset, "MN")["estimate"] - 1.0) < 0.04
               and pick(dataset, "MN")["verdict"] == "yes" and pick(dataset, "MN")["family"] == "secondary")
            ok(f"M is QU minus N and MN is Q1 minus N {dataset}",
               abs(pick(dataset, "M")["estimate"] - pick(dataset, "QU")["estimate"] + pick(dataset, "N")["estimate"]) < 1e-9
               and abs(pick(dataset, "MN")["estimate"] - pick(dataset, "Q1")["estimate"]
                       + pick(dataset, "N")["estimate"]) < 1e-9
               and pick(dataset, "M")["family"] == pick(dataset, "N")["family"] == "primary")
            ok(f"absolute measure {dataset}", abs(pick(dataset, "Q1", "abs_psnr_harder")["estimate"] - 1.0) < 0.03)
            ok(f"standard test {dataset}", abs(pick(dataset, "Q1", "psnr_trained")["estimate"]) < 0.03)
        ok("family sizes", int(pick("ct2xr_bone", "Q1")["family_size"]) == 5 * len(DATASETS) == 20
           and int(pick("ct2xr_bone", "Q3")["family_size"]) == len(DATASETS)
           and pick("ct2xr_bone", "Q3")["family"] == "curvature"
           # secondary: 7 contrasts x 3 measures x 4 datasets, MN on the primary measure, 7 contrasts x 4 external sets
           and int(pick("ct2xr_bone", "MN")["family_size"]) == 7 * 3 * 4 + 4 + 7 * 4)
        ok("mechanism holds", result["claim"]["mechanism_outcome"] == "holds"
           and set(result["claim"]["mechanism_by_modality"].values()) == {"supported"})
        ok("external set analysed", pick("ct2xr_bone", "Q1", t="jsrt_bone_anchor")["family"] == "secondary"
           and abs(pick("ct2xr_bone", "Q1", t="jsrt_bone_anchor")["estimate"] - 1.0) < 0.03)
        ok("claim fails when Q2 is no in two modalities", result["claim"]["outcome"] == "fails")
        ok("all runs valid", len(result["valid"]) == len(planned_runs()))
        first = {n: (out / f"{n}.csv").read_bytes() for n in result["tables"]}
        analyse(root, out, None, check_predictions_hash=False)
        ok("tables reproducible byte for byte", all((out / f"{n}.csv").read_bytes() == b for n, b in first.items()))

        # predictions are scored against the verdicts
        anchors = [{"dataset": name, **values} for name, values in ANCHORS.items()]
        measured = pd.DataFrame(anchors + [
            {"dataset": "ct2xr_bone", "input_residual_over_range": 0.06, "target_share_1_8_1_4": 0.008,
             "delta_rel_patches_mean": 0.24, "residual_share_1_4_1_2": 0.01, "input_residual_std": 15.0,
             "target_p50": 149.0},
            {"dataset": "m4raw_denoise", "input_residual_over_range": 0.03, "target_share_1_8_1_4": 0.06,
             "delta_rel_patches_mean": 0.44, "residual_share_1_4_1_2": 0.63, "input_residual_std": 7.6,
             "target_p50": 30.0},
            {"dataset": "mayo_ldct_abdomen", "input_residual_over_range": 0.04, "target_share_1_8_1_4": 0.04,
             "delta_rel_patches_mean": 0.41, "residual_share_1_4_1_2": 0.42, "input_residual_std": 9.9,
             "target_p50": 0.0},
            {"dataset": "mayo_ldct_chest", "input_residual_over_range": 0.03, "target_share_1_8_1_4": 0.02,
             "delta_rel_patches_mean": 0.3, "residual_share_1_4_1_2": 0.3, "input_residual_std": 9.0,
             "target_p50": 100.0}])
        # fixed predictions for two datasets; the other two take theirs from an addendum (prepared after fixing)
        predict(measured, ["ct2xr_bone", "mayo_ldct_abdomen"]).to_csv(Path(tmp) / "predictions.csv", index=False)
        predict(measured, ["m4raw_denoise", "mayo_ldct_chest"]).to_csv(Path(tmp) / "addendum.csv", index=False)
        try:
            analyse(root, out, Path(tmp) / "predictions.csv", check_predictions_hash=False)
            ok("refuses a dataset that was run without predictions", False)
        except Refusal as refusal:
            ok("refuses a dataset that was run without predictions",
               "m4raw_denoise" in str(refusal) and "mayo_ldct_chest" in str(refusal))
        scored = analyse(root, out, Path(tmp) / "predictions.csv", check_predictions_hash=False,
                         addendum_path=Path(tmp) / "addendum.csv")["tables"]["T5_predictions"]
        result_of = lambda d, c, e: scored[(scored["dataset"] == d) & (scored["contrast"] == c)
                                           & (scored["explanation"] == e)]["result"].item()
        ok("predictions scored", result_of("ct2xr_bone", "Q1", EXPECTATION) == "confirmed"          # + and yes
           and result_of("ct2xr_bone", "QU", EXPECTATION) == "confirmed"                            # + and yes
           and result_of("ct2xr_bone", "MN", EXPECTATION) == "confirmed"                            # + and yes
           and result_of("ct2xr_bone", "N", EXPECTATION) == "confirmed"                             # 0 and null
           and result_of("ct2xr_bone", "M", EXPECTATION) == "confirmed"                             # + and yes
           and result_of("ct2xr_bone", "Q3", EXPECTATION) == "confirmed"                            # 0 and null
           and result_of("ct2xr_bone", "Q3", "intensity_range") == "not met"                        # + and null
           and result_of("ct2xr_bone", "Q3", "input_noise") == "met"                                # 0 and null
           and result_of("ct2xr_bone", "Q2", EXPECTATION) == "confirmed"                            # 0 and no
           and result_of("m4raw_denoise", "Q2", EXPECTATION) == "not confirmed"                     # + and no
           and len(scored) == 4 * len(expected_rows()))
        ok("a dataset prepared after fixing is scored from the addendum",
           result_of("mayo_ldct_chest", "M", EXPECTATION) == "confirmed"                            # + and yes
           and result_of("mayo_ldct_chest", "N", EXPECTATION) == "confirmed"                        # 0 and null
           and result_of("mayo_ldct_chest", "Q3", "input_noise") == "not met")                      # + and null
        try:
            analyse(root, out, Path(tmp) / "predictions.csv")
            ok("predictions hash enforced", False)
        except Refusal:
            ok("predictions hash enforced", True)
        try:
            analyse(root, out, Path(tmp) / "predictions.csv", check_predictions_hash=False,
                    addendum_path=Path(tmp) / "predictions.csv")
            ok("an addendum cannot restate fixed predictions", False)
        except Refusal:
            ok("an addendum cannot restate fixed predictions", True)

        # refusal: a missing run, a run that is only planned, an incomplete table, a wrong manifest
        victim = ("m4raw_denoise", "r0", 4003)
        folder = run_dir(root, *victim)
        saved = (folder / "run.json").read_text()
        (folder / "run.json").unlink()
        for name, action, restore in (
            ("refuses a completed run without files", lambda: None, lambda: (folder / "run.json").write_text(saved)),
            ("refuses a run that is only planned", lambda: _set_registry(root, victim, "planned", ""),
             lambda: _set_registry(root, victim, "completed", "")),
            ("refuses invalid without a reason", lambda: _set_registry(root, victim, "invalid", ""),
             lambda: _set_registry(root, victim, "completed", "")),
        ):
            action()
            try:
                analyse(root, Path(tmp) / "never", None, check_predictions_hash=False)
                ok(name, False)
            except Refusal as refusal:
                ok(name, "m4raw_denoise" in str(refusal))
            restore()
        ok("nothing written on refusal", not (Path(tmp) / "never").exists())
        # refusal before the pilot has run: no registry, the registry as planned, a planned run that is not listed
        empty = Path(tmp) / "empty"
        empty.mkdir()
        try:
            analyse(empty, Path(tmp) / "never", None, check_predictions_hash=False)
            ok("refuses a run root without a registry", False)
        except Refusal as refusal:
            ok("refuses a run root without a registry", "run_registry.csv" in str(refusal))
        plan_table().to_csv(empty / "run_registry.csv", index=False)
        try:
            analyse(empty, Path(tmp) / "never", None, check_predictions_hash=False)
            ok("refuses the registry as planned, naming every run", False)
        except Refusal as refusal:
            ok("refuses the registry as planned, naming every run",
               str(refusal).count("run neither completed nor recorded as invalid") == len(planned_runs()) == 200)
        with contextlib.redirect_stderr(io.StringIO()) as messages:
            code = main(["analyse", "--runs", str(empty), "--out", str(Path(tmp) / "never"),
                         "--predictions", str(Path(tmp) / "predictions.csv")])
        ok("the command line refuses with exit code 2 and writes nothing",
           code == 2 and "REFUSED" in messages.getvalue() and not (Path(tmp) / "never").exists())
        registry_text = (root / "run_registry.csv").read_text()
        listed = pd.read_csv(root / "run_registry.csv", dtype=str, keep_default_na=False)
        listed[~((listed["train_dataset"] == "mayo_ldct_chest") & (listed["arm"] == "lnunetscal")
                 & (listed["seed"] == "4005"))].to_csv(root / "run_registry.csv", index=False)
        try:
            analyse(root, Path(tmp) / "never", None, check_predictions_hash=False)
            ok("refuses a registry without a planned run", False)
        except Refusal as refusal:
            ok("refuses a registry without a planned run",
               "planned run not in the registry: ('mayo_ldct_chest', 'lnunetscal', 4005)" in str(refusal))
        (root / "run_registry.csv").write_text(registry_text)
        metrics = folder / "metrics__m4raw_denoise.csv"
        frame = pd.read_csv(metrics)
        frame[frame["level"] != "noise_x3"].to_csv(metrics, index=False)
        try:
            analyse(root, Path(tmp) / "never", None, check_predictions_hash=False)
            ok("refuses a table without a planned level", False)
        except Refusal:
            ok("refuses a table without a planned level", True)
        frame.iloc[:-1].to_csv(metrics, index=False)
        try:
            analyse(root, Path(tmp) / "never", None, check_predictions_hash=False)
            ok("refuses a table with a missing row", False)
        except Refusal:
            ok("refuses a table with a missing row", True)
        frame.to_csv(metrics, index=False)
        record = json.loads(saved)
        record["test_manifest_sha256"]["m4raw_denoise"] = "0" * 64
        (folder / "run.json").write_text(json.dumps(record))
        try:
            analyse(root, Path(tmp) / "never", None, check_predictions_hash=False)
            ok("refuses another test manifest", False)
        except Refusal:
            ok("refuses another test manifest", True)
        (folder / "run.json").write_text(saved)
        # a dataset whose manifests are recorded by an addendum: its runs must agree with each other
        other = run_dir(root, "mayo_ldct_chest", "innorm", 4004) / "run.json"
        kept = other.read_text()
        other.write_text(json.dumps({**json.loads(kept), "train_manifest_sha256": "another"}))
        try:
            analyse(root, Path(tmp) / "never", None, check_predictions_hash=False)
            ok("refuses runs of one dataset that disagree on the training manifest", False)
        except Refusal as refusal:
            ok("refuses runs of one dataset that disagree on the training manifest", "mayo_ldct_chest" in str(refusal))
        other.write_text(kept)

        # a run recorded as invalid is accepted and its pairs drop out
        _set_registry(root, victim, "invalid", "diverged at update 41,000")
        result = analyse(root, out, None, check_predictions_hash=False)
        t3 = result["tables"]["T3_contrasts"]
        ok("invalid run accepted, pair dropped", int(pick("m4raw_denoise", "Q3")["n_seeds"]) == 4
           and int(pick("m4raw_denoise", "Q1")["n_seeds"]) == 5 and len(result["valid"]) == len(planned_runs()) - 1)
        _set_registry(root, ("m4raw_denoise", "innorm", 4002), "invalid", "crash")
        result = analyse(root, out, None, check_predictions_hash=False)
        t3 = result["tables"]["T3_contrasts"]
        ok("interaction uses seeds valid in all four arms", int(pick("m4raw_denoise", "M")["n_seeds"]) == 4
           and int(pick("m4raw_denoise", "MN")["n_seeds"]) == 4 and int(pick("m4raw_denoise", "N")["n_seeds"]) == 4
           and int(pick("m4raw_denoise", "Q1")["n_seeds"]) == 5 and int(pick("m4raw_denoise", "QU")["n_seeds"]) == 5)
        _set_registry(root, ("m4raw_denoise", "innorm", 4002), "completed", "")
        _set_registry(root, victim, "completed", "")

    # -- a scenario in which the claim holds, one with a loss on the standard test, one failing the identity rule
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "runs", Path(tmp) / "out"
        effects = {}
        for dataset in DATASETS:
            effects.update({(dataset, "nafnetscal"): 1.0, (dataset, "r0"): 1.2, (dataset, "r1reduced"): 1.2,
                            (dataset, "nafnetaug"): 0.8, (dataset, "nafnetscalaug"): 1.4,
                            (dataset, "lnunetscal"): 0.9})
        _synthetic_tree(root, effects)
        ok("claim holds", analyse(root, out, None, check_predictions_hash=False)["claim"]["outcome"] == "holds")
        registry_text = (root / "run_registry.csv").read_text()
        for arm in ARMS:
            for seed in SEEDS:
                _set_registry(root, ("mayo_ldct_chest", arm, seed), "invalid", "dataset dropped before the start")
        result = analyse(root, out, None, check_predictions_hash=False)
        t3 = result["tables"]["T3_contrasts"]
        ok("a dataset that was not run leaves the rule", result["claim"]["outcome"] == "holds"
           and result["claim"]["datasets_not_run"] == ["mayo_ldct_chest"]
           and int(t3[(t3["family"] == "primary")]["family_size"].iloc[0]) == 5 * (len(DATASETS) - 1)
           and result["claim"]["modality_verdicts"]["Q1|CT"] == "yes")
        (root / "run_registry.csv").write_text(registry_text)
        for seed in SEEDS:
            _set_registry(root, ("ct2xr_bone", "nafnetscal", seed), "invalid", "diverged")
        result = analyse(root, out, None, check_predictions_hash=False)
        ok("a dataset that was run without a valid pair blocks the claim", result["claim"]["outcome"] == "partly"
           and result["claim"]["datasets_not_run"] == [])
        (root / "run_registry.csv").write_text(registry_text)
        bench = pd.read_csv(root / "timing_benchmark.csv")
        slow = bench.copy()
        slow.loc[slow["arm"] == "nafnetscal", "train_seconds_per_1000_updates"] = 105.0
        slow.to_csv(root / "timing_benchmark.csv", index=False)
        ok("added cost blocks the claim", analyse(root, out, None, check_predictions_hash=False)["claim"]["outcome"] == "partly")
        bench.to_csv(root / "timing_benchmark.csv", index=False)
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "runs", Path(tmp) / "out"
        _synthetic_tree(root, {**effects, **{(d, "innormscal"): 0.9 for d in DATASETS}})
        result = analyse(root, out, None, check_predictions_hash=False)
        t3 = result["tables"]["T3_contrasts"]
        row = lambda c: t3[(t3["test_set"] == "m4raw_denoise") & (t3["contrast"] == c)
                           & (t3["measure"] == PRIMARY_MEASURE)].iloc[0]
        ok("an effect in the null control contradicts the mechanism", row("N")["null_verdict"] == "effect"
           and abs(row("M")["estimate"]) < 0.04 and row("M")["verdict"] != "yes"
           and result["claim"]["mechanism_outcome"] == "fails" and result["claim"]["outcome"] == "holds")
    # -- the mechanism is read inside the U-Net body: an effect in NAFNet alone does not support it
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "runs", Path(tmp) / "out"
        mixed, penalty = dict(effects), {}
        for dataset, spec in DATASETS.items():
            if spec["modality"] == "CT":
                mixed[(dataset, "lnunetscal")] = 0.0             # no effect of the scaling in the layer-normalized U-Net
            elif spec["modality"] == "MRI":
                mixed[(dataset, "lnunetscal")] = -0.1            # a lower loss bought at the trained level only
                penalty[(dataset, "lnunetscal")] = 1.0
        _synthetic_tree(root, mixed, trained_penalty=penalty)
        result = analyse(root, out, None, check_predictions_hash=False)
        t3 = result["tables"]["T3_contrasts"]
        t4b = result["tables"]["T4b_mechanism"].set_index("train_dataset")
        row = lambda d, c: t3[(t3["test_set"] == d) & (t3["contrast"] == c) & (t3["measure"] == PRIMARY_MEASURE)].iloc[0]
        ok("mechanism by modality from the U-Net contrasts", result["claim"]["mechanism_by_modality"] == {
            "CT": "contradicted", "MRI": "undecided", "XR": "supported"}
           and result["claim"]["mechanism_outcome"] == "partly")
        ok("the supporting contrast does not replace the primary one",
           all(row(d, "MN")["verdict"] == "yes" and row(d, "Q1")["verdict"] == "yes" for d in DATASETS)
           and row("mayo_ldct_abdomen", "QU")["verdict"] == "no" and row("mayo_ldct_abdomen", "M")["verdict"] == "undecided"
           and t4b.loc["mayo_ldct_abdomen", "mechanism"] == "contradicted"
           and t4b.loc["mayo_ldct_abdomen", "supporting_MN_verdict"] == "yes")
        ok("a lower loss without a higher absolute PSNR under shift does not support the mechanism",
           row("m4raw_denoise", "QU")["verdict"] == "yes" and t4b.loc["m4raw_denoise", "QU_verdict"] == "undecided"
           and row("m4raw_denoise", "M")["verdict"] == "yes" and t4b.loc["m4raw_denoise", "mechanism"] == "undecided")
        ok("the robustness outcome does not depend on the U-Net arms", result["claim"]["outcome"] == "holds")
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "runs", Path(tmp) / "out"
        penalty = {(d, "nafnetscal"): 0.5 for d in DATASETS}
        _synthetic_tree(root, effects, trained_penalty=penalty)
        result = analyse(root, out, None, check_predictions_hash=False)
        t3 = result["tables"]["T3_contrasts"]
        row = t3[(t3["test_set"] == "ct2xr_bone") & (t3["contrast"] == "Q1") & (t3["measure"] == "psnr_trained")].iloc[0]
        ok("loss on the standard test measured", abs(row["estimate"] + 0.5) < 0.03)
        ok("claim fails on a loss at the standard test", result["claim"]["outcome"] == "fails")
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "runs", Path(tmp) / "out"
        _synthetic_tree(root, effects, trained_penalty={("ct2xr_bone", "nafnet"): 6.0})
        # the five ct2xr runs of arm 1 are now below the identity map at the trained level
        result = analyse(root, out, None, check_predictions_hash=False)
        t1 = result["tables"]["T1_runs"]
        dropped = t1[(t1["train_dataset"] == "ct2xr_bone") & (t1["arm"] == "nafnet")]
        ok("identity rule marks runs invalid", (~dropped["valid"].astype(bool)).all()
           and len(result["valid"]) == len(planned_runs()) - 5)
        t3 = result["tables"]["T3_contrasts"]
        row = t3[(t3["test_set"] == "ct2xr_bone") & (t3["contrast"] == "Q1") & (t3["measure"] == PRIMARY_MEASURE)].iloc[0]
        ok("contrast without valid pairs has no verdict", int(row["n_seeds"]) == 0 and row["verdict"] == "")

    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "runs", Path(tmp) / "out"
        curved = dict(effects)
        for dataset in DATASETS:
            if NOISY_TRAINING_INPUT[dataset]:
                curved.update({(dataset, "r0"): 0.2, (dataset, "r1reduced"): 1.5})   # +1.3 dB, margin 0.75
        _synthetic_tree(root, curved)
        common = {"residual_share_1_4_1_2": 0.3, "input_residual_std": 9.0, "target_p50": 100.0}
        measured = pd.DataFrame([{"dataset": name, **values} for name, values in ANCHORS.items()] + [
            {"dataset": "mayo_ldct_abdomen", "input_residual_over_range": 0.05, "target_share_1_8_1_4": 0.02,
             "delta_rel_patches_mean": 0.3, **common},
            {"dataset": "mayo_ldct_chest", "input_residual_over_range": 0.03, "target_share_1_8_1_4": 0.02,
             "delta_rel_patches_mean": 0.3, **common},
            {"dataset": "m4raw_denoise", "input_residual_over_range": 0.03, "target_share_1_8_1_4": 0.06,
             "delta_rel_patches_mean": 0.44, **common},
            {"dataset": "ct2xr_bone", "input_residual_over_range": 0.06, "target_share_1_8_1_4": 0.008,
             "delta_rel_patches_mean": 0.24, **common}])
        predict(measured).to_csv(Path(tmp) / "predictions.csv", index=False)
        result = analyse(root, out, Path(tmp) / "predictions.csv", check_predictions_hash=False)
        scored = result["tables"]["T5_predictions"]
        by = result["tables"]["T5b_predictions_by_explanation"].set_index("explanation")
        q3 = scored[(scored["contrast"] == "Q3") & (scored["explanation"] == EXPECTATION)].set_index("dataset")
        ok("a curvature benefit is seen as one", result["claim"]["curvature_by_dataset"] == {
            "mayo_ldct_abdomen": "benefit", "mayo_ldct_chest": "benefit", "m4raw_denoise": "benefit",
            "ct2xr_bone": "null"})
        ok("the null expectation for curvature is then not confirmed",
           q3["result"].to_dict() == {"mayo_ldct_abdomen": "not confirmed", "mayo_ldct_chest": "not confirmed",
                                      "m4raw_denoise": "not confirmed", "ct2xr_bone": "confirmed"})
        ok("only the explanations whose whole pattern is met are revived",
           bool(by.loc["input_noise", "revived"]) and bool(by.loc["noise_scale_texture", "revived"])
           and not bool(by.loc["intensity_range", "revived"]) and not bool(by.loc["hierarchy", "revived"]))
        ok("the primary outcomes do not depend on curvature", result["claim"]["outcome"] == "holds"
           and result["claim"]["mechanism_outcome"] == "holds")

    # -- every optional item present: task measures, stored quantities, learning-rate tuning
    with tempfile.TemporaryDirectory() as tmp:
        root, out = Path(tmp) / "runs", Path(tmp) / "out"
        _synthetic_tree(root, effects, extras=True)
        tables = analyse(root, out, None, check_predictions_hash=False)["tables"]
        t3 = tables["T3_contrasts"]
        row = lambda d, c, m: t3[(t3["test_set"] == d) & (t3["contrast"] == c) & (t3["measure"] == m)].iloc[0]
        ok("task measure analysed in the secondary family",
           all(abs(row(d, "Q1", "task_harder")["estimate"] - 0.01) < 0.002
               and row(d, "Q1", "task_harder")["family"] == "secondary"
               and abs(row(d, "Q1", "task_trained")["estimate"]) < 0.002
               and row(d, "Q1", "task_trained")["family"] == "descriptive" for d in DATASETS))
        ok("family sizes with every item available", int(row("ct2xr_bone", "Q1", PRIMARY_MEASURE)["family_size"]) == 20
           and int(row("ct2xr_bone", "Q3", PRIMARY_MEASURE)["family_size"]) == 4
           and int(row("ct2xr_bone", "MN", PRIMARY_MEASURE)["family_size"]) == 144)
        t9 = tables["T9_lr_selection"]
        ok("learning-rate table of the design", len(t9) == len(DATASETS) * len(LR_FAMILIES) == 20
           and (t9["selected_multiplier"] == 1.0).all() and t9["runs_use_selected"].all()
           and t9["tuning_as_planned"].all() and t9["arms_agree"].all() and int(t9["tuning_runs"].sum()) == 120)
        t6 = tables["T6_compute"]
        ok("compute table of the design", len(t6) == len(DATASETS) * len(ARMS) == 40 and (t6["runs"] == 5).all()
           and (t6["lr_tuning_runs"] == 3).all() and abs(t6["train_gpu_hours_total"].sum() - 200 * 3.0) < 1e-9
           and abs(t6["lr_tuning_gpu_hours"].sum() - 120 * 0.5) < 1e-9)
        t8b = tables["T8b_noise_gain_contrasts"].set_index(["train_dataset", "contrast", "band"])
        ok("stored quantities: the scaled arm passes less noise where the scaling acts, the same where it is absorbed",
           all(abs(t8b.loc[(d, "QU", "total"), "reduction_mean"] - 0.18) < 0.02
               and abs(t8b.loc[(d, "Q1", "total"), "reduction_mean"] - 0.2) < 0.02
               and abs(t8b.loc[(d, "N", "total"), "reduction_mean"]) < 0.02
               and int(t8b.loc[(d, "QU", "total"), "seeds"]) == 5 for d in DATASETS)
           and len(t8b) == len(DATASETS) * 5 * 2)
        t8c = tables["T8c_noise_gain_and_loss"].set_index("train_dataset")
        ok("stored quantities: runs that pass more noise lose more",
           all(t8c.loc[d, "spearman_gain_loss"] > 0.8 and int(t8c.loc[d, "runs"]) == 50 for d in DATASETS))
        t8 = tables["T8_diagnostics"]
        ok("stored quantities per arm and update", set(t8["checkpoint"]) == {0, UPDATE_BUDGET}
           and (t8["seeds"] == 5).all() and len(t8[t8["quantity"] == "activation_rms"]) == 40)
        ok("every table is written", (out / "analysis_manifest.json").is_file() and all(
            (out / f"{name}.csv").is_file() for name in (
                "T1_runs", "T2_measures_by_arm", "T3_contrasts", "T4_claim", "T4b_mechanism", "T6_compute", "T7_levels",
                "T8_diagnostics", "T8b_noise_gain_contrasts", "T8c_noise_gain_and_loss", "T9_lr_selection")))

    # -- learning-rate selection (section 6 of the protocol)
    tuning = pd.DataFrame([{"train_dataset": "ct2xr_bone", "arm": arm, "multiplier": m, "validation_psnr_db": v,
                            "gpu_hours": 1.0}
                           for arm, scores in (("lnunet", {0.3: 30.0, 1.0: 31.0, 3.0: 30.5}),
                                               ("lnunetscal", {0.3: 30.2, 1.0: 30.8, 3.0: 31.5}))
                           for m, v in scores.items()])
    ok("learning rate: the best mean over the two arms of a family", selected_multiplier(tuning) == 3.0)
    ok("learning rate: a tie goes to the smaller rate", selected_multiplier(tuning.assign(validation_psnr_db=30.0)) == 0.3)
    trained = {("ct2xr_bone", arm, seed): {"learning_rate_multiplier": 3.0} for arm in LR_FAMILIES["L"] for seed in SEEDS}
    t9 = lr_selection_table({"lr_selection": tuning, "runs": trained})
    ok("learning rate: a selection at the edge without the further candidate is flagged",
       len(t9) == 1 and t9.iloc[0]["selected_multiplier"] == 3.0 and bool(t9.iloc[0]["runs_use_selected"])
       and not bool(t9.iloc[0]["tuning_as_planned"]) and not bool(t9.iloc[0]["arms_agree"]))
    further = pd.DataFrame([{"train_dataset": "ct2xr_bone", "arm": arm, "multiplier": 10.0, "validation_psnr_db": 29.0,
                             "gpu_hours": 1.0} for arm in LR_FAMILIES["L"]])
    t9 = lr_selection_table({"lr_selection": pd.concat([tuning, further], ignore_index=True), "runs": trained})
    ok("learning rate: the further candidate completes the plan and the rule is applied once more",
       bool(t9.iloc[0]["tuning_as_planned"]) and t9.iloc[0]["selected_multiplier"] == 3.0
       and int(t9.iloc[0]["tuning_runs"]) == 8)
    ok("tuning runs of the design", len(DATASETS) * len(ARMS) * len(LR_CANDIDATES) == 120)

    # -- prediction rule
    tau = thresholds()
    ok("thresholds", abs(tau["intensity_range"] - math.sqrt(0.0269128 * 0.0522688)) < 1e-15
       and abs(tau["hierarchy"] - 0.2229) < 1e-4 and abs(tau["noise_scale_texture"] - 0.009386) < 1e-6)
    ok("the two reference tasks lie on opposite sides of every threshold",
       all(property_sign(e, ANCHORS["jsrt_bone"][PROPERTY_EXPLANATIONS[e][0]])[0] == "0"
           and property_sign(e, ANCHORS["lodopab_ct_exploratory"][PROPERTY_EXPLANATIONS[e][0]])[0] == "+"
           for e in ("intensity_range", "noise_scale_texture"))
       and property_sign("hierarchy", ANCHORS["jsrt_bone"]["delta_rel_patches_mean"])[0] == "+"
       and property_sign("hierarchy", ANCHORS["lodopab_ct_exploratory"]["delta_rel_patches_mean"])[0] == "0")
    ok("borderline flag", property_sign("intensity_range", tau["intensity_range"] * 1.05) == ("+", True)
       and property_sign("intensity_range", tau["intensity_range"] * 0.8) == ("0", False))
    ok("level factors", [level_factor(v) for v in ("alpha_1.5", "noise_x1.25", "dose_0.003")] == [1.5, 1.25, 0.003])
    synthetic = pd.DataFrame([
        {"dataset": "jsrt_bone", **ANCHORS["jsrt_bone"]}, {"dataset": "lodopab_ct_exploratory",
                                                           **ANCHORS["lodopab_ct_exploratory"]},
        {"dataset": "ct2xr_bone", "input_residual_over_range": 0.06, "target_share_1_8_1_4": 0.008,
         "delta_rel_patches_mean": 0.2, "residual_share_1_4_1_2": 0.01, "input_residual_std": 15.0, "target_p50": 149.0},
        {"dataset": "m4raw_denoise", "input_residual_over_range": 0.03, "target_share_1_8_1_4": 0.06,
         "delta_rel_patches_mean": 0.44, "residual_share_1_4_1_2": 0.63, "input_residual_std": 7.6, "target_p50": 30.0},
        {"dataset": "mayo_ldct_abdomen", "input_residual_over_range": 0.05, "target_share_1_8_1_4": 0.02,
         "delta_rel_patches_mean": 0.3, "residual_share_1_4_1_2": 0.9, "input_residual_std": 4.0, "target_p50": 100.0}])
    table = predict(synthetic)
    sign = lambda d, c, e: table[(table["dataset"] == d) & (table["contrast"] == c) & (table["explanation"] == e)]["sign"].item()
    ok("predict Q3: expectation, then the four revival patterns",
       [sign("ct2xr_bone", "Q3", e) for e in EXPLANATIONS] == ["0", "+", "0", "0", "+"]
       and [sign("m4raw_denoise", "Q3", e) for e in EXPLANATIONS] == ["0", "0", "+", "+", "0"])
    ok("predict QU, N, M and MN", all(sign(d, "N", EXPECTATION) == "0" and sign(d, "M", EXPECTATION) == "+"
                                      and sign(d, "QU", EXPECTATION) == "+" and sign(d, "MN", EXPECTATION) == "+"
                                      for d in ("ct2xr_bone", "m4raw_denoise")))
    ok("predict Q1 and Q2", all(sign(d, "Q1", EXPECTATION) == "+" for d in ("ct2xr_bone", "m4raw_denoise"))
       and sign("ct2xr_bone", "Q2", EXPECTATION) == "0"            # white quantum noise inside the range
       and sign("m4raw_denoise", "Q2", EXPECTATION) == "+"         # not zero-mean
       and sign("mayo_ldct_abdomen", "Q2", EXPECTATION) == "0")    # white, zero-mean, small
    ok("revival patterns exist for the curvature contrast only",
       set(table[table["role"] == "revival pattern"]["contrast"]) == {"Q3"}
       and set(table[table["role"] == "expected"]["explanation"]) == {EXPECTATION})
    covered, detail = augmentation_covers("ct2xr_bone", {"target_p50": 149.0})
    by_hand = np.mean([63.75 * math.sqrt(math.exp(4 * 149 / 255) / (d * 1e5)) for d in (0.3, 0.1, 0.03, 0.01, 0.003)])
    ok("radiograph amplitude by hand", covered and abs(detail["amplitude"] - by_hand) < 1e-12)
    ok("coverage needs the amplitude inside the range",
       not augmentation_covers("mayo_ldct_abdomen", {"residual_share_1_4_1_2": 0.9, "input_residual_std": 12.0})[0])
    ok("predictions complete and rule-consistent", check_predictions(table.astype(str), "t") == []
       and len(table) == 3 * len(expected_rows()) == 33)
    ok("an edited expectation is detected",
       len(check_predictions(table.astype(str).assign(sign=lambda f: f["sign"].where(
           ~((f["contrast"] == "Q3") & (f["explanation"] == EXPECTATION)), "+")), "t")) == 3)
    ok("a missing row is detected", len(check_predictions(table.astype(str).iloc[1:], "t")) == 1)
    edited = table.astype(str).copy()
    edited.loc[(edited["dataset"] == "ct2xr_bone") & (edited["contrast"] == "Q3")
               & (edited["explanation"] == "hierarchy"), "sign"] = "0"
    ok("an edited sign is detected", len(check_predictions(edited, "t")) == 1)
    try:
        predict(synthetic.assign(delta_rel_patches_mean=synthetic["delta_rel_patches_mean"] * 1.01))
        ok("changed anchors are refused", False)
    except Refusal:
        ok("changed anchors are refused", True)
    ok("subset of datasets", set(predict(synthetic, ["m4raw_denoise"])["dataset"]) == {"m4raw_denoise"})

    # -- the fixed design: ten arms, 200 runs, five pairs, the mechanism contrast inside the U-Net body
    ok("planned runs", len(ARMS) == len(set(ARMS)) == 10 and len(DATASETS) == 4 and len(SEEDS) == 5
       and len(planned_runs()) == len(set(planned_runs())) == len(DATASETS) * len(ARMS) * len(SEEDS) == 200
       and len(plan_table()) == 200 and set(plan_table()["status"]) == {"planned"})
    ok("every arm is in exactly one learning-rate family of two arms",
       sorted(arm for arms in LR_FAMILIES.values() for arm in arms) == sorted(ARMS)
       and all(len(arms) == 2 for arms in LR_FAMILIES.values()) and len(LR_FAMILIES) == 5)
    ok("every tested pair is trained at one learning rate",
       all(set(CONTRASTS[c][0][:2]) in [set(arms) for arms in LR_FAMILIES.values()] for c in ("Q1", "Q2", "QU", "N", "Q3")))
    ok("contrasts use planned arms only", all(arm in ARMS for terms in CONTRASTS.values() for term in terms
                                              for arm in term[:2]))
    ok("the mechanism contrast is the U-Net pair difference; the NAFNet difference is supporting",
       CONTRASTS["M"] == (CONTRASTS["QU"][0], (*CONTRASTS["N"][0][:2], -1.0))
       and CONTRASTS["MN"] == (CONTRASTS["Q1"][0], (*CONTRASTS["N"][0][:2], -1.0))
       and "M" in PRIMARY_CONTRASTS and "MN" not in PRIMARY_CONTRASTS and SUPPORTING_CONTRASTS == ("MN",)
       and set(PRIMARY_CONTRASTS) | set(SUPPORTING_CONTRASTS) | {CURVATURE_CONTRAST} == set(TESTED_CONTRASTS))
    sizes: dict = {}
    for internal, test_sets in ((True, DATASETS), (False, EXTERNAL)):
        for _ in test_sets:
            for contrast in CONTRASTS:
                for measure in MEASURES:
                    family = family_of(contrast, measure, internal)
                    sizes[family] = sizes.get(family, 0) + 1
    # primary: 5 contrasts x 4 datasets; curvature: Q3 x 4 datasets; secondary at most: 7 contrasts x 4 measures
    # x 4 datasets, MN on the primary measure x 4 datasets, 7 contrasts x 4 external test sets
    ok("family sizes of the full design", sizes["primary"] == 5 * 4 == 20 and sizes["curvature"] == 4
       and sizes["secondary"] == 7 * 4 * 4 + 4 + 7 * 4 == 144 and len(EXTERNAL) == 4)
    ok("margins: a reference for every contrast with a 'no' or 'null' verdict, none for M and MN",
       set(MARGIN_REFERENCE) == {"Q1", "Q2", "QU", "N", "Q3"} and all(r in CONTRASTS for r in MARGIN_REFERENCE.values())
       and set(NULL_CONTRASTS) <= set(MARGIN_REFERENCE) and set(GUARDED_CONTRASTS) == {"Q1", "Q2", "QU"})
    frame = pd.DataFrame({"source_unit_id": ["a", "b"], "patient_id": ["p", "q"], "level": ["dose_1", "dose_0.3"],
                          "replicate": [0, 0], **{c: [1.0, 1.0] for c in METRIC_COLUMNS},
                          **{f"{c}_input": [1.0, 1.0] for c in METRIC_COLUMNS}})
    spec = {"trained": "dose_1", "harder": ("dose_0.3",), "easier": (), "units": 2, "rows": 3}
    ok("row count of the fixed manifest enforced", len(check_metrics(frame, spec, "t")) == 1
       and check_metrics(frame, {**spec, "rows": 2}, "t") == [])
    for name, rows in real_rows.items():
        if rows is not None:
            {**DATASETS, **EXTERNAL}[name]["rows"] = rows
    print(f"selftest passed: {len(done)} checks")


# ------------------------------------------------------------------------------------------------ command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("selftest")
    plan = commands.add_parser("plan")
    plan.add_argument("--out", required=True, type=Path)
    run = commands.add_parser("analyse")
    run.add_argument("--runs", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--predictions", required=True, type=Path)
    run.add_argument("--predictions-addendum", type=Path, default=None)
    pred = commands.add_parser("predict")
    pred.add_argument("--properties", required=True, type=Path)
    pred.add_argument("--out", required=True, type=Path)
    pred.add_argument("--datasets", nargs="*", default=None)
    args = parser.parse_args(argv)
    if args.command == "selftest":
        selftest()
        return 0
    if args.command == "plan":
        rows = plan_table()
        rows.to_csv(args.out, index=False)
        print(f"{len(rows)} planned runs written to {args.out}")
        return 0
    if args.command == "predict":
        try:
            table = predict(pd.read_csv(args.properties), args.datasets)
        except Refusal as refusal:
            print(f"REFUSED: {refusal}", file=sys.stderr)
            return 2
        args.out.write_text(table.to_csv(index=False, lineterminator="\n"))
        print(table.to_string(index=False))
        print(f"sha256 {sha256_file(args.out)}  {args.out}")
        return 0
    try:
        result = analyse(args.runs, args.out, args.predictions, addendum_path=args.predictions_addendum)
    except Refusal as refusal:
        print("REFUSED: the analysis does not run on incomplete or inconsistent inputs.\n" + str(refusal),
              file=sys.stderr)
        return 2
    print(json.dumps(result["claim"], indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
