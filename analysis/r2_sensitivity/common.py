"""Shared loaders and interval code for the post hoc r2 sensitivity analyses.

Nothing here changes a protocol verdict. The loaders reuse the conventions of r1_controls/:
- unit table: PSNR averaged within (seed, independent unit, level) over replicates and slices;
- clean: Gaussian level 0;
- degradation AUC: trapezoid area of (clean - PSNR) over the evaluator's normalized severity;
- secondary axes: the clean level is prepended at severity 0, as in the confirmatory analysis
  (post_m4_generator._with_nominal).
Intervals: the official paired crossed bootstrap (seed_robust_inference.official_bootstrap,
namespaces derived as in r1_controls.compare) and the crossed random-effects interval.
Follow-up arms apply the section 5.1 validity rule per run (clean PSNR above the identity map).
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
R1 = HERE.parent / "r1_controls"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(R1))
from analyse_r1_controls import GEN  # noqa: E402
from seed_robust_inference import crossed_re_interval, official_bootstrap  # noqa: E402

SIGMA = np.array([0, 5, 10, 15, 25, 35, 50, 75], dtype=float)
SECONDARY = ["poisson", "speckle", "brightness_brightening", "brightness_darkening",
             "contrast_increase", "contrast_decrease"]
STRONGEST = {"gaussian": 7, "poisson": 6, "speckle": 5, "brightness_brightening": 3,
             "brightness_darkening": 3, "contrast_increase": 3, "contrast_decrease": 3}
LABEL = {"jsrt_bone": "JSRT", "lodopab_ct_exploratory": "LoDoPaB-CT", "div2k": "DIV2K"}

# Follow-up arms: (folder, file prefix before the seed, candidate seeds).
FOLLOW = {
    ("jsrt_bone", "c0"): ("metrics", "jsrt_bone_he_followup_r1c_r0_fold0_seed", (1001, 1002, 1003)),
    ("jsrt_bone", "c1"): ("metrics", "jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", (1001, 1002, 1003)),
    ("jsrt_bone", "a1"): ("metrics", "jsrt_bone_he_followup_r1c_a1freebias_fold0_seed", (1001, 1002, 1003)),
    ("jsrt_bone", "a2"): ("metrics", "jsrt_bone_he_followup_r1c_a2stdscale_fold0_seed", (1001, 1002, 1003)),
    ("jsrt_bone", "a3"): ("metrics", "jsrt_bone_he_followup_r1c_a3kaiming_fold0_seed", (1001, 1002, 1003)),
    ("jsrt_bone", "a4"): ("metrics", "jsrt_bone_he_followup_r1c_a4euclidend_fold0_seed", (1001, 1002, 1003)),
    ("jsrt_bone", "eeaug"): ("inputs", "jsrt_bone_ee_followup_r1_noiseaug_fold0_seed", (1001, 1002, 1003)),
    ("jsrt_bone", "heaug"): ("metrics", "jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed", (1001, 1002, 1003)),
    ("jsrt_bone", "zerobias"): ("inputs", "jsrt_bone_ee_followup_r1_biasfree_fold0_seed", (1001, 1002, 1003)),
    ("lodopab_ct_exploratory", "c0"): ("metrics", "lodopab_ct_exploratory_he_followup_r1c_r0_seed",
                                       (1001, 1002, 1003, 1004, 1005)),
    ("lodopab_ct_exploratory", "c1"): ("metrics", "lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed",
                                       (1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011)),
    ("div2k", "c0"): ("metrics", "div2k_he_followup_r1c_r0_seed", (1001, 1002, 1003)),
}
ORIGINAL = ("he", "ee")


def raw_followup(task: str, arm: str) -> pd.DataFrame:
    folder, prefix, seeds = FOLLOW[(task, arm)]
    paths = [METRICS / f"{prefix}{s}_test_metrics.parquet" for s in seeds]
    paths = [p for p in paths if p.exists()]
    return pd.concat(pd.read_parquet(p) for p in paths)


def _with_nominal(t: pd.DataFrame, axis: str) -> pd.DataFrame:
    if axis == "gaussian":
        return t[t.corruption_axis == "gaussian"]
    nominal = t[(t.corruption_axis == "gaussian") & (t.severity_order == 0)].copy()
    nominal["corruption_axis"] = axis
    nominal["normalized_severity"] = 0.0
    return pd.concat([nominal, t[t.corruption_axis == axis]], ignore_index=True)


def unit_table(task: str, arm: str, axis: str = "gaussian") -> pd.DataFrame:
    """Columns seed, independent_unit_id, severity_order, psnr_db, normalized_severity."""
    if arm in ORIGINAL:
        u = pd.read_parquet(GEN / "independent_unit_metrics.parquet")
        u = u[(u.dataset == task) & (u.model_id == arm)]
        u = _with_nominal(u, axis)
        cols = ["seed", "independent_unit_id", "severity_order", "psnr_db", "normalized_severity"]
        return u[cols].reset_index(drop=True)
    m = _with_nominal(raw_followup(task, arm), axis)
    return (m.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
             .agg(psnr_db=("psnr_db", "mean"), normalized_severity=("normalized_severity", "first")))


def identity_clean(task: str) -> float:
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    return float(fm[(fm.task == task) & (fm.severity_order == 0)].drop_duplicates("slice").psnr_input.mean())


def valid_seeds(task: str, arm: str) -> list[int]:
    """Section 5.1 per run for follow-up arms; original arms are taken as they are."""
    t = unit_table(task, arm)
    clean = t[t.severity_order == 0].groupby("seed").psnr_db.mean()
    ident = identity_clean(task)
    if arm in ORIGINAL or not np.isfinite(ident):  # DIV2K: the clean input equals the target
        return sorted(clean.index.tolist())
    return sorted(clean[clean > ident].index.tolist())


def gaussian_endpoints(t: pd.DataFrame) -> pd.DataFrame:
    """Per (seed, unit): clean, deg_auc (ordinal j/L), deg_auc_phys (sigma/75), abs_mean (mean PSNR, sigma > 0)."""
    rows = []
    x_phys = SIGMA / SIGMA[-1]
    for (seed, unit), g in t.groupby(["seed", "independent_unit_id"]):
        g = g.sort_values("severity_order")
        if g.severity_order.tolist() != list(range(8)):
            raise ValueError(f"incomplete Gaussian grid for seed {seed} unit {unit}")
        p = g.psnr_db.to_numpy(np.float64); x = g.normalized_severity.to_numpy(np.float64)
        rows.append(dict(seed=seed, unit=unit, clean=p[0], deg_auc=float(np.trapz(p[0] - p, x)),
                         deg_auc_phys=float(np.trapz(p[0] - p, x_phys)), abs_mean=float(p[1:].mean())))
    return pd.DataFrame(rows).set_index(["seed", "unit"]).sort_index()


def axis_auc(t: pd.DataFrame) -> pd.Series:
    """Degradation AUC on one axis with the clean level prepended (confirmatory definition)."""
    out = {}
    for (seed, unit), g in t.groupby(["seed", "independent_unit_id"]):
        g = g.sort_values("normalized_severity")
        x = g.normalized_severity.to_numpy(np.float64)
        if x[0] != 0.0 or x[-1] != 1.0 or np.any(np.diff(x) <= 0):
            raise ValueError(f"invalid AUC grid for seed {seed} unit {unit}")
        p = g.psnr_db.to_numpy(np.float64)
        out[(seed, unit)] = float(np.trapz(p[0] - p, x))
    s = pd.Series(out); s.index = s.index.set_names(["seed", "unit"])
    return s.sort_index()


def interval(a: pd.Series, b: pd.Series, name: str, task: str, tag: str, higher_better: bool) -> dict:
    """Paired (by seed ID and unit) crossed bootstrap and RE interval, positive favouring a.

    With tag in {"clean", "deg_auc"} the namespace equals that of r1_controls.compare, so the
    replicate stream, and therefore the interval, is identical to the existing analysis.
    """
    d = (a - b) if higher_better else (b - a)
    mat = d.unstack("unit").sort_index().to_numpy(np.float64)
    if np.isnan(mat).any():
        raise ValueError(f"{name}: arms are not paired on seeds and units")
    boot = official_bootstrap(mat, f"{task}|mean_within_independent_unit|{tag}|psnr_db|{name}")
    lo, hi = np.quantile(boot, [0.025, 0.975])
    re_lo, re_hi, df, _ = crossed_re_interval(mat)
    return dict(task=LABEL[task], comparison=name, endpoint=tag, estimate=float(mat.mean()), boot_lo=float(lo),
                boot_hi=float(hi), re_lo=float(re_lo), re_hi=float(re_hi), re_df=float(df),
                seeds=mat.shape[0], units=mat.shape[1],
                seed_means=" ".join(f"{v:.2f}" for v in mat.mean(axis=1)))
