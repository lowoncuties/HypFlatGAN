"""Shared loaders for the round-2 post hoc analyses (reviewer requests, 2026-11-17).

Post hoc. Nothing here changes a protocol verdict. Conventions follow r2_sensitivity/common.py and
r1_controls/: PSNR averaged within (seed, independent unit, Gaussian level); clean = level 0; degradation
AUC = trapezoid of (clean - PSNR) over the evaluator's normalized severity j/7; follow-up arms apply the
section 5.1 validity rule per run (clean PSNR above the identity map); original arms (H/E, E/E) are taken
as they are. Paired intervals reuse r2_sensitivity.common.interval (official crossed bootstrap, crossed
random-effects interval); unpaired intervals reproduce r2_sensitivity/crossed_unpaired.py and also return
the replicate array.
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
SA = HERE.parent
for p in (SA / "r2_sensitivity", SA, SA / "r1_controls"):
    sys.path.insert(0, str(p))
import common as c2  # noqa: E402  (r2_sensitivity/common.py)
from analyse_r1_controls import collapse as collapse_jsrt  # noqa: E402
from crossed_unpaired import _two_way_ms  # noqa: E402
from seed_robust_inference import REPLICATES, derived_seed  # noqa: E402
from scipy import stats  # noqa: E402

J, C = "jsrt_bone", "lodopab_ct_exploratory"
R1 = SA / "r1_controls"
S8 = tuple(range(1001, 1009))
S3 = (1001, 1002, 1003)

# (task, arm) -> (unused folder label, file prefix before the seed, candidate seeds)
FOLLOW = {
    (J, "c0"): ("metrics", "jsrt_bone_he_followup_r1c_r0_fold0_seed", S8),
    (J, "c1"): ("metrics", "jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", S8),
    (J, "a1"): ("metrics", "jsrt_bone_he_followup_r1c_a1freebias_fold0_seed", S3),
    (J, "a2"): ("metrics", "jsrt_bone_he_followup_r1c_a2stdscale_fold0_seed", S3),
    (J, "a3"): ("metrics", "jsrt_bone_he_followup_r1c_a3kaiming_fold0_seed", S3),
    (J, "a4"): ("metrics", "jsrt_bone_he_followup_r1c_a4euclidend_fold0_seed", S3),
    (J, "a12"): ("metrics", "jsrt_bone_he_followup_r1c_a12freebiasstdscale_fold0_seed", S3),
    (J, "a13"): ("metrics", "jsrt_bone_he_followup_r1c_a13freebiaskaiming_fold0_seed", S3),
    (J, "a23"): ("metrics", "jsrt_bone_he_followup_r1c_a23stdscalekaiming_fold0_seed", S3),
    (J, "r05"): ("metrics", "jsrt_bone_he_followup_r1c_r0p5_fold0_seed", S3),
    (J, "c0l1"): ("metrics", "jsrt_bone_he_followup_r1c_r0l1only_fold0_seed", S3),
    (J, "eel1"): ("metrics", "jsrt_bone_ee_followup_r1c_l1only_fold0_seed", S3),
    (J, "eeaug"): ("inputs", "jsrt_bone_ee_followup_r1_noiseaug_fold0_seed", S3),
    (J, "c1aug"): ("metrics", "jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed", S3),
    (J, "zerobias"): ("inputs", "jsrt_bone_ee_followup_r1_biasfree_fold0_seed", S3),
    (C, "c0"): ("metrics", "lodopab_ct_exploratory_he_followup_r1c_r0_seed", (1001, 1002, 1003, 1004, 1005)),
    (C, "c1"): ("metrics", "lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed",
                (1004, 1005, 1006, 1007, 1008, 1009)),
    (C, "r05"): ("metrics", "lodopab_ct_exploratory_he_followup_r1c_r0p5_seed", S3),
}
ORIGINAL = ("he", "ee")
NAME = {"he": "H/E", "ee": "E/E", "c0": "C0", "c1": "C1", "a1": "A1", "a2": "A2", "a3": "A3", "a4": "A4",
        "a12": "A12", "a13": "A13", "a23": "A23", "r05": "R=0.5", "c0l1": "C0-L1", "eel1": "E/E-L1",
        "eeaug": "E/E+aug", "c1aug": "C1+aug", "zerobias": "zero-bias"}


def raw(task: str, arm: str) -> pd.DataFrame:
    folder, prefix, seeds = FOLLOW[(task, arm)]
    paths = [METRICS / f"{prefix}{s}_test_metrics.parquet" for s in seeds]
    m = pd.concat(pd.read_parquet(p) for p in paths if p.exists())
    return m[m.corruption_axis == "gaussian"]


def unit_table(task: str, arm: str) -> pd.DataFrame:
    if arm in ORIGINAL:
        return c2.unit_table(task, arm)
    return (raw(task, arm).groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
            .agg(psnr_db=("psnr_db", "mean"), normalized_severity=("normalized_severity", "first")))


def valid_seeds(task: str, arm: str) -> list[int]:
    t = unit_table(task, arm)
    clean = t[t.severity_order == 0].groupby("seed").psnr_db.mean()
    if arm in ORIGINAL:
        return sorted(clean.index.tolist())
    return sorted(clean[clean > c2.identity_clean(task)].index.tolist())


def endpoints(t: pd.DataFrame) -> pd.DataFrame:
    """Per (seed, unit): clean, deg_auc, abs_mean (mean PSNR over sigma > 0), p75, auc_le25, L1..L7, P1..P7."""
    rows = []
    for (seed, unit), g in t.groupby(["seed", "independent_unit_id"]):
        g = g.sort_values("severity_order")
        if g.severity_order.tolist() != list(range(8)):
            raise ValueError(f"incomplete Gaussian grid for seed {seed} unit {unit}")
        p = g.psnr_db.to_numpy(np.float64); x = g.normalized_severity.to_numpy(np.float64)
        r = dict(seed=seed, unit=unit, clean=p[0], deg_auc=float(np.trapz(p[0] - p, x)),
                 abs_mean=float(p[1:].mean()), p75=float(p[7]), auc_le25=float(np.trapz(p[0] - p[:5], x[:5])))
        for j in range(1, 8):
            r[f"L{j}"] = float(p[0] - p[j]); r[f"P{j}"] = float(p[j])
        rows.append(r)
    return pd.DataFrame(rows).set_index(["seed", "unit"]).sort_index()


def arm_endpoints(task: str, arm: str, seeds=None) -> pd.DataFrame:
    e = endpoints(unit_table(task, arm))
    keep = valid_seeds(task, arm) if seeds is None else [s for s in seeds if s in valid_seeds(task, arm)]
    return e[e.index.get_level_values("seed").isin(keep)]


def collapse_rates(task: str, arm: str) -> pd.Series:
    """Below-identity rate at sigma = 75 per seed (protocol collapse indicator, > 0.5)."""
    if task == J:
        r = collapse_jsrt(arm, unit_table(task, arm), task=J)
        return r.set_index("seed").below_identity_sigma75
    fm = pd.read_csv(SA / "failure_modes_v1.csv.gz")
    fm = fm[(fm.task == C) & (fm.severity_order == 7)]
    if arm in ORIGINAL:
        f = fm[fm.arm == arm]
        return f.assign(b=f.psnr_pred < f.psnr_input).groupby("seed").b.mean()
    inp = fm.drop_duplicates("slice").set_index("slice").psnr_input
    m = raw(task, arm)
    top = m[(m.severity_order == 7) & (m.replicate == 0) & m.source_unit_id.isin(inp.index)].copy()
    top["below"] = top.psnr_db.to_numpy() < inp.reindex(top.source_unit_id).to_numpy()
    return top.groupby("seed").below.mean()


def seed_summary(task: str, arm: str) -> pd.DataFrame:
    e = endpoints(unit_table(task, arm))
    s = e.groupby("seed").mean()
    s["valid"] = s.index.isin(valid_seeds(task, arm))
    s["below75"] = collapse_rates(task, arm).reindex(s.index)
    s["collapsed"] = s.below75 > 0.5
    s.insert(0, "arm", NAME[arm]); s.insert(0, "task", task)
    return s.reset_index()


def paired(ea: pd.DataFrame, eb: pd.DataFrame, measure: str, name: str, task: str) -> dict:
    """Paired over shared seeds; positive favours a (loss-type measures are sign-flipped)."""
    shared = sorted(set(ea.index.get_level_values("seed")) & set(eb.index.get_level_values("seed")))
    higher = measure in ("clean", "abs_mean", "p75") or measure.startswith("P")
    r = c2.interval(ea.loc[shared, measure], eb.loc[shared, measure], name, task, measure, higher)
    r["design"] = f"paired {len(shared)} seeds"
    return r


def unpaired_boot(a: np.ndarray, b: np.ndarray, namespace: str) -> np.ndarray:
    """Exactly the replicate loop of crossed_unpaired.unpaired_crossed, returning the replicates."""
    sa, u = a.shape; sb = b.shape[0]
    rng = np.random.Generator(np.random.PCG64(derived_seed(namespace)))
    boot = np.empty(REPLICATES)
    for i in range(REPLICATES):
        ia = rng.integers(0, sa, size=sa); ib = rng.integers(0, sb, size=sb); iu = rng.integers(0, u, size=u)
        boot[i] = a[ia[:, None], iu[None, :]].mean() - b[ib[:, None], iu[None, :]].mean()
    return boot


def unpaired_re(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Estimate, SE and Satterthwaite df of crossed_unpaired's random-effects interval."""
    sa, u = a.shape; sb = b.shape[0]
    d = a.mean(axis=0) - b.mean(axis=0)
    ms_d = float(np.var(d, ddof=1))
    terms = [(u - 1, ms_d / u)]; var = ms_d / u
    for m, s in ((a, sa), (b, sb)):
        ms_s, ms_e, df_s, df_e = _two_way_ms(m)
        if ms_s > ms_e:
            var += (ms_s - ms_e) / (u * s)
            terms += [(df_s, ms_s / (u * s)), (df_e, -ms_e / (u * s))]
    df = var ** 2 / sum(c ** 2 / k for k, c in terms)
    return float(a.mean() - b.mean()), float(np.sqrt(var)), float(df)


def matrix(e: pd.DataFrame, measure: str) -> np.ndarray:
    return e[measure].unstack("unit").sort_index().to_numpy(np.float64)


def unpaired(ea: pd.DataFrame, eb: pd.DataFrame, measure: str, name: str, task: str) -> tuple[dict, np.ndarray]:
    higher = measure in ("clean", "abs_mean", "p75") or measure.startswith("P")
    sign = 1.0 if higher else -1.0
    a, b = sign * matrix(ea, measure), sign * matrix(eb, measure)
    ns = f"{task}|mean_within_independent_unit|{measure}|psnr_db|{name}"
    boot = unpaired_boot(a, b, ns)
    est, se, df = unpaired_re(a, b)
    t = stats.t.ppf(0.975, df)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return (dict(task=c2.LABEL[task], comparison=name, endpoint=measure, estimate=est, boot_lo=float(lo),
                 boot_hi=float(hi), re_lo=est - t * se, re_hi=est + t * se, re_df=df, re_se=se,
                 seeds=f"{a.shape[0]}+{b.shape[0]}", units=a.shape[1], design="unpaired"), boot)
