"""Amendment 7 blocks 7c (L1-only), 7d (one-property arms) and 7f (dose; as amended by Deviation 5).

Protocol: protocols/followups/r1c_amendment7_r2_runs.md; r1c_deviations.md (Deviations 4 and 5).
Validity (section 5.1) per run; invalid runs reported and excluded. Readings:
- 7c: E/E-L1 collapses in >= 2 of 3 -> "the E/E collapse does not need the adversarial term"; 0 of 3 -> "needs it";
  otherwise inconclusive. Also C0-L1 vs C0, E/E-L1 vs E/E and C0-L1 vs E/E-L1 (paired over seeds 1001-1003).
- 7d: each one-property arm (A12 keeps the calibrated initialization, A13 the feature down-scaling, A23 the bias
  tie) against C0 with the ingredient rule: retained (interval above -delta and no collapse) -> "that property
  alone suffices"; lost if below -delta or >= 2 collapses; otherwise inconclusive.
- 7f: descriptive dose reading per task over R in {0, 0.5, 1}; "graded" if the R = 0.5 mean AUC lies between the
  C0 and C1 means. Paired where seeds are shared, unpaired crossed otherwise (Deviation 5).
A conclusion is unqualified only where the random-effects interval agrees (Deviation 4).
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

import analyse_l0_lodopab as l0
from analyse_r1_controls import collapse, compare, endpoints, unit_table_confirmatory

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
sys.path.insert(0, str(HERE.parent / "r2_sensitivity"))
from crossed_unpaired import unpaired_crossed  # noqa: E402

J, C = "jsrt_bone", "lodopab_ct_exploratory"
DELTA = {J: 1.9, C: 2.0}
S3 = [1001, 1002, 1003]


def load(prefix: str, seeds) -> pd.DataFrame:
    paths = [METRICS / f"{prefix}{s}_test_metrics.parquet" for s in seeds]
    m = pd.concat(pd.read_parquet(p) for p in paths if p.exists())
    return m[m.corruption_axis == "gaussian"]


def identity(task: str) -> float:
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    return fm[(fm.task == task) & (fm.severity_order == 0)].drop_duplicates("slice").psnr_input.mean()


def valid(m: pd.DataFrame, task: str, name: str, log: list) -> pd.DataFrame:
    clean = l0.unit_table(m).query("severity_order == 0").groupby("seed").psnr_db.mean()
    bad = clean[clean <= identity(task)].index.tolist()
    log.append(f"validity {name}: clean {clean.round(2).to_dict()} (identity {identity(task):.2f}); invalid {bad}")
    return m[~m.seed.isin(bad)]


def cp(k: int, n: int) -> str:
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return f"{k}/{n} [{lo:.2f}, {hi:.2f}]"


def n_coll(m: pd.DataFrame, task: str, name: str) -> tuple[int, int, dict]:
    if task == J:
        r = collapse(name, l0.unit_table(m), task=J)
        rates = dict(zip(r.seed, r.below_identity_sigma75))
    else:
        r = l0.collapse_rates(m)
        r = r[r.arm == "flat"]
        rates = dict(zip(r.seed, r.below))
    k = int(sum(v > 0.5 for v in rates.values()))
    return k, len(rates), {s: round(v, 2) for s, v in rates.items()}


def matrix(e: pd.DataFrame, ep: str) -> np.ndarray:
    return e[ep].unstack(level=-1).sort_index(axis=1).to_numpy()


def unpaired(ea, eb, name, task):
    rows = []
    for ep, sign in (("clean", 1.0), ("deg_auc", -1.0)):
        r = unpaired_crossed(sign * matrix(ea, ep), sign * matrix(eb, ep), f"{task}|{ep}|{name}")
        rows.append(dict(comparison=name, endpoint=ep, **r))
    return rows


def rule(lo, hi, k, delta):
    if lo > -delta and k == 0:
        return "retained"
    if hi < -delta or k >= 2:
        return "lost"
    return "inconclusive"


def main() -> None:
    log, rows, counts = [], [], {}
    arms = {
        "c0": (J, load("jsrt_bone_he_followup_r1c_r0_fold0_seed", range(1001, 1009))),
        "c1": (J, load("jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", range(1001, 1009))),
        "c0_l1": (J, load("jsrt_bone_he_followup_r1c_r0l1only_fold0_seed", S3)),
        "ee_l1": (J, load("jsrt_bone_ee_followup_r1c_l1only_fold0_seed", S3)),
        "a12": (J, load("jsrt_bone_he_followup_r1c_a12freebiasstdscale_fold0_seed", S3)),
        "a13": (J, load("jsrt_bone_he_followup_r1c_a13freebiaskaiming_fold0_seed", S3)),
        "a23": (J, load("jsrt_bone_he_followup_r1c_a23stdscalekaiming_fold0_seed", S3)),
        "r05": (J, load("jsrt_bone_he_followup_r1c_r0p5_fold0_seed", S3)),
        "ct_c0": (C, load("lodopab_ct_exploratory_he_followup_r1c_r0_seed", range(1001, 1006))),
        "ct_c1": (C, load("lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", (1004, 1005, 1006, 1007, 1008, 1009))),
        "ct_r05": (C, load("lodopab_ct_exploratory_he_followup_r1c_r0p5_seed", S3)),
    }
    e = {}
    for name, (task, m) in arms.items():
        m = valid(m, task, name, log)
        arms[name] = (task, m)
        counts[name] = n_coll(m, task, name)
        e[name] = endpoints(l0.unit_table(m))
    e["ee"] = endpoints(unit_table_confirmatory("ee"))
    ee_coll = collapse("ee", unit_table_confirmatory("ee"))
    counts["ee"] = (int((ee_coll.below_identity_sigma75 > 0.5).sum()), len(ee_coll), {})

    def paired(a, b, name, task=J):
        sh = sorted(set(e[a].index.get_level_values("seed")) & set(e[b].index.get_level_values("seed")))
        return compare(e[a].loc[sh], e[b].loc[sh], f"{name} {sh}", task)

    rows += paired("c0_l1", "c0", "7c c0_l1 - c0") + paired("ee_l1", "ee", "7c ee_l1 - ee")
    rows += paired("c0_l1", "ee_l1", "7c c0_l1 - ee_l1")
    for a in ("a12", "a13", "a23"):
        rows += paired(a, "c0", f"7d {a} - c0")
    rows += paired("r05", "c0", "7f jsrt r05 - c0") + paired("r05", "c1", "7f jsrt r05 - c1")
    rows += paired("ct_r05", "ct_c0", "7f ct r05 - c0", C)
    rows += unpaired(e["ct_r05"], e["ct_c1"], "7f ct r05 - c1 (unpaired)", C)
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "a7cdf_inference.csv", index=False, float_format="%.4f")
    print("\n".join(log))
    for name, (k, n, rates) in counts.items():
        print(f"collapse {name}: {cp(k, n)} {rates}")
    print("seed-mean AUC:", {k: v.deg_auc.groupby("seed").mean().round(2).to_dict() for k, v in e.items() if k != "ee"})
    keep = ["comparison", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"]
    print(res[keep].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    k_ee = counts["ee_l1"][0]
    print("7c reading:", "does not need adversarial term" if k_ee >= 2 else "needs it" if k_ee == 0 else "inconclusive")
    for a in ("a12", "a13", "a23"):
        r = res[res.comparison.str.startswith(f"7d {a}") & (res.endpoint == "deg_auc")].iloc[0]
        k = counts[a][0]
        print(f"7d {a}: boot {rule(r.boot_lo, r.boot_hi, k, 1.9)}, RE {rule(r.re_lo, r.re_hi, k, 1.9)}")
    for task, (c0, r05, c1) in {J: ("c0", "r05", "c1"), C: ("ct_c0", "ct_r05", "ct_c1")}.items():
        mu = {k: e[k].deg_auc.groupby("seed").mean().mean() for k in (c0, r05, c1)}
        lo, hi = sorted([mu[c0], mu[c1]])
        print(f"7f {task}: mean AUC C0 {mu[c0]:.2f}, R=0.5 {mu[r05]:.2f}, C1 {mu[c1]:.2f} -> "
              f"{'graded' if lo <= mu[r05] <= hi else 'not graded'}")


if __name__ == "__main__":
    main()
