"""Post hoc sensitivity analyses after the round-2 internal reviews (no protocol verdict changes).

1. delta sensitivity: the prespecified JSRT rules re-applied at delta = 1.1 dB (half the lower bootstrap
   bound of H/E - E/E) besides 1.9 dB, under both the bootstrap and the random-effects interval. The
   intervals are read from the existing r1_controls CSVs; nothing is recomputed.
2. absolute measure: mean PSNR over the noise levels sigma > 0 (higher is better).
3. AUC coordinate: degradation AUC with the levels placed at sigma/75 instead of j/7.
   For 2 and 3 the existing clean and AUC rows are first reproduced with the same bootstrap namespaces.
   A measure-specific margin is re-derived by the same rule as delta (half the H/E - E/E estimate on that
   measure, per task) to show whether a verdict would read differently; this is descriptive.
4. collapse statistics: Fisher exact tests, Clopper-Pearson bounds, and the collapse count at thresholds
   0.25 / 0.5 / 0.75 of the below-input rate at sigma = 75 and sigma = 50.
5. secondary corruptions: per-arm degradation AUC per corruption, the main contrasts with both intervals,
   and below-input rates at the strongest level (identity PSNR from server_secondary_inputs.py).
Orientation: positive favours the first-named arm. Run with the repository .venv python.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import (LABEL, ORIGINAL, R1, SECONDARY, SIGMA, STRONGEST, axis_auc, gaussian_endpoints,
                    interval, raw_followup, unit_table, valid_seeds)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
STATUS = "post hoc (r2 sensitivity); not a protocol verdict"
DELTA = 1.9

# (namespace name used by the existing analysis, arm a, arm b); positive favours a.
JSRT = [("flat_vs_he", "c0", "he"), ("flat_vs_ee", "c0", "ee"), ("c0_vs_c1", "c0", "c1"), ("c1_vs_he", "c1", "he"),
        ("a1_vs_c0", "a1", "c0"), ("a2_vs_c0", "a2", "c0"), ("a3_vs_c0", "a3", "c0"), ("a4_vs_c0", "a4", "c0"),
        ("a4_vs_ee", "a4", "ee"), ("noiseaug_vs_he", "eeaug", "he"), ("heaug_vs_eeaug", "heaug", "eeaug"),
        ("he_vs_ee", "he", "ee")]
OTHER = [("flat_vs_he", "c0", "he"), ("flat_vs_ee", "c0", "ee"), ("he_vs_ee", "he", "ee")]
CONTRASTS = {"jsrt_bone": JSRT, "lodopab_ct_exploratory": OTHER, "div2k": OTHER}
SHORT = {"flat_vs_he": "C0 - H/E", "flat_vs_ee": "C0 - E/E", "c0_vs_c1": "C0 - C1", "c1_vs_he": "C1 - H/E",
         "a1_vs_c0": "A1 - C0", "a2_vs_c0": "A2 - C0", "a3_vs_c0": "A3 - C0", "a4_vs_c0": "A4 - C0",
         "a4_vs_ee": "A4 - E/E", "noiseaug_vs_he": "E/E+aug - H/E", "heaug_vs_eeaug": "H/E+aug - E/E+aug",
         "he_vs_ee": "H/E - E/E"}
EXISTING = {"jsrt_bone": ["r1c_flat_inference.csv", "amendment6_inference.csv", "a1a2_inference.csv",
                          "r1_controls_inference.csv", "r1d_c2_inference.csv"],
            "lodopab_ct_exploratory": ["l0_lodopab_inference.csv"], "div2k": ["r1d_c2_inference.csv"]}
LODOPAB_PRIMARY = [1001, 1002, 1003]


def seeds_for(task: str, arm: str) -> list[int]:
    """Valid seeds (section 5.1); the zero-bias control is reported with all its seeds and flagged."""
    if arm == "zerobias":
        return sorted(unit_table(task, arm).seed.unique().tolist())
    return valid_seeds(task, arm)


def paired_seeds(task: str, a: str, b: str) -> list[int]:
    s = sorted(set(seeds_for(task, a)) & set(seeds_for(task, b)))
    return [x for x in s if x in LODOPAB_PRIMARY] if task == "lodopab_ct_exploratory" else s


def existing_rows(task: str) -> pd.DataFrame:
    frames = []
    for f in EXISTING[task]:
        d = pd.read_csv(R1 / f)
        if "dataset" in d.columns:
            d = d[d.dataset == task]
        frames.append(d)
    return pd.concat(frames).drop_duplicates(["comparison", "endpoint"])


# ---------------------------------------------------------------------------- 1. delta sensitivity
def collapse_counts() -> dict[str, tuple[int, int]]:
    def count(f: str, arm: str, col: str = "below_identity_sigma75") -> tuple[int, int]:
        d = pd.read_csv(R1 / f); d = d[d.arm == arm]
        return int((d[col] > 0.5).sum()), len(d)
    return {"c0": count("amendment6_collapse.csv", "c0"), "c1": count("amendment6_collapse.csv", "c1"),
            "a1": count("a1a2_collapse.csv", "a1"), "a2": count("a1a2_collapse.csv", "a2"),
            "a3": count("a1a2_collapse.csv", "a3"), "a4": count("a1a2_collapse.csv", "a4"),
            "he": count("r1_controls_collapse.csv", "he (confirmatory)"),
            "ee": count("r1_controls_collapse.csv", "ee (confirmatory)"),
            "eeaug": count("r1_controls_collapse.csv", "noiseaug"),
            "heaug": count("r1d_c2_collapse.csv", "he+aug (R1-D)")}


def reading(name: str, lo: float, hi: float, d: float, k: dict[str, tuple[int, int]], clean_lo: float) -> str:
    if name in ("flat_vs_he", "c0_vs_c1"):  # protocol section 5.3, curvature
        if lo > -d and k["c0"][0] == 0:
            return "retained" + (" (equivalent)" if hi < d else "")
        return "lost" if (hi < -d or k["c0"][0] >= 2) else "inconclusive"
    if name == "c1_vs_he":  # implementation check: within +-delta, no collapse
        return "matched (interval within +-delta)" if (lo > -d and hi < d and k["c1"][0] == 0) else "not shown matched"
    if name in ("a1_vs_c0", "a2_vs_c0", "a3_vs_c0", "a4_vs_c0"):  # ingredient rule
        arm = name[:2]; n_coll = k[arm][0]
        r = ("necessary" if (hi < -d or n_coll >= 2) else
             "not necessary" if (lo > -d and n_coll == 0) else "inconclusive")
        if arm == "a4":
            r += ("; reproduces E/E" if (n_coll >= 2 and hi < -d) else
                  "; does not reproduce E/E" if (n_coll == 0 and lo > -d) else "; E/E reproduction inconclusive")
        return r
    if name == "a4_vs_ee":  # descriptive: is A4 as fragile as E/E?
        return "within +-delta of E/E" if (lo > -d and hi < d) else "not within +-delta of E/E"
    if name == "noiseaug_vs_he":  # R1-A: no collapse and matches or exceeds H/E
        return ("at least as robust (non-inferior within delta)" if (lo > -d and k["eeaug"][0] == 0)
                else "not shown at least as robust")
    if name == "heaug_vs_eeaug":  # R1-D
        if lo > 0 and clean_lo > -0.20:
            return "complementary"
        return "subsumed" if ((lo > -d and hi < d) or hi < 0) else "inconclusive"
    return "reference"


def item1() -> pd.DataFrame:
    ex = existing_rows("jsrt_bone"); k = collapse_counts()
    he_ee = ex[(ex.comparison == "he_vs_ee") & (ex.endpoint == "deg_auc")].iloc[0]
    d_low = he_ee.boot_lo / 2
    rows = []
    for name, _, _ in JSRT:
        auc = ex[(ex.comparison == name) & (ex.endpoint == "deg_auc")].iloc[0]
        clean = ex[(ex.comparison == name) & (ex.endpoint == "clean")].iloc[0]
        rec = dict(contrast=SHORT[name], estimate=auc.estimate, boot_lo=auc.boot_lo, boot_hi=auc.boot_hi,
                   re_lo=auc.re_lo, re_hi=auc.re_hi)
        for dname, d in (("1.9", DELTA), (f"{d_low:.2f}", d_low)):
            rec[f"boot_delta{dname}"] = reading(name, auc.boot_lo, auc.boot_hi, d, k, clean.boot_lo)
            rec[f"re_delta{dname}"] = reading(name, auc.re_lo, auc.re_hi, d, k, clean.re_lo)
        rows.append(rec)
    t = pd.DataFrame(rows)
    t.attrs["delta_low"] = d_low
    t["status"] = STATUS
    return t


# ------------------------------------------------------------------------- 2-3. other measures
def endpoints_cache() -> dict:
    cache = {}
    for task, contrasts in CONTRASTS.items():
        for arm in {a for _, x, y in contrasts for a in (x, y)}:
            cache[(task, arm)] = gaussian_endpoints(unit_table(task, arm))
    return cache


def item23(cache: dict) -> tuple[pd.DataFrame, list[str]]:
    rows, checks = [], []
    for task, contrasts in CONTRASTS.items():
        ex = existing_rows(task)
        for name, a, b in contrasts:
            seeds = paired_seeds(task, a, b)
            ea, eb = cache[(task, a)].loc[seeds], cache[(task, b)].loc[seeds]
            for tag, col, hb in (("clean", "clean", True), ("deg_auc", "deg_auc", False),
                                 ("abs_mean_sigma_gt0", "abs_mean", True),
                                 ("deg_auc_sigma_over_75", "deg_auc_phys", False)):
                r = interval(ea[col], eb[col], name, task, tag, hb)
                r["contrast"] = SHORT[name]
                if tag in ("clean", "deg_auc"):
                    ref = ex[(ex.comparison == name) & (ex.endpoint == tag)]
                    if len(ref):
                        ref = ref.iloc[0]
                        err = max(abs(r[c] - ref[c]) for c in ("estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"))
                        r["max_abs_diff_to_existing_csv"] = err
                        checks.append(f"V1 reproduce {LABEL[task]} {SHORT[name]} {tag}: max abs diff {err:.1e}")
                rows.append(r)
    t = pd.DataFrame(rows)
    # Measure-specific margin by the delta rule: half the H/E - E/E estimate on that measure (descriptive).
    t["margin_same_rule"] = np.nan
    for (task, tag), g in t.groupby(["task", "endpoint"]):
        ref = g[g.comparison == "he_vs_ee"]
        if tag in ("abs_mean_sigma_gt0", "deg_auc_sigma_over_75", "deg_auc") and len(ref):
            t.loc[g.index, "margin_same_rule"] = abs(ref.estimate.iloc[0]) / 2
    t["status"] = STATUS
    return t, checks


# ----------------------------------------------------------------------------- 4. collapse
def below_rates(task: str, arm: str, order: int) -> pd.DataFrame:
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    fm = fm[(fm.task == task) & (fm.severity_order == order)]
    inp = fm.drop_duplicates("slice").set_index("slice").psnr_input
    seeds = seeds_for(task, arm)
    if task == "lodopab_ct_exploratory":
        if arm in ORIGINAL:
            f = fm[fm.arm == arm].assign(below=lambda x: x.psnr_pred < x.psnr_input)
            r = f.groupby("seed").agg(below=("below", "mean"), n=("below", "size")).reset_index()
        else:
            m = raw_followup(task, arm)
            m = m[(m.corruption_axis == "gaussian") & (m.severity_order == order) & (m.replicate == 0)
                  & m.source_unit_id.isin(inp.index)].copy()
            m["below"] = m.psnr_db.to_numpy() < inp.reindex(m.source_unit_id).to_numpy()
            r = m.groupby("seed").agg(below=("below", "mean"), n=("below", "size")).reset_index()
    else:
        t = unit_table(task, arm)
        top = t[t.severity_order == order].copy()
        top["below"] = top.psnr_db.to_numpy() < inp.reindex(top.independent_unit_id).to_numpy()
        r = top.groupby("seed").agg(below=("below", "mean"), n=("below", "size")).reset_index()
    r = r[r.seed.isin(seeds)]
    return r.assign(task=LABEL[task], arm=arm, sigma=int(SIGMA[order]))


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def fisher_by_hand(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact p: sum of hypergeometric probabilities not above the observed one."""
    total, draws, succ = n1 + n2, n1, k1 + k2
    pmf = {x: stats.hypergeom.pmf(x, total, succ, draws) for x in range(max(0, draws - (total - succ)),
                                                                        min(draws, succ) + 1)}
    p_obs = pmf[k1]
    return float(sum(p for p in pmf.values() if p <= p_obs * (1 + 1e-7)))


def item4() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    arms = {"jsrt_bone": ["he", "ee", "c0", "c1", "a1", "a2", "a3", "a4", "eeaug", "heaug", "zerobias"],
            "lodopab_ct_exploratory": ["he", "ee", "c0", "c1"], "div2k": ["he", "ee", "c0"]}
    rates = pd.concat([below_rates(task, arm, o) for task, al in arms.items() for arm in al for o in (7, 6)])
    rows = []
    for (task, arm, sigma), g in rates.groupby(["task", "arm", "sigma"], sort=False):
        rec = dict(task=task, arm=arm, sigma=sigma, seeds=len(g),
                   rates=" ".join(f"{v:.2f}" for v in g.below))
        for thr in (0.25, 0.5, 0.75):
            k = int((g.below > thr).sum()); lo, hi = clopper_pearson(k, len(g))
            rec[f"collapsed_gt{thr}"] = f"{k}/{len(g)} [{lo:.2f}, {hi:.2f}]"
        rows.append(rec)
    thr_table = pd.DataFrame(rows).assign(status=STATUS)

    checks = []
    # V1: the sigma = 75 rates reproduce the existing collapse CSVs.
    ref = {("JSRT", "c0"): ("amendment6_collapse.csv", "c0"), ("JSRT", "c1"): ("amendment6_collapse.csv", "c1"),
           ("JSRT", "a1"): ("a1a2_collapse.csv", "a1"), ("JSRT", "a2"): ("a1a2_collapse.csv", "a2"),
           ("JSRT", "a3"): ("a1a2_collapse.csv", "a3"), ("JSRT", "a4"): ("a1a2_collapse.csv", "a4"),
           ("JSRT", "he"): ("r1_controls_collapse.csv", "he (confirmatory)"),
           ("JSRT", "ee"): ("r1_controls_collapse.csv", "ee (confirmatory)"),
           ("JSRT", "eeaug"): ("r1_controls_collapse.csv", "noiseaug"),
           ("JSRT", "zerobias"): ("r1_controls_collapse.csv", "biasfree"),
           ("JSRT", "heaug"): ("r1d_c2_collapse.csv", "he+aug (R1-D)"),
           ("DIV2K", "c0"): ("r1d_c2_collapse.csv", "flat (C2)"), ("DIV2K", "he"): ("r1d_c2_collapse.csv", "he"),
           ("DIV2K", "ee"): ("r1d_c2_collapse.csv", "ee"),
           ("LoDoPaB-CT", "c0"): ("l0_extension_collapse.csv", "flat"), ("LoDoPaB-CT", "he"): ("l0_extension_collapse.csv", "he"),
           ("LoDoPaB-CT", "ee"): ("l0_extension_collapse.csv", "ee"), ("LoDoPaB-CT", "c1"): ("l0_extension_collapse.csv", "r1")}
    for (task, arm), (f, label) in ref.items():
        d = pd.read_csv(R1 / f); d = d[d.arm == label]
        if "dataset" in d.columns:
            d = d[d.dataset == {"JSRT": "jsrt_bone", "DIV2K": "div2k"}[task]]
        if "source" in d.columns and arm != "c1":
            d = d[d.source == "flat+original"]
        col = "below" if "below" in d.columns else "below_identity_sigma75"
        mine = rates[(rates.task == task) & (rates.arm == arm) & (rates.sigma == 75)].set_index("seed").below
        theirs = d.set_index("seed")[col]
        theirs = theirs[theirs.index.isin(mine.index)]
        err = float(np.max(np.abs(mine.reindex(theirs.index).to_numpy() - theirs.to_numpy())))
        checks.append(f"V1 collapse rates {task} {arm} sigma75 vs {f}: max abs diff {err:.1e} over {len(theirs)} seeds")

    tests = []
    for label, (k1, n1), (k2, n2) in (("JSRT H/E vs E/E", (0, 3), (3, 3)),
                                      ("LoDoPaB-CT H/E vs E/E", (0, 3), (2, 3)),
                                      ("JSRT C0 vs A4", (0, 3), (3, 3))):
        p_scipy = float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided").pvalue)
        p_hand = fisher_by_hand(k1, n1, k2, n2)
        tests.append(dict(test=label, counts=f"{k1}/{n1} vs {k2}/{n2}", fisher_p=p_scipy, fisher_p_by_hand=p_hand,
                          cp_first="[{:.3f}, {:.3f}]".format(*clopper_pearson(k1, n1)),
                          cp_second="[{:.3f}, {:.3f}]".format(*clopper_pearson(k2, n2))))
        checks.append(f"V2 Fisher {label}: scipy {p_scipy:.4f}, hypergeometric sum {p_hand:.4f}")
    for k, n in ((0, 3), (3, 3), (2, 3), (1, 5), (0, 5)):
        lo, hi = clopper_pearson(k, n)
        ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
        checks.append(f"V2 Clopper-Pearson {k}/{n}: beta [{lo:.4f}, {hi:.4f}], binomtest [{ci.low:.4f}, {ci.high:.4f}]")
    return thr_table, pd.DataFrame(tests).assign(status=STATUS), checks


# ------------------------------------------------------------------- 5. secondary corruptions
SEC_ARMS = {"jsrt_bone": ["he", "ee", "c0", "c1", "a1", "a2", "a3", "a4", "eeaug", "heaug", "zerobias"],
            "lodopab_ct_exploratory": ["he", "ee", "c0", "c1"], "div2k": ["he", "ee", "c0"]}
SEC_CONTRASTS = {"jsrt_bone": [("flat_vs_he", "c0", "he"), ("flat_vs_ee", "c0", "ee"), ("he_vs_ee", "he", "ee"),
                               ("noiseaug_vs_he", "eeaug", "he")],
                 "lodopab_ct_exploratory": OTHER, "div2k": OTHER}


def item5() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    effect = pd.read_csv(Path(__file__).resolve().parents[2] / "results" / "original_comparison" / "effect_summary.csv")
    effect = effect[(effect.metric == "psnr_db") & (effect.aggregation == "mean_within_independent_unit")]
    aucs, arm_rows, rows, checks = {}, [], [], []
    for task, arms in SEC_ARMS.items():
        for arm in arms:
            seeds = seeds_for(task, arm)
            present = sorted(unit_table(task, arm).seed.unique().tolist())
            flag = ("all seeds below the identity map (validity flag)" if arm == "zerobias" else
                    " ".join(str(x) for x in sorted(set(present) - set(seeds))))
            for axis in SECONDARY + ["gaussian"]:
                s = axis_auc(unit_table(task, arm, axis))
                s = s[s.index.get_level_values("seed").isin(seeds)]
                aucs[(task, arm, axis)] = s
                per_seed = s.groupby(level="seed").mean()
                arm_rows.append(dict(task=LABEL[task], arm=arm, axis=axis, mean_auc=float(s.mean()),
                                     seed_means=" ".join(f"{v:.2f}" for v in per_seed), seeds=len(per_seed),
                                     validity_note=flag))
        for name, a, b in SEC_CONTRASTS[task]:
            seeds = paired_seeds(task, a, b)
            for axis in SECONDARY + ["gaussian"]:
                sa = aucs[(task, a, axis)].loc[seeds]; sb = aucs[(task, b, axis)].loc[seeds]
                if name == "he_vs_ee":  # namespace of the confirmatory analysis, to reproduce it
                    r = interval(sa, sb, "ee|he", task, f"auc|{axis}", False)
                    ref = effect[(effect.dataset == task) & (effect.endpoint == "normalized_degradation_auc")
                                 & (effect.corruption_axis == axis)].iloc[0]
                    err = max(abs(r["estimate"] - ref.estimate), abs(r["boot_lo"] - ref.ci_95_low),
                              abs(r["boot_hi"] - ref.ci_95_high))
                    checks.append(f"V1 reproduce confirmatory {LABEL[task]} H/E - E/E {axis}: max abs diff {err:.1e}")
                    r["comparison"] = name
                else:
                    r = interval(sa, sb, name, task, f"auc|{axis}", False)
                r.update(contrast=SHORT[name], axis=axis)
                rows.append(r)
    # V2: one unit by hand on a secondary axis.
    t = unit_table("jsrt_bone", "c0", "poisson")
    g = t[(t.seed == 1001) & (t.independent_unit_id == t.independent_unit_id.iloc[0])].sort_values("normalized_severity")
    x, p = g.normalized_severity.tolist(), g.psnr_db.tolist()
    hand = sum((x[i + 1] - x[i]) * ((p[0] - p[i]) + (p[0] - p[i + 1])) / 2 for i in range(len(x) - 1))
    mine = aucs[("jsrt_bone", "c0", "poisson")].loc[(1001, g.independent_unit_id.iloc[0])]
    checks.append(f"V2 hand trapezoid JSRT C0 seed 1001 poisson: {hand:.6f} vs {mine:.6f}")
    return (pd.DataFrame(arm_rows).assign(status=STATUS), pd.DataFrame(rows).assign(status=STATUS), checks)


def secondary_below_input() -> pd.DataFrame | None:
    """Below-input rate at the strongest level of each secondary corruption (replicate 0)."""
    srv = HERE / "server_out"
    if not (srv / "secondary_inputs.csv").exists():
        return None
    inp = pd.read_csv(srv / "secondary_inputs.csv")
    orig = pd.read_csv(srv / "secondary_original_preds.csv")
    rows = []
    for task, arms in SEC_ARMS.items():
        ti = inp[inp.task == task].set_index(["slice", "axis"]).psnr_input
        for arm in arms:
            seeds = seeds_for(task, arm)
            if arm in ORIGINAL:
                pr = orig[(orig.task == task) & (orig.arm == arm)].rename(columns={"psnr_pred": "psnr"})
            else:
                m = raw_followup(task, arm)
                m = m[(m.replicate == 0) & m.corruption_axis.isin(SECONDARY)]
                m = m[m.severity_order == m.corruption_axis.map(STRONGEST)]
                m = m[m.source_unit_id.astype(str).isin(set(inp[inp.task == task].slice.astype(str)))]
                pr = m.rename(columns={"source_unit_id": "slice", "corruption_axis": "axis", "psnr_db": "psnr"})
            pr = pr[pr.seed.isin(seeds)].copy()
            pr["slice"] = pr.slice.astype(str)
            ref = ti.reindex(pd.MultiIndex.from_arrays([pr.slice, pr.axis])).to_numpy()
            if np.isnan(ref).any():
                raise ValueError(f"missing identity PSNR for {task} {arm}")
            pr["below"] = pr.psnr.to_numpy() < ref
            for (axis, seed), g in pr.groupby(["axis", "seed"]):
                rows.append(dict(task=LABEL[task], arm=arm, axis=axis, level=STRONGEST[axis], seed=seed,
                                 below_input_rate=float(g.below.mean()), n=len(g)))
    return pd.DataFrame(rows).assign(status=STATUS)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    log: list[str] = []
    t1 = item1()
    t1.to_csv(OUT / "item1_delta_sensitivity.csv", index=False, float_format="%.4f")
    log.append(f"delta_low = {t1.attrs['delta_low']:.4f}")
    cache = endpoints_cache()
    # V2 for item 2: abs_mean = clean - deg_auc - (clean - PSNR_75)/14 (ordinal coordinate identity).
    e = cache[("jsrt_bone", "c0")]
    t75 = unit_table("jsrt_bone", "c0").query("severity_order == 7").set_index(["seed", "independent_unit_id"]).psnr_db
    t75.index = t75.index.set_names(["seed", "unit"])
    ident = e.clean - e.deg_auc - (e.clean - t75.reindex(e.index)) / 14
    log.append(f"V2 abs_mean identity JSRT C0: max abs diff {float(np.max(np.abs(ident - e.abs_mean))):.1e}")
    # V2 for item 3: physical-coordinate AUC by an explicit loop for one unit.
    g = unit_table("jsrt_bone", "c0").query("seed == 1001")
    g = g[g.independent_unit_id == g.independent_unit_id.iloc[0]].sort_values("severity_order")
    p = g.psnr_db.to_numpy(); xs = SIGMA / 75
    hand = sum((xs[i + 1] - xs[i]) * ((p[0] - p[i]) + (p[0] - p[i + 1])) / 2 for i in range(7))
    log.append(f"V2 hand physical AUC JSRT C0 seed 1001 unit {g.independent_unit_id.iloc[0]}: {hand:.6f} vs "
               f"{e.loc[(1001, g.independent_unit_id.iloc[0])].deg_auc_phys:.6f}")
    t23, c23 = item23(cache); log += c23
    # V1 for item 3: H/E - E/E physical AUC against seed_robust_inference (estimate and RE interval).
    for task, est, lo, hi in (("JSRT", 7.163, 1.431, 12.896), ("LoDoPaB-CT", 5.915, 4.524, 7.306),
                              ("DIV2K", -1.953, -3.154, -0.753)):
        r = t23[(t23.task == task) & (t23.comparison == "he_vs_ee") & (t23.endpoint == "deg_auc_sigma_over_75")].iloc[0]
        log.append(f"V1 physical AUC {task} H/E - E/E: {r.estimate:+.3f} [{r.re_lo:.3f}, {r.re_hi:.3f}] vs "
                   f"seed_robust_inference {est:+.3f} [{lo:.3f}, {hi:.3f}]")
    t23.to_csv(OUT / "item2_3_measures.csv", index=False, float_format="%.4f")
    thr, tests, c4 = item4(); log += c4
    thr.to_csv(OUT / "item4_collapse_thresholds.csv", index=False)
    tests.to_csv(OUT / "item4_collapse_tests.csv", index=False, float_format="%.4f")
    arm_auc, sec, c5 = item5(); log += c5
    arm_auc.to_csv(OUT / "item5_secondary_arm_auc.csv", index=False, float_format="%.4f")
    sec.to_csv(OUT / "item5_secondary_contrasts.csv", index=False, float_format="%.4f")
    below = secondary_below_input()
    if below is not None:
        below.to_csv(OUT / "item5_secondary_below_input.csv", index=False, float_format="%.4f")
        log.append(f"secondary below-input rows: {len(below)}")
    else:
        log.append("secondary below-input: server output not yet available")
    (OUT / "validation_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
