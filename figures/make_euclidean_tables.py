"""Standard and property-augmented Euclidean generators, and the added seeds of the Euclidean arms.

Writes into tables/:
  supp_s_euclid.tex           the complete account of these runs (text with its numbers, per-seed tables,
                              comparison table); make_supplement_assembled.py cuts the supplement's tables out of it;
  supp_tab_blocks_euclid.tex  the rows of these blocks for the table of planned analyses;
  euclid_contrasts.csv        every contrast (degradation AUC at j/7 and at sigma/75, mean absolute PSNR, clean
                              PSNR) with the paired crossed bootstrap and the random-effects interval;
  euclid_arms.csv             per-arm summaries (valid seeds, collapse count, means).
Inputs: the per-run test metrics (data/metrics/ or $HGC_METRICS), the unit table of the original comparison, and
results/euclidean_baselines/lr_selection.json (the learning-rate selection record of the standard U-Net, written
once before its main runs). Same loaders, validity rule, collapse indicator and interval code as the other analyses;
the AUC and clean-PSNR intervals are checked against analysis/euclidean_baselines/*_inference.csv.
Usage (from the repository root, after the analyses): python figures/make_euclidean_tables.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, fisher_exact
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tables"
SA = REPO / "analysis"
R1, R2S, EUC = SA / "r1_controls", SA / "r2_sensitivity", SA / "euclidean_baselines"
METRICS = Path(os.environ.get("HGC_METRICS", REPO / "data" / "metrics"))
sys.path[:0] = [str(R1), str(R2S), str(SA)]

import analyse_a7cdf as a  # noqa: E402
import analyse_l0_lodopab as l0  # noqa: E402
import common as cm  # noqa: E402
from analyse_r1_controls import collapse  # noqa: E402

J, C = a.J, a.C
DELTA = 1.9
WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}
SEEDS5 = range(1001, 1006)
PREFIX = {"std": "jsrt_bone_ee_followup_r1c_stdunet_lrx03_fold0_seed",
          "scal": "jsrt_bone_ee_followup_r1c_eedownscale_fold0_seed",
          "calib": "jsrt_bone_ee_followup_r1c_eecalib_fold0_seed",
          "c0": "jsrt_bone_he_followup_r1c_r0_fold0_seed"}
REFNAME = {"std": "std_unet", "scal": "ee_down", "calib": "ee_calib"}
# Added seeds of the original Euclidean arms (pooled with the original seeds after the evaluator check).
MORE = {"ee": "jsrt_bone_ee_followup_r1c_ee_fold0_seed", "eeaug": "jsrt_bone_ee_followup_r1c_noiseaug_fold0_seed",
        "eect": "lodopab_ct_exploratory_ee_followup_r1c_ee_seed"}
EVALCHECK = {"E/E": ("a10eq_jsrt_bone_ee_m7_seed1001", "orig_ee_1001"),
             "E/E+aug": ("a10eq_jsrt_bone_ee_noiseaug_seed1001", "orig_eeaug_1001")}
LABEL = {"std": "E/E (std.)", "scal": "E/E+scal.", "calib": "E/E+calib.", "ee": "E/E", "c0": "C0"}
LONG = {"std": "standard Euclidean U-Net", "scal": "E/E with the feature down-scaling",
        "calib": "E/E with the calibrated initialization"}


def neg(v: float, fmt: str = "{:+.2f}") -> str:
    return fmt.format(v).replace("-", "$-$")


def iv(lo: float, hi: float) -> str:
    if np.isnan(lo) or np.isnan(hi):
        return "--"
    return f"[{lo:.2f}, {hi:.2f}]".replace("-", "$-$")


def seed_table(t: pd.DataFrame, below: pd.Series, ident: float) -> pd.DataFrame:
    """Per seed: clean, mean degradation AUC, mean absolute PSNR, PSNR at sigma = 75, below-input rate, validity."""
    e = cm.gaussian_endpoints(t)
    out = pd.DataFrame({"clean": e.clean.groupby("seed").mean(), "auc": e.deg_auc.groupby("seed").mean(),
                        "abs_mean": e.abs_mean.groupby("seed").mean()})
    out["p75"] = t[t.severity_order == 7].groupby("seed").psnr_db.mean()
    out["below75"] = below
    out["valid"] = out.clean > ident
    return out


def per_seed_raw(prefix: str, seeds) -> pd.DataFrame:
    """Every run that exists (valid or not): clean, below-input rate at sigma = 75, AUC, PSNR at 75, mean PSNR."""
    t = l0.unit_table(a.load(prefix, seeds))
    r = collapse(prefix, t, J).set_index("seed").below_identity_sigma75
    return seed_table(t, r, a.identity(J))


def evaluator_check() -> dict:
    """The original seed-1001 checkpoints of E/E and E/E+aug, re-evaluated with the evaluator of the added runs,
    must reproduce the stored per-image metrics to 1e-4 dB before original and added seeds are pooled."""
    key = ["source_unit_id", "corruption", "corruption_axis", "severity_order", "replicate"]
    orig = {"orig_ee_1001": METRICS / "jsrt_bone_ee_m7_generator_confirmatory_fold0_seed1001_test_metrics.parquet",
            "orig_eeaug_1001": METRICS / "jsrt_bone_ee_followup_r1_noiseaug_fold0_seed1001_test_metrics.parquet"}
    out = {}
    for lab, (new, o) in EVALCHECK.items():
        x = pd.read_parquet(METRICS / f"{new}_test_metrics.parquet")
        y = pd.read_parquet(orig[o])
        mm = x.merge(y, on=key, suffixes=("_n", "_o"))
        if not len(mm) == len(x) == len(y):
            raise SystemExit(f"evaluator check {lab}: cases do not match")
        out[lab] = (len(mm), float((mm.psnr_db_n - mm.psnr_db_o).abs().max()))
    if max(d for _, d in out.values()) > 1e-4:
        raise SystemExit(f"evaluator check failed {out}: added seeds must not be pooled")
    return out


def more_seeds() -> dict:
    """Original plus added seeds of E/E (JSRT, LoDoPaB-CT) and E/E+aug (JSRT).
    Returns {arm: (per-seed rows of every run, pooled unit table)}. The pooled table keeps the original seeds as in
    the 28-model comparison (whose plan had no validity rule) and the valid added seeds; E/E+aug is a follow-up arm,
    so the rule applies to all its seeds."""
    out = {}
    fm = pd.read_csv(SA / "failure_modes_v1.csv.gz")
    for k, task, orig_arm in (("ee", J, "ee"), ("eeaug", J, "eeaug"), ("eect", C, "ee")):
        orig = cm.unit_table(task, orig_arm)
        raw = a.load(MORE[k], range(1004, 1009))
        t_all = pd.concat([orig, l0.unit_table(raw)[orig.columns]], ignore_index=True)
        if task == J:
            below = collapse(k, t_all, J).set_index("seed").below_identity_sigma75
        else:  # LoDoPaB-CT: replicate 0 per test slice, as for every CT arm
            top = fm[(fm.task == C) & (fm.severity_order == 7) & (fm.arm == "ee")]
            r_old = top.assign(b=top.psnr_pred < top.psnr_input).groupby("seed").b.mean()
            rn = l0.collapse_rates(raw)
            below = pd.concat([r_old, rn[rn.arm == "flat"].set_index("seed").below])
        rows = seed_table(t_all, below, a.identity(task))
        rows["original"] = rows.index < 1004
        keep = rows.index[(rows.original & (k != "eeaug")) | rows.valid]
        rows["pooled"] = rows.index.isin(keep)
        out[k] = (rows, t_all[t_all.seed.isin(keep)].reset_index(drop=True))
    return out


def main() -> None:
    ident = a.identity(J)
    check = evaluator_check()
    more = more_seeds()
    seeds, ends = {}, {}
    for k in ("std", "scal", "calib", "c0"):
        rng = range(1001, 1009) if k == "c0" else SEEDS5
        seeds[k] = per_seed_raw(PREFIX[k], rng)
        m = a.valid(a.load(PREFIX[k], rng), J, k, [])
        ends[k] = cm.gaussian_endpoints(l0.unit_table(m))
    ends["ee"] = cm.gaussian_endpoints(more["ee"][1])
    ends["ee_orig"] = cm.gaussian_endpoints(cm.unit_table(J, "ee"))
    ends["eeaug"] = cm.gaussian_endpoints(more["eeaug"][1])
    ends["eect"] = cm.gaussian_endpoints(more["eect"][1])
    ends["c0ct"] = cm.gaussian_endpoints(l0.unit_table(a.valid(a.load("lodopab_ct_exploratory_he_followup_r1c_r0_seed",
                                                                         range(1001, 1006)), C, "c0ct", [])))
    ee_seed_clean = ends["ee"].clean.groupby("seed").mean()
    ee_valid = sorted(ee_seed_clean[ee_seed_clean > ident].index)

    def pair(x, y, restrict=None):
        sh = sorted(set(ends[x].index.get_level_values("seed")) & set(ends[y].index.get_level_values("seed")))
        return [s for s in sh if restrict is None or s in restrict]

    # (arm, reference label, arm endpoints, reference endpoints, seeds, comparison name = bootstrap namespace, task)
    plan = []
    for k in ("std", "scal", "calib"):
        sh = pair(k, "ee")
        plan.append((k, "ee", k, "ee", sh, f"10 {REFNAME[k]} vs pooled E/E paired {sh}", J))
        sh = pair(k, "ee", ee_valid)
        plan.append((k, "ee_valid", k, "ee", sh, f"10 {REFNAME[k]} vs pooled E/E paired {sh}", J))
        sh = pair(k, "ee_orig")
        plan.append((k, "ee_orig", k, "ee_orig", sh, f"10 {REFNAME[k]} vs E/E {sh}", J))
        sh = pair(k, "c0")
        plan.append((k, "c0", k, "c0", sh, f"10 {REFNAME[k]} vs C0 {sh}", J))
    sh = pair("c0", "ee")
    plan.append(("c0", "ee", "c0", "ee", sh, f"10a C0 vs E/E {sh}", J))
    sh = pair("c0", "ee", ee_valid)
    plan.append(("c0", "ee_valid", "c0", "ee", sh, f"10a C0 vs E/E excl 1001 {sh}", J))
    sh = pair("eeaug", "ee")
    plan.append(("eeaug", "ee", "eeaug", "ee", sh, f"10a E/E+aug vs E/E {sh}", J))
    sh = pair("c0ct", "eect")
    plan.append(("c0ct", "eect", "c0ct", "eect", sh, f"10d C0 vs E/E (CT) {sh}", C))
    rows = []
    for arm, ref, x, y, sh, name, task in plan:
        ea, eb = ends[x].loc[sh], ends[y].loc[sh]
        for ep, hb in (("deg_auc", False), ("deg_auc_phys", False), ("abs_mean", True), ("clean", True)):
            r = cm.interval(ea[ep], eb[ep], name, task, ep, hb)
            r.update(arm=arm, ref=ref, n=len(sh))
            rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "euclid_contrasts.csv", index=False, float_format="%.4f")

    # consistency with the analyses of record: AUC and clean-PSNR intervals with the same bootstrap namespace
    hits = 0
    for f in ("baselines_inference.csv", "added_seeds_inference.csv"):
        ref = pd.read_csv(EUC / f)
        for r in res[res.endpoint.isin(["deg_auc", "clean"])].itertuples():
            hit = ref[(ref.comparison == r.comparison) & (ref.endpoint == r.endpoint)]
            if len(hit):
                h = hit.iloc[0]
                diff = max(abs(h.estimate - r.estimate), abs(h.boot_lo - r.boot_lo), abs(h.boot_hi - r.boot_hi),
                           abs(h.re_lo - r.re_lo), abs(h.re_hi - r.re_hi))
                assert diff < 1e-3, f"{r.comparison} {r.endpoint}: differs from {f} by {diff}"
                hits += 1
    print(f"contrasts agree with baselines_inference.csv / added_seeds_inference.csv ({hits} matches)")

    arms = []
    for k in ("std", "scal", "calib", "c0"):
        s = seeds[k]
        v = s[s.valid]
        arms.append(dict(arm=k, run=len(s), valid=len(v), collapsed=int((v.below75 > 0.5).sum()),
                         auc=v.auc.mean(), p75=v.p75.mean(), clean=v.clean.mean(), abs_mean=v.abs_mean.mean(),
                         clean_min=v.clean.min(), clean_max=v.clean.max()))
    for k in ("ee", "eeaug", "eect"):
        s = more[k][0]
        v = s[s.pooled]
        arms.append(dict(arm=k, run=len(s), valid=len(v), collapsed=int((v.below75 > 0.5).sum()),
                         auc=v.auc.mean(), p75=v.p75.mean(), clean=v.clean.mean(), abs_mean=v.abs_mean.mean(),
                         clean_min=v.clean.min(), clean_max=v.clean.max()))
    arms = pd.DataFrame(arms).set_index("arm")
    arms.to_csv(OUT / "euclid_arms.csv", float_format="%.4f")
    for k in ("std", "scal", "calib"):
        print(k, seeds[k].round(3).to_dict("index"))
    for k in ("ee", "eeaug", "eect"):
        print(k, more[k][0].round(3).to_dict("index"))
    print("evaluator check", check)
    write_section(seeds, arms, res, ident, ee_valid, more, check)


def get(res: pd.DataFrame, arm: str, ref: str, ep: str) -> pd.Series:
    return res[(res.arm == arm) & (res.ref == ref) & (res.endpoint == ep)].iloc[0]


def reading(arms: pd.DataFrame, res: pd.DataFrame, k: str) -> str:
    """Readings as fixed: they apply once all five planned seeds have run; invalid runs are not replaced, and the
    no-collapse branches need five valid seeds."""
    a_ = arms.loc[k]
    if a_.run < 5:
        return "interim"
    if k == "std":
        return ("does not collapse" if a_.collapsed == 0 and a_.valid == 5 else
                "also collapses" if a_.collapsed >= 2 else "inconclusive")
    lo = get(res, k, "ee", "deg_auc").boot_lo
    if a_.collapsed == 0 and a_.valid == 5 and lo > DELTA:
        return "gives the robustness"
    return "does not" if a_.collapsed >= 2 else "inconclusive"


def fisher_pooled(more: dict) -> list:
    """Pooled two-task collapse test, E/E vs H/E (post hoc in the original analysis; descriptive here)."""
    fm = pd.read_csv(SA / "failure_modes_v1.csv.gz")
    he = fm[(fm.task.isin([J, C])) & (fm.severity_order == 7) & (fm.arm == "he")]
    he_r = he.assign(b=he.psnr_pred < he.psnr_input).groupby(["task", "seed"]).b.mean()
    k_he, n_he = int((he_r > 0.5).sum()), len(he_r)
    out = []
    for tag, drop in (("all", ()), ("without seed 1001", (1001,))):
        kk = nn = 0
        for k in ("ee", "eect"):
            s = more[k][0]
            s = s[s.pooled & ~((k == "ee") & s.index.isin(drop))]
            kk += int((s.below75 > 0.5).sum()); nn += len(s)
        out.append(dict(tag=tag, k=kk, n=nn, k_he=k_he, n_he=n_he,
                        p=float(fisher_exact([[kk, nn - kk], [k_he, n_he - k_he]])[1])))
    return out


def cpb(k: int, n: int) -> str:
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return f"{k} of {n} seeds (exact 95\\% interval {lo:.2f} to {hi:.2f})"


def more_section(more: dict, res: pd.DataFrame, check: dict, ident: float, c0_rows: pd.DataFrame) -> tuple[str, str]:
    """Subsection and per-seed table for the seeds added to E/E and E/E+aug (JSRT) and E/E (LoDoPaB-CT)."""
    ee, aug, ct = (more[k][0] for k in ("ee", "eeaug", "eect"))
    nc = lambda d: int((d.below75 > 0.5).sum())  # noqa: E731
    ee_p, aug_p, ct_p = ee[ee.pooled], aug[aug.pooled], ct[ct.pooled]
    ee_inv = ee.index[~ee.pooled].tolist()
    ee_low = ee.index[ee.original & ~ee.valid].tolist()
    ee_nc = ee_p.index[ee_p.below75 <= 0.5].tolist()
    ct_new = ct[~ct.original]
    fis = fisher_pooled(more)
    ncase = f"{next(iter(check.values()))[0]:,}".replace(",", "{,}")
    c0_max = c0_rows[c0_rows.valid].auc.max()
    nc_vs_c0 = ("still lost more PSNR to noise than any C0 seed" if len(ee_nc) and ee_p.loc[ee_nc].auc.min() > c0_max
                else "lost less PSNR to noise than some C0 seed")
    share = lambda k, n: ("in no seed" if k == 0 else "in every seed" if k == n else  # noqa: E731
                          "in half of the seeds" if 2 * k == n else "in most seeds" if 2 * k > n else "in a minority of seeds")

    def ci(r):
        re_ = iv(r.re_lo, r.re_hi).replace("[", "(").replace("]", ")")
        return f"{neg(r.estimate)}~dB {iv(r.boot_lo, r.boot_hi)} {re_}"

    c0ee, c0ee_v = get(res, "c0", "ee", "deg_auc"), get(res, "c0", "ee_valid", "deg_auc")
    c0ct = get(res, "c0ct", "eect", "deg_auc")
    augee = get(res, "eeaug", "ee", "deg_auc")
    ident_ct = a.identity(C)
    L = [r"\begin{table}[!htbp]",
         r"\caption{Original Euclidean Arms With Added Seeds: Per Seed}\label{tab:supp-euclid-more}",
         r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
         r"\textbf{Arm} & \textbf{Seed} & \textbf{Clean} & \textbf{Below input} & \textbf{Coll.} & "
         r"\textbf{AUC} & \textbf{PSNR, $\sigma=75$} & \textbf{Mean PSNR}\\", r"\midrule"]
    for lab, d in (("E/E, JSRT", ee), ("E/E+aug, JSRT", aug), ("E/E, LoDoPaB-CT", ct)):
        for i, (seed, r) in enumerate(d.iterrows()):
            coll = ("yes" if r.below75 > 0.5 else "no") if r.pooled else "invalid"
            mark = r"$^{\ast}$" if r.original else ""
            L.append(f"{lab if i == 0 else ''} & {seed}{mark} & {r.clean:.2f} & {r.below75:.2f} & {coll} & "
                     f"{r.auc:.2f} & {r.p75:.1f} & {r.abs_mean:.2f}\\\\")
        L.append(r"\addlinespace")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}\\[3pt]",
          r"\parbox{0.95\linewidth}{\scriptsize Columns as in Table~\ref{tab:supp-euclid-seeds}; LoDoPaB-CT over the "
          rf"60 test patients, identity map {ident_ct:.2f}~dB (JSRT {ident:.2f}~dB). $^\ast$Seeds of the original "
          r"comparison (E/E) or of the first augmentation block (E/E+aug), also listed in "
          r"Tables~\ref{tab:supp-seeds-jsrt} and~\ref{tab:supp-seeds-lodopab}. The original E/E seeds are kept as in the "
          r"28-model comparison, whose plan had no validity rule; added seeds follow the rule.}",
          r"\end{table}"]
    tab = "\n".join(L)
    text = (
        r"\subsection{More Seeds for the Original Euclidean Arms}\label{supp:euclid-more}" "\n\n"
        r"Five seeds each were added to E/E and E/E+aug (JSRT) and to E/E (LoDoPaB-CT) with the original "
        r"configurations, and pooled with the original seeds because the re-evaluated seed-1001 checkpoints "
        rf"reproduced the stored per-image PSNR (largest difference {max(d for _, d in check.values()):.1f}~dB), the "
        r"condition fixed for pooling (Table~\ref{tab:supp-euclid-more}). E/E collapsed in "
        rf"{cpb(nc(ee_p), len(ee_p))} on bone suppression ({nc(ee_p[~ee_p.index.isin(ee_low)])} of "
        rf"{len(ee_p) - len(ee_low)} without seed {', '.join(map(str, ee_low))}) and in {cpb(nc(ct_p), len(ct_p))} on "
        rf"low-dose CT, E/E+aug in {nc(aug_p)} of {len(aug_p)}; pooled over both tasks, E/E collapsed in "
        rf"{fis[0]['k']} of {fis[0]['n']} seeds and H/E in {fis[0]['k_he']} of {fis[0]['n_he']} (Fisher exact "
        rf"$p={fis[0]['p']:.3f}$; {fis[1]['p']:.3f} without seed {', '.join(map(str, ee_low))}; descriptive). "
        r"Contrasts with C0: Table~\ref{tab:supp-euclid-comp}."
    )
    return text, tab


def write_section(seeds, arms, res, ident, ee_valid, more, check) -> None:
    lr = json.loads((REPO / "results" / "euclidean_baselines" / "lr_selection.json").read_text())
    sc = lr["scores_mean_clean_psnr_db"]
    mult = {"lrx03": r"$\times$0.3", "lrx1": r"$\times$1", "lrx3": r"$\times$3"}
    rate = {"lrx03": r"$6\times10^{-5}$", "lrx1": r"$2\times10^{-4}$", "lrx3": r"$6\times10^{-4}$"}
    assert abs(lr["learning_rate"] - 6e-5) < 1e-12 and lr["selected"] == "lrx03"
    s_std, s_scal, s_cal = (arms.loc[k] for k in ("std", "scal", "calib"))
    n_scal = int(s_scal.valid)
    scal_done = n_scal == 5
    cal_invalid = seeds["calib"][~seeds["calib"].valid].index.tolist()
    cs = seeds["calib"]
    stalled = [s_ for s_ in cal_invalid if cs.loc[s_, "auc"] < 0.05 and abs(cs.loc[s_, "p75"] - cs.loc[s_, "clean"]) < 0.05]
    below_id = [s_ for s_ in cal_invalid if s_ not in stalled]
    cal_bits = []
    if stalled:
        cal_bits.append(f"seed{'s' if len(stalled) > 1 else ''} {', '.join(map(str, stalled))} did not train, "
                        f"with {cs.loc[stalled[0], 'clean']:.2f}~dB at every level")
    if below_id:
        cal_bits.append(f"seed{'s' if len(below_id) > 1 else ''} {', '.join(map(str, below_id))} fit clean images "
                        "below the identity map")
    cal_note = ("E/E+calib.: " + "; ".join(cal_bits) + ".") if cal_bits else ""

    # per-seed table
    L = [r"\begin{table}[!htbp]",
         r"\caption{Standard and Property-Augmented Euclidean Generators on Bone Suppression: Per Seed}"
         r"\label{tab:supp-euclid-seeds}",
         r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
         r"\textbf{Arm} & \textbf{Seed} & \textbf{Clean} & \textbf{Below input} & \textbf{Coll.} & "
         r"\textbf{AUC} & \textbf{PSNR, $\sigma=75$} & \textbf{Mean PSNR}\\", r"\midrule"]
    for k in ("std", "scal", "calib"):
        s = seeds[k]
        for i, (seed, r) in enumerate(s.iterrows()):
            name = LABEL[k] if i == 0 else ""
            coll = ("yes" if r.below75 > 0.5 else "no") if r.valid else "invalid"
            L.append(f"{name} & {seed} & {r.clean:.2f} & {r.below75:.2f} & {coll} & {r.auc:.2f} & {r.p75:.1f} & "
                     f"{r.abs_mean:.2f}\\\\")
        L.append(r"\addlinespace")
    L[-1] = r"\midrule"
    c0 = arms.loc["c0"]
    L.append(f"C0 (mean) & 1001--1008 & {c0.clean:.2f} & -- & 0/{int(c0.valid)} & {c0.auc:.2f} & {c0.p75:.1f} & "
             f"{c0.abs_mean:.2f}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\\[3pt]",
          r"\parbox{0.95\linewidth}{\scriptsize Bone suppression (JSRT), Gaussian noise; PSNR in dB. Clean: clean "
          rf"test PSNR; the identity map gives {ident:.2f}~dB, and a run at or below it is invalid (excluded, not "
          r"replaced). Below input: fraction of test images whose output is worse than the noisy input at "
          r"$\sigma=75$; Coll.: collapsed (fraction above 0.5). AUC: degradation AUC, levels spaced $j/7$ (smaller "
          r"is more robust). Mean PSNR: mean absolute PSNR over $\sigma>0$. "
          + ("" if scal_done else rf"E/E+scal.: {n_scal} of five planned seeds. ")
          + cal_note + "}",
          r"\end{table}"]
    tab_seeds = "\n".join(L)

    # comparison table
    L = [r"\begin{table}[!htbp]",
         r"\caption{Euclidean Generators Added Later: Comparisons}\label{tab:supp-euclid-comp}",
         r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.5pt}", r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
         r"\textbf{X vs Y} & \textbf{$n$} & \textbf{Measure} & \textbf{Est.} & \textbf{Bootstrap 95\%} & "
         r"\textbf{Random eff.\ 95\%} & \textbf{$\sigma/75$}\\"]
    for k in ("std", "scal", "calib"):
        L.append(r"\midrule")
        for ref, rl in (("ee", "E/E"), ("ee_valid", "E/E, valid seeds"), ("c0", "C0")):
            for j, (ep, lab) in enumerate((("deg_auc", "AUC"), ("abs_mean", "Mean PSNR"), ("clean", "Clean"))):
                r = get(res, k, ref, ep)
                ph = neg(get(res, k, ref, "deg_auc_phys").estimate) if ep == "deg_auc" else ""
                first = f"{LABEL[k]} vs {rl}" if j == 0 else ""
                n = str(int(r.n)) if j == 0 else ""
                L.append(f"{first} & {n} & {lab} & {neg(r.estimate)} & {iv(r.boot_lo, r.boot_hi)} & "
                         f"{iv(r.re_lo, r.re_hi)} & {ph}\\\\")
    L.append(r"\midrule")
    L.append(r"\multicolumn{7}{@{}l}{\emph{More seeds for the original Euclidean arms (Section~\ref{supp:euclid-more})}}\\")
    for arm, ref, lab_ in (("c0", "ee", "C0 vs E/E"), ("c0", "ee_valid", "C0 vs E/E, valid seeds"),
                           ("eeaug", "ee", "E/E+aug vs E/E"), ("c0ct", "eect", "C0 vs E/E, low-dose CT")):
        for j, (ep, lab) in enumerate((("deg_auc", "AUC"), ("abs_mean", "Mean PSNR"), ("clean", "Clean"))):
            r = get(res, arm, ref, ep)
            ph = neg(get(res, arm, ref, "deg_auc_phys").estimate) if ep == "deg_auc" else ""
            L.append(f"{lab_ if j == 0 else ''} & {str(int(r.n)) if j == 0 else ''} & {lab} & {neg(r.estimate)} & "
                     f"{iv(r.boot_lo, r.boot_hi)} & {iv(r.re_lo, r.re_hi)} & {ph}\\\\")
    L += [r"\bottomrule", r"\end{tabular}\\[3pt]",
          r"\parbox{0.95\linewidth}{\scriptsize Paired over the seeds both arms share ($n$). Positive values favor "
          r"X: for the AUC, X degraded less; for the mean and clean PSNR, X scored higher. Bootstrap: 95\% crossed "
          r"bootstrap over seeds and test images, which decides the readings; random effects: the wider "
          r"seed-level interval. $\sigma/75$: the AUC estimate with the levels at the spacing of the written plan. "
          r"E/E includes its added seeds (Table~\ref{tab:supp-euclid-more}). "
          rf"E/E, valid seeds: without the original E/E seed whose clean PSNR is below the identity map "
          rf"(seeds {', '.join(map(str, ee_valid))}). Bone suppression unless stated.}}",
          r"\end{table}"]
    tab_comp = "\n".join(L)

    std_ee, std_c0 = get(res, "std", "ee", "deg_auc"), get(res, "std", "c0", "deg_auc")
    std_ee_cl = get(res, "std", "ee", "clean")
    std_c0_abs = get(res, "std", "c0", "abs_mean")
    std_ee_abs = get(res, "std", "ee", "abs_mean")
    fm = pd.read_csv(SA / "failure_modes_v1.csv.gz")
    noisy75 = fm[(fm.task == J) & (fm.severity_order == 7)].drop_duplicates("slice").psnr_input.mean()
    scal_ee, scal_c0 = get(res, "scal", "ee", "deg_auc"), get(res, "scal", "c0", "deg_auc")
    scal_c0_cl = get(res, "scal", "c0", "clean")
    scal_c0_abs = get(res, "scal", "c0", "abs_mean")
    s_scal = arms.loc["scal"]
    cal_ee = get(res, "calib", "ee", "deg_auc")
    rd_std, rd_scal, rd_cal = (reading(arms, res, k) for k in ("std", "scal", "calib"))
    sh_scal = "--".join(map(str, (1001, 1005))) if int(get(res, "scal", "ee", "deg_auc").n) == 5 else "?"
    # the text below states that E/E (std.) and E/E did not differ in absolute PSNR: check it
    assert std_ee_abs.boot_lo < 0 < std_ee_abs.boot_hi and std_ee_abs.re_lo < 0 < std_ee_abs.re_hi
    scal_orig = get(res, "scal", "ee_orig", "deg_auc")
    cal_c0 = get(res, "calib", "c0", "deg_auc")

    def ci(r):  # supplement convention: bootstrap [brackets], random effects (parentheses)
        re_ = iv(r.re_lo, r.re_hi).replace("[", "(").replace("]", ")")
        return f"{neg(r.estimate)}~dB {iv(r.boot_lo, r.boot_hi)} {re_}"

    if scal_done:
        scal_text = (rf"No valid seed of E/E+scal.\ collapsed (0 of {n_scal}), and it degraded less than E/E "
                     rf"({ci(scal_ee)}); the bootstrap interval lies above $+\delta$, so the reading fixed in "
                     rf"advance applies: \emph{{the down-scaling gives the Euclidean generator the robustness}}"
                     + (" (the random-effects interval agrees)" if scal_ee.re_lo > DELTA else
                        r" (by the bootstrap; the random-effects interval also excludes zero but extends below "
                        r"$+\delta$)") + ". "
                     + rf"(Three original E/E seeds: {ci(scal_orig)}.) ")
    else:
        scal_text = (rf"With {WORD[n_scal]} of the five planned seeds, the reading is not yet applied. No valid seed "
                     rf"collapsed (0 of {n_scal}), and E/E+scal.\ degraded less than E/E ({ci(scal_ee)}). ")
    both = scal_c0.boot_lo > -DELTA and scal_c0.re_lo > -DELTA
    differs = scal_c0.boot_lo > 0 or scal_c0.boot_hi < 0
    margin = ("stayed within the margin under both intervals" if both else
              "stayed within the margin by the bootstrap" if scal_c0.boot_lo > -DELTA else "did not stay within the margin")
    scal_text += (rf"Against the flat network C0 it {margin}" + ("" if differs else " and was not shown to differ")
                  + rf": AUC {ci(scal_c0)}; mean PSNR {ci(scal_c0_abs)}. Its clean PSNR was "
                  rf"{abs(scal_c0_cl.estimate):.2f}~dB " + ("lower" if scal_c0_cl.estimate < 0 else "higher")
                  + r" than C0's in point estimate (bootstrap " + iv(scal_c0_cl.boot_lo, scal_c0_cl.boot_hi)
                  + rf"), and its mean PSNR at $\sigma=75$ was {s_scal.p75:.1f}~dB against {arms.loc['c0'].p75:.1f}~dB "
                  r"for C0 (means over seeds).")

    scal_head = ("The down-scaling alone made the Euclidean generator robust." if rd_scal == "gives the robustness"
                 else "The down-scaling alone: no collapse so far." if not scal_done else
                 f"The down-scaling alone: {rd_scal}.")
    cal_invalid_text = "; ".join(cal_bits) if cal_bits else "every seed is valid"
    more_text, tab_more = more_section(more, res, check, ident, seeds["c0"])
    text = rf"""\section{{Euclidean Generators Added Later}}\label{{supp:euclid}}

These arms were added after all main results were known and test two questions: does a
standard, tuned Euclidean U-Net also collapse, and does a single property of the flat network make the Euclidean
generator robust? The designs, the learning-rate selection and the readings below were fixed before any of the runs.
The arms are exploratory, like the follow-up study, and every earlier reading is unchanged. All three use the
original trainer and configuration of E/E (data, update budget, optimizer, losses, discriminator, moving average and
evaluator), with only the stated changes. The validity rule of Section~\ref{{supp:protocol}} applies to every run.

\subsection{{Arms}}

\emph{{Standard Euclidean U-Net, E/E (std.).}} E/E with affine layer normalization (learnable per-channel scale and
shift, initialized to the identity) and a global residual output: the generator returns its input plus the output of
the head, clipped to $[0,1]$, instead of a sigmoid of the head. The head kernel and bias start at zero, so the
generator is the identity map at initialization. Everything else (Kaiming initialization, zero biases, ReLU, average
pooling, bilinear upsampling, skip concatenation) is as in E/E.

\emph{{E/E with the feature down-scaling, E/E+scal.}} The input is multiplied by 0.1 and the output of every layer
normalization with $C$ channels by $\min(1, m/(\sqrt{{c}}\sqrt{{C}}))$ with $c=0.1$ and $m=1$, the constants by which
the flat network scales its input and normalized features (Proposition~3 of the main text; 0.559, 0.395, 0.280, 0.198 and 0.140 for
$C=32$, 64, 128, 256 and 512). These are exactly the two factors that ablation A2 removes from the flat network.
Before training, the scaled layer normalization was checked to equal the capped tangent normalization of the
hyperbolic code for every width (maximum difference 0.0).

\emph{{E/E with the calibrated initialization, E/E+calib.}} The Euclidean counterpart of the calibrated
initialization of the hyperbolic generator: each convolution kernel and the head kernel are multiplied by the factor
that makes the mean squared per-pixel norm of the layer's output equal that of its input, on the calibration batch of the hyperbolic generator (eight training crops,
the same calibration seed). With zero biases a Euclidean convolution is linear in this factor, which therefore has a
closed form; a bisection gave the same factors (relative difference below $5\times10^{{-7}}$).

\subsection{{Learning-Rate Selection for the Standard U-Net}}

The learning rate was chosen on training data only. Within each stratum of the training set, the radiographs were
sorted by identifier, shuffled with a fixed seed, and the first 20\% held out: {lr['validation_radiographs']}
validation and 153 training radiographs. The test set was not used. Three candidates, {mult['lrx03']}, {mult['lrx1']}
and {mult['lrx3']} of the E/E learning rate (generator and discriminator together: {rate['lrx03']}, {rate['lrx1']}
and {rate['lrx3']}), were trained with one seed each on the 153 radiographs for the full schedule and evaluated on
clean validation images. The rule, fixed in advance: take the highest mean validation PSNR; exclude a candidate at or
below the identity map on the validation images; treat differences below 0.05~dB as ties, broken in favor of
$\times$1, then of the smaller rate. The candidates reached {sc['lrx03']:.2f}, {sc['lrx1']:.2f} and
{sc['lrx3']:.2f}~dB (identity map {lr['identity_mean_psnr_db']:.2f}~dB), so {mult['lrx03']} ({rate['lrx03']}) was
selected. The five main runs used it on the full training set of 191 radiographs.

\subsection{{Readings Fixed Before the Runs}}

\emph{{E/E (std.)}}: collapse in at least two of five valid seeds reads ``also collapses'', in none ``does not
collapse'', otherwise inconclusive. \emph{{E/E+scal.\ and E/E+calib.}}: no collapse in five valid seeds and a
bootstrap interval against E/E entirely above $+\delta$ ($\delta=1.9$~dB, so the arm keeps at least half of the
hyperbolic advantage over E/E) read ``the property gives the Euclidean generator the robustness''; collapse in at
least two of five reads ``it does not''; otherwise inconclusive; invalid runs are not replaced. Comparisons with
E/E pair the shared seeds ({sh_scal} for E/E (std.) and E/E+scal.), with and without the original E/E seed below the
identity map (Table~\ref{{tab:supp-euclid-comp}}).

\subsection{{Results}}

\emph{{The standard U-Net did not collapse but was far less robust than the flat network.}} No seed
collapsed (0 of {int(s_std.valid)}), so the reading is \emph{{{rd_std}}}. It fit clean images better than any other
Euclidean arm ({s_std.clean_min:.2f} to {s_std.clean_max:.2f}~dB, {std_ee_cl.estimate:.2f}~dB above E/E). On the primary
measure it lost more PSNR to noise than E/E ({ci(std_ee)}); in absolute PSNR under noise it was not shown to differ
from E/E (mean PSNR {ci(std_ee_abs)}), so its larger loss partly reflects its higher clean PSNR. Against the flat network
it was far less robust on every measure: AUC {ci(std_c0)}; mean PSNR {s_std.abs_mean:.1f}~dB against
{arms.loc['c0'].abs_mean:.1f}~dB ({ci(std_c0_abs)}). At $\sigma=75$ its output scored {s_std.p75:.1f}~dB, just above the
noisy input ({noisy75:.1f}~dB; Table~\ref{{tab:supp-euclid-seeds}}): the residual path keeps the output close to the
input, so at $\sigma=75$ no output fell below it, but little of the strong noise was removed. The collapse as
defined here is thus tied to the non-residual Euclidean design; the learning rate also differs from that of E/E
(affine), so their roles are not separated. The robustness advantage of the flat and hyperbolic networks held against
this standard, tuned U-Net.

\emph{{{scal_head}}} {scal_text}

\emph{{The calibrated initialization: {rd_cal}.}} {WORD[int(s_cal.valid)].capitalize()} of five seeds are valid
({cal_invalid_text}); none collapsed, E/E+calib.\ degraded less than E/E ({ci(cal_ee)}) and was not shown to differ
from C0 ({ci(cal_c0)}). With fewer than five valid seeds the reading is \emph{{{rd_cal}}}.

{more_text}

{tab_seeds}

{tab_comp}

{tab_more}

\clearpage
"""
    (OUT / "supp_s_euclid.tex").write_text(text)
    out_std = f"{rd_std} (0 of {int(s_std.valid)})"
    if scal_done:
        out_scal = f"E/E+scal.: {rd_scal} (0 of 5; interval above $+\\delta$)"
    else:
        out_scal = (f"E/E+scal.: interim, {WORD[n_scal]} of five seeds (0 of {n_scal} collapse; interval above "
                    f"$+\\delta$)")
    out_cal = (f"E/E+calib.: {rd_cal} ({WORD[int(s_cal.valid)]} valid of five; no collapse)" if s_cal.run == 5
               else f"E/E+calib.: interim, {WORD[int(s_cal.valid)]} valid seeds (no collapse)")
    ee, aug, ct = (more[k][0] for k in ("ee", "eeaug", "eect"))
    ee_p, aug_p, ct_p = ee[ee.pooled], aug[aug.pooled], ct[ct.pooled]
    nc = lambda d: int((d.below75 > 0.5).sum())  # noqa: E731
    fis = fisher_pooled(more)
    rows = [
        r"Standard Euclidean U-Net: E/E (std.), learning rate chosen on a validation split of the training set "
        r"(JSRT, 5) & \emph{also collapses} if ${\ge}2$ seeds collapse; \emph{does not collapse} if none & "
        + out_std + r" & yes\\",
        r"One property in E/E: E/E+scal., E/E+calib.\ (JSRT, 5 each) & \emph{gives the robustness} if no seed "
        r"collapses and the interval against E/E lies above $+\delta$; \emph{does not} if ${\ge}2$ collapse; read "
        r"with all five seeds & " + out_scal + "; " + out_cal + r" & yes\\",
        r"More seeds: E/E and E/E+aug (JSRT, 5 more each), with an evaluator check on the original seed 1001 & "
        r"pool only if the re-evaluated seed-1001 checkpoints reproduce the stored per-image PSNR to $10^{-4}$~dB; "
        r"then descriptive: collapse counts, C0 vs E/E, pooled test & "
        rf"check passed (difference {max(d for _, d in check.values()):.1f}~dB); E/E {nc(ee_p)} of {len(ee_p)} "
        rf"collapse, E/E+aug {nc(aug_p)} of {len(aug_p)} & yes\\",
        r"More seeds: E/E (LoDoPaB-CT, 5 more) & descriptive: collapse counts, C0 vs E/E, pooled test & "
        rf"E/E {nc(ct_p)} of {len(ct_p)} collapse; pooled with bone suppression {fis[0]['k']} of {fis[0]['n']} & yes\\",
    ]
    (OUT / "supp_tab_blocks_euclid.tex").write_text("\n".join(rows) + "\n")
    print(f"wrote supp_s_euclid.tex (readings: std {rd_std}; scal {rd_scal}; calib {rd_cal}); Fisher {fis}")


if __name__ == "__main__":
    main()
