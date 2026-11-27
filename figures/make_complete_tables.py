"""Complete arm summary and comparison rows behind the paper's tables. Run figures/make_euclidean_tables.py first.

Writes into tables/:
  glance_summary.csv   per arm and task: seeds, collapse, mean degradation AUC, PSNR at sigma = 75 and clean PSNR
                       (computed from the per-run test metrics with the same loaders, validity rule and collapse
                       indicator as the analyses);
  keycomp_rows.csv     every comparison of the paper: primary degradation-AUC contrast with bootstrap and
                       random-effects intervals (the *_inference.csv files of analysis/r1_controls), the
                       planned-spacing AUC (sigma/75) and the mean absolute PSNR (analysis/r2_round2/results and
                       analysis/r2_sensitivity/results), and the Euclidean-generator rows (tables/euclid_*.csv).
The main-text tables (figures/make_main_tables.py) and the supplement's complete arm and comparison tables
(figures/make_supplement_assembled.py) select their rows from these two files and import the loaders defined here.
Usage (from the repository root, after the analyses): python figures/make_complete_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tables"
SA = REPO / "analysis"
R1, R2S, R2R = SA / "r1_controls", SA / "r2_sensitivity", SA / "r2_round2"
sys.path[:0] = [str(R2R), str(R1), str(R2S), str(SA)]

import analyse_a7cdf as a  # noqa: E402
import analyse_l0_lodopab as l0  # noqa: E402
from analyse_r1_controls import collapse, endpoints, unit_table_confirmatory, unit_table_followup  # noqa: E402

J, C, D = "jsrt_bone", "lodopab_ct_exploratory", "div2k"

# Property arms named by the properties they keep (tie: bias tie; scal.: feature down-scaling;
# calib.: calibrated initialization), used in Tables III and IV.
KEEPS = {"C0": "all three", "A1": "scal.+calib.", "A2": "tie+calib.", "A3": "tie+scal.",
         "A12": r"calib.\ only", "A13": r"scal.\ only", "A23": "tie only", "A4": "none"}


def pname(code: str) -> str:
    return f"{KEEPS[code]} ({code})"


def per_seed(t: pd.DataFrame) -> pd.DataFrame:
    """Per seed: clean PSNR, PSNR at sigma = 75 (severity 7) and mean degradation AUC over test units."""
    e = endpoints(t)
    out = pd.DataFrame({"clean": e.clean.groupby("seed").mean(), "auc": e.deg_auc.groupby("seed").mean()})
    out["p75"] = t[t.severity_order == 7].groupby("seed").psnr_db.mean()
    return out


def follow_arm(prefix: str, seeds, task: str, planned: int | None = None) -> dict:
    raw = a.load(prefix, seeds)
    if task == D:  # DIV2K: trained with noise; no validity rule; collapse indicator as in the paper
        t = l0.unit_table(raw)
        r = collapse(prefix, t, D)
        return table_arm(t, dict(zip(r.seed, r.below_identity_sigma75)))
    total = raw.seed.nunique()
    m = a.valid(raw, task, prefix, [])
    k, n, _ = a.n_coll(m, task, prefix)
    s = per_seed(l0.unit_table(m))
    return dict(valid=n, total=total, collapsed=k, auc=s.auc.mean(), p75=s.p75.mean(), clean=s.clean.mean(),
                planned=planned or total)


def table_arm(t: pd.DataFrame, rates: dict) -> dict:
    s = per_seed(t)
    k = int(sum(v > 0.5 for v in rates.values()))
    return dict(valid=len(s), total=len(s), collapsed=k, auc=s.auc.mean(), p75=s.p75.mean(), clean=s.clean.mean(),
                planned=len(s))


def conf_arm(model: str, task: str) -> dict:
    t = unit_table_confirmatory(model, task)
    if task == C:
        ref = l0.collapse_rates(a.load("lodopab_ct_exploratory_he_followup_r1c_r0_seed", (1001,)))
        ref = ref[ref.arm == model]
        rates = dict(zip(ref.seed, ref.below))
    else:
        r = collapse(model, t, task)
        rates = dict(zip(r.seed, r.below_identity_sigma75))
    return table_arm(t, rates)


def reference(task: str) -> dict:
    fm = pd.read_csv(SA / "failure_modes_v1.csv.gz")
    f = fm[fm.task == task].drop_duplicates(["slice", "severity_order"])
    return dict(clean=f[f.severity_order == 0].psnr_input.mean(), p75=f[f.severity_order == 7].psnr_input.mean())


EUC = pd.read_csv(OUT / "euclid_contrasts.csv")
EUC_ARMS = pd.read_csv(OUT / "euclid_arms.csv").set_index("arm")
SCAL_DONE = int(EUC_ARMS.loc["scal", "valid"]) == 5
_scal_lo = EUC[(EUC.arm == "scal") & (EUC.ref == "ee") & (EUC.endpoint == "deg_auc")].boot_lo.iloc[0]
SCAL_VERDICT = ("robust" if SCAL_DONE and int(EUC_ARMS.loc["scal", "collapsed"]) == 0 and _scal_lo > 1.9 else
                "interim" if not SCAL_DONE else "inconclusive")
WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five"}


def euc_arm(k: str) -> dict:
    """Original Euclidean arms with their added seeds (pooled after the evaluator check; make_euclid_C.py)."""
    r = EUC_ARMS.loc[k]
    return dict(valid=int(r.valid), total=int(r.run), collapsed=int(r.collapsed), auc=r.auc, p75=r.p75,
                clean=r.clean, planned=int(r.run))

GLANCE = [
    # (task, label, configuration, verdict, loader)
    (J, "E/E", "Euclidean generator", "--$^a$", lambda: euc_arm("ee")),
    (J, "H/E", "hyperbolic generator", "--", lambda: conf_arm("he", J)),
    (J, "C1", "H/E retrained, $R=1$", "equivalent$^b$",
     lambda: follow_arm("jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", range(1001, 1009), J)),
    (J, "C0", "flat network, $R=0$", "kept",
     lambda: follow_arm("jsrt_bone_he_followup_r1c_r0_fold0_seed", range(1001, 1009), J)),
    (J, "C0.5", "knob at $R=0.5$", "--",
     lambda: follow_arm("jsrt_bone_he_followup_r1c_r0p5_fold0_seed", range(1001, 1004), J)),
    (J, "C2", "knob at $R=2$", "--",
     lambda: follow_arm("jsrt_bone_he_followup_r1c_r2_fold0_seed", range(1001, 1004), J)),
    (J, "E/E (L1)", "E/E, $L_1$ loss only", "--$^c$",
     lambda: follow_arm("jsrt_bone_ee_followup_r1c_l1only_fold0_seed", range(1001, 1004), J)),
    (J, "C0 (L1)", "C0, $L_1$ loss only", "--",
     lambda: follow_arm("jsrt_bone_he_followup_r1c_r0l1only_fold0_seed", range(1001, 1004), J)),
    (J, "E/E (aff.)", "E/E, affine LN", "--$^c$",
     lambda: follow_arm("jsrt_bone_ee_followup_r1c_affineln_fold0_seed", range(1001, 1004), J)),
    (J, "E/E (std.)", "E/E, affine LN, residual output, tuned rate", "no collapse$^e$",
     lambda: follow_arm("jsrt_bone_ee_followup_r1c_stdunet_lrx03_fold0_seed", range(1001, 1006), J)),
    (J, "E/E+scal.", "E/E with C0's feature down-scaling", SCAL_VERDICT + "$^f$",
     lambda: follow_arm("jsrt_bone_ee_followup_r1c_eedownscale_fold0_seed", range(1001, 1006), J, planned=5)),
    (J, "E/E+aug", "E/E, noise augmentation", "--$^a$", lambda: euc_arm("eeaug")),
    (J, "C1+aug", "C1, noise augmentation", "equivalent",
     lambda: follow_arm("jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed", range(1001, 1004), J)),
    # Replication on bone suppression on new seeds, the same in all four arms; fixed in advance, analysed on its own.
    (J, "C0 (repl.)", "C0, paired replication on new seeds", "--",
     lambda: follow_arm("jsrt_bone_he_followup_r1c_r0_fold0_seed", range(3001, 3006), J)),
    (J, "C1 (repl.)", "C1, paired replication on new seeds", "--",
     lambda: follow_arm("jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", range(3001, 3006), J)),
    (J, "E/E (repl.)", "E/E, paired replication on new seeds", "--",
     lambda: follow_arm("jsrt_bone_ee_followup_r1c_ee_fold0_seed", range(3001, 3006), J)),
    (J, "E/E+scal.\\ (repl.)", "E/E+scal., paired replication on new seeds", "--",
     lambda: follow_arm("jsrt_bone_ee_followup_r1c_eedownscale_fold0_seed", range(3001, 3006), J)),
    (C, "E/E", "Euclidean generator", "--$^a$", lambda: euc_arm("eect")),
    (C, "H/E", "hyperbolic generator", "--", lambda: conf_arm("he", C)),
    (C, "C1", "H/E retrained, $R=1$", "--",
     lambda: follow_arm("lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", (1004, 1005, 1006, 1007, 1008, 1009), C)),
    (C, "C0", "flat network, $R=0$", "inconclusive$^d$",
     lambda: follow_arm("lodopab_ct_exploratory_he_followup_r1c_r0_seed", range(1001, 1006), C)),
    # Paired replication of the low-dose CT comparison on new seeds, fixed in advance and analysed on its own.
    (C, "C1 (repl.)", "C1, paired replication on new seeds", "--",
     lambda: follow_arm("lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", range(3001, 3006), C)),
    (C, "C0 (repl.)", "C0, paired replication on new seeds", "--",
     lambda: follow_arm("lodopab_ct_exploratory_he_followup_r1c_r0_seed", range(3001, 3006), C)),
    (C, "C0.5", "knob at $R=0.5$", "--",
     lambda: follow_arm("lodopab_ct_exploratory_he_followup_r1c_r0p5_seed", range(1001, 1004), C)),
    (C, "C2", "knob at $R=2$", "--",
     lambda: follow_arm("lodopab_ct_exploratory_he_followup_r1c_r2_seed", range(1001, 1004), C)),
    (D, "E/E", "Euclidean generator", "--", lambda: conf_arm("ee", D)),
    (D, "H/E", "hyperbolic generator", "--", lambda: conf_arm("he", D)),
    (D, "C0", "flat network, $R=0$", "--",
     lambda: follow_arm("div2k_he_followup_r1c_r0_seed", range(1001, 1004), D)),
]
TASKNAME = {J: "Bone suppression (JSRT)", C: "Low-dose CT (LoDoPaB-CT, exploratory)", D: "Natural images (DIV2K, trained with noise)"}


def make_glance() -> None:
    rows = []
    for task, lab, cfg, verdict, fn in GLANCE:
        r = fn()
        rows.append(dict(task=task, arm=lab, configuration=cfg, verdict=verdict, **r))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "glance_summary.csv", index=False, float_format="%.4f")
    lines = [r"\begin{table*}[!t]",
             r"\caption{Results at a Glance}\label{tab:glance}",
             r"\centering\scriptsize",
             r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}llcccccl@{}}",
             r"\toprule",
             r"\textbf{Arm} & \textbf{Configuration} & \textbf{Seeds} & \textbf{Collapsed} & "
             r"\textbf{Degr.\ AUC (dB)} & \textbf{PSNR at $\sigma=75$} & \textbf{Clean PSNR} & \textbf{Verdict}\\"]
    for task in (J, C, D):
        ref = reference(task)
        lines.append(r"\midrule")
        ident = f"; identity map: {ref['clean']:.2f}~dB" if np.isfinite(ref["clean"]) else ""
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{TASKNAME[task]}}}; noisy input at $\sigma=75$: "
                     rf"{ref['p75']:.1f}~dB{ident}}}\\")
        for r in df[df.task == task].itertuples():
            seeds = f"{r.valid}" if r.valid == r.total else f"{r.valid} of {r.total}"
            lines.append(f"{r.arm} & {r.configuration} & {seeds} & {r.collapsed}/{r.valid} & {r.auc:.2f} & "
                         f"{r.p75:.1f} & {r.clean:.2f} & {r.verdict}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}\\[3pt]",
              r"\parbox{\textwidth}{\scriptsize Verdicts (fixed before each set of runs; Section~\ref{sec:stats}): "
              r"\emph{kept}, within the margin $\delta$ of the reference (half the hyperbolic advantage: 1.9~dB on "
              r"bone suppression, 2.0~dB on low-dose CT) with no collapse; \emph{lost}, below the margin or at least "
              r"two collapses; \emph{inconclusive}, neither; \emph{equivalent}, within $\pm\delta$ with no collapse; "
              r"--, no rule (observations, comparators, descriptive arms). "
              r"Means over valid seeds (clean PSNR above the identity map), except the original E/E and H/E arms, "
              r"whose plan had no validity rule ($^a$); contrasts in "
              r"Table~\ref{tab:keycomp} pair the seeds two arms share (column $n$) and can differ from "
              r"differences of these means (C0 on bone suppression: @C0ALL@ over eight seeds, @C0THREE@ over the "
              r"three shared with H/E). Collapsed: more than half of the test images below the noisy input at "
              r"$\sigma=75$. Degr.\ AUC: PSNR lost to noise, averaged over levels; smaller is more robust. PSNR in "
              r"dB. Original trainer: E/E, H/E and the E/E variants; others: reduced-form trainer. "
              r"$^a$Three original and five added seeds (Section~\ref{sec:res-euclid}); an original seed below the "
              r"identity map is kept (Section~\ref{sec:observation}; without it, 5/6). "
              r"$^b$Implementation check prespecified on seed 1001 (passed); equivalent on the three seeds shared with H/E; over all eight seeds, 1 of 7 valid C1 seeds "
              r"collapsed. "
              r"$^c$All seeds collapsed: the Euclidean collapse needs neither the adversarial loss nor the "
              r"non-affine normalization (reading fixed in advance). $^d$Against H/E (compared first); against C1 "
              r"(later runs), curvature carried part of the robustness. "
              r"$^{e,f}$Added after the main results, readings fixed before the runs (Section~\ref{sec:res-euclid}); "
              + ("$^f$no collapse in five seeds and the bootstrap interval against E/E above $+\\delta$." if SCAL_DONE
                 else f"$^f${WORD[int(EUC_ARMS.loc['scal', 'valid'])]} of five planned seeds, reading not yet applied.")
              + "}",
              r"\end{table*}"]
    c0all = df[(df.task == J) & (df.arm == "C0")].auc.iloc[0]
    fac = pd.read_csv(R2R / "results" / "v77_factorial_cells.csv")
    c0three = fac[fac.arm == "C0"].mean_auc.iloc[0]
    text = "\n".join(lines).replace("@C0ALL@", f"{c0all:.2f}").replace("@C0THREE@", f"{c0three:.2f}")


# Key comparisons. Each row: (group, label, primary csv relative to r1_controls, comparison name,
# dataset filter, source of the alternative measures, verdict as stated in the paper, row mark).
# Alternative-measure sources: ("item", task, name) r2_sensitivity item2_3_measures.csv;
# ("v77", task, name) r2_round2 v77_key_measures.csv; ("kc", task, name) r2_round2 key_contrasts.csv;
# ("self",) the primary csv itself; ("none",) not computed (dash; clean PSNR from the primary csv);
# ("alt", task, name) r2_round2 supp_alt_measures.csv (the remaining contrasts of the supplementary sensitivity
# table); ("euc",) tables/euclid_contrasts.csv.
G_OBS = "Observation, bone suppression (Table~\\ref{tab:observation})"
G_CJ = "Curvature, bone suppression"
G_CC = "Curvature, low-dose CT (exploratory)"
G_P = "Properties, bone suppression (Table~\\ref{tab:factorial})"
G_E = "Euclidean controls, bone suppression"
G_A = "Augmentation, bone suppression"
G_D = "Natural images (DIV2K)"
V77 = "../r2_round2/results/v77_key_measures.csv"
KEY = [
    (G_CJ, "C0 vs H/E", "r1c_flat_inference.csv", "flat_vs_he", None, ("item", "JSRT", "flat_vs_he"), "kept", ""),
    (G_CJ, "C0 vs C1", "amendment6_inference.csv", "c0_vs_c1", None, ("item", "JSRT", "c0_vs_c1"), "kept", ""),
    (G_CJ, "C0 vs C1, eight seeds", "a7b_inference.csv", "a7b_c0_vs_c1", None,
     ("v77", "JSRT", "JSRT C0 vs C1 (8 seeds)"), "kept", ""),
    (G_CJ, "C1 vs H/E", "amendment6_inference.csv", "c1_vs_he", None, ("item", "JSRT", "c1_vs_he"), "equivalent", ""),
    (G_CJ, "C0 vs E/E", "EUC", ("c0", "ee"), None, ("euc",), "--", "$^j$"),
    (G_CC, "H/E vs C0", "l0_lodopab_inference.csv", "flat_vs_he", None, ("v77", "LoDoPaB-CT", "CT C0 vs H/E"),
     "inconclusive", "$^b$"),
    (G_CC, "C1 vs C0 (unpaired)", "../r2_sensitivity/results/a7a_c0_vs_c1.csv", "C0 - C1 (7a)", None,
     ("v77", "LoDoPaB-CT", "CT C0 vs C1"), "inconclusive", "$^{c,d}$"),
    (G_CC, "C0 vs C1 (replication)", "ct_confirm_inference.csv", "c0_vs_c1_confirmatory_ct", None, ("none",),
     "not confirmed", ""),
    (G_CC, "C1 vs H/E", "../r2_round2/results/c1_vs_he_ct.csv", "c1_vs_he_unpaired_ct", None, ("self",),
     "--", "$^i$"),
    (G_CC, "C0.5 vs C0", "a7cdf_inference.csv", "7f ct r05 - c0 [1001, 1002, 1003]", None, ("alt", "LoDoPaB-CT", "CT C0.5 vs C0"),
     "--", ""),
    (G_CC, "C2 vs C1 (unpaired)", "a9_inference.csv", "9a ct R2 vs C1 (unpaired)", None, ("alt", "LoDoPaB-CT", "CT C2 vs C1"), "--", ""),
    (G_P, pname("A1") + " vs C0", "a1a2_inference.csv", "a1_vs_c0", None, ("item", "JSRT", "a1_vs_c0"), "kept$^e$", ""),
    (G_P, pname("A2") + " vs C0", "a1a2_inference.csv", "a2_vs_c0", None, ("item", "JSRT", "a2_vs_c0"), "kept$^e$", ""),
    (G_P, pname("A3") + " vs C0", "a1a2_inference.csv", "a3_vs_c0", None, ("item", "JSRT", "a3_vs_c0"), "kept$^e$", ""),
    (G_P, pname("A12") + " vs C0", V77, "JSRT A12 vs C0 (all valid)", None, ("v77", "JSRT", "JSRT A12 vs C0 (all valid)"),
     "inconclusive", ""),
    (G_P, pname("A13") + " vs C0", "a7cdf_inference.csv", "7d a13 - c0 [1001, 1002, 1003]", None,
     ("kc", "JSRT", "7d a13 - c0 [1001, 1002, 1003]"), "kept$^f$", ""),
    (G_P, pname("A23") + " vs C0", V77, "JSRT A23 vs C0 (all valid)", None, ("v77", "JSRT", "JSRT A23 vs C0 (all valid)"),
     "lost", ""),
    (G_P, pname("A4") + " vs C0", "a1a2_inference.csv", "a4_vs_c0", None, ("item", "JSRT", "a4_vs_c0"), "lost", "$^g$"),
    (G_P, pname("A4") + " vs E/E", "amendment6_inference.csv", "a4_vs_ee", None, ("item", "JSRT", "a4_vs_ee"),
     "--", ""),
    (G_E, "C0 (L1) vs E/E (L1)", "a7cdf_inference.csv", "7c c0_l1 - ee_l1 [1001, 1002, 1003]", None,
     ("v77", "JSRT", "JSRT C0 (L1) vs E/E (L1)"), "--$^h$", ""),
    (G_E, "E/E (aff.) vs C0", "a9_inference.csv", "9c EE-affine vs C0 [1001, 1002, 1003]", None,
     ("v77", "JSRT", "JSRT E/E-affine vs C0"), "--$^h$", ""),
    (G_E, "E/E (std.) vs E/E", "EUC", ("std", "ee"), None, ("euc",), "--", "$^j$"),
    (G_E, "E/E (std.) vs C0", "EUC", ("std", "c0"), None, ("euc",), "--", "$^j$"),
    (G_E, "E/E+scal.\\ vs E/E", "EUC", ("scal", "ee"), None, ("euc",), SCAL_VERDICT, "$^j$"),
    (G_E, "E/E+scal.\\ vs C0", "EUC", ("scal", "c0"), None, ("euc",), "--", "$^j$"),
    (G_A, "E/E+aug vs H/E", "r1_controls_inference.csv", "noiseaug_vs_he", None, ("item", "JSRT", "noiseaug_vs_he"),
     "--", ""),
    (G_A, "C1+aug vs E/E+aug", "r1d_c2_inference.csv", "heaug_vs_eeaug", "jsrt_bone",
     ("item", "JSRT", "heaug_vs_eeaug"), "equivalent", ""),
    (G_D, "C0 vs H/E", "r1d_c2_inference.csv", "flat_vs_he", "div2k", ("item", "DIV2K", "flat_vs_he"), "--", ""),
]

NAN = pd.Series(dict(estimate=np.nan, boot_lo=np.nan, boot_hi=np.nan))


def num(v: float) -> str:
    return "--" if np.isnan(v) else f"{v:+.2f}".replace("-", "$-$")


PRIMARY = {(G_CJ, "C0 vs H/E"), (G_CC, "C1 vs C0 (unpaired)")}
# Low-dose CT curvature rows list the curved arm first, so that positive values mean curvature helped,
# matching the text; their estimates are the negated C0-first contrasts of the source files.
FLIP = {(G_CC, "H/E vs C0"), (G_CC, "C1 vs C0 (unpaired)")}


def seeds_n(d: pd.Series, flip: bool) -> str:
    """Seeds per arm: shared seeds for a paired contrast, X+Y for an unpaired one."""
    a_, b_ = d.get("seeds_a"), d.get("seeds_b")
    if str(d.get("design", "")).startswith("unpaired") and "c1_seeds" in d and "he_seeds" in d:
        a_, b_ = len(str(d["c1_seeds"]).split()), len(str(d["he_seeds"]).split())
    if a_ is not None and b_ is not None and pd.notna(a_) and pd.notna(b_):
        a_, b_ = int(a_), int(b_)
        if a_ != b_ or str(d.get("design", "")).startswith("unpaired") or "c1_seeds" in d:
            return f"{b_}+{a_}" if flip else f"{a_}+{b_}"
        return str(a_)
    return str(int(d["seeds"]))


def short_label(g: str, lab: str) -> str:
    """Display label in the single-column Table III (n already marks unpaired contrasts as X+Y)."""
    if g == G_P and lab.endswith(" vs C0"):
        return lab[: -len(" vs C0")]
    return {"C1 vs C0 (unpaired)": "C1 vs C0", "C2 vs C1 (unpaired)": "C2 vs C1",
            "C0 vs C1, eight seeds": "C0 vs C1, 8 seeds", "C0 (L1) vs E/E (L1)": r"C0 vs E/E, $L_1$ only"}.get(lab, lab)


def agree(est: float, alts) -> str:
    """Sign check of the post hoc alternative measures against the primary estimate."""
    vals = [v for v in alts if not np.isnan(v)]
    if not vals:
        return "--"
    return r"\checkmark" if all(np.sign(v) == np.sign(est) for v in vals) else r"$\times$"


def make_keycomp() -> None:
    item = pd.read_csv(R2S / "results" / "item2_3_measures.csv")
    v77 = pd.read_csv(R2R / "results" / "v77_key_measures.csv")
    kc = pd.read_csv(R2R / "results" / "key_contrasts.csv")
    alt_m = pd.read_csv(R2R / "results" / "supp_alt_measures.csv")
    rows, lines, alt = [], [], []
    def hd(*ls: str) -> str:  # stacked bold header cell
        return r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(rf"\textbf{{{x}}}" for x in ls) + r"\end{tabular}"
    lines += [r"\begin{table}[!t]", r"\caption{Key Comparisons}\label{tab:keycomp}", r"\centering\scriptsize",
              r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}lcccccl@{}}", r"\toprule",
              r"\textbf{Contrast X vs Y} & \textbf{$n$} & " + hd("Est.", "(dB)") + " & " + hd("Bootstrap", r"95\%")
              + " & " + hd("Random", r"effects 95\%") + " & " + r"\textbf{Alt.}" + r" & \textbf{Verdict}\\"]
    group = None
    for g, lab, csv, cmpname, ds, src, verdict, mark in KEY:
        if csv == "EUC":
            d0 = EUC.assign(comparison=EUC.arm + "|" + EUC.ref)
            d = d0[d0.comparison == "|".join(cmpname)].assign(seeds_a=lambda x: x.n, seeds_b=lambda x: x.n)
        else:
            d0 = pd.read_csv(R1 / csv)
            d = d0[d0.comparison == cmpname]
        if ds is not None and "dataset" in d:
            d = d[d.dataset == ds]
        d = d.set_index("endpoint")
        p = d.loc["deg_auc"].copy()
        flip = (g, lab) in FLIP
        nstr = seeds_n(p, flip)
        if flip:
            p["estimate"], p["boot_lo"], p["boot_hi"] = -p.estimate, -p.boot_hi, -p.boot_lo
            p["re_lo"], p["re_hi"] = -p.re_hi, -p.re_lo
        kind = src[0]
        if kind == "item":
            sub = item[(item.task == src[1]) & (item.comparison == src[2])].set_index("endpoint")
            phys, absm, cl = sub.loc["deg_auc_sigma_over_75"], sub.loc["abs_mean_sigma_gt0"], sub.loc["clean"]
        elif kind == "v77":
            sub = v77[(v77.task == src[1]) & (v77.comparison == src[2])].set_index("endpoint")
            phys, absm, cl = sub.loc["deg_auc_phys"], sub.loc["abs_mean"], sub.loc["clean"]
        elif kind == "kc":
            sub = kc[(kc.task == src[1]) & (kc.comparison == src[2])].set_index("endpoint")
            phys, absm, cl = NAN, sub.loc["abs_mean"], sub.loc["clean"]
            a13 = alt_m[(alt_m.task == src[1]) & (alt_m.comparison == "JSRT A13 vs C0")].set_index("endpoint")
            if src[2].startswith("7d a13") and len(a13):
                assert abs(a13.loc["deg_auc", "estimate"] - p.estimate) < 1e-3
                phys = a13.loc["deg_auc_phys"]
        elif kind == "alt":
            sub = alt_m[(alt_m.task == src[1]) & (alt_m.comparison == src[2])].set_index("endpoint")
            assert abs(sub.loc["deg_auc", "estimate"] - (-p.estimate if (g, lab) in FLIP else p.estimate)) < 1e-3
            phys, absm, cl = sub.loc["deg_auc_phys"], sub.loc["abs_mean"], sub.loc["clean"]
        elif kind == "euc":
            phys, absm, cl = d.loc["deg_auc_phys"], d.loc["abs_mean"], d.loc["clean"]
        elif kind == "self":
            phys, absm, cl = NAN, d.loc["abs_mean"], d.loc["clean"]
        else:  # not computed
            phys, absm, cl = NAN, NAN, d.loc["clean"]
        sgn = -1.0 if flip else 1.0
        phys, absm, cl = phys.copy(), absm.copy(), cl.copy()
        for ser in (phys, absm, cl):
            ser["estimate"] = sgn * ser["estimate"]
        rows.append(dict(group=g, contrast=lab, n=nstr, estimate=p.estimate, boot_lo=p.boot_lo, boot_hi=p.boot_hi,
                         re_lo=p.re_lo, re_hi=p.re_hi, phys=phys.estimate, absm=absm.estimate, clean=cl.estimate,
                         verdict=verdict))
        if g != group:
            head = g.replace("Properties, bone suppression", "Properties, bone suppression, vs C0 unless stated")
            lines += [r"\midrule", rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{head}}}}}\\"]
            ghead = g.split(' (Table')[0].replace('$^j$', '')
            alt += [r"\midrule", rf"\multicolumn{{5}}{{@{{}}l}}{{\emph{{{ghead}}}}}\\"]
            group = g
        boot = f"[{p.boot_lo:.2f}, {p.boot_hi:.2f}]".replace("-", "$-$")
        re_ = f"[{p.re_lo:.2f}, {p.re_hi:.2f}]".replace("-", "$-$")
        chk = agree(p.estimate, [phys.estimate, absm.estimate])
        cells = [f"{short_label(g, lab)}{mark}", nstr, num(p.estimate), boot, re_, chk, verdict]
        if (g, lab) in PRIMARY:  # decisive contrast: a dagger defined in the note, not bold
            inner = mark.strip("$^{}")
            dag = rf"$^{{\dagger{',' + inner if inner else ''}}}$"
            cells[0] = f"{short_label(g, lab)}{dag}"
        lines.append(" & ".join(cells) + r"\\")
        alt.append(f"{lab} & {num(p.estimate)} & {num(phys.estimate)} & {num(absm.estimate)} & "
                   f"{num(cl.estimate)}\\\\")
    pd.DataFrame(rows).to_csv(OUT / "keycomp_rows.csv", index=False, float_format="%.4f")
    lines += [r"\bottomrule", r"\end{tabular}\\[3pt]",
              r"\parbox{\columnwidth}{\scriptsize Contrast ``X vs Y'': degradation AUC of Y minus that of X, so "
              r"positive values favor X (X degraded less). On low-dose CT the curved arm is listed first, so "
              r"positive values there mean that curvature helped. $n$: seeds per arm, those shared by both arms "
              r"for a paired contrast and X+Y for an unpaired one. $^{\dagger}$The contrast on which each task's "
              r"curvature conclusion rests. Bootstrap: 95\% crossed bootstrap, which decides the verdicts fixed "
              r"in advance; random effects: the wider seed-level interval (Section~\ref{sec:stats}). "
              r"Verdicts and margin $\delta$ as in Table~\ref{tab:glance}. Alt.\ (alternative measures, "
              r"post hoc): \checkmark{} if the AUC at the planned $\sigma/75$ spacing and the mean absolute PSNR "
              r"have the same sign as the estimate, $\times$ if either differs (where only the mean PSNR was "
              r"computed, it alone); values in Supplementary "
              r"Table~\supptab{supp-alt-all}. $^b$Compared first. $^c$In runs added after interim results "
              r"(Section~\ref{sec:res-curv}). $^d$Both intervals exclude zero, so curvature carried part of the "
              r"robustness; whether more than half is inconclusive. $^e$Bootstrap verdict only; the random-effects "
              r"interval extends below $-\delta$. $^f$Prevents the collapse; full robustness inconclusive. "
              r"$^g$Reproducing E/E's degradation (prespecified: this contrast below $-\delta$ and at least two collapses) inconclusive; against E/E itself A4 degraded less (descriptive). $^h$All three Euclidean seeds collapsed. $^i$Post "
              r"hoc. $^j$With runs added after the main results; readings fixed before the runs "
              r"(Section~\ref{sec:res-euclid}); verdict: Table~\ref{tab:glance}.}",
              r"\end{table}"]
    # Body of the supplementary table "Key Comparisons Under the Alternative Measures"; the float and its
    # caption are in the supplement's sensitivity section.
    sup = [r"{\scriptsize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
           r"\textbf{Contrast X vs Y} & \textbf{Primary} & \textbf{AUC, $\sigma/75$} & "
           r"\textbf{Mean PSNR} & \textbf{$\Delta$ Clean}\\"] + alt + [
           r"\bottomrule", r"\end{tabular}\par}",
           r"\smallskip\parbox{\linewidth}{\scriptsize Positive values favor X. Primary: degradation AUC at the "
           r"equal spacing $j/7$. AUC at the planned $\sigma/75$ spacing and the mean absolute PSNR over $\sigma>0$ "
           r"are post hoc; $\Delta$ Clean: clean PSNR of X minus that of Y. --: not computed. Point estimates in dB "
           r"for every row of the main text's Key Comparisons table. Intervals: Table~\ref{tab:supp-sens-measures}(b) "
           r"and, for the C0 vs E/E, E/E (std.) and E/E+scal.\ rows, Table~\ref{tab:supp-euclid-comp}.}\par"]


if __name__ == "__main__":
    make_glance()
    make_keycomp()
    print("wrote glance_summary.csv, keycomp_rows.csv")
