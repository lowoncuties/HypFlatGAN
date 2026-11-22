"""Tables of the supplementary material: per-level PSNR (panel a of the per-level table), per-seed results,
all paired comparisons and the stalled-start counts.

Inputs (read only):
  * original E/E and H/E arms: the confirmatory independent-unit table (via analyse_r1_controls helpers);
  * follow-up runs: analysis/data/metrics/<run>_test_metrics.parquet
    (sha256 equal to the server copies);
  * noisy-input PSNR and the LoDoPaB-CT collapse sample: analysis/failure_modes_v1.csv.gz;
  * interval estimates: the *_inference.csv files written by the r1_controls analysis scripts;
  * stuck starts: analysis/stalled_starts/results/stuck_starts_all.csv (stuck_starts.csv plus stuck_starts_pool6.csv, Amendment 7 runs, and stuck_starts_pool7.csv, Amendment 9 runs).
Table text names blocks by what they tested, never by amendment or deviation number.
Validity (Supplementary Section S-IV, applied per run): clean PSNR above the identity map (noisy-input PSNR at
level 0). Invalid runs are listed and marked, and kept out of every summary. Runs whose rules had no validity criterion
(original arms, the two controls) are flagged when they fall below the identity map but kept. Runs whose inputs do not exist yet are
listed as pending. Usage: <project .venv>/bin/python make_supplement_tables.py  (writes tables/supp_tab_*.tex)
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tables"
SA = HERE.parent / "analysis"
METRICS = Path(os.environ.get("HGC_METRICS", HERE.parent / "data" / "metrics"))
R1 = SA / "r1_controls"
sys.path.insert(0, str(R1))
from analyse_r1_controls import endpoints, unit_table_confirmatory  # noqa: E402

FM = pd.read_csv(SA / "failure_modes_v1.csv.gz")
JSRT, LODO = "jsrt_bone", "lodopab_ct_exploratory"
SIGMA = [0, 5, 10, 15, 25, 35, 50, 75]


def load(prefix: str, seeds) -> pd.DataFrame | None:
    paths = [p for s in seeds for p in [METRICS / f"{prefix}{s}_test_metrics.parquet"] if p.exists()]
    if not paths:
        return None
    m = pd.concat(pd.read_parquet(p) for p in paths)
    return m[m.corruption_axis == "gaussian"]


def units(m: pd.DataFrame) -> pd.DataFrame:
    return (m.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
             .agg(psnr_db=("psnr_db", "mean"), normalized_severity=("normalized_severity", "first")))


def input_psnr(task: str) -> pd.Series:
    f = FM[FM.task == task].drop_duplicates(["slice", "severity_order"])
    return f.groupby("severity_order").psnr_input.mean()


INP = {JSRT: input_psnr(JSRT), LODO: input_psnr(LODO)}

# ---------------------------------------------------------------- arms
S3 = (1001, 1002, 1003)
JSRT_ARMS = [  # label, loader
    ("E/E", lambda: unit_table_confirmatory("ee")),
    ("H/E", lambda: unit_table_confirmatory("he")),
    ("C0 ($R=0$)", lambda: units(load("jsrt_bone_he_followup_r1c_r0_fold0_seed", S3))),
    ("C1 ($R=1$)", lambda: units(load("jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", S3))),
    ("A1 free biases", lambda: units(load("jsrt_bone_he_followup_r1c_a1freebias_fold0_seed", S3))),
    ("A2 standard scaling", lambda: units(load("jsrt_bone_he_followup_r1c_a2stdscale_fold0_seed", S3))),
    ("A3 Kaiming init.", lambda: units(load("jsrt_bone_he_followup_r1c_a3kaiming_fold0_seed", S3))),
    ("A4 A1+A2+A3", lambda: units(load("jsrt_bone_he_followup_r1c_a4euclidend_fold0_seed", S3))),
    ("Zero-bias control", lambda: units(load("jsrt_bone_ee_followup_r1_biasfree_fold0_seed", S3))),
    ("E/E+aug", lambda: units(load("jsrt_bone_ee_followup_r1_noiseaug_fold0_seed", S3))),
    ("H/E+aug ($R=1$)", lambda: units(load("jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed", S3))),
]


def lodo_rates(m: pd.DataFrame) -> pd.Series:
    """Below-input rate at sigma 75 on the fixed 5-slice-per-patient sample (replicate 0), as analyse_l0_lodopab."""
    fm = FM[(FM.task == LODO) & (FM.severity_order == 7)]
    inp = fm.drop_duplicates("slice").set_index("slice").psnr_input
    top = m[(m.severity_order == 7) & (m.replicate == 0) & m.source_unit_id.isin(inp.index)].copy()
    top["below"] = top.psnr_db.to_numpy() < inp.reindex(top.source_unit_id).to_numpy()
    return top.groupby("seed").below.mean()


def lodo_rates_ref(arm: str) -> pd.Series:
    fm = FM[(FM.task == LODO) & (FM.severity_order == 7) & (FM.arm == arm)]
    return fm.assign(below=fm.psnr_pred < fm.psnr_input).groupby("seed").below.mean()


def jsrt_rates(t: pd.DataFrame) -> pd.Series:
    inp = FM[(FM.task == JSRT) & (FM.severity_order == 7)].drop_duplicates("slice").set_index("slice").psnr_input
    top = t[t.severity_order == 7].copy()
    top["below"] = top.psnr_db.to_numpy() < inp.reindex(top.independent_unit_id).to_numpy()
    return top.groupby("seed").below.mean()


def f2(x, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    x = 0.0 if abs(x) < 0.005 else x
    s = f"{x:+.2f}" if sign else f"{x:.2f}"
    return s.replace("-", "$-$")


# Arms of the flat-endpoint protocol and its amendments, to which the section 5.1 validity criterion applies.
CHECKED = {"C0 ($R=0$)", "C1 ($R=1$)", "A1 free biases", "A2 standard scaling", "A3 Kaiming init.", "A4 A1+A2+A3",
           "H/E+aug ($R=1$)", "C0 (LoDoPaB-CT)", "C1 (LoDoPaB-CT)", "C0 ($R=0$), added seeds", "C1 ($R=1$), added seeds",
           "C0\,(L1)", "E/E\,(L1)", "A12 (calibrated init.\\ only)", "A13 (down-scaling only)", "A23 (bias tie only)",
           "$R=0.5$", "$R=0.5$ (LoDoPaB-CT)", "C2 ($R=2$)", "E/E\,(aff.)", "C2 (LoDoPaB-CT)"}

A7_JSRT = [  # later JSRT blocks (Amendments 7 and 9); each arm's seeds are listed together
    ("C0 ($R=0$), added seeds", "jsrt_bone_he_followup_r1c_r0_fold0_seed", (1004, 1005, 1006, 1007, 1008)),
    ("C1 ($R=1$), added seeds", "jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", (1004, 1005, 1006, 1007, 1008)),
    ("C0\,(L1)", "jsrt_bone_he_followup_r1c_r0l1only_fold0_seed", S3),
    ("E/E\,(L1)", "jsrt_bone_ee_followup_r1c_l1only_fold0_seed", S3),
    ("A12 (calibrated init.\\ only)", "jsrt_bone_he_followup_r1c_a12freebiasstdscale_fold0_seed", (1001, 1002, 1003, 1004, 1005, 1006)),
    ("A13 (down-scaling only)", "jsrt_bone_he_followup_r1c_a13freebiaskaiming_fold0_seed", S3),
    ("A23 (bias tie only)", "jsrt_bone_he_followup_r1c_a23stdscalekaiming_fold0_seed", (1001, 1002, 1003, 1004, 1005, 1006)),
    ("$R=0.5$", "jsrt_bone_he_followup_r1c_r0p5_fold0_seed", S3),
    ("C2 ($R=2$)", "jsrt_bone_he_followup_r1c_r2_fold0_seed", S3),
    ("E/E\,(aff.)", "jsrt_bone_ee_followup_r1c_affineln_fold0_seed", S3),
]


def per_seed_rows(label, t, rates, task):
    e = endpoints(t)
    clean = e.clean.groupby("seed").mean(); auc = e.deg_auc.groupby("seed").mean()
    p75 = t[t.severity_order == 7].groupby("seed").psnr_db.mean()
    ident, i75 = INP[task].loc[0], INP[task].loc[7]
    rows = []
    for s in sorted(clean.index):
        valid = bool(clean[s] > ident) if label in CHECKED else None
        flag = label not in CHECKED and not bool(clean[s] > ident)  # below identity; rules without the criterion
        rows.append(dict(arm=label, seed=int(s), clean=clean[s], auc=auc[s], p75=p75[s], gain=p75[s] - i75,
                         below=rates.get(s, np.nan), valid=valid, flag=flag))
    return rows


# Display names of the ablations in the per-level table, as in the main text (Fig. 1).
LEVEL_LABEL = {"A1 free biases": "A1 (no bias tie)", "A2 standard scaling": "A2 (no down-scaling)",
               "A3 Kaiming init.": "A3 (no calibration)", "A4 A1+A2+A3": "A4 (none of the three)"}

# Short arm names for the per-seed tables (the levels table keeps the descriptive names).
SHORT = {"C0 ($R=0$)": "C0", "C1 ($R=1$)": "C1", "A1 free biases": "A1", "A2 standard scaling": "A2",
         "A3 Kaiming init.": "A3", "A4 A1+A2+A3": "A4", "Zero-bias control": "Zero-bias", "H/E+aug ($R=1$)": "H/E+aug",
         "C0 ($R=0$), added seeds": "C0", "C1 ($R=1$), added seeds": "C1", "A12 (calibrated init.\\ only)": "A12",
         "A13 (down-scaling only)": "A13", "A23 (bias tie only)": "A23", "$R=0.5$": "C0.5", "C2 ($R=2$)": "C2",
         "C0 (LoDoPaB-CT)": "C0", "C1 (LoDoPaB-CT)": "C1", "$R=0.5$ (LoDoPaB-CT)": "C0.5", "C2 (LoDoPaB-CT)": "C2"}


def seed_table(rows, caption, label, note):
    """Per-seed table, set as two side-by-side halves split at an arm boundary."""
    body, prev = [], None
    for r in rows:
        if prev is not None and r["arm"] != prev:
            body.append((r["arm"], r"\addlinespace[2pt]"))
        prev = r["arm"]
        arm = SHORT.get(r["arm"], r["arm"])
        if r.get("pending"):
            body.append((r["arm"], rf"{arm} & {r['seed']} & \multicolumn{{4}}{{c}}{{\textcolor{{red}}{{[PENDING]}}}} & pending\\"))
            continue
        coll = r["below"] > 0.5
        if r["valid"] is False:
            status = r"\textbf{invalid}"
        else:
            status = ("collapse" if coll else "no") + (r"$^{\dagger}$" if r.get("flag") else "")
        auc = f2(r['auc']) + (r"$^{\ddagger}$" if r["valid"] is False and abs(r["auc"]) < 0.01 else "")
        body.append((r["arm"], f"{arm} & {r['seed']} & {f2(r['clean'])} & {auc} & {f2(r['p75'])} & "
                               f"{f2(r['below'])} & {status}\\\\"))
    # split at the arm boundary closest to the middle
    seps = [i for i, (_, l) in enumerate(body) if l.startswith(r"\addlinespace")]
    cut = min(seps, key=lambda i: abs(i - len(body) / 2)) if seps else len(body)
    head = [r"\begin{tabular}[t]{@{}lrrrrrl@{}}", r"\toprule",
            r"\textbf{Arm} & \textbf{Seed} & \textbf{Clean} & \textbf{AUC} & \textbf{PSNR$_{75}$} & \textbf{Below}"
            r" & \textbf{Collapse}\\", r"\midrule"]
    half = lambda part: "\n".join(head + [l for _, l in part] + [r"\bottomrule", r"\end{tabular}"])  # noqa: E731
    lines = [r"\begin{table}[!htbp]", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\centering\scriptsize",
             r"\setlength{\tabcolsep}{3pt}", half(body[:cut]) + r"\hfill", half(body[cut + 1:]),
             r"\par\smallskip\parbox{\linewidth}{\scriptsize " + note + "}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def other_tasks_panel() -> str:
    """Panel (b) of the LoDoPaB-CT per-seed table: DIV2K (E/E, H/E and C0) and fastMRI (E/E and H/E).

    Clean and AUC as in the other per-seed tables, from the independent-unit metrics (fastMRI: Rician axis, levels
    at sigma/50 as recorded by the evaluator). Below: on DIV2K, unit PSNR (mean over the five noise realizations)
    against the noisy-input PSNR of realization 0, as for JSRT; on fastMRI, the fixed sample of five slices per
    volume (realization 0), as for the LoDoPaB-CT reference arms and the collapse counts of the main text.
    """
    from analyse_r1_controls import GEN
    u = pd.read_parquet(GEN / "independent_unit_metrics.parquet")
    cols = ["seed", "independent_unit_id", "severity_order", "psnr_db", "normalized_severity"]

    def unit(ds, arm, axis):
        return u[(u.dataset == ds) & (u.model_id == arm) & (u.corruption_axis == axis)][cols]

    def rates_units(t, ds, top):
        inp = FM[(FM.task == ds) & (FM.severity_order == top)].drop_duplicates("slice").set_index("slice").psnr_input
        x = t[t.severity_order == top].copy()
        x["below"] = x.psnr_db.to_numpy() < inp.reindex(x.independent_unit_id).to_numpy()
        return x.groupby("seed").below.mean()

    def rates_slices(ds, arm, top):
        f = FM[(FM.task == ds) & (FM.severity_order == top) & (FM.arm == arm)]
        return f.assign(below=f.psnr_pred < f.psnr_input).groupby("seed").below.mean()

    def rows(label, t, rates, top):
        e = endpoints(t)
        clean = e.clean.groupby("seed").mean(); auc = e.deg_auc.groupby("seed").mean()
        ptop = t[t.severity_order == top].groupby("seed").psnr_db.mean()
        out = []
        for s in sorted(clean.index):
            b = rates.get(s, np.nan)
            out.append(f"{label} & {int(s)} & {f2(clean[s])} & {f2(auc[s])} & {f2(ptop[s])} & {f2(b)} & "
                       + ("collapse" if b > 0.5 else "no") + r"\\")
        return out

    div = []
    for lab, arm in (("E/E", "ee"), ("H/E", "he")):
        t = unit("div2k", arm, "gaussian")
        div += rows(lab, t, rates_units(t, "div2k", 7), 7) + [r"\addlinespace[2pt]"]
    c0 = units(load("div2k_he_followup_r1c_r0_seed", S3))
    div += rows("C0", c0, rates_units(c0, "div2k", 7), 7)
    fmri = []
    for lab, arm in (("E/E", "ee"), ("H/E", "he")):
        fmri += rows(lab, unit("fastmri", arm, "rician"), rates_slices("fastmri", arm, 6), 6) + [r"\addlinespace[2pt]"]
    fmri = fmri[:-1]
    i_div = FM[(FM.task == "div2k") & (FM.severity_order == 7)].drop_duplicates("slice").psnr_input.mean()
    i_mri = FM[(FM.task == "fastmri") & (FM.severity_order == 6)].drop_duplicates("slice").psnr_input.mean()

    def half(title, body):
        return "\n".join([r"\begin{tabular}[t]{@{}lrrrrrl@{}}", rf"\multicolumn{{7}}{{@{{}}l}}{{\emph{{{title}}}}}\\",
                          r"\toprule", r"\textbf{Arm} & \textbf{Seed} & \textbf{Clean} & \textbf{AUC} & "
                          r"\textbf{PSNR$_{\max}$} & \textbf{Below} & \textbf{Collapse}\\", r"\midrule", *body,
                          r"\bottomrule", r"\end{tabular}"])
    note = (r"DIV2K: 100 test images, Gaussian noise; fastMRI: 100 test volumes (PSNR averaged within volume), "
            r"Rician noise up to $\sigma=50$, with the AUC levels placed at $\sigma/50$ as recorded by the evaluation "
            r"code. E/E and H/E: the 28-model comparison; C0: the flat network on DIV2K (descriptive). PSNR$_{\max}$: "
            rf"mean test PSNR at the strongest level (noisy input: DIV2K {i_div:.2f}~dB at $\sigma=75$; fastMRI "
            rf"{i_mri:.2f}~dB at $\sigma=50$ on the slice sample). Below: as in Table~\ref{{tab:supp-seeds-jsrt}}, at the "
            r"strongest level; on fastMRI on the fixed sample of five slices per volume (first noise realization). "
            r"No validity flag is applied: on DIV2K the clean condition equals the target, so the identity map has no "
            r"finite PSNR, and the fastMRI runs belong to the 28-model comparison, whose rules had no validity criterion.")
    return "\n".join([r"\medskip", r"{\footnotesize\itshape (b) DIV2K and fastMRI}\par\smallskip",
                      half("DIV2K", div) + r"\hfill", half("fastMRI", fmri),
                      r"\par\smallskip\parbox{\linewidth}{\scriptsize " + note + "}"]) + "\n"


def main() -> None:
    # ---------------- JSRT: per level and per seed
    jsrt = {}
    for lab, f in JSRT_ARMS:
        t = f()
        if t is not None:
            jsrt[lab] = t
    rows = []
    for lab, t in jsrt.items():
        rows += per_seed_rows(lab, t, jsrt_rates(t), JSRT)
    valid = {(r["arm"], r["seed"]) for r in rows if r["valid"] is not False}
    lev = [r"{\footnotesize\itshape (a) JSRT test PSNR (dB): mean over the valid seeds among 1001--1003 of the mean over the 50 test radiographs}\par\smallskip",
           r"{\footnotesize", r"\begin{tabular}{@{}lc" + "r" * len(SIGMA) + "@{}}",
           r"\toprule", r"\textbf{Arm} & \textbf{Seeds} & " + " & ".join(rf"$\sigma={s}$" for s in SIGMA) + r"\\", r"\midrule",
           "Noisy input & -- & " + " & ".join(f2(INP[JSRT].loc[i]) for i in range(8)) + r"\\"]
    # IEEE convention "bold = best": the highest mean PSNR at each level is bolded within each group of arms
    # (trained without noise augmentation; trained with it). Rounded values are compared, so ties are all bolded.
    # The zero-bias control (all seeds below the identity map) never counts.
    means, nseed = {}, {}
    for lab, t in jsrt.items():
        t = t[[(lab, int(s)) in valid for s in t.seed]]
        means[lab] = t.groupby(["severity_order", "seed"]).psnr_db.mean().groupby("severity_order").mean()
        nseed[lab] = t.seed.nunique()
    groups = [[lab for lab in means if "+aug" not in lab], [lab for lab in means if "+aug" in lab]]
    for gi, group in enumerate(groups):
        if gi:
            lev.append(r"\midrule")
        cand = [lab for lab in group if lab != "Zero-bias control"]
        best = {i: max(round(means[lab].loc[i], 2) for lab in cand) for i in range(8)}
        for lab in group:
            cells = [f2(means[lab].loc[i]) for i in range(8)]
            cells = [rf"\textbf{{{c}}}" if lab in cand and round(means[lab].loc[i], 2) == best[i] else c
                     for i, c in enumerate(cells)]
            lev.append(f"{LEVEL_LABEL.get(lab, lab)} & {nseed[lab]} & " + " & ".join(cells) + r"\\")
    above_id = {lab: means[lab].loc[0] - INP[JSRT].loc[0] for lab in ("E/E", "H/E") if lab in means}
    above_txt = ("Clean PSNR above the identity map, from unrounded means: "
                 + ", ".join(f"{lab} {v:.2f}~dB" for lab, v in above_id.items()) + ". ")
    lev += [r"\bottomrule", r"\end{tabular}\par}", r"\smallskip\parbox{0.95\linewidth}{\scriptsize "
            + above_txt +
            r"Bold: best (highest) mean per noise level, within the arms trained without noise augmentation (upper "
            r"group) and with it (lower group), excluding the noisy input and the zero-bias control; not a significance "
            r"claim (AUC intervals in Table~\ref{tab:supp-comparisons}). Level 0 of the noisy input is the identity "
            r"map; the noisy-input row uses the first noise realization of each level. Invalid runs are excluded "
            r"(Table~\ref{tab:supp-seeds-jsrt}). The arms of the later blocks are given per seed in "
            r"Table~\ref{tab:supp-seeds-jsrt-a7}.}\par"]
    (OUT / "supp_tab_levels.tex").write_text("\n".join(lev) + "\n")
    note = (r"Clean: PSNR without corruption (dB); AUC: degradation AUC over the Gaussian levels (dB, smaller is more "
            rf"robust); PSNR$_{{75}}$: mean test PSNR at $\sigma=75$ (noisy input: {INP[JSRT].loc[7]:.2f}~dB); Below: "
            r"fraction of test radiographs whose output PSNR is below that of the noisy input at $\sigma=75$; collapse if "
            rf"Below $>0.5$. Invalid: clean PSNR not above the identity map ({INP[JSRT].loc[0]:.2f}~dB), the validity "
            r"criterion of the follow-up arms (Section~\ref{supp:validity}); invalid runs are excluded from all summaries "
            r"and counts. $^{\dagger}$Clean PSNR not above the identity map in a run whose rules had no validity criterion "
            r"(original arms and the zero-bias control); kept and flagged. A1--A4: ablations; Zero-bias: zero-bias control.")
    (OUT / "supp_tab_seeds_jsrt.tex").write_text(seed_table(
        rows, "Per-Seed Results on JSRT (50 Test Radiographs)", "tab:supp-seeds-jsrt", note))
    arows = []
    for lab, prefix, seeds in A7_JSRT:
        m = load(prefix, seeds)
        if m is not None:
            t = units(m)
            arows += per_seed_rows(lab, t, jsrt_rates(t), JSRT)
    (OUT / "supp_tab_seeds_jsrt_a7.tex").write_text(seed_table(
        arows, "Per-Seed Results of the Later Follow-Up Runs on JSRT", "tab:supp-seeds-jsrt-a7",
        r"Columns and validity as in Table~\ref{tab:supp-seeds-jsrt}. C0 and C1: the five added seeds of each. "
        r"(L1): trained on the $L_1$ loss alone, the discriminator never updated. A12, A13 and A23 keep one property "
        r"(A12 the calibrated initialization, A13 the feature down-scaling, A23 the bias tie); seeds 1004--1006 of "
        r"A12 and A23 were added in the last block. C0.5 and C2: curvature knob $R=0.5$ and $R=2$. "
        r"E/E\,(aff.): E/E with affine layer normalization (learnable per-channel scale and shift, "
        r"identity-initialized). $^{\ddagger}$The AUC is near 0 because the output barely changes with the noise; "
        r"the run never trained (Section~\ref{supp:deadstart})."))
    rows += arows

    # ---------------- LoDoPaB-CT: per seed
    lrows = []
    for lab, arm in (("E/E", "ee"), ("H/E", "he")):
        t = unit_table_confirmatory(arm, LODO)
        lrows += per_seed_rows(lab, t, lodo_rates_ref(arm), LODO)
    for lab, prefix, seeds in (("C0 (LoDoPaB-CT)", "lodopab_ct_exploratory_he_followup_r1c_r0_seed", (1001, 1002, 1003, 1004, 1005)),
                               ("C1 (LoDoPaB-CT)", "lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", (1004, 1005, 1006, 1007, 1008, 1009)),
                               ("$R=0.5$ (LoDoPaB-CT)", "lodopab_ct_exploratory_he_followup_r1c_r0p5_seed", (1001, 1002, 1003)),
                               ("C2 (LoDoPaB-CT)", "lodopab_ct_exploratory_he_followup_r1c_r2_seed", (1001, 1002, 1003))):
        for s in seeds:
            m = load(prefix, (s,))
            if m is None:
                lrows.append(dict(arm=lab, seed=s, pending=True))
                continue
            lrows += per_seed_rows(lab, units(m), lodo_rates(m), LODO)
    note = (r"Columns as in Table~\ref{tab:supp-seeds-jsrt}, over the 60 test patients (PSNR averaged within patient). "
            rf"Noisy input at $\sigma=75$: {INP[LODO].loc[7]:.2f}~dB; identity map: {INP[LODO].loc[0]:.2f}~dB. Below is "
            r"computed on the fixed sample of five slices per patient (replicate 0). Seeds 1001--1003 of C0 form the "
            r"first prespecified verdict. C0 seeds 1004--1005 and C1 seeds 1004--1005 were added after C0 seed 1001 "
            r"collapsed; C1 seed 1006 replaces the invalid seed 1005, declared before its run; C1 seeds 1007--1009 were "
            r"added after the first two valid C1 seeds had degraded less than every C0 seed. The C0.5 ($R=0.5$) and C2 "
            r"($R=2$) seeds come from later blocks (Table~\ref{tab:supp-blocks}). $^{\ddagger}$The AUC is 0 because "
            r"the output is constant (saturated at zero) and does not change with the noise; the run never trained "
            r"(Section~\ref{supp:deadstart}).")
    lodo_tab = seed_table(lrows, "Per-Seed Results on LoDoPaB-CT, DIV2K and fastMRI", "tab:supp-seeds-lodopab", note)
    lodo_tab = lodo_tab.replace(r"\setlength{\tabcolsep}{3pt}" + "\n",
                                r"\setlength{\tabcolsep}{3pt}" + "\n" + r"{\footnotesize\itshape (a) LoDoPaB-CT}\par\smallskip" + "\n", 1)
    lodo_tab = lodo_tab.replace(r"\end{table}", other_tasks_panel() + r"\label{tab:supp-seeds-other}" + "\n" + r"\end{table}")
    (OUT / "supp_tab_seeds_lodopab.tex").write_text(lodo_tab)

    # ---------------- paired comparisons
    off = pd.read_csv(SA / "seed_robust_inference.csv").replace({"endpoint": {"normalized_degradation_auc": "deg_auc"}})

    def rd(name):
        return pd.read_csv(R1 / name)
    spec = [  # (task, label, csv, comparison, dataset filter)
        ("JSRT", "H/E $-$ E/E$^{d}$", "official", "JSRT", None),
        ("JSRT", "C0 $-$ H/E", "r1c_flat_inference.csv", "flat_vs_he", None),
        ("JSRT", "C0 $-$ E/E", "r1c_flat_inference.csv", "flat_vs_ee", None),
        ("JSRT", "C0 $-$ C1", "amendment6_inference.csv", "c0_vs_c1", None),
        ("JSRT", "C1 $-$ H/E", "amendment6_inference.csv", "c1_vs_he", None),
        ("JSRT", "A1 $-$ C0", "a1a2_inference.csv", "a1_vs_c0", None),
        ("JSRT", "A2 $-$ C0$^{a}$", "a1a2_inference.csv", "a2_vs_c0", None),
        ("JSRT", "A3 $-$ C0", "a1a2_inference.csv", "a3_vs_c0", None),
        ("JSRT", "A4 $-$ C0", "a1a2_inference.csv", "a4_vs_c0", None),
        ("JSRT", "A4 $-$ E/E", "amendment6_inference.csv", "a4_vs_ee", None),
        ("JSRT", "E/E+aug $-$ E/E", "r1_controls_inference.csv", "noiseaug_vs_ee", None),
        ("JSRT", "E/E+aug $-$ H/E", "r1_controls_inference.csv", "noiseaug_vs_he", None),
        ("JSRT", "H/E+aug $-$ E/E+aug", "r1d_c2_inference.csv", "heaug_vs_eeaug", "jsrt_bone"),
        ("JSRT", "H/E+aug $-$ H/E", "r1d_c2_inference.csv", "heaug_vs_he", "jsrt_bone"),
        ("JSRT", "H/E+aug $-$ E/E", "r1d_c2_inference.csv", "heaug_vs_ee", "jsrt_bone"),
        ("JSRT", "Zero-bias control $-$ E/E$^{f}$", "r1_controls_inference.csv", "biasfree_vs_ee", None),
        ("JSRT", "Zero-bias control $-$ H/E$^{f}$", "r1_controls_inference.csv", "biasfree_vs_he", None),
        ("JSRT", "C0 $-$ C1, eight seeds$^{h}$", "a7b_inference.csv", "a7b_c0_vs_c1", None),
        ("JSRT", "C0 $-$ H/E, all C0 seeds$^{i}$", "a7b_inference.csv", "a7b_c0_vs_he_unpaired_all_c0", None),
        ("JSRT", "C0\,(L1) $-$ E/E\,(L1)", "a7cdf_inference.csv", "7c c0_l1 - ee_l1 [1001, 1002, 1003]", None),
        ("JSRT", "C0\,(L1) $-$ C0", "a7cdf_inference.csv", "7c c0_l1 - c0 [1001, 1002, 1003]", None),
        ("JSRT", "E/E\,(L1) $-$ E/E", "a7cdf_inference.csv", "7c ee_l1 - ee [1001, 1002, 1003]", None),
        ("JSRT", "A12 $-$ C0, first block$^{j}$", "a7cdf_inference.csv", "7d a12 - c0 [1002, 1003]", None),
        ("JSRT", "A13 $-$ C0", "a7cdf_inference.csv", "7d a13 - c0 [1001, 1002, 1003]", None),
        ("JSRT", "A23 $-$ C0, first block$^{j}$", "a7cdf_inference.csv", "7d a23 - c0 [1001, 1003]", None),
        ("JSRT", "$R=0.5$ $-$ C0", "a7cdf_inference.csv", "7f jsrt r05 - c0 [1001, 1002, 1003]", None),
        ("JSRT", "$R=0.5$ $-$ C1", "a7cdf_inference.csv", "7f jsrt r05 - c1 [1001, 1002, 1003]", None),
        ("JSRT", "A12 $-$ C0, all valid seeds$^{l}$", "../r2_round2/results/v77_key_measures.csv", "JSRT A12 vs C0 (all valid)", None),
        ("JSRT", "A23 $-$ C0, all valid seeds$^{l}$", "../r2_round2/results/v77_key_measures.csv", "JSRT A23 vs C0 (all valid)", None),
        ("JSRT", "C2 $-$ C0$^{j}$", "a9_inference.csv", "9b jsrt R2 vs C0 [1002, 1003]", None),
        ("JSRT", "C2 $-$ C1$^{j}$", "a9_inference.csv", "9b jsrt R2 vs C1 [1002, 1003]", None),
        ("JSRT", "E/E\\,(aff.) $-$ E/E", "a9_inference.csv", "9c EE-affine vs EE [1001, 1002, 1003]", None),
        ("JSRT", "E/E\\,(aff.) $-$ C0", "a9_inference.csv", "9c EE-affine vs C0 [1001, 1002, 1003]", None),
        ("DIV2K", "H/E $-$ E/E$^{d}$", "official", "DIV2K", None),
        ("DIV2K", "C0 $-$ H/E", "r1d_c2_inference.csv", "flat_vs_he", "div2k"),
        ("DIV2K", "C0 $-$ E/E", "r1d_c2_inference.csv", "flat_vs_ee", "div2k"),
        ("LoDoPaB-CT", "H/E $-$ E/E$^{d}$", "official", "LoDoPaB-CT", None),
        ("LoDoPaB-CT", "C0 $-$ H/E$^{b}$", "l0_lodopab_inference.csv", "flat_vs_he", None),
        ("LoDoPaB-CT", "C0 $-$ E/E$^{b}$", "l0_lodopab_inference.csv", "flat_vs_ee", None),
        ("LoDoPaB-CT", "C0 $-$ C1, matched$^{c}$", "l0_extension_matched.csv", "flat_vs_r1_matched", None),
        ("LoDoPaB-CT", "C0 $-$ C1 (unpaired)$^{g}$", "../r2_sensitivity/results/a7a_c0_vs_c1.csv", "C0 - C1 (7a)", None),
        ("LoDoPaB-CT", "$R=0.5$ $-$ C0", "a7cdf_inference.csv", "7f ct r05 - c0 [1001, 1002, 1003]", None),
        ("LoDoPaB-CT", "$R=0.5$ $-$ C1$^{k}$", "a7cdf_inference.csv", "7f ct r05 - c1 (unpaired)", None),
        ("LoDoPaB-CT", "C2 $-$ C0", "a9_inference.csv", "9a ct R2 vs C0 [1001, 1002, 1003]", None),
        ("LoDoPaB-CT", "C2 $-$ C1$^{k}$", "a9_inference.csv", "9a ct R2 vs C1 (unpaired)", None),
        ("fastMRI", "H/E $-$ E/E$^{d,e}$", "official", "fastMRI", None),
    ]
    out = [r"\begin{table*}[!htbp]" if False else r"\begin{table}[!htbp]",
           r"\caption{All Comparisons ``X vs Y'' (dB)}",
           r"\label{tab:supp-comparisons}", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{@{}llrllrllc@{}}", r"\toprule",
           r"\textbf{Task} & \textbf{Comparison} & \multicolumn{3}{c}{\textbf{Degradation AUC}} & "
           r"\multicolumn{3}{c}{\textbf{Clean PSNR}} & \textbf{Seeds}\\", r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}", r"\midrule"]
    prev = None
    for task, lab, csv, comp, ds in spec:
        if csv == "official":
            d = off[off.task == comp].set_index("endpoint")
        else:
            d = rd(csv)
            if ds is not None:
                d = d[d.dataset == ds]
            d = d[d.comparison == comp].set_index("endpoint")
        if d.empty:
            continue
        if prev is not None and task != prev:
            out.append(r"\addlinespace[3pt]")
        prev = task
        cells = []
        for ep in ("deg_auc", "clean"):
            r = d.loc[ep]
            re_ = "--" if pd.isna(r.re_lo) else f"({f2(r.re_lo)}, {f2(r.re_hi)})"
            cells += [f2(r.estimate, True), f"[{f2(r.boot_lo)}, {f2(r.boot_hi)}]", re_]
        r0 = d.loc["deg_auc"]
        if "seeds" in d.columns and not pd.isna(r0.get("seeds")):
            seed_lbl = f"{int(r0.seeds)}"
        else:
            seed_lbl = f"{int(r0.seeds_a)}\\,/\\,{int(r0.seeds_b)}"
        out.append(f"{task} & {lab} & " + " & ".join(cells) + f" & {seed_lbl}\\\\")
    out += [r"\bottomrule", r"\end{tabular}",
            r"\par\smallskip\begin{minipage}{0.95\linewidth}\footnotesize "
            r"Estimate, 95\% crossed-bootstrap interval [brackets] and 95\% crossed random-effects interval "
            r"(parentheses); paired over the shared seeds unless marked unpaired; positive values favor X. Seeds: "
            r"paired seeds, or the seeds of each arm (X\,/\,Y) where unpaired. "
            r"For the AUC, ``X vs Y'' is the AUC of Y minus that of X, so positive values mean that X degrades less; the main text states the same contrasts as ``X degraded $d$~dB less (or more) than Y'', with intervals of the stated quantity. JSRT: 50 test radiographs; "
            r"DIV2K: 100 test images; LoDoPaB-CT: 60 test patients. "
            r"$^{a}$Valid seeds 1002--1003 only; seed 1001 failed the validity criterion. With two seeds the "
            r"random-effects interval has about one degree of freedom. "
            r"$^{b}$First prespecified LoDoPaB-CT contrast, seeds 1001--1003; inconclusive. "
            r"$^{c}$Seeds shared by valid C0 and C1 runs among 1004--1005, descriptive; no random-effects interval with one seed. "
            r"$^{d}$The 28-model comparison, from its prespecified analysis (as in the main text). "
            r"$^{e}$fastMRI: Rician noise, 100 test volumes, five seeds. "
            r"$^{f}$All seeds fail the validity criterion (Section~\ref{supp:validity}); reported for completeness, no "
            r"conclusion is drawn from these rows. "
            r"$^{g}$Prespecified contrast of a block added after interim results: C0 seeds 1001--1005 against the valid "
            r"C1 seeds 1004 and 1006--1009. The arms share only seed 1004, so the crossed bootstrap resamples seeds "
            r"independently within each arm (Section~\ref{supp:protocol})."
            r" $^{h}$Five added seeds per arm: the seven seeds with valid runs of both arms (C1 seed 1005 invalid). "
            r"$^{i}$Unpaired crossed bootstrap over the eight C0 and three H/E seeds; sensitivity analysis. "
            r"$^{j}$Two valid seeds; with two seeds the random-effects interval has about one degree of freedom. "
            r"$^{k}$Unpaired; the arms share no seed. "
            r"$^{l}$A12 and A23 on their valid seeds among 1001--1006 (1004--1006 added in the last block), paired with "
            r"C0 over the shared seeds (four each). C2: curvature knob $R=2$; E/E\,(aff.): E/E with affine layer "
            r"normalization."
            r"\end{minipage}", r"\end{table}"]
    (OUT / "supp_tab_comparisons.tex").write_text("\n".join(out) + "\n")

    # ---------------- stuck starts: summary table (the per-run list is in the analysis outputs)
    st = pd.read_csv(SA / "stalled_starts/results/stuck_starts_all.csv")
    zb = st.run.str.contains("biasfree")
    groups = [("Calibrated hyperbolic", st.init == "hyperbolic_calibrated"),
              ("Euclidean with biases", (st.init == "euclidean") & ~zb),
              ("Euclidean zero-bias control", (st.init == "euclidean") & zb),
              ("Kaiming (A3, A4, A13, A23)", st.init == "kaiming")]
    s_lines = [r"\begin{table}[!htbp]", r"\caption{Stalled Starts by Initialization, from the Training Logs of All Runs (Post Hoc)}",
               r"\label{tab:supp-stuck}", r"\centering\footnotesize", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
               r"\textbf{Initialization} & \textbf{Runs} & \textbf{Stalled at start} & \textbf{Never recovered}\\", r"\midrule"]
    for lab, m in groups:
        g = st[m]
        n_st = int(g.stuck_start.sum()); n_nev = int((g.stuck_start & g.recovered_step.isna()).sum())
        s_lines.append(f"{lab} & {len(g)} & {n_st} & {n_nev}\\\\")
    s_lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip\begin{minipage}{0.95\linewidth}\footnotesize "
                r"A run stalls if, at a logged update after the first within the 5{,}000-update reconstruction warm-up, the "
                r"$L_1$ loss is at least 0.1 while the generator gradient norm is below 10; it recovers at the first later "
                r"logged update with $L_1<0.06$. The "
                r"criterion was set after the logs had been seen.\end{minipage}", r"\end{table}"]
    (OUT / "supp_tab_stuck.tex").write_text("\n".join(s_lines) + "\n")

    print("wrote", sorted(p.name for p in OUT.glob("supp_tab_*.tex")))
    for r in rows + lrows:
        if not r.get("pending") and r["valid"] is False:
            print("invalid:", r["arm"], r["seed"], round(r["clean"], 2))


def rename_arms() -> None:
    """Display name of the augmented R = 1 arm: C1+aug (the generator is C1, not H/E)."""
    for f in OUT.glob("supp_tab_*.tex"):
        f.write_text(f.read_text().replace("H/E+aug", "C1+aug"))


if __name__ == "__main__":
    main()
    rename_arms()
