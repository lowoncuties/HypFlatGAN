"""Main-text tables of the paper.

Same sources, loaders, validity rule and collapse indicator as figures/make_complete_tables.py (imported, not copied);
only the selection of rows and columns and the notes differ. Run figures/make_euclidean_tables.py first.

Writes into tables/:
  tab_arms.tex        Table II, arms and results per arm: the main arms on bone suppression and low-dose CT.
  tab_rules.tex       Table III, the decision rules (verdict, condition, where used); no data.
  tab_contrasts.tex   Table IV, key comparisons: degradation-AUC contrast with both intervals, one arm order
                      (the flat network first in every curvature contrast) and one sign convention.
  tab_properties.tex  Table V, the 2^3 property design with each variant's contrast against C0.
  main_tables.csv     the numbers printed in the three tables.
Rows left out here (knob at R = 0.5 and 2, L1-only and affine-normalization arms, DIV2K, the remaining contrasts)
are reported in the supplement.
Usage (from the repository root, after the analyses): python figures/make_main_tables.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_complete_tables as mt  # noqa: E402

OUT, R1, R2R = mt.OUT, mt.R1, mt.R2R
J, C = mt.J, mt.C

# Table II. Arm label -> (configuration, runs). Runs: P planned 28-model comparison; F follow-up runs fixed
# before any follow-up result; A follow-up runs added after interim results (supplementary table of rules);
# R the paired replication on low-dose CT and the down-scaling test on its seeds, each fixed in advance and
# analysed on its own.
ARMS = {
    (J, "E/E"): ("Euclidean generator", "P, A"),
    (J, "H/E"): ("hyperbolic generator", "P"),
    (J, "C1"): ("H/E retrained in reduced form, knob $R=1$", "F, A"),
    (J, "C0"): ("flat network, knob $R=0$", "F, A"),
    (J, "E/E+scal."): ("E/E with the feature down-scaling of C0", "A"),
    (J, "E/E (std.)"): ("standard U-Net: affine normalization, residual output, tuned rate", "A"),
    (J, "E/E+aug"): ("E/E trained with Gaussian noise", "F, A"),
    (J, "C1+aug"): ("C1 trained with Gaussian noise", "A"),
    (C, "E/E"): ("Euclidean generator", "P, A"),
    (C, "H/E"): ("hyperbolic generator", "P"),
    (C, "C1"): ("H/E retrained in reduced form, knob $R=1$", "A"),
    (C, "C0"): ("flat network, knob $R=0$", "A"),
    (C, "C1 (repl.)"): ("C1, paired replication on new seeds", "R"),
    (C, "C0 (repl.)"): ("C0, paired replication on new seeds", "R"),
    (C, "E/E (new seeds)"): ("E/E on the seeds of the replication", "R"),
    (C, "E/E+scal."): ("E/E with the feature down-scaling of C0, same seeds", "R"),
}
TASKNAME = {J: "Bone suppression (JSRT)", C: "Low-dose CT (LoDoPaB-CT)"}


def minus(s: str) -> str:
    return s.replace("-", "$-$")


def make_arms() -> pd.DataFrame:
    loaders = {(task, lab): fn for task, lab, _cfg, _v, fn in mt.GLANCE}
    rows = [dict(task=task, arm=lab, configuration=cfg, runs=runs, **loaders[(task, lab)]())
            for (task, lab), (cfg, runs) in ARMS.items()]
    df = pd.DataFrame(rows)
    lines = [r"\begin{table*}[!t]",
             r"\caption{Arms and Results per Arm}\label{tab:glance}",
             r"\centering\scriptsize",
             r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{@{}llcccccc@{}}",
             r"\toprule",
             r"\textbf{Arm} & \textbf{Configuration} & \textbf{Runs} & \textbf{Seeds} & \textbf{Collapsed} & "
             r"\textbf{Degr.\ AUC (dB)} & \textbf{PSNR at $\sigma=75$} & \textbf{Clean PSNR}\\"]
    for task in (J, C):
        ref = mt.reference(task)
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{{TASKNAME[task]}}}; noisy input at $\sigma=75$: "
                     rf"{ref['p75']:.1f}~dB; identity map: {ref['clean']:.2f}~dB}}\\")
        for r in df[df.task == task].itertuples():
            seeds = f"{r.valid}" if r.valid == r.total else f"{r.valid} of {r.total}"
            if (task, r.arm) == (J, "E/E"):
                seeds += "$^a$"
            lines.append(f"{r.arm} & {r.configuration} & {r.runs} & {seeds} & {r.collapsed}/{r.valid} & "
                         f"{r.auc:.2f} & {r.p75:.1f} & {r.clean:.2f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}\\[3pt]",
              r"\parbox{\textwidth}{\scriptsize Means over valid seeds; PSNR in dB. Seeds: ``$N$ of $M$'' is "
              r"$N$ valid of $M$ trained seeds; a single number means that all are valid. Collapsed: collapsed "
              r"of valid seeds (both defined in Section~\ref{sec:tasks}). Degr.\ AUC: "
              r"PSNR lost to noise, averaged over the levels; smaller is more robust. Runs: P, planned 28-model "
              r"comparison; F, follow-up runs fixed before any follow-up result; A, follow-up runs added after "
              r"interim results; R, paired runs on new seeds, fixed before the runs: the replications and the test of "
              r"the down-scaling on low-dose CT (Section~\ref{sec:stats}). E/E, H/E and the E/E variants use the original "
              r"trainer, the C arms the reduced-form trainer. $^a$One added seed is invalid. The seven counted "
              r"include one seed of the planned comparison that lies below the identity map and collapsed; it is "
              r"kept because that comparison had no validity rule. Without it, five of six collapsed. "
              r"Property variants: Table~\ref{tab:factorial}; further knob settings, controls and "
              r"DIV2K: Supplementary Table~\supptab{supp-arms}.}",
              r"\end{table*}"]
    (OUT / "tab_arms.tex").write_text("\n".join(lines) + "\n")
    return df.assign(table="II")


# Table III. (block, source row of make_complete_tables.KEY, label, verdict, mark). No row is sign-flipped: every
# source contrast already lists the arm shown first.
B_J = "Curvature, bone suppression"
B_C = "Curvature, low-dose CT"
B_E = "Euclidean generators, bone suppression"
B_EC = "Euclidean generators, low-dose CT (new seeds)"
B_K = "Controls, bone suppression"
CONTRASTS = [
    (B_J, (mt.G_CJ, "C0 vs H/E"), "C0 vs H/E", "retained", r"$^{\dagger}$"),
    (B_J, (mt.G_CJ, "C0 vs C1, eight seeds"), "C0 vs C1", "retained", ""),
    (B_J, (mt.G_CJ, "C1 vs H/E"), "C1 vs H/E", "equivalent", ""),
    (B_C, (mt.G_CC, "H/E vs C0"), "C0 vs H/E", "undecided", ""),
    (B_C, (mt.G_CC, "C1 vs C0 (unpaired)"), "C0 vs C1 (earlier)", "C1 more robust$^a$", ""),
    (B_C, (mt.G_CC, "C0 vs C1 (replication)"), "C0 vs C1 (repl.)", "retained", r"$^{\dagger}$"),
    (B_E, (mt.G_CJ, "C0 vs E/E"), "C0 vs E/E", "--", ""),
    (B_E, (mt.G_E, "E/E+scal.\\ vs E/E"), "E/E+scal.\\ vs E/E", mt.SCAL_VERDICT, ""),
    (B_E, (mt.G_E, "E/E+scal.\\ vs C0"), "E/E+scal.\\ vs C0", "--", ""),
    (B_E, (mt.G_E, "E/E (std.) vs C0"), "E/E (std.) vs C0", "--", ""),
    (B_EC, (mt.G_EC, "C0 vs E/E"), "C0 vs E/E", "--", ""),
    (B_EC, (mt.G_EC, "E/E+scal.\\ vs E/E"), "E/E+scal.\\ vs E/E", "undecided", ""),
    (B_EC, (mt.G_EC, "E/E+scal.\\ vs C0"), "E/E+scal.\\ vs C0", "undecided", ""),
    (B_K, (mt.G_E, "C0 (L1) vs E/E (L1)"), "C0 vs E/E, $L_1$ only", "--$^b$", ""),
    (B_K, (mt.G_E, "E/E (aff.) vs C0"), "E/E (aff.) vs C0", "--$^b$", ""),
    (B_K, (mt.G_A, "C1+aug vs E/E+aug"), "C1+aug vs E/E+aug", "equivalent", ""),
]


def primary(src: tuple) -> pd.Series:
    """Degradation-AUC row of one source contrast (make_complete_tables.KEY entry), unflipped."""
    (csv, cmpname, ds), = [(k[2], k[3], k[4]) for k in mt.KEY if (k[0], k[1]) == src]
    if csv == "EUC":
        d0 = mt.EUC.assign(comparison=mt.EUC.arm + "|" + mt.EUC.ref)
        d = d0[d0.comparison == "|".join(cmpname)].assign(seeds_a=lambda x: x.n, seeds_b=lambda x: x.n)
    else:
        d0 = pd.read_csv(R1 / csv)
        d = d0[d0.comparison == cmpname]
    if ds is not None and "dataset" in d:
        d = d[d.dataset == ds]
    return d.set_index("endpoint").loc["deg_auc"]


def make_contrasts() -> pd.DataFrame:
    def hd(*ls: str) -> str:  # stacked bold header cell
        return r"\begin{tabular}[b]{@{}c@{}}" + r"\\".join(rf"\textbf{{{x}}}" for x in ls) + r"\end{tabular}"
    lines = [r"\begin{table}[!t]", r"\caption{Key Comparisons}\label{tab:keycomp}", r"\centering\scriptsize",
             r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}lccccl@{}}", r"\toprule",
             r"\textbf{Contrast X vs Y} & \textbf{$n$} & " + hd("Est.", "(dB)") + " & " + hd("Bootstrap", r"95\%")
             + " & " + hd("Random", r"effects 95\%") + r" & \textbf{Verdict}\\"]
    rows, block = [], None
    for b, src, lab, verdict, mark in CONTRASTS:
        p = primary(src)
        n = mt.seeds_n(p, False)
        if b != block:
            lines += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{b}}}}}\\"]
            block = b
        lines.append(" & ".join([lab + mark, n, mt.num(p.estimate), minus(f"[{p.boot_lo:.2f}, {p.boot_hi:.2f}]"),
                                 minus(f"[{p.re_lo:.2f}, {p.re_hi:.2f}]"), verdict]) + r"\\")
        rows.append(dict(table="III", block=b, contrast=lab, n=n, estimate=p.estimate, boot_lo=p.boot_lo,
                         boot_hi=p.boot_hi, re_lo=p.re_lo, re_hi=p.re_hi, verdict=verdict))
    lines += [r"\bottomrule", r"\end{tabular}\\[3pt]",
              r"\parbox{\columnwidth}{\scriptsize ``X vs Y'': degradation AUC of Y minus that of X; positive "
              r"values favor X (X degraded less). $n$: seeds per arm, those shared for a paired contrast and X+Y "
              r"for an unpaired one. Verdicts: Table~\ref{tab:rules}, read on the bootstrap interval; the "
              r"random-effects interval is the wider seed-level one. $^{\dagger}$The contrast on which each "
              r"task's curvature conclusion rests. On low-dose CT it is the paired replication on new seeds, "
              r"fixed in advance: it does not confirm the earlier difference (its interval includes zero), and "
              r"C0 is retained under both intervals. $^a$Rule of these earlier runs, which were added after "
              r"interim results: interval below zero. $^b$All three "
              r"Euclidean seeds collapsed.}",
              r"\end{table}"]
    (OUT / "tab_contrasts.tex").write_text("\n".join(lines) + "\n")
    return pd.DataFrame(rows)


def make_properties() -> pd.DataFrame:
    f = pd.read_csv(R2R / "results" / "v77_factorial_cells.csv")
    verdict = {"C0": "--", "A1": "retained$^a$", "A2": "retained$^a$", "A3": "retained$^a$", "A12": "undecided",
               "A13": "retained$^b$", "A23": "lost", "A4": "lost$^c$"}
    # The main text names a variant by what it keeps; the codes A1 ... A4 are used in the supplement only.
    name = lambda arm: mt.pname(arm) if arm == "C0" else re.sub(r"\s*\(A\d+\)$", "", mt.pname(arm))  # noqa: E731
    mark = lambda v: r"\checkmark" if int(v) == 1 else "--"  # noqa: E731
    lines = [r"\begin{table}[!t]",
             r"\caption{The Three Properties: All Eight Combinations on Bone Suppression}\label{tab:factorial}",
             r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}lccccccl@{}}", r"\toprule",
             r"\textbf{Variant keeps} & \textbf{Tie} & \textbf{Scal.} & \textbf{Calib.} & \textbf{Seeds} & "
             r"\textbf{Coll.} & \textbf{vs C0} & \textbf{Verdict}\\", r"\midrule"]
    rows = []
    for r in f.itertuples():
        tot = int(r.valid_seeds) + int(r.invalid_seeds)
        seeds = f"{r.valid_seeds}" if int(r.invalid_seeds) == 0 else f"{r.valid_seeds} of {tot}"
        est = np.nan
        if r.arm != "C0":
            est = primary((mt.G_P, mt.pname(r.arm) + " vs C0")).estimate
        lines.append(f"{name(r.arm)} & {mark(r.b)} & {mark(r.d)} & {mark(r.i)} & {seeds} & "
                     f"{r.collapsed}/{r.valid_seeds} & {mt.num(est)} & {verdict[r.arm]}\\\\")
        rows.append(dict(table="IV", arm=r.arm, valid=int(r.valid_seeds), total=tot, collapsed=int(r.collapsed),
                         estimate=est, verdict=verdict[r.arm]))
    lines += [r"\bottomrule", r"\end{tabular}\\[3pt]",
              r"\parbox{\columnwidth}{\scriptsize \checkmark: property kept (tie: bias tie; scal.: feature "
              r"down-scaling; calib.: calibrated initialization). Seeds: valid of trained; C0 with its first "
              r"three seeds. Coll.: collapsed of valid. vs C0: degradation-AUC contrast with C0 in dB on shared "
              r"seeds (positive: degraded less); intervals and the codes of the variants in Supplementary "
              r"Table~\supptab{supp-keycomp}. Verdicts: Table~\ref{tab:rules}. $^a$The random-effects interval "
              r"extends below $-\delta$. $^b$At a lower PSNR at $\sigma=75$ than C0 "
              r"(Section~\ref{sec:res-ingredients}). $^c$All three seeds collapsed.}", r"\end{table}"]
    (OUT / "tab_properties.tex").write_text("\n".join(lines) + "\n")
    return pd.DataFrame(rows)


def make_rules() -> None:
    """Table III: the decision rules as verdict, condition and use. Static text; the margins are those of the
    protocol (half of the H/E vs E/E difference of the planned comparison)."""
    rows = [("retained", r"lower bound above $-\delta$, and no seed collapses",
             r"C0 vs H/E or C1; property variants vs C0; E/E+scal.\ vs C0 on low-dose CT"),
            ("lost", r"upper bound below $-\delta$, or at least two seeds collapse", "same contrasts"),
            ("undecided", "neither of the two above", "same contrasts"),
            ("equivalent", r"within $\pm\delta$, and no seed collapses", "C1 vs H/E; C1+aug vs E/E+aug"),
            ("robust", r"above $+\delta$, and no seed collapses", r"E/E+scal.\ vs E/E"),
            ("confirmed", r"below zero, also under the random-effects interval (\emph{not confirmed} if it "
             r"includes zero)", "the earlier CT difference, in the replication")]
    lines = [r"\begin{table}[!t]", r"\caption{Decision Rules}\label{tab:rules}", r"\centering\scriptsize",
             r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{@{}l>{\raggedright\arraybackslash}p{0.44\columnwidth}"
             r">{\raggedright\arraybackslash}p{0.34\columnwidth}@{}}", r"\toprule",
             r"\textbf{Verdict} & \textbf{95\% bootstrap interval of the contrast} & \textbf{Used for}\\",
             r"\midrule"]
    lines += [rf"\emph{{{v}}} & {c} & {u}\\" for v, c, u in rows]
    lines += [r"\bottomrule", r"\end{tabular}\\[3pt]",
              r"\parbox{\columnwidth}{\scriptsize Contrast: degradation AUC of an arm against its reference; "
              r"positive values favor the arm. $\delta$: half of the hyperbolic advantage, 1.9~dB on bone "
              r"suppression and 2.0~dB on low-dose CT. Contrasts without a rule are descriptive (``--'').}",
              r"\end{table}"]
    (OUT / "tab_rules.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    make_rules()
    out = pd.concat([make_arms(), make_contrasts(), make_properties()], ignore_index=True)
    out.to_csv(OUT / "main_tables.csv", index=False, float_format="%.4f")
    print("wrote tab_arms.tex, tab_rules.tex, tab_contrasts.tex, tab_properties.tex, main_tables.csv")
