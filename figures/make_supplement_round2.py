"""Supplementary tables of the post hoc analyses (clean fit, the property design, per-level cost, clipping,
Holm correction), generated from analysis/r2_round2/results/*.csv. Writes tables/supp_tab_r2_*.tex (the
per-level, clipping and Holm files are panels that the supplement wraps into its tables).
Usage: python figures/make_supplement_round2.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent.parent / "tables"
R2 = HERE.parent / "analysis" / "r2_round2"
RES = R2 / "results"


def f(x: float, d: int = 2) -> str:
    s = f"{x:.{d}f}"
    return s.replace("-", "$-$")


def fs(x: float, d: int = 2) -> str:
    """Signed estimate, as in the other contrast tables."""
    return f"{x:+.{d}f}".replace("-", "$-$")


def re_ci(lo: float, hi: float) -> str:
    """Random-effects interval in parentheses, as promised at the start of the supplement."""
    return f"({f(lo)}, {f(hi)})"


def ci(lo: float, hi: float, d: int = 2) -> str:
    return f"[{f(lo, d)}, {f(hi, d)}]"


def two(a: str, b: str) -> str:
    return r"\begin{tabular}[c]{@{}c@{}}" + a + r"\\\relax " + b + r"\end{tabular}"


def panel(title: str, tabular: str, note: str, size: str = r"\footnotesize") -> str:
    """One panel of a supplementary table (italic title, tabular, note); the float is written elsewhere."""
    return ("{\\footnotesize\\itshape " + title + "}\\par\\smallskip\n{" + size + "\\setlength{\\tabcolsep}{3pt}\n"
            + tabular.strip() + "\\par}\n\\smallskip\\parbox{0.95\\linewidth}{\\scriptsize " + note.strip() + "}\\par\n")


def write(name: str, body: str) -> None:
    (HERE / name).write_text(body)
    print("wrote", name)


def key_table() -> None:
    k = pd.read_csv(RES / "key_contrasts.csv")
    # Final-review addition (post hoc): C1 vs the original H/E on LoDoPaB-CT (c1_vs_he_ct.py).
    k = pd.concat([k, pd.read_csv(RES / "c1_vs_he_ct.csv")], ignore_index=True)
    adj = pd.read_csv(RES / "adjusted_auc.csv")
    rows = [
        ("JSRT", "a7b_c0_vs_c1", r"C0 $-$ C1 (8 seeds, 7 pairs)"),
        ("JSRT", "flat_vs_he", r"C0 $-$ H/E (3 seeds)"),
        ("JSRT", "c0_vs_ee", r"C0 $-$ E/E (3 seeds)"),
        ("LoDoPaB-CT", "c0_vs_c1_unpaired_a7", r"C0 $-$ C1 (5\,/\,5, unpaired)"),
        ("LoDoPaB-CT", "c1_vs_he_unpaired_ct", r"C1 $-$ H/E (5\,/\,3, unpaired)"),
        ("JSRT", "7d a13 - c0", r"A13 $-$ C0 (3 seeds)"),
        ("JSRT", "7c c0_l1 - ee_l1", r"C0\,(L1) $-$ E/E\,(L1) (3 seeds)"),
    ]
    # C0 - E/E (3 seeds) duplicates contrasts reported elsewhere: take its AUC interval from the
    # primary analysis (r1c_flat_inference.csv) and its mean-PSNR interval from the sensitivity
    # analysis (item2_3_measures.csv), so every table quotes one value.
    sa = R2.parent
    prim = pd.read_csv(sa / "r1_controls/r1c_flat_inference.csv")
    prim = prim[(prim.comparison == "flat_vs_ee") & (prim.endpoint == "deg_auc")].iloc[0]
    sens = pd.read_csv(sa / "r2_sensitivity/results/item2_3_measures.csv")
    sens = sens[(sens.task == "JSRT") & (sens.comparison == "flat_vs_ee") & (sens.endpoint == "abs_mean_sigma_gt0")].iloc[0]
    override = {("c0_vs_ee", "deg_auc"): prim, ("c0_vs_ee", "abs_mean"): sens}
    lines = []
    for task, comp, label in rows:
        sub = k[(k.task == task) & k.comparison.str.startswith(comp)]
        cells = []
        for ep in ("deg_auc", "abs_mean", "p75"):
            r = override.get((comp, ep), sub[sub.endpoint == ep].iloc[0])
            first = f"{fs(r.estimate)} {ci(r.boot_lo, r.boot_hi)}"
            second = re_ci(r.re_lo, r.re_hi) if pd.notna(r.re_lo) else "(n/a)"
            cells.append(two(first, second))
        a = adj[(adj.task == task) & adj.comparison.str.startswith(comp)]
        if len(a):
            a = a.iloc[0]
            cells.append(f"{fs(a.adjusted_favours_a)} {ci(a.boot_lo, a.boot_hi)}")
        else:
            cells.append("---")
        lines.append(f"{task} & {label} & " + " & ".join(cells) + r"\\")
    # Task x curvature: the JSRT C0 - C1 contrast minus the LoDoPaB-CT one, on the three measures.
    it = pd.read_csv(RES / "interaction.csv").set_index("endpoint")
    cells = [two(f"{fs(it.loc[ep].interaction_jsrt_minus_ct)} {ci(it.loc[ep].boot_lo, it.loc[ep].boot_hi)}",
                 re_ci(it.loc[ep].re_lo, it.loc[ep].re_hi)) for ep in ("deg_auc", "abs_mean", "p75")]
    lines += [r"\addlinespace[2pt]",
              r"JSRT $-$ CT & C0 $-$ C1, task difference$^{a}$ & " + " & ".join(cells) + r" & ---\\"]
    body = r"""\begin{table}[!htbp]
\caption{Clean Fit and Robustness: Key Contrasts on Absolute and Clean-Adjusted Measures, and Correlations (Post Hoc)}
\label{tab:supp-r2-key}\label{tab:supp-r2-interaction}\label{tab:supp-r2-corr}
\centering
{\footnotesize\itshape (a) Key contrasts and the task difference}\par\smallskip
{\scriptsize\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}llcccc@{}}
\toprule
\textbf{Task} & \textbf{Contrast} & \textbf{Degradation AUC} & \textbf{Mean PSNR, $\sigma>0$} & \textbf{PSNR at $\sigma=75$} & \textbf{Clean-adjusted AUC}\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}\par}
\smallskip\parbox{0.95\linewidth}{\scriptsize Positive values favor the first-named arm
(for the AUC: it degraded less; for PSNR: it is higher). Bootstrap interval [brackets], then random-effects (RE)
interval (parentheses). Clean-adjusted AUC: seed-level regression of the AUC on arm and seed clean PSNR with a
pooled within-arm slope, bootstrap over seeds; clean PSNR is itself an outcome of the arm, so this is
a descriptive comparison at equal clean fit. For C0 $-$ E/E, the AUC interval is that of the primary
analysis (Table~\ref{tab:supp-comparisons}) and the mean-PSNR interval that of
Table~\ref{tab:supp-sens-measures}; the other measures come from this analysis. $^{a}$The JSRT contrast (paired,
seven seeds) minus the LoDoPaB-CT one (unpaired); positive values mean that removing curvature hurt less on JSRT.
The tasks are independent: the bootstrap takes the difference of replicates, and the RE interval uses
Welch--Satterthwaite degrees of freedom.}\par
\medskip
""" + corr_panel() + r"""\end{table}
"""
    write("supp_tab_r2_key.tex", body)


def corr_panel() -> str:
    # All valid seeds of the listed arms, including the A12 seeds of the last block (corr_all_valid.py); the
    # round-2 correlations.csv predates that block.
    c = pd.read_csv(RES / "corr_all_valid.csv").set_index("set")
    keep = [
        ("JSRT robust family, all valid seeds", "JSRT, robust family, all valid seeds"),
        ("JSRT robust family, valid non-collapsed seeds", "JSRT, robust family, non-collapsed seeds"),
        ("JSRT C0", "JSRT, C0"),
        ("JSRT C1 non-collapsed", "JSRT, C1, non-collapsed seeds"),
        ("JSRT H/E", "JSRT, H/E"),
        ("JSRT E/E family", "JSRT, E/E family"),
        ("LoDoPaB-CT robust family", "LoDoPaB-CT, robust family"),
    ]
    lines = []
    for key, label in keep:
        r = c.loc[key]
        lines.append(f"{label} & {int(r.n)} & {f(r.pearson_clean_deg_auc)} & {f(r.spearman_clean_deg_auc)}"
                     f" & {f(r.pearson_clean_p75)}" + r"\\")
    tab = r"""\begin{tabular}{@{}lcccc@{}}
\toprule
\textbf{Seeds} & \textbf{$n$} & \textbf{Pearson, AUC} & \textbf{Spearman, AUC} & \textbf{Pearson, PSNR at $\sigma=75$}\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}"""
    return panel("(b) Correlation of seed clean PSNR with robustness", tab,
                 r"""Robust family on JSRT: all valid seeds of H/E, C0, C1, A1--A3, A12, A13, C0.5 and C0\,(L1); the
non-collapsed seeds exclude C1 seed 1004. E/E family: E/E, E/E\,(L1) and E/E+aug; the seeds of the zero-bias control,
also a member, are all invalid. Robust family on LoDoPaB-CT: all valid seeds of H/E, C0, C1 and C0.5. The families
were defined before the last training block; its C2 and E/E\,(aff.) seeds are not members.""")


def factorial_table() -> None:
    """Cells and effects with the added seeds of A12 and A23 (Amendment 9; r2_round2/v77_extras.py, item 6)."""
    cells = pd.read_csv(RES / "v77_factorial_cells.csv")
    names = {"C0": "C0", "A1": "A1 (no bias tie)", "A2": "A2 (no down-scaling)", "A3": "A3 (no calibration)",
             "A12": "A12 (calibration only)", "A13": "A13 (down-scaling only)", "A23": "A23 (bias tie only)",
             "A4": "A4 (none)"}
    mark = {1: r"$\checkmark$", 0: "--"}
    # IEEE "bold = best" on the cell means: lowest AUC, highest PSNR at sigma=75 and clean PSNR (printed values,
    # ties all bold; every cell holds valid seeds only).
    best = {"mean_auc": min(float(f(x)) for x in cells.mean_auc), "mean_p75": max(float(f(x)) for x in cells.mean_p75),
            "mean_clean": max(float(f(x)) for x in cells.mean_clean)}
    bf = lambda col, x: rf"\textbf{{{f(x)}}}" if float(f(x)) == best[col] else f(x)  # noqa: E731
    lines = []
    for _, r in cells.iterrows():
        lines.append(f"{names[r.arm]} & {mark[int(r.b)]} & {mark[int(r.d)]} & {mark[int(r.i)]} & "
                     f"{int(r.valid_seeds)} & {int(r.collapsed)} & {bf('mean_auc', r.mean_auc)} & "
                     f"{bf('mean_p75', r.mean_p75)} & {bf('mean_clean', r.mean_clean)}" + r"\\")
    eff = pd.read_csv(RES / "v77_factorial_effects.csv")
    pat = eff[eff.kind == "pattern"].set_index("effect").estimate.astype(int)
    n_valid = int(cells.valid_seeds.sum())
    neither = cells[(cells.d == 0) & (cells.i == 0)]; dori = cells[(cells.d == 1) | (cells.i == 1)]
    p = float(eff[eff.kind == "fisher"].estimate.iloc[0])
    mant, ex = f"{p:.1e}".split("e")
    elines = []
    for kind, lab in (("effect_deg_auc", "AUC"), ("effect_p75", r"PSNR at $\sigma=75$")):
        parts = []
        for e in ("b", "d", "i", "bd", "di"):
            r = eff[(eff.kind == kind) & (eff.effect == e)].iloc[0]
            parts.append(f"{e}: {f(r.estimate)} {ci(r.boot_lo, r.boot_hi)}")
        elines.append(f"{lab}: " + "; ".join(parts))
    body = r"""\begin{table}[!htbp]
\caption{The $2^3$ Property Design on JSRT: Collapse and Cell Means (Post Hoc Reading)}
\label{tab:supp-r2-factorial}
\centering\footnotesize
\begin{tabular}{@{}lcccccccc@{}}
\toprule
\textbf{Arm} & \textbf{Bias tie} & \textbf{Down-scaling} & \textbf{Calibration} & \textbf{Valid seeds} & \textbf{Collapsed} & \textbf{AUC} & \textbf{PSNR, $\sigma=75$} & \textbf{Clean PSNR}\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{0.95\linewidth}\footnotesize Bold: best cell mean per column (lowest AUC, highest
PSNR); not a significance claim. C0 on seeds 1001--1003; A12 and A23 on seeds 1001--1006 (1004--1006 added in the
last block); invalid runs excluded. Collapse occurred only in the two cells lacking both
the down-scaling and the calibration (""" + f"{int(neither.collapsed.sum())} of {int(neither.valid_seeds.sum())}" + r""" valid seeds) and never in a cell
with either (""" + f"{int(dori.collapsed.sum())} of {int(dori.valid_seeds.sum())}" + r"""; descriptive Fisher exact $p=""" + f"{float(mant):.1f}" + r"""\times10^{""" + f"{int(ex)}" + r"""}$, not a test of a
prespecified hypothesis, because the rule was read after the data were seen), nor in the five C0 seeds 1004--1008.
The rule ``collapse if and only if both are absent'' fits """ + f"{pat['collapse iff neither d nor i']} of {n_valid}" + r""" valid seeds. """ + {1: "One", 2: "Two", 3: "Three"}.get(int(neither.valid_seeds.sum() - neither.collapsed.sum()), str(int(neither.valid_seeds.sum() - neither.collapsed.sum()))) + r""" added A23 seeds did not collapse, so the rule fails the check fixed before those seeds ran. Rules
based on one property fit fewer seeds: """ + f"{pat['collapse iff no i']}" + r""" (calibration), """ + f"{pat['collapse iff no d']}" + r""" (down-scaling) and """ + f"{pat['collapse iff no b']} of {n_valid}" + r""" (bias tie). Effects (with the factor minus without,
unweighted cell means, bootstrap over seeds within cells; b bias tie, d down-scaling, i calibration, bd and di
interactions; for the AUC negative means less degradation): """ + "; ".join(elines) + r""".\end{minipage}
\end{table}
"""
    write("supp_tab_r2_factorial.tex", body)


def levels_and_clipping() -> None:
    """Panels (b) and (c) of the per-level table: low-noise cost and clipping of the noisy condition."""
    pl = pd.read_csv(RES / "per_level_contrasts.csv")
    rows = []
    for task in ("JSRT", "LoDoPaB-CT"):
        for comp, name in (("r2r_he_vs_ee", r"H/E $-$ E/E"), ("r2r_c0_vs_ee", r"C0 $-$ E/E")):
            sub = pl[(pl.task == task) & (pl.comparison == comp)]
            if sub.empty:
                continue
            cells = []
            for ep in ("L1", "L2", "L3", "L4", "auc_le25"):
                r = sub[sub.endpoint == ep]
                cells.append("---" if r.empty else f"{f(r.iloc[0].estimate)} {ci(r.iloc[0].boot_lo, r.iloc[0].boot_hi)}")
            rows.append(f"{task} & {name} & " + " & ".join(cells) + r"\\")
    tab = r"""\begin{tabular}{@{}llccccc@{}}
\toprule
\textbf{Task} & \textbf{Contrast} & \textbf{$\sigma=5$} & \textbf{$\sigma=10$} & \textbf{$\sigma=15$} & \textbf{$\sigma=25$} & \textbf{AUC over $\sigma\le25$}\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}"""
    write("supp_tab_r2_levels.tex", panel(
        "(b) Low-noise cost: paired differences in PSNR lost relative to the model's own clean output (dB)", tab,
        r"""Positive values favor the first-named arm (it lost less). Bootstrap intervals over three paired seeds. In
absolute PSNR, H/E stayed above E/E at every level on JSRT (e.g., $+0.56$ [0.09, 1.18] dB at $\sigma=5$).""",
        size=r"\scriptsize"))
    clip = pd.read_csv(RES / "clipping.csv")
    clines = [f"{r.task} & {int(r.sigma)} & {f(r.clip_fraction, 3)} & {f(r.mean_shift_8bit, 1)} & {f(r.share_of_input_mse_from_mean_shift, 3)}"
              f" & {f(r.psnr_of_uniform_shift_db, 1)}" + r"\\" for _, r in clip.iterrows() if int(r.sigma) in (5, 25, 50, 75)]
    tab = r"""\begin{tabular}{@{}lccccc@{}}
\toprule
\textbf{Task} & \textbf{$\sigma$} & \textbf{Clipped fraction} & \textbf{Mean shift (gray levels)} & \textbf{Share of input MSE} & \textbf{PSNR cap of the shift (dB)}\\
\midrule
""" + "\n".join(clines) + r"""
\bottomrule
\end{tabular}"""
    write("supp_tab_r2_clip.tex", panel(
        "(c) Clipping of the noisy condition to the 8-bit range", tab,
        r"""Closed form over the test intensity histograms; it agrees with the values measured by the evaluation code
(clipped fraction within 0.008, shift within 0.7 gray levels). The last column is the PSNR of an output that differs
from the target only by the uniform mean shift. Brightening by a factor of 1.5 shifts the mean more than clipping does;
under it, E/E, H/E and C0 all scored about 17.5~dB on JSRT, and none collapsed.""", size=r"\scriptsize"))


def holm_table() -> None:
    """Panel (b) of the noise-transfer table: the 18 permutation tests with Holm-adjusted p-values."""
    h = pd.read_csv(RES / "holm_mechanism.csv")
    # The nine JSRT tests are summarized in the note (none is near significance); the table lists LoDoPaB-CT.
    js = h[h.task.str.startswith("jsrt")]
    h = h[~h.task.str.startswith("jsrt")]
    lines = [f"{'JSRT' if r.task.startswith('jsrt') else 'LoDoPaB-CT'} & {int(r.sigma)} & {r.measure.replace('_', ' ')} & "
             f"{f(r.diff_c0_minus_c1, 3)} & {f(r.perm_p, 3)} & {f(r.holm_all18, 2)} & {f(r.holm_within_task, 2)}" + r"\\"
             for _, r in h.iterrows()]
    tab = r"""\begin{tabular}{@{}llccccc@{}}
\toprule
\textbf{Task} & \textbf{$\sigma$} & \textbf{Measure} & \textbf{C0 minus C1} & \textbf{Permutation $p$} & \textbf{Holm, all 18} & \textbf{Holm, within task}\\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}"""
    write("supp_tab_r2_holm.tex", panel(
        "(b) Permutation tests of C0 against C1 with Holm correction, LoDoPaB-CT", tab,
        r"""C0 minus C1: the seed mean of C0 minus that of C1, for the measures of panel (a); unlike the contrasts elsewhere in
this supplement, a positive value means that C0 passes more of the noise, which disfavors C0. Band mid and band high:
output-to-input noise power ratio from 1/8 to 1/4 and above 1/4 cycles per pixel. Two-sided permutation tests over seeds; Holm correction over all 18 tests (both tasks) and within each task. The nine
JSRT tests (the same measures and levels) gave permutation $p\ge""" + f"{js.perm_p.min():.1f}" + r"""$ and """
        + (r"Holm-adjusted $p=1.00$" if js.holm_all18.min() >= 0.995 else rf"Holm-adjusted $p\ge{js.holm_all18.min():.2f}$")
        + r"""; with three seeds per arm on JSRT, the smallest attainable exact $p$ is
0.10.""", size=r"\scriptsize"))


def main() -> None:
    key_table()
    factorial_table()
    levels_and_clipping()
    holm_table()
    # The clean-fit scatter (R2 / "figures/clean_vs_robustness.pdf") is no longer part of the supplement.


if __name__ == "__main__":
    main()
