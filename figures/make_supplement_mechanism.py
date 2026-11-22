"""Tables of the post hoc diagnostics section of the supplement, from
analysis/r2_mechanism/results/ (m1_summary.csv, m2_seed_means.csv, m3_task_stats.csv).
Read only; writes supp_tab_mech_transfer.tex (panel (a) of the noise-transfer table; its tests with the Holm
correction are panel (b), written by make_supplement_round2.py) and supp_tab_mech.tex (nonlinearity use and task
statistics, one table). Inner layers for M2: every convolution except the input convolution (enc0.first) and the
head, as in the r2_mechanism README.
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tables"
RES = HERE.parent / "analysis" / "r2_mechanism" / "results"
TASK = {"jsrt_bone": "JSRT", "lodopab_ct_exploratory": "LoDoPaB-CT"}


def f(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$")


def rng(m, lo, hi, d=2):
    return f"{f(m, d)} [{f(lo, d)}, {f(hi, d)}]"


def main() -> None:
    summ = pd.read_csv(RES / "m1_summary.csv")
    lines = [r"{\footnotesize\itshape (a) Output change relative to the input noise: mean over seeds [range]}\par\smallskip",
             r"{\footnotesize\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llllll@{}}", r"\toprule",
             r"\textbf{Task} & $\sigma$ & \textbf{Measure} & \textbf{C0} & \textbf{C1} & \textbf{H/E; E/E}\\",
             r"\midrule"]
    names = {"gain": "gain", "band_low": "power, low band", "band_mid": "power, mid band", "band_high": "power, high band"}
    prev = None
    for task in TASK:
        for sigma in (35, 75):
            ref = summ[(summ.task == task) & (summ.sigma == sigma)].set_index("arm")
            for meas in names:
                c0, c1 = ref.loc["c0"], ref.loc["c1"]
                key = (task, sigma)
                if prev is not None and key != prev:
                    lines.append(r"\addlinespace[2pt]")
                prev = key
                lines.append(f"{TASK[task]} & {sigma} & {names[meas]} & "
                             f"{rng(c0[meas + '_mean'], c0[meas + '_min'], c0[meas + '_max'])} & "
                             f"{rng(c1[meas + '_mean'], c1[meas + '_min'], c1[meas + '_max'])} & "
                             f"{f(ref.loc['he', meas + '_mean'])}; {f(ref.loc['ee', meas + '_mean'])}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}\par}", r"\smallskip\parbox{0.95\linewidth}{\scriptsize "
              r"Gain: $\lVert f(x+n)-f(x)\rVert_2/\lVert n\rVert_2$, a ratio of norms (not of squared norms), on a fixed, "
              r"seeded subset of ten test images per "
              r"task with the same noise draws for every model. Power: radial power of $f(x+n)-f(x)$ relative to that of "
              r"$n$ in three bands (low: below 1/8, mid: 1/8 to 1/4, high: above 1/4 cycles per pixel); a value above 1 "
              r"means the network amplifies the noise in that band. C0: LoDoPaB-CT seeds 1001--1005, JSRT 1001--1003; "
              r"C1: LoDoPaB-CT valid seeds 1004 and 1006--1009, JSRT 1001--1003. H/E and E/E: mean over their three seeds, "
              r"for reference. Tests of C0 against C1 are in panel (b).}\par"]
    (OUT / "supp_tab_mech_transfer.tex").write_text("\n".join(lines) + "\n")

    m2 = pd.read_csv(RES / "m2_seed_means.csv")
    inner = m2[~m2.layer.isin(["enc0.first", "head"])]
    per_seed = inner.groupby(["task", "sigma", "seed"])[["s_p90", "d_norm"]].mean().reset_index()
    lines = [r"\begin{table}[!htbp]", r"\caption{Nonlinearity Use in C1 and Task Statistics (Post Hoc)}",
              r"\label{tab:supp-mech-m2}\label{tab:supp-mech-m3}", r"\centering",
              r"{\footnotesize\itshape (a) Use of the curvature-dependent nonlinearity in C1: mean over the inner "
              r"convolutions, mean over seeds [range]}\par\smallskip",
              r"{\footnotesize\begin{tabular}{@{}lrll@{}}", r"\toprule",
              r"\textbf{Task} & $\sigma$ & \textbf{$s$, 90th percentile} & \textbf{Departure from the flat map}\\",
              r"\midrule"]
    for task in TASK:
        for sigma in (0, 75):
            g = per_seed[(per_seed.task == task) & (per_seed.sigma == sigma)]
            lines.append(f"{TASK[task]} & {sigma} & {rng(g.s_p90.mean(), g.s_p90.min(), g.s_p90.max())} & "
                         f"{rng(g.d_norm.mean(), g.d_norm.min(), g.d_norm.max())}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}\par}", r"\smallskip\parbox{0.95\linewidth}{\scriptsize "
              r"$s=\sqrt{c}\lVert q\rVert$ is the normalized patch radius of Proposition~1; the departure is the relative "
              r"difference, after the layer normalization, between the curvature-dependent output of a convolution and its "
              r"$R\to0$ linearization. The input convolution (linear on both tasks, $s\le0.02$) and the head are "
              r"excluded.}\par", r"\medskip"]

    m3 = pd.read_csv(RES / "m3_task_stats.csv")
    med = m3.groupby("task")[["p99_8bit", "std_8bit", "sigma75_over_range", "frac_flat", "hf_rms_source_8bit",
                              "hf_rms_target_8bit"]].median()
    lines += [r"{\footnotesize\itshape (b) Task statistics of the diagnostic subset (medians over images)}\par\smallskip",
              r"{\footnotesize\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
              r"\textbf{Task} & \textbf{99th pct.} & \textbf{Std} & \textbf{$\sigma_{75}$/range} & \textbf{Near-flat $5\times5$} "
              r"& \textbf{HF RMS input; target}\\", r"\midrule"]
    for task in TASK:
        r = med.loc[task]
        lines.append(f"{TASK[task]} & {r.p99_8bit:.0f} & {r.std_8bit:.0f} & {r.sigma75_over_range:.2f} & "
                     f"{100 * r.frac_flat:.0f}\\% & {r.hf_rms_source_8bit:.1f}; {r.hf_rms_target_8bit:.1f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}\par}", r"\smallskip\parbox{0.95\linewidth}{\scriptsize "
              r"Intensities on the 8-bit scale. Range: 1st to 99th percentile. Near-flat: share of $5\times5$ neighborhoods "
              r"with local standard deviation below 2/255. HF RMS: high-pass root mean square of the condition image and of "
              r"the target; the LoDoPaB-CT inputs are low-dose reconstructions that already contain noise.}\par",
              r"\end{table}"]
    (OUT / "supp_tab_mech.tex").write_text("\n".join(lines) + "\n")
    print("wrote supp_tab_mech_transfer.tex and supp_tab_mech.tex")


if __name__ == "__main__":
    main()
