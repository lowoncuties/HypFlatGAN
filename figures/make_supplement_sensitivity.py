"""Tables and prose numbers of the supplementary section "Post Hoc Sensitivity Analyses".

Inputs (read only): the CSVs in analysis/r2_sensitivity/results/, written by
analyse_r2_sensitivity.py in that folder, and, when present, the bone-suppression metric in
analysis/r2_bone_metric/ (results/arm_summary.csv, results/contrasts.csv,
server_out/per_image.csv, server_out/thresholds.json), written by analyse_bone_metric.py. Outputs: ../supp_tab_sens_*.tex. Every table and every number quoted
in supp_s11_sensitivity.tex is generated here, so rerunning the analysis and then this script updates the
section without hand edits. The qualitative statements of the prose are checked against the data; a failed
check prints a warning and puts a red pending marker at the top of the section.
Usage: python figures/make_supplement_sensitivity.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tables"
RES = HERE.parent / "analysis" / "r2_sensitivity" / "results"

TASKS = {"JSRT": "JSRT", "LoDoPaB-CT": "LoDoPaB-CT", "DIV2K": "DIV2K"}
ARMS = {"he": "H/E", "ee": "E/E", "c0": "C0", "c1": "C1", "a1": "A1", "a2": "A2", "a3": "A3", "a4": "A4",
        "eeaug": "E/E+aug", "heaug": "H/E+aug", "zerobias": "Zero-bias control"}
AXES = [("poisson", "Poisson"), ("speckle", "Speckle"), ("brightness_brightening", "Bright.\\,$+$"),
        ("brightness_darkening", "Bright.\\,$-$"), ("contrast_increase", "Contr.\\,$+$"),
        ("contrast_decrease", "Contr.\\,$-$")]
PHOTO = [a for a, _ in AXES[2:]]
VERDICT = {"retained (equivalent)": "retained, equiv.", "inconclusive": "inconcl.", "reference": "---",
           "matched (interval within +-delta)": "matched", "not shown matched": "not matched",
           "necessary; E/E reproduction inconclusive": "necessary$^{a}$",
           "not within +-delta of E/E": "outside $\\pm\\delta$",
           "at least as robust (non-inferior within delta)": "at least as robust"}
PROSE = {"retained (equivalent)": "retained and equivalent", "matched (interval within +-delta)": "matched",
         "not shown matched": "not shown to match", "necessary; E/E reproduction inconclusive": "necessary",
         "not within +-delta of E/E": "outside the margin of E/E",
         "at least as robust (non-inferior within delta)": "at least as robust"}
FAILED: list[str] = []


def join(items: list[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return "; ".join(items[:-1]) + "; and " + items[-1]


def num(x: float, sign: bool = False) -> str:
    s = f"{x:+.2f}" if sign else f"{x:.2f}"
    return s.replace("-", "$-$")


def ci(lo: float, hi: float, br: str = "[]") -> str:
    return f"{br[0]}{num(lo)}, {num(hi)}{br[1]}"


def contrast(s: str) -> str:
    return s.replace(" - ", " $-$ ")


def check(ok: bool, what: str) -> None:
    if not ok:
        FAILED.append(what)
        print("PROSE CHECK FAILED:", what)


def table(title: str, spec: str, header: list[str], rows: list[str], note: str = "",
          size: str = "\\scriptsize") -> str:
    """One panel of a supplementary table: italic title, tabular, note (no float)."""
    out = [f"{{\\footnotesize\\itshape {title}}}\\par\\smallskip" if title else "", f"{{{size}\\setlength{{\\tabcolsep}}{{3pt}}",
           f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *header, "\\midrule", *rows, "\\bottomrule",
           "\\end{tabular}\\par}"]
    if note:
        out.append(f"\\smallskip\\parbox{{\\linewidth}}{{\\scriptsize {note}}}\\par")
    return "\n".join(out)


def wrap(labels: list[str], caption: str, panels: list[str]) -> str:
    """A floating table made of one or more panels; every label refers to the same table number."""
    return "\n".join(["\\begin{table}[!htbp]", f"\\caption{{{caption}}}", *(f"\\label{{{x}}}" for x in labels),
                      "\\centering", "\n\\medskip\n".join(panels), "\\end{table}"]) + "\n"


def bold_best(cells: list[str], values: list[float | None], best) -> list[str]:
    """Bold the best printed value(s) of one column; None marks rows that never count (invalid, reference)."""
    vals = [v for v in values if v is not None]
    if not vals:
        return cells
    b = best(vals)
    return [f"\\textbf{{{c}}}" if v is not None and v == b else c for c, v in zip(cells, values)]


def delta_table(d1: pd.DataFrame) -> tuple[str, dict]:
    cols = [c for c in d1.columns if c.startswith("boot_delta")]
    deltas = sorted((c.removeprefix("boot_delta") for c in cols), key=float, reverse=True)
    hi, lo = deltas[0], deltas[-1]
    rows, changes = [], []
    # The H/E - E/E reference row is the observation itself: take its interval from the primary
    # analysis of the 28-model comparison (seed_robust_inference.csv, Table I), not a second stream.
    prim = pd.read_csv(HERE.parent / "analysis" / "seed_robust_inference.csv")
    prim = prim[(prim.task == "JSRT") & (prim.endpoint == "normalized_degradation_auc")].iloc[0]
    for _, r in d1.iterrows():
        if r.contrast == "H/E - E/E":
            r = r.copy()
            r["boot_lo"], r["boot_hi"], r["re_lo"], r["re_hi"] = prim.boot_lo, prim.boot_hi, prim.re_lo, prim.re_hi
        v = [VERDICT.get(r[f"{k}_delta{d}"], r[f"{k}_delta{d}"]) for d in (hi, lo) for k in ("boot", "re")]
        rows.append(f"{contrast(r.contrast)} & {num(r.estimate, True)} & {ci(r.boot_lo, r.boot_hi)} & "
                    f"{ci(r.re_lo, r.re_hi, '()')} & " + " & ".join(v) + "\\\\")
        for k, name in (("boot", "bootstrap"), ("re", "random-effects")):
            a, b = r[f"{k}_delta{hi}"], r[f"{k}_delta{lo}"]
            if a != b:
                changes.append(f"{contrast(r.contrast)} under the {name} interval, from "
                               f"{PROSE.get(a, a)} to {PROSE.get(b, b)}")
    header = ["& & & & \\multicolumn{2}{c}{$\\delta=" + hi + "$~dB} & \\multicolumn{2}{c}{$\\delta=" + lo + "$~dB}\\\\",
              "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
              "\\textbf{Contrast} & \\textbf{Est.} & \\textbf{Bootstrap} & \\textbf{RE} & \\textbf{Boot.} & \\textbf{RE}"
              " & \\textbf{Boot.} & \\textbf{RE}\\\\"]
    tex = table(f"(a) JSRT readings at the prespecified margin ($\\delta={hi}$~dB) and at $\\delta={lo}$~dB, "
                "under the bootstrap and the random-effects intervals",
                "@{}lrllllll@{}", header, rows,
                f"Degradation AUC in dB; positive values mean that the first-named arm degraded less. $\\delta={lo}$~dB "
                "is half the lower bootstrap bound of H/E $-$ E/E. The protocol reads each rule with the bootstrap "
                "interval; the random-effects columns apply the same rule to that interval. Equiv.: retained, and "
                "the interval lies within $\\pm\\delta$. Outside $\\pm\\delta$: the A4 $-$ E/E interval does not lie "
                "within $\\pm\\delta$ (descriptive; the rule for A4 in Table~\\ref{tab:supp-blocks} uses its contrast "
                "with C0 and the collapse count). ``---'': reference contrast without a rule. $^{a}$Reproduction of "
                "E/E inconclusive.")
    che = d1.set_index("contrast").loc["C0 - H/E"]
    m = {"sensDeltaHigh": hi, "sensDeltaLow": lo,
         "sensDeltaClause": ("The readings that change at the stricter margin are " + join(changes)
                             if changes else "No reading changes at the stricter margin"),
         "sensCHeRElo": num(che.re_lo)}
    check(che[f"boot_delta{lo}"].startswith("retained") and che[f"re_delta{lo}"].startswith("retained"),
          f"C0 - H/E is no longer retained under both intervals at delta={lo}")
    return tex, m


RR = HERE.parent / "analysis" / "r2_round2" / "results"
# Later contrasts of the all-comparisons table under the alternative measures (post hoc), with display labels.
# v77_key_measures.csv: the key contrasts of the later blocks; supp_alt_measures.csv: the remaining rows.
# Each entry: source comparison -> (task, display label, insert after this label or None for the end of the task).
LATER = {
    "JSRT E/E+aug vs E/E": ("JSRT", "E/E+aug - E/E", "E/E+aug - H/E"),
    "JSRT C1+aug vs H/E": ("JSRT", "C1+aug - H/E", "H/E+aug - E/E+aug"),
    "JSRT C1+aug vs E/E": ("JSRT", "C1+aug - E/E", "C1+aug - H/E"),
    "JSRT C0 vs C1 (8 seeds)": ("JSRT", "C0 - C1, eight seeds", None),
    "JSRT C0 vs H/E (all C0 seeds)": ("JSRT", "C0 - H/E, all C0 seeds", None),
    "JSRT C0 (L1) vs E/E (L1)": ("JSRT", "C0\\,(L1) - E/E\\,(L1)", None),
    "JSRT C0 (L1) vs C0": ("JSRT", "C0\\,(L1) - C0", None),
    "JSRT E/E (L1) vs E/E": ("JSRT", "E/E\\,(L1) - E/E", None),
    "JSRT A12 vs C0 (all valid)": ("JSRT", "A12 - C0, all valid seeds", None),
    "JSRT A13 vs C0": ("JSRT", "A13 - C0", None),
    "JSRT A23 vs C0 (all valid)": ("JSRT", "A23 - C0, all valid seeds", None),
    "JSRT C0.5 vs C0": ("JSRT", "C0.5 - C0", None),
    "JSRT C0.5 vs C1": ("JSRT", "C0.5 - C1", None),
    "JSRT C2 vs C0": ("JSRT", "C2 - C0", None),
    "JSRT C2 vs C1": ("JSRT", "C2 - C1", None),
    "JSRT E/E-affine vs E/E": ("JSRT", "E/E\\,(aff.) - E/E", None),
    "JSRT E/E-affine vs C0": ("JSRT", "E/E\\,(aff.) - C0", None),
    "CT C0 vs C1": ("LoDoPaB-CT", "C0 - C1", None),
    "CT C0.5 vs C0": ("LoDoPaB-CT", "C0.5 - C0", None),
    "CT C0.5 vs C1": ("LoDoPaB-CT", "C0.5 - C1", None),
    "CT C2 vs C0": ("LoDoPaB-CT", "C2 - C0", None),
    "CT C2 vs C1": ("LoDoPaB-CT", "C2 - C1", None),
}
EP = {"abs_mean": "abs_mean_sigma_gt0", "deg_auc_phys": "deg_auc_sigma_over_75", "deg_auc": "deg_auc", "clean": "clean"}


def all_measures(d2: pd.DataFrame) -> pd.DataFrame:
    """The earlier contrasts plus the later ones, in the order of the table; column seeds_lbl for display."""
    d2 = d2.assign(seeds_lbl=d2.seeds.astype(int).astype(str))
    extra = pd.concat([pd.read_csv(RR / "v77_key_measures.csv"), pd.read_csv(RR / "supp_alt_measures.csv")])
    extra = extra[extra.comparison.isin(LATER)].reset_index(drop=True)
    unp = extra.design.str.startswith("unpaired")
    extra["seeds_lbl"] = [f"{int(a)}\\,/\\,{int(b)}" if u else f"{int(s)}"
                          for u, a, b, s in zip(unp, extra.seeds_a.fillna(0), extra.seeds_b.fillna(0), extra.seeds.fillna(0))]
    # The mean-PSNR intervals of four of these contrasts are already reported in the clean-fit table (and in the
    # main text) from key_contrasts.csv; use those, so that one contrast never shows two bootstrap intervals.
    key = pd.read_csv(RR / "key_contrasts.csv").query("endpoint == 'abs_mean'").set_index("comparison")
    same = {"JSRT C0 vs C1 (8 seeds)": "a7b_c0_vs_c1", "CT C0 vs C1": "c0_vs_c1_unpaired_a7",
            "JSRT A13 vs C0": "7d a13 - c0 [1001, 1002, 1003]",
            "JSRT C0 (L1) vs E/E (L1)": "7c c0_l1 - ee_l1 [1001, 1002, 1003]"}
    for comp, kc in same.items():
        i = extra.index[(extra.comparison == comp) & (extra.endpoint == "abs_mean")]
        if len(i) != 1 or abs(extra.loc[i[0], "estimate"] - key.loc[kc, "estimate"]) > 0.005:
            raise ValueError(f"mean PSNR of {comp} does not match key_contrasts.csv")
        for c in ("estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"):
            extra.loc[i[0], c] = key.loc[kc, c]
    extra["task"] = extra.comparison.map(lambda c: LATER[c][0])
    extra["contrast"] = extra.comparison.map(lambda c: LATER[c][1])
    extra["endpoint"] = extra.endpoint.map(EP)
    cols = ["task", "contrast", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi", "seeds_lbl"]
    order = list(dict.fromkeys(zip(d2.task, d2.contrast)))
    for comp, (task, lab, after) in LATER.items():
        if (task, lab) in order:
            raise ValueError(f"duplicate contrast {task} {lab}")
        if after is not None:
            order.insert(order.index((task, after)) + 1, (task, lab))
        else:
            last = max(i for i, (t, _) in enumerate(order) if t == task)
            order.insert(last + 1, (task, lab))
    out = pd.concat([d2[cols], extra[cols]], ignore_index=True)
    out["_k"] = [order.index((t, c)) for t, c in zip(out.task, out.contrast)]
    return out.sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)


def measures_table(d2: pd.DataFrame) -> tuple[str, dict]:
    rows, last = [], None
    ref = {}
    for (task, comp), g in d2.groupby(["task", "contrast"], sort=False):
        e = g.set_index("endpoint")
        a, s = e.loc["abs_mean_sigma_gt0"], e.loc["deg_auc_sigma_over_75"]
        if last is not None and task != last:
            rows.append("\\addlinespace[3pt]")
        last = task
        rows.append(f"{TASKS[task]} & {contrast(comp)} & {num(s.estimate, True)} & {ci(s.boot_lo, s.boot_hi)} & "
                    f"{ci(s.re_lo, s.re_hi, '()')} & {num(a.estimate, True)} & {ci(a.boot_lo, a.boot_hi)} & "
                    f"{ci(a.re_lo, a.re_hi, '()')} & {a.seeds_lbl}\\\\")
        if comp == "H/E - E/E":
            ref[task] = (abs(s.estimate) / 2, abs(a.estimate) / 2)
    header = ["& & \\multicolumn{3}{c}{\\textbf{AUC, levels at $\\sigma/75$}} & \\multicolumn{3}{c}{\\textbf{Mean PSNR over $\\sigma>0$}} &\\\\",
              "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
              "\\textbf{Task} & \\textbf{Comparison} & \\textbf{Est.} & \\textbf{Bootstrap} & \\textbf{RE} & \\textbf{Est.} & "
              "\\textbf{Bootstrap} & \\textbf{RE} & \\textbf{Seeds}\\\\"]
    refs = "; ".join(f"{TASKS[t]} {num(x)} and {num(y)}~dB" for t, (x, y) in ref.items())
    tex = table("(b) The contrasts of Table~\\ref{tab:supp-comparisons} under two alternative robustness measures (dB)",
                "@{}llrllrllc@{}", header, rows,
                "Positive values favor the first-named arm: less degradation, or a higher mean PSNR under noise. "
                "The AUC with levels at $\\sigma/75$ places each noise level at its physical value instead of "
                f"$j/L$. For reference, half the H/E $-$ E/E difference on the two measures is {refs}. "
                "Seeds: paired seeds, or the seeds of each arm (X\\,/\\,Y) for the unpaired contrasts. All contrasts "
                "of Table~\\ref{tab:supp-comparisons} are included except the failed zero-bias control, the two-seed "
                "A12 and A23 rows of the first block (replaced by the rows on all valid seeds), the one-seed "
                "LoDoPaB-CT C0 $-$ C1 contrast and fastMRI, whose Rician levels are already placed at $\\sigma/50$.")

    def get(task, comp, ep):
        return d2[(d2.task == task) & (d2.contrast == comp) & (d2.endpoint == ep)].iloc[0]

    def psnr_phrase(r, other):
        word = "higher" if r.estimate >= 0 else "lower"
        return f"{num(abs(r.estimate))}~dB {word} than {other} ({num(r.boot_lo)} to {num(r.boot_hi)})"

    def auc_phrase(r, other):
        word = "less" if r.estimate >= 0 else "more"
        return f"degraded {num(abs(r.estimate))}~dB {word} than {other} ({num(r.boot_lo)} to {num(r.boot_hi)})"

    ct = get("LoDoPaB-CT", "C0 - H/E", "abs_mean_sigma_gt0")
    excl = lambda lo, hi: lo > 0 or hi < 0  # noqa: E731
    ct_note = ("the bootstrap interval excludes zero and the random-effects interval does not"
               if excl(ct.boot_lo, ct.boot_hi) and not excl(ct.re_lo, ct.re_hi) else
               "both intervals exclude zero" if excl(ct.boot_lo, ct.boot_hi) else "the bootstrap interval includes zero")
    agree, n, odd = 0, 0, []
    for (task, comp), g in d2.groupby(["task", "contrast"], sort=False):
        e = g.set_index("endpoint")
        signs = {ep: e.loc[ep].estimate > 0 for ep in ("deg_auc", "abs_mean_sigma_gt0", "deg_auc_sigma_over_75")}
        n += 1
        if len(set(signs.values())) == 1:
            agree += 1
        else:
            odd.append(f"{contrast(comp)} on {TASKS[task]}")
    m = {"sensAbsJsrtCHe": psnr_phrase(get("JSRT", "C0 - H/E", "abs_mean_sigma_gt0"), "H/E"),
         "sensAbsJsrtCEe": psnr_phrase(get("JSRT", "C0 - E/E", "abs_mean_sigma_gt0"), "E/E"),
         "sensAbsCtCHe": psnr_phrase(ct, "H/E"), "sensAbsCtNote": ct_note,
         "sensSigJsrtCHe": auc_phrase(get("JSRT", "C0 - H/E", "deg_auc_sigma_over_75"), "H/E"),
         "sensSigCtCHe": auc_phrase(get("LoDoPaB-CT", "C0 - H/E", "deg_auc_sigma_over_75"), "H/E"),
         "sensSignAgree": f"{agree} of {n}", "sensSignOdd": join(odd) if odd else "none"}
    return tex, m


def collapse_tables(t4: pd.DataFrame, th: pd.DataFrame) -> tuple[str, dict]:
    vs = " vs.\\ "
    rows = [f"{r.test.replace(' vs ', vs)} & {r.counts} & {r.fisher_p:.2f} & {r.cp_first} & {r.cp_second}\\\\"
            for _, r in t4.iterrows()]
    # Post hoc pooling of the two medical tasks (the analysis plan did not pool tasks), so that the
    # main-text pooled p-value is verifiable from its inputs.
    from scipy.stats import beta as _beta, fisher_exact as _fisher

    def _cp(k: int, n: int) -> str:
        lo = 0.0 if k == 0 else _beta.ppf(0.025, k, n - k + 1)
        hi = 1.0 if k == n else _beta.ppf(0.975, k + 1, n - k)
        return f"[{lo:.3f}, {hi:.3f}]"

    sel = t4[t4.test.isin(["JSRT H/E vs E/E", "LoDoPaB-CT H/E vs E/E"])]
    if len(sel) == 2:
        first = [tuple(int(x) for x in c.split(" vs ")[0].split("/")) for c in sel.counts]
        second = [tuple(int(x) for x in c.split(" vs ")[1].split("/")) for c in sel.counts]
        k1, n1 = sum(k for k, _ in first), sum(n for _, n in first)
        k2, n2 = sum(k for k, _ in second), sum(n for _, n in second)
        p_pool = _fisher([[k1, n1 - k1], [k2, n2 - k2]])[1]
        rows.append(f"JSRT and LoDoPaB-CT, H/E{vs}E/E (pooled)$^{{*}}$ & {k1}/{n1} vs {k2}/{n2} & {p_pool:.3f} & "
                    f"{_cp(k1, n1)} & {_cp(k2, n2)}\\\\")
    tex = table("",
                "@{}llrll@{}", ["\\textbf{Test} & \\textbf{Collapsed} & \\textbf{$p$} & \\textbf{95\\% bounds, first} & "
                               "\\textbf{95\\% bounds, second}\\\\"], rows,
                "Collapse at the prespecified threshold (below-input rate $>0.5$ at $\\sigma=75$). Bounds are exact "
                "Clopper--Pearson intervals of the collapse rate. $^{*}$Sums JSRT and LoDoPaB-CT; the analysis plan "
                "did not pool tasks, so this test is post hoc.")
    kn = lambda s: s.split(" [")[0]  # noqa: E731
    rows2, last, thr_changes, s50_changes = [], None, [], []
    for (task, arm), g in th.groupby(["task", "arm"], sort=False):
        g = g.set_index("sigma")
        a, b = g.loc[75], g.loc[50]
        if last is not None and task != last:
            rows2.append("\\addlinespace[3pt]")
        last = task
        rows2.append(f"{TASKS[task]} & {ARMS[arm]} & " + " & ".join(kn(a[f"collapsed_gt{t}"]) for t in ("0.25", "0.5", "0.75"))
                     + " & " + " & ".join(kn(b[f"collapsed_gt{t}"]) for t in ("0.25", "0.5", "0.75"))
                     + f" & {a['collapsed_gt0.5'].split(' ', 1)[1]}\\\\")
        c75 = {t: kn(a[f"collapsed_gt{t}"]) for t in ("0.25", "0.5", "0.75")}
        if len(set(c75.values())) > 1:
            thr_changes.append(f"{ARMS[arm]} on {TASKS[task]} (" + ", ".join(f"{v} at {t}" for t, v in c75.items()) + ")")
        if kn(b["collapsed_gt0.5"]) != c75["0.5"]:
            s50_changes.append(f"{ARMS[arm]} on {TASKS[task]} ({kn(b['collapsed_gt0.5'])} at $\\sigma=50$ against {c75['0.5']} at $\\sigma=75$)")
    header = ["& & \\multicolumn{3}{c}{$\\sigma=75$} & \\multicolumn{3}{c}{$\\sigma=50$} &\\\\",
              "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
              "\\textbf{Task} & \\textbf{Arm} & $>0.25$ & $>0.5$ & $>0.75$ & $>0.25$ & $>0.5$ & $>0.75$ & "
              "\\textbf{95\\% bounds}$^{a}$\\\\"]
    tex = wrap(["tab:supp-sens-fisher"], "Two-Sided Fisher Exact Tests of the Collapse Counts (Post Hoc)", [tex])
    f = t4.set_index("test")
    cp3 = re.findall(r"[\d.]+", f.loc["JSRT H/E vs E/E"].cp_second)
    m = {"sensFisherJsrt": f"{f.loc['JSRT H/E vs E/E'].fisher_p:.2f}",
         "sensFisherCt": f"{f.loc['LoDoPaB-CT H/E vs E/E'].fisher_p:.2f}",
         "sensFisherAfour": f"{f.loc['JSRT C0 vs A4'].fisher_p:.2f}",
         "sensCPthreeLo": f"{float(cp3[0]):.2f}",
         "sensThrClause": "At $\\sigma=75$, the counts are the same at all three thresholds"
                          + (" except for " + join(thr_changes) if thr_changes else ""),
         "sensFiftyClause": "At $\\sigma=50$, the prespecified threshold gives the same counts as at $\\sigma=75$"
                            + (" except for " + join(s50_changes) if s50_changes else "")}
    return tex, m


def secondary_tables(auc: pd.DataFrame, bel: pd.DataFrame, con: pd.DataFrame) -> tuple[str, dict]:
    strongest = bel.groupby(["task", "axis"])["level"].transform("max") == bel["level"]
    bel = bel[strongest]
    below = bel.assign(c=bel.below_input_rate > 0.5).groupby(["task", "arm", "axis"]).c.agg(["sum", "count"])
    rows, flags, entries = [], {}, []
    for (task, arm), g in auc.groupby(["task", "arm"], sort=False):
        g = g.set_index("axis")
        note = str(g.validity_note.dropna().iloc[0]) if g.validity_note.notna().any() else ""
        mark = ""
        if note:
            mark = "$^{\\dagger}$" if "identity" in note else "$^{*}$"
            flags[mark] = note
        cells = [num(g.loc[a].mean_auc) for a in ["gaussian"] + [x for x, _ in AXES]]
        # an arm whose seeds all fail the validity criterion ($^{\\dagger}$) never counts as best
        vals = [None if mark == "$^{\\dagger}$" else float(c.replace("$-$", "-")) for c in cells]
        bl = [f"{int(below.loc[(task, arm, a), 'sum'])}/{int(below.loc[(task, arm, a), 'count'])}"
              for a in ("poisson", "speckle")]
        entries.append((task, f"{TASKS[task]} & {ARMS[arm]}{mark}", cells, vals, bl))
    for i, task in enumerate(dict.fromkeys(e[0] for e in entries)):
        grp = [e for e in entries if e[0] == task]
        cols = [bold_best([e[2][j] for e in grp], [e[3][j] for e in grp], min) for j in range(len(grp[0][2]))]
        if i:
            rows.append("\\addlinespace[3pt]")
        for k, e in enumerate(grp):
            rows.append(e[1] + " & " + " & ".join(c[k] for c in cols) + " & " + " & ".join(e[4]) + "\\\\")
    header = ["& & \\multicolumn{7}{c}{\\textbf{Degradation AUC (dB)}} & \\multicolumn{2}{c}{\\textbf{Below input}}\\\\",
              "\\cmidrule(lr){3-9}\\cmidrule(lr){10-11}",
              "\\textbf{Task} & \\textbf{Arm} & Gauss. & " + " & ".join(n for _, n in AXES) + " & Poisson & Speckle\\\\"]
    tex = table("",
                "@{}ll" + "r" * 7 + "cc@{}", header, rows,
                "Bold: best (lowest) mean per task and column among all arms listed, with and without noise "
                "augmentation, excluding arms whose seeds are all invalid; not a significance claim. "
                "Mean degradation AUC over seeds (lower: degraded less): JSRT follow-up arms on seeds 1001--1003, "
                "LoDoPaB-CT C0 and C1 on all valid seeds, original arms on their three seeds. Bright.\\,$\\pm$ and Contr.\\,$\\pm$: "
                "brightening/darkening and contrast increase/decrease. Below input: seeds whose below-input rate "
                "exceeds 0.5 at the strongest level. Under brightness and contrast shifts most arms fall below the "
                "shifted input, so these axes compare arms with each other, not with the input. $^{*}$Invalid seed "
                "excluded (Section~\\ref{supp:validity}). $^{\\dagger}$All seeds below the identity map; reported with "
                "a validity flag.")
    tex = wrap(["tab:supp-sens-secondary-arms"], "Degradation Under the Secondary Corruptions, per Arm (Post Hoc)", [tex])

    def c(task, comp, axis):
        return con[(con.task == task) & (con.contrast == comp) & (con.axis == axis)].iloc[0]

    def bk(task, arm, axis):
        return int(below.loc[(task, arm, axis), "sum"]), int(below.loc[(task, arm, axis), "count"])

    def less(r):
        return f"{num(abs(r.estimate))}~dB {'less' if r.estimate >= 0 else 'more'}"

    m = {}
    ee_j, ee_c = bk("JSRT", "ee", "poisson"), bk("LoDoPaB-CT", "ee", "poisson")
    m["sensPoisEE"] = f"{ee_j[0]} of {ee_j[1]} E/E seeds on JSRT and {ee_c[0]} of {ee_c[1]} on LoDoPaB-CT"
    param = [("JSRT", a) for a in ("he", "c0", "c1", "a1", "a2", "a3")] + [("LoDoPaB-CT", a) for a in ("he", "c1")]
    k_param = sum(bk(t, a, "poisson")[0] for t, a in param)
    check(k_param == 0, "a seed of H/E, C0, C1 or A1-A3 (JSRT) or H/E, C1 (LoDoPaB-CT) is below the input under Poisson")
    check(ee_j[0] > ee_j[1] / 2 and ee_c[0] > ee_c[1] / 2, "E/E is no longer below the input in most seeds under Poisson")
    a4, c0c = bk("JSRT", "a4", "poisson"), bk("LoDoPaB-CT", "c0", "poisson")
    m["sensPoisAfour"] = f"{a4[0]} of {a4[1]}"
    m["sensPoisCzeroCt"] = f"{c0c[0]} of {c0c[1]}"
    m["sensPoisHeEe"] = (f"{less(c('JSRT', 'H/E - E/E', 'poisson'))} than E/E on JSRT and "
                         f"{less(c('LoDoPaB-CT', 'H/E - E/E', 'poisson'))} on LoDoPaB-CT")
    check(c("JSRT", "H/E - E/E", "poisson").estimate > 0 and c("LoDoPaB-CT", "H/E - E/E", "poisson").estimate > 0,
          "H/E no longer degrades less than E/E under Poisson on both tasks")
    cj, cc = c("JSRT", "C0 - H/E", "poisson"), c("LoDoPaB-CT", "C0 - H/E", "poisson")
    m["sensPoisCHe"] = (f"{less(cj)} than H/E on JSRT ({num(cj.boot_lo)} to {num(cj.boot_hi)}) and "
                        f"{less(cc)} on LoDoPaB-CT ({num(cc.boot_lo)} to {num(cc.boot_hi)})")
    sp = [abs(c(t, k, "speckle").estimate) for t in ("JSRT", "LoDoPaB-CT") for k in ("H/E - E/E", "C0 - E/E", "C0 - H/E")]
    m["sensSpeckleMax"] = num(max(sp))
    pj = [c("JSRT", k, a) for k in ("H/E - E/E", "C0 - E/E") for a in PHOTO]
    check(all(r.estimate < 0 for r in pj), "H/E or C0 no longer degrades more than E/E on every JSRT brightness/contrast shift")
    m["sensPhotoJsrt"] = f"{num(min(abs(r.estimate) for r in pj))} to {num(max(abs(r.estimate) for r in pj))}"
    m["sensPhotoJsrtBoot"] = f"{sum(r.boot_hi < 0 for r in pj)} of {len(pj)}"
    m["sensPhotoJsrtRE"] = f"{sum(r.re_hi < 0 for r in pj)} of {len(pj)}"
    pc = [c("LoDoPaB-CT", k, a) for k in ("H/E - E/E", "C0 - E/E") for a in PHOTO]
    m["sensPhotoCtMax"] = num(max([abs(r.estimate) for r in pc if r.estimate < 0] or [0.0]))
    au = [c("JSRT", "E/E+aug - H/E", a) for a, _ in AXES]
    check(all(r.estimate >= 0 for r in au), "E/E+aug no longer degrades no more than H/E on every JSRT corruption")
    check(all(min(r.boot_lo, r.re_lo) > -float(DELTA_HIGH) for r in au),
          "an E/E+aug - H/E interval on a secondary corruption extends below -delta")
    m["sensAugRange"] = f"{num(min(r.estimate for r in au))} to {num(max(r.estimate for r in au))}"
    dv = [c("DIV2K", k, a) for k in ("H/E - E/E", "C0 - E/E") for a, _ in AXES]
    check(all(r.estimate < 0 for r in dv), "on DIV2K, H/E or C0 no longer degrades more than E/E on every corruption")
    m["sensDivRange"] = f"{num(min(abs(r.estimate) for r in dv))} to {num(max(abs(r.estimate) for r in dv))}"
    return tex, m


BONE = HERE.parent / "analysis" / "r2_bone_metric"
BONE_ARMS = ["E/E", "H/E", "C0", "C1", "A1", "A2", "A3", "A4", "E/E+aug", "H/E+aug", "zero-bias"]
BONE_CONTRASTS = ["H/E - E/E", "C0 - E/E", "C0 - H/E", "E/E+aug - H/E"]


def bone_tables() -> tuple[str, dict] | None:
    """Bone-residual ratio (r2_bone_metric): primary threshold = 80th training percentile."""
    if not (BONE / "results/arm_summary.csv").exists():
        return None
    import json
    summ = pd.read_csv(BONE / "results/arm_summary.csv")
    con = pd.read_csv(BONE / "results/contrasts.csv")
    per = pd.read_csv(BONE / "server_out/per_image.csv")
    thr = json.loads((BONE / "server_out/thresholds.json").read_text())
    s80 = summ[summ.threshold == 80]
    at = lambda arm, sig: s80[(s80.arm == arm) & (s80.sigma == sig)].iloc[0]  # noqa: E731
    rows = [f"Identity map (the input) & {num(at('identity', 0).ratio)} & {num(at('noisy input', 75).ratio)} & ---\\\\",
            "\\addlinespace[2pt]"]
    invalid, entries = set(), []
    for arm in BONE_ARMS:
        a, b = at(arm, 0), at(arm, 75)
        mark = ""
        if str(a.flag) == "validity flag":
            mark = "$^{\\dagger}$"
        elif "(invalid)" in str(a.ratio_per_seed):
            mark = "$^{*}$"
            invalid |= {(arm, int(x.split(":")[0])) for x in str(a.ratio_per_seed).split() if "(invalid)" in x}
        name = "Zero-bias control" if arm == "zero-bias" else arm
        cells = [num(a.ratio), num(b.ratio)]
        vals = [None if mark == "$^{\\dagger}$" else float(c) for c in cells]  # flagged arm never counts
        entries.append((f"{name}{mark}", cells, vals, int(a.seeds_used)))
    cols = [bold_best([e[1][j] for e in entries], [e[2][j] for e in entries], min) for j in range(2)]
    rows += [f"{e[0]} & {cols[0][k]} & {cols[1][k]} & {e[3]}\\\\" for k, e in enumerate(entries)]
    tex = table("(a) Bone-residual ratio inside the bone region",
                "@{}lccc@{}", ["\\textbf{Arm} & \\textbf{Clean} & \\textbf{$\\sigma=75$} & \\textbf{Seeds}\\\\"], rows,
                "Bold: best (lowest) mean per column, excluding the identity map and the flagged arm; not a "
                "significance claim. Summed absolute error inside the bone region divided by the summed absolute bone signal there, "
                "averaged over the 50 test images and the seeds: 1 for the identity map, 0 for perfect suppression. "
                "Region: bone map above its 80th training percentile. $^{*}$Invalid seed excluded "
                "(Section~\\ref{supp:validity}). $^{\\dagger}$Fails the validity criterion; reported with a flag.",
                size="\\footnotesize")
    c80 = con[con.threshold == 80]
    cr = []
    for comp in BONE_CONTRASTS:
        cells = []
        for sig in (0, 75):
            r = c80[(c80.contrast == comp) & (c80.sigma == sig)].iloc[0]
            cells.append(f"{num(r.estimate, True)} & {ci(r.boot_lo, r.boot_hi)} & {ci(r.re_lo, r.re_hi, '()')}")
        cr.append(f"{contrast(comp)} & " + " & ".join(cells) + "\\\\")
    header = ["& \\multicolumn{3}{c}{\\textbf{Clean}} & \\multicolumn{3}{c}{\\textbf{$\\sigma=75$}}\\\\",
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
              "\\textbf{Contrast} & \\textbf{Est.} & \\textbf{Bootstrap} & \\textbf{RE} & \\textbf{Est.} & "
              "\\textbf{Bootstrap} & \\textbf{RE}\\\\"]
    tex = wrap(["tab:supp-sens-bone", "tab:supp-sens-bone-contrasts"],
               "Bone-Residual Ratio Inside the Bone Region, JSRT (Post Hoc)",
               [tex, table("(b) Differences in the bone-residual ratio",
                           "@{}lrllrll@{}", header, cr,
                           "Negative values mean that the first-named arm leaves less bone signal and noise in the bone "
                           "region. Paired crossed bootstrap [brackets] and crossed random-effects interval (parentheses).",
                           size="\\footnotesize")])

    # numbers for the prose, and the checks behind its statements
    p80 = per[per.threshold == 80]
    first = p80[(p80.arm == p80.arm.iloc[0]) & (p80.seed == p80.seed.iloc[0]) & (p80.sigma == 0)]
    rf = first.set_index("source_unit_id").region_frac
    whole = rf[rf > 0.999].index.tolist()

    def arm_means(d):
        keep = [(a, sd) not in invalid for a, sd in zip(d.arm, d.seed)]
        return d[keep].groupby(["arm", "seed"]).ratio.mean().groupby("arm").mean()

    ex = {}
    for sig in (0, 75):
        d = p80[p80.sigma == sig]
        full = arm_means(d)
        ref = s80[s80.sigma == sig].set_index("arm").ratio.reindex(full.index)
        assert (full - ref).abs().max() < 1e-3, "per-image aggregation does not reproduce arm_summary.csv"
        ex[sig] = (full - arm_means(d[~d.source_unit_id.isin(whole)])).abs().max()
    m = {"boneTauSeventy": str(thr["p70_code"]), "boneTauEighty": str(thr["p80_code"]),
         "boneTauNinety": str(thr["p90_code"]),
         "boneRegionMean": f"{100 * rf.mean():.0f}\\%",
         "boneRegionRange": f"{100 * rf.drop(whole).min():.0f}\\% to {100 * rf.drop(whole).max():.0f}\\%",
         "boneWholeImages": ", ".join(whole) if whole else "none",
         "boneExclZero": num(ex[0]), "boneExclSev": num(ex[75]),
         "boneNoisy": num(at("noisy input", 75).ratio), "boneSevEE": num(at("E/E", 75).ratio),
         "boneSevHeAug": num(at("H/E+aug", 75).ratio)}
    for arm, key in (("E/E", "EE"), ("H/E", "HE"), ("C0", "Czero"), ("C1", "Cone")):
        m[f"boneClean{key}"] = num(at(arm, 0).ratio)
    robust = [at(a, 75).ratio for a in ("H/E", "C0", "C1")]
    m["boneSevRange"] = f"{num(min(robust))} to {num(max(robust))}"
    check(all(at(a, 0).ratio < at("E/E", 0).ratio for a in ("H/E", "C0", "C1")),
          "H/E, C0 or C1 no longer leaves less bone than E/E on clean images")
    check(all(r < at("noisy input", 75).ratio and r < at("E/E", 75).ratio for r in robust),
          "H/E, C0 or C1 is no longer below both the noisy input and E/E at sigma=75")
    check(min(robust) > 1, "a robust arm's sigma=75 ratio is below 1 (the text says it exceeds the bone signal)")
    others = [at(a, 75).ratio for a in BONE_ARMS if a != "H/E+aug"]
    check(at("H/E+aug", 75).ratio < 1 and all(r >= 1 for r in others),
          "H/E+aug is no longer the only arm below 1 at sigma=75")
    cl = [c80[(c80.contrast == k) & (c80.sigma == 0)].iloc[0] for k in ("H/E - E/E", "C0 - E/E")]
    boot_ex = all(r.boot_hi < 0 for r in cl)
    re_ex = [r.re_hi < 0 or r.re_lo > 0 for r in cl]
    m["boneCleanNote"] = ("the bootstrap intervals of the difference exclude zero" if boot_ex else
                          "the bootstrap intervals of the difference do not both exclude zero")
    m["boneCleanNote"] += (" and the random-effects intervals do not" if not any(re_ex) else
                           " and so does the random-effects interval of " + " and ".join(
                               k for k, e in zip(("H/E", "C0"), re_ex) if e))
    odd = []
    for comp in BONE_CONTRASTS:
        for sig in (0, 75):
            e = con[(con.contrast == comp) & (con.sigma == sig)].estimate
            if (e > 0).any() and (e < 0).any():
                where = "$\\sigma=75$" if sig else "clean input"
                odd.append(f"{contrast(comp)} at {where} (estimates "
                           f"{num(e.min())} to {num(e.max())})")
    m["boneSignNote"] = ("" if not odd else ", except " + join(odd))
    return tex, m


DELTA_HIGH = "1.9"


def main() -> None:
    global DELTA_HIGH
    d1 = pd.read_csv(RES / "item1_delta_sensitivity.csv")
    t1, m = delta_table(d1)
    DELTA_HIGH = m["sensDeltaHigh"]
    t2, m2 = measures_table(all_measures(pd.read_csv(RES / "item2_3_measures.csv")))
    t3, m3 = collapse_tables(pd.read_csv(RES / "item4_collapse_tests.csv"), pd.read_csv(RES / "item4_collapse_thresholds.csv"))
    t4, m4 = secondary_tables(pd.read_csv(RES / "item5_secondary_arm_auc.csv"),
                              pd.read_csv(RES / "item5_secondary_below_input.csv"),
                              pd.read_csv(RES / "item5_secondary_contrasts.csv"))
    for d in (m2, m3, m4):
        m.update(d)
    bone = bone_tables()
    if bone is not None:
        (OUT / "supp_tab_sens_bone.tex").write_text(bone[0])
        m.update(bone[1])
    else:
        (OUT / "supp_tab_sens_bone.tex").unlink(missing_ok=True)
    m["sensChecks"] = ("" if not FAILED else
                       "\\pending{Regenerated data no longer support: " + "; ".join(FAILED) + ". Revise the text.}")
    (OUT / "supp_tab_sens_delta.tex").write_text(wrap(["tab:supp-sens-delta", "tab:supp-sens-measures"],
                                                      "Sensitivity to the Margin and to the Robustness Measure (Post Hoc)",
                                                      [t1, t2]))
    (OUT / "supp_tab_sens_collapse.tex").write_text(t3)
    (OUT / "supp_tab_sens_secondary.tex").write_text(t4)
    (OUT / "supp_tab_sens_numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items())
                                                   + ("\\bonemetrictrue\n" if bone is not None else ""))
    print("wrote supp_tab_sens_{delta,collapse,secondary,numbers}.tex",
          "and supp_tab_sens_bone.tex;" if bone is not None else "(bone metric not available yet);",
          "prose checks passed" if not FAILED else f"{len(FAILED)} PROSE CHECK(S) FAILED")


def rename_arms() -> None:
    """Display name of the augmented R = 1 arm: C1+aug (the generator is C1, not H/E)."""
    for f in OUT.glob("supp_tab_*.tex"):
        f.write_text(f.read_text().replace("H/E+aug", "C1+aug"))


if __name__ == "__main__":
    main()
    rename_arms()
