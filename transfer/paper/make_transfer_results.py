"""Tables and figures of the transfer study, made from the output of its fixed analysis.

Reads the folder written by `analyse_pilot.py analyse` (tables T1 to T9 and analysis_manifest.json) and writes

    <out>/tables/*.tex                    LaTeX tables for the main text and the supplement
    <out>/numbers.json                    every number and verdict that the text quotes
    <out>/fig_transfer_contrasts_v2.pdf   the seven tested contrasts on the four datasets
    <out>/fig_supp_transfer_levels_v2.pdf PSNR per test level, without and with the down-scaling

No statistic is computed here: every value is copied from the analysis tables. The verdict words of the paper are
the verdicts of the analysis under other names (`paper_verdict`), and the script stops if they disagree with the
outcome tables that the analysis wrote itself (T4, T4b and T5).

With --timing, the timing benchmark that the analysis read for the cost condition (timing_benchmark.csv of the
runs folder), the note of the outcomes table also gives the largest difference in run time.

Usage:  python make_transfer_results.py --analysis DIR --out DIR [--timing FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# ---------------------------------------------------------------------------------------------- names of the paper

# dataset -> (short name, name of the supplement, unit, level order from easier to harder, tick labels, axis label)
CT_LEVELS = ("alpha_0", "alpha_0.5", "alpha_1", "alpha_1.5", "alpha_2", "alpha_3")
MR_LEVELS = ("noise_x0.71", "noise_x1", "noise_x1.25", "noise_x1.5", "noise_x2", "noise_x3")
XR_LEVELS = ("dose_1", "dose_0.3", "dose_0.1", "dose_0.03", "dose_0.01", "dose_0.003")
CT_TICKS = ("0", "0.5", "1", "1.5", "2", "3")
MR_TICKS = ("0.71", "1", "1.25", "1.5", "2", "3")
XR_TICKS = ("100", "30", "10", "3", "1", "0.3")
DATASETS = {
    "mayo_ldct_abdomen": dict(short="Abdomen CT", long="Mayo abdomen CT", unit="patients", levels=CT_LEVELS,
                              ticks=CT_TICKS, trained="alpha_1", axis=r"noise residual, multiplier $\tau$"),
    "mayo_ldct_chest": dict(short="Chest CT", long="Mayo chest CT", unit="patients", levels=CT_LEVELS,
                            ticks=CT_TICKS, trained="alpha_1", axis=r"noise residual, multiplier $\tau$"),
    "m4raw_denoise": dict(short="Brain MRI", long="M4Raw", unit="subjects", levels=MR_LEVELS,
                          ticks=MR_TICKS, trained="noise_x1", axis="noise level (acquired = 1)"),
    "ct2xr_bone": dict(short="Radiographs", long="ct2xr", unit="patients", levels=XR_LEVELS,
                       ticks=XR_TICKS, trained="dose_1", axis="dose (% of the provided dose)"),
}
# external test set -> (name of the supplement, training dataset of its networks)
EXTERNAL = {"lodopab_ct_external": ("LoDoPaB-CT", "mayo_ldct_chest"),
            "fastmri_knee_external": ("fastMRI knee", "m4raw_denoise"),
            "jsrt_bone_anchor": ("JSRT", "ct2xr_bone"),
            "szch_des": ("SZCH-X-Rays", "ct2xr_bone")}
ARMS = {"nafnet": "NAFNet", "nafnetscal": "NAFNet+scal.", "nafnetaug": "NAFNet+aug",
        "nafnetscalaug": "NAFNet+scal.+aug", "lnunet": "E/E", "lnunetscal": "E/E+scal.", "innorm": "E/E (IN)",
        "innormscal": "E/E (IN)+scal.", "r0": "C0", "r1reduced": "C1"}
# tested contrast -> (label, arms, prediction as in the supplement's table of contrasts)
TESTED = {
    "Q1": ("Down-scaling in NAFNet", "NAFNet+scal.\\ vs NAFNet", "helps"),
    "Q2": ("Down-scaling with augmentation", "NAFNet+scal.+aug vs NAFNet+aug", "helps; none on radiographs"),
    "QU": ("Down-scaling in E/E", "E/E+scal.\\ vs E/E", "helps"),
    "N": ("Down-scaling in E/E (IN)", "E/E (IN)+scal.\\ vs E/E (IN)", "none"),
    "M": ("Mechanism", "E/E effect minus E/E (IN) effect", "positive"),
    "MN": ("NAFNet against E/E (IN)", "NAFNet effect minus E/E (IN) effect", "positive"),
    "Q3": ("Curvature", "C1 vs C0", "none"),
}
DESCRIPTIVE = {"D1": ("Remedies", "NAFNet+aug vs NAFNet+scal."), "D2": ("Augmentation", "NAFNet+aug vs NAFNet"),
               "D3": ("Hyperbolic lead", "C1 vs E/E"), "D4": ("Flat network against scaled E/E", "C0 vs E/E+scal."),
               "D5": ("Normalization", "E/E vs E/E (IN)")}
GUARDED = ("Q1", "Q2", "QU")      # "helps" also needs a higher mean PSNR at the harder levels
NULLS = ("N", "Q3")               # contrasts with a predicted null
PRIMARY = "loss_psnr"
# predicted signs of the fixed predictions files, checked against T5
PREDICTED_SIGN = {c: {d: "+" for d in DATASETS} for c in ("Q1", "Q2", "QU", "M", "MN")}
PREDICTED_SIGN["Q2"]["ct2xr_bone"] = "0"
PREDICTED_SIGN.update({c: {d: "0" for d in DATASETS} for c in NULLS})

INK, MUTED, GRID, BAND, SOFT = "#1f1f1e", "#6b6a64", "#e4e3dd", "#ecebe6", "#b9b8b1"
# Line colours: checked with the palette validator as the pairs that share a panel (orange with violet; green with
# blue, the colours of C0 and C1 in the earlier figures). Marker and line style carry the identity as well.
WITHOUT = dict(color="#eb6834", marker="o", ls="-", label="without down-scaling")
WITH = dict(color="#6250d6", marker="v", ls="--", label="with down-scaling")
FLAT = dict(color="#1baf7a", marker="^", ls="-", label="C0")
CURVED = dict(color="#2a78d6", marker="s", ls="--", label="C1")
PDF_METADATA = {"CreationDate": None}  # no date in the file, so a rerun reproduces it byte for byte
plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "lines.linewidth": 1.2, "lines.markersize": 3.2, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


# ---------------------------------------------------------------------------------------------- reading


def finite(value) -> bool:
    return value is not None and isinstance(value, (int, float, np.floating, np.integer)) and math.isfinite(value)


class Analysis:
    def __init__(self, folder: Path, timing: Path | None = None) -> None:
        # only an empty field is missing: pandas would otherwise read the verdict "null" as a missing value
        read = lambda name: pd.read_csv(folder / f"{name}.csv", keep_default_na=False, na_values=[""])
        self.runs, self.arms, self.contrasts = read("T1_runs"), read("T2_measures_by_arm"), read("T3_contrasts")
        self.claim, self.mechanism, self.predictions = read("T4_claim"), read("T4b_mechanism"), read("T5_predictions")
        self.compute, self.levels = read("T6_compute"), read("T7_levels")
        self.lr = read("T9_lr_selection") if (folder / "T9_lr_selection.csv").exists() else None
        self.manifest = json.loads((folder / "analysis_manifest.json").read_text())
        self.timing = pd.read_csv(timing) if timing else None
        self.test_sets = list(dict.fromkeys(self.contrasts["test_set"]))
        self._cells = {(r["test_set"], r["contrast"], r["measure"]): r for r in self.contrasts.to_dict("records")}

    def cell(self, test_set: str, contrast: str, measure: str = PRIMARY) -> dict | None:
        return self._cells.get((test_set, contrast, measure))

    def raw_verdict(self, test_set: str, contrast: str) -> str:
        """The verdict as the analysis names it: yes/no/undecided, or null/benefit/harm/undecided for a null."""
        row = self.cell(test_set, contrast)
        if contrast in NULLS:
            if row["null_verdict"] == "effect":
                return "benefit" if row["estimate"] > 0 else "harm"
            return row["null_verdict"] if isinstance(row["null_verdict"], str) else "undecided"
        verdict = row["verdict"] if isinstance(row["verdict"], str) else "undecided"
        if contrast in GUARDED and verdict == "yes":
            absolute = self.cell(test_set, contrast, "abs_psnr_harder")
            if not (finite(absolute["boot_low"]) and absolute["boot_low"] > 0):
                return "undecided"
        return verdict

    def paper_verdict(self, test_set: str, contrast: str) -> str:
        raw = self.raw_verdict(test_set, contrast)
        if contrast in NULLS:
            return {"null": "null", "benefit": "effect", "harm": "effect", "undecided": "undecided"}[raw]
        if contrast in GUARDED:
            return {"yes": "helps", "no": "does not help", "undecided": "undecided"}[raw]
        return {"yes": "positive", "no": "none", "undecided": "undecided"}[raw]

    def prediction_result(self, dataset: str, contrast: str) -> str:
        """confirmed, not confirmed or undecided: the analysis' score of the prediction fixed before the runs."""
        p = self.predictions
        hit = p[(p["dataset"] == dataset) & (p["contrast"] == contrast) & (p["explanation"] == "expectation")]
        if len(hit) != 1:
            sys.exit(f"expected one prediction for {dataset} {contrast}, found {len(hit)}")
        return hit.iloc[0]["result"]

    def check(self) -> None:
        """The renamed verdicts must be the ones on which the analysis based its outcomes."""
        for record in self.predictions[self.predictions["explanation"] == "expectation"].to_dict("records"):
            d, c = record["dataset"], record["contrast"]
            observed = record["observed_verdict"] if isinstance(record["observed_verdict"], str) else "undecided"
            if observed != self.raw_verdict(d, c):
                sys.exit(f"verdict of {d} {c}: T5 says {observed}, T3 gives {self.raw_verdict(d, c)}")
            if record["sign"] != PREDICTED_SIGN[c][d]:
                sys.exit(f"predicted sign of {d} {c} is {record['sign']}, the table text assumes "
                         f"{PREDICTED_SIGN[c][d]}")
            word, result = self.paper_verdict(d, c), record["result"]
            agrees = word in (("helps", "positive") if record["sign"] == "+" else ("null", "does not help", "none"))
            expected = "undecided" if word == "undecided" else ("confirmed" if agrees else "not confirmed")
            if result != expected:
                sys.exit(f"{d} {c}: verdict '{word}' with predicted sign {record['sign']} reads {expected}, "
                         f"T5 says {result}")
        for record in self.claim.to_dict("records"):
            if record["primary_verdict"] != "not run" and record["verdict_for_claim"] != self.raw_verdict(
                    record["train_dataset"], record["contrast"]):
                sys.exit(f"T4 and T3 disagree on {record['train_dataset']} {record['contrast']}")
        for record in self.mechanism.to_dict("records"):
            if record["mechanism"] != "not run" and record["QU_verdict"] != self.raw_verdict(
                    record["train_dataset"], "QU"):
                sys.exit(f"T4b and T3 disagree on {record['train_dataset']} QU")
        unknown = [t for t in self.test_sets if t not in DATASETS and t not in EXTERNAL]
        if unknown:
            sys.exit("test sets without a name in this script: " + ", ".join(unknown))


# ---------------------------------------------------------------------------------------------- LaTeX helpers


def num(value, digits: int = 2, sign: bool = False, scale: float = 1.0) -> str:
    if not finite(value):
        return "--"
    # A negative value that rounds to zero is printed as -0.00: the rules read on which side of zero a bound lies.
    text = f"{value * scale:+.{digits}f}" if sign else f"{value * scale:.{digits}f}"
    return text.replace("-", "$-$")


def interval(low, high, digits: int = 2, scale: float = 1.0) -> str:
    if not (finite(low) and finite(high)):
        return "--"
    return f"[{num(low, digits, scale=scale)}, {num(high, digits, scale=scale)}]"


def p_value(value) -> str:
    if not finite(value):
        return "--"
    return "$<$0.001" if value < 0.001 else f"{value:.3f}"


def estimate_interval(row: dict | None, digits: int = 2, scale: float = 1.0) -> str:
    if row is None or not finite(row.get("estimate")):
        return "--"
    return f"{num(row['estimate'], digits, True, scale)} {interval(row['boot_low'], row['boot_high'], digits, scale)}"


MARK = {"confirmed": "~\\checkmark", "not confirmed": "~$\\times$", "undecided": ""}


def table(caption: str, label: str, columns: str, header: str, body: list[str], note: str, *,
          size: str = "\\footnotesize", fit: bool = False, placement: str = "!htbp", sep: str = "4pt") -> str:
    tabular = "\\begin{tabular}{@{}" + columns + "@{}}\n\\toprule\n" + header + "\\\\\n\\midrule\n" + "\n".join(
        body) + "\n\\bottomrule\n\\end{tabular}"
    if fit:
        tabular = "\\resizebox{\\textwidth}{!}{%\n" + tabular + "}"
    return (f"\\begin{{table}}[{placement}]\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\centering{size}\n"
            f"\\setlength{{\\tabcolsep}}{{{sep}}}\n{tabular}\n"
            f"\\par\\smallskip\\begin{{minipage}}{{0.95\\linewidth}}\\scriptsize {note}\\end{{minipage}}\n"
            "\\end{table}\n")


def group(text: str, columns: int) -> str:
    return f"\\multicolumn{{{columns}}}{{@{{}}l}}{{\\emph{{{text}}}}}\\\\"


def with_rules(blocks: list[list[str]]) -> list[str]:
    """Join groups of rows with a rule between them."""
    rows: list[str] = []
    for index, block in enumerate(blocks):
        rows += (["\\midrule"] if index else []) + block
    return rows


# ---------------------------------------------------------------------------------------------- tables


def main_table(a: Analysis) -> str:
    """Seven tested contrasts by four datasets: estimate, bootstrap interval, verdict, prediction mark."""
    body = []
    for contrast, (label, _, predicted) in TESTED.items():
        if contrast in ("MN", "Q3"):
            body.append("\\midrule")
        first, second = [label, predicted], ["", ""]
        for dataset in DATASETS:
            first.append(estimate_interval(a.cell(dataset, contrast)))
            second.append(f"\\emph{{{a.paper_verdict(dataset, contrast)}}}"
                          + MARK[a.prediction_result(dataset, contrast)])
        body += [" & ".join(first) + "\\\\", " & ".join(second) + "\\\\[2pt]"]
    header = " & ".join(["\\textbf{Contrast}", "\\textbf{Predicted}"]
                        + [f"\\textbf{{{spec['short']}}}" for spec in DATASETS.values()])
    note = ("Difference in the PSNR lost at the unseen levels (dB) with its 95\\% bootstrap interval; positive values "
            "favor the first-named arm (the scaled network, or C1). Second line: verdict by the rules of "
            "Section~\\ref{sec:transfer-design}, which also use the seed-level interval and the corrected $p$-value; "
            "\\checkmark: the prediction fixed before the runs was confirmed; $\\times$: it was not; no mark: "
            "undecided. Arms: down-scaling in NAFNet, NAFNet+scal.\\ vs NAFNet; with augmentation, "
            "NAFNet+scal.+aug vs NAFNet+aug; in E/E, E/E+scal.\\ vs E/E; in E/E (IN), E/E (IN)+scal.\\ vs E/E (IN); "
            "mechanism, the effect in E/E minus the effect in E/E (IN); NAFNet against E/E (IN), the effect in "
            "NAFNet minus the effect in E/E (IN); curvature, C1 vs C0. All statistics: "
            "Supplementary Table~\\supptab{supp-tr-results}.")
    return table("Transfer Study: Contrasts on the PSNR Lost at the Unseen Levels", "tab:transfer-results",
                 "llcccc", header, body, note, size="\\scriptsize", fit=True, placement="!t", sep="5pt").replace(
        "\\begin{minipage}{0.95\\linewidth}", "\\begin{minipage}{\\textwidth}")


def contrast_rows(a: Analysis, test_set: str, dataset: str | None) -> list[str]:
    rows = []
    for contrast, (label, _, _) in TESTED.items():
        row = a.cell(test_set, contrast)
        if row is None:
            continue
        absolute, trained = a.cell(test_set, contrast, "abs_psnr_harder"), a.cell(test_set, contrast, "psnr_trained")
        cells = [label, str(int(row["n_seeds"])) if finite(row.get("n_seeds")) else "0",
                 num(row["estimate"], sign=True), interval(row["boot_low"], row["boot_high"]),
                 interval(row["seed_low"], row["seed_high"]), p_value(row["p_adjusted"]), num(row["delta"]),
                 estimate_interval(absolute), estimate_interval(trained), a.paper_verdict(test_set, contrast)]
        if dataset is not None:
            cells.append(a.prediction_result(dataset, contrast))
        rows.append(" & ".join(cells) + "\\\\")
    return rows


CONTRAST_HEADER = ("\\textbf{Contrast} & \\textbf{Seeds} & \\textbf{Est.} & \\textbf{Bootstrap 95\\%} & "
                   "\\textbf{Seed-level 95\\%} & \\textbf{$p$ (corr.)} & "
                   "\\textbf{$\\delta_{\\mathrm{T}}$} & "
                   "\\textbf{Mean PSNR, harder levels} & \\textbf{PSNR, trained level} & \\textbf{Verdict}")
CONTRAST_NOTE = ("Est.: difference in the PSNR lost at the unseen levels (dB); positive values favor the first-named "
                 "arm. Seeds: seeds valid in all arms of the contrast. $p$ (corr.): exact Wilcoxon signed-rank test "
                 "over units, Benjamini--Hochberg corrected within the family. $\\delta_{\\mathrm{T}}$: margin; the "
                 "mechanism contrasts have none. Mean PSNR, harder levels, and PSNR, trained level: difference in dB "
                 "with its bootstrap interval.")


def results_table(a: Analysis) -> str:
    blocks = [[group(f"{spec['long']} ({int(a.cell(d, 'Q1')['n_units'])} {spec['unit']})", 11)]
              + contrast_rows(a, d, d) for d, spec in DATASETS.items()]
    return table("Transfer Study: Tested Contrasts on the Four Datasets", "tab:supp-tr-results", "lcccccccccl",
                 CONTRAST_HEADER + " & \\textbf{Prediction}", with_rules(blocks), CONTRAST_NOTE
                 + " Prediction: the prediction of Table~\\ref{tab:supp-tr-contrasts}, scored by the fixed analysis.",
                 size="\\scriptsize", fit=True, sep="3pt")


def external_table(a: Analysis) -> str | None:
    blocks = []
    for test_set, (name, dataset) in EXTERNAL.items():
        if test_set in a.test_sets:
            units = a.cell(test_set, "Q1")["n_units"]
            head = f"{name}, networks trained on {DATASETS[dataset]['long']}" + (
                f" ({int(units)} units)" if finite(units) and units else "")
            blocks.append([group(head, 10)] + contrast_rows(a, test_set, None))
    if not blocks:
        return None
    return table("Transfer Study: Tested Contrasts on the External Test Sets", "tab:supp-tr-external",
                 "lccccccccl", CONTRAST_HEADER, with_rules(blocks), CONTRAST_NOTE
                 + " The external test sets do not enter the outcomes defined in advance; their tests belong to the "
                 "secondary family.", size="\\scriptsize", fit=True, sep="3pt")


def secondary_table(a: Analysis) -> str:
    measures = (("loss_ssim", "SSIM lost"), ("loss_ms_ssim", "MS-SSIM lost"), ("task_harder", "Task measure"))
    blocks = []
    for dataset, spec in DATASETS.items():
        rows = [group(spec["long"], 7)]
        for contrast, (label, _, _) in TESTED.items():
            cells = [label]
            for measure, _ in measures:
                row = a.cell(dataset, contrast, measure)
                cells += [estimate_interval(row, scale=100.0), p_value(row["p_adjusted"]) if row else "--"]
            rows.append(" & ".join(cells) + "\\\\")
        blocks.append(rows)
    header = "\\textbf{Contrast}" + "".join(
        f" & \\textbf{{{name} ($\\times100$)}} & \\textbf{{$p$ (corr.)}}" for _, name in measures)
    note = ("Difference with its 95\\% bootstrap interval, multiplied by 100; positive values favor the first-named "
            "arm (a smaller loss, or a higher task measure at the harder levels). $p$ (corr.): corrected within the "
            "secondary family. Task measure: Dice overlap of the segmentations for CT and MRI, and the bone-residual "
            "measure for the radiographs (Section~\\ref{supp:transfer}); ``--'': not available.")
    return table("Transfer Study: Secondary Measures", "tab:supp-tr-secondary", "lcccccc", header,
                 with_rules(blocks), note, size="\\scriptsize", fit=True, sep="3pt")


def descriptive_table(a: Analysis) -> str:
    blocks = []
    for measure, title in ((PRIMARY, "PSNR lost at the unseen levels"),
                           ("abs_psnr_harder", "Mean PSNR over the harder levels")):
        rows = [" & ".join([f"{label}: {arms}"] + [estimate_interval(a.cell(d, contrast, measure)) for d in DATASETS])
                + "\\\\" for contrast, (label, arms) in DESCRIPTIVE.items()]
        blocks.append([group(title, 5)] + rows)
    header = "\\textbf{Contrast} & " + " & ".join(f"\\textbf{{{s['short']}}}" for s in DATASETS.values())
    return table("Transfer Study: Descriptive Contrasts", "tab:supp-tr-descriptive", "lcccc", header,
                 with_rules(blocks),
                 "Difference in dB with its 95\\% bootstrap interval; positive values favor the first-named arm "
                 "(a smaller loss, or a higher mean PSNR). Not tested.", size="\\scriptsize", fit=True)


def arms_table(a: Analysis) -> str:
    t, blocks = a.arms, []
    for dataset, spec in DATASETS.items():
        own = t[(t["train_dataset"] == dataset) & (t["test_set"] == dataset)].set_index("arm")
        runs = a.runs[a.runs["train_dataset"] == dataset]
        inputs = own[["psnr_input_trained__mean", "psnr_input_harder__mean"]]
        if (inputs.max() - inputs.min()).max() > 0.005:
            print(f"note: the input PSNR of {dataset} differs between arms by more than 0.005 dB", file=sys.stderr)
        rows = [group(f"{spec['long']}; degraded input: {inputs.iloc[:, 0].mean():.2f}~dB at the trained level, "
                      f"{inputs.iloc[:, 1].mean():.2f}~dB over the harder levels", 10)]
        for arm, name in ARMS.items():
            trained = int((runs["arm"] == arm).sum())
            valid = int(((runs["arm"] == arm) & (runs["valid"].astype(str) == "True")).sum())
            if arm not in own.index:
                rows.append(f"{name} & 0 of {trained}" + " & --" * 8 + "\\\\")
                continue
            r = own.loc[arm]
            task = "task_trained__mean" in own.columns
            rows.append(" & ".join([
                name, str(valid) if valid == trained else f"{valid} of {trained}",
                num(r["collapsed__mean"], 0, scale=100.0) + "\\%", num(r["psnr_trained__mean"]),
                num(r["abs_psnr_harder__mean"]), f"{num(r['loss_psnr__mean'])} ({num(r['loss_psnr__sd_seeds'])})",
                num(r["psnr_hardest__mean"]), num(r["loss_ssim__mean"], scale=100.0),
                num(r["task_trained__mean"], 1, scale=100.0) if task else "--",
                num(r["task_harder__mean"], 1, scale=100.0) if task else "--"]) + "\\\\")
        blocks.append(rows)
    header = ("\\textbf{Arm} & \\textbf{Seeds} & \\textbf{Collapsed units} & \\textbf{PSNR, trained} & "
              "\\textbf{PSNR, harder} & \\textbf{PSNR lost (SD)} & \\textbf{PSNR, hardest} & "
              "\\textbf{SSIM lost ($\\times100$)} & \\textbf{Task, trained} & \\textbf{Task, harder}")
    note = ("Means over the valid seeds, on the dataset's own test set; PSNR in dB. Seeds: ``$N$ of $M$'' is $N$ "
            "valid of $M$ trained seeds; a single number means that all are valid. Collapsed units: share of test "
            "units that collapsed at the hardest level. PSNR, harder: mean over the unseen harder levels. PSNR lost: "
            "the primary measure, with the standard deviation over seeds. Task: task measure ($\\times100$) at the "
            "trained level and over the harder levels.")
    return table("Transfer Study: Results per Arm", "tab:supp-tr-arms-results", "lccccccccc", header,
                 with_rules(blocks), note, size="\\scriptsize", fit=True, sep="3pt")


def invalid_table(a: Analysis) -> str | None:
    bad = a.runs[a.runs["valid"].astype(str) != "True"]
    if bad.empty:
        return None
    body = []
    for r in bad.to_dict("records"):
        reason = r["reason"] if isinstance(r["reason"], str) and r["reason"] else "--"
        body.append(" & ".join([DATASETS[r["train_dataset"]]["long"], ARMS[r["arm"]], str(int(r["seed"])),
                                num(r.get("psnr_trained")), num(r.get("psnr_identity_trained")),
                                reason.replace("_", "\\_").replace("%", "\\%")]) + "\\\\")
    header = ("\\textbf{Dataset} & \\textbf{Arm} & \\textbf{Seed} & \\textbf{PSNR, trained level} & "
              "\\textbf{Degraded input} & \\textbf{Reason}")
    return table("Transfer Study: Invalid Runs", "tab:supp-tr-invalid", "lllccp{5.0cm}", header, body,
                 "PSNR in dB at the trained level. A run is valid if it exceeds the degraded input there; invalid runs "
                 "are not replaced, and their pairs drop out of the contrasts.", size="\\scriptsize")


def outcomes_table(a: Analysis) -> str:
    claim, modality = a.manifest["claim"], a.manifest["claim"]["modality_verdicts"]
    word = {"yes": "helps", "no": "does not help", "undecided": "undecided", "not run": "not run"}
    first = []
    for dataset, spec in DATASETS.items():
        cells = [spec["long"]]
        for contrast in ("Q1", "Q2"):
            r = a.claim[(a.claim["train_dataset"] == dataset) & (a.claim["contrast"] == contrast)].iloc[0]
            trained = a.cell(dataset, contrast, "psnr_trained")
            cells += [word[r["verdict_for_claim"]], estimate_interval(trained),
                      interval(trained["seed_low"], trained["seed_high"])]
        first.append(" & ".join(cells) + "\\\\")
    second = []
    for r in a.mechanism.to_dict("records"):
        d = r["train_dataset"]
        second.append(" & ".join([DATASETS[d]["long"], a.paper_verdict(d, "QU"), a.paper_verdict(d, "N"),
                                  a.paper_verdict(d, "M"), a.paper_verdict(d, "MN"), r["mechanism"]]) + "\\\\")
    by_modality = lambda c: ", ".join(f"{m} {word[modality[f'{c}|{m}']]}" for m in ("CT", "MRI", "XR"))
    cost = claim["cost"]
    yes = lambda key: "yes" if cost.get(key) else "no"
    times = ""
    if a.timing is not None:
        train, inference = largest_time_difference(a.timing)
        times = (" (timing benchmark, three repeats per arm on each of the two card types; largest difference "
                 f"between the scaled and the unscaled NAFNet {num(train, 1)}\\% in training and "
                 f"{num(inference, 1)}\\% in inference time; the run times of Table~\\ref{{tab:supp-tr-compute}} "
                 "were logged on shared servers and are not used here)")
    panel_a = ("\\begin{tabular}{@{}lllllll@{}}\n\\toprule\n"
               " & \\multicolumn{3}{c}{\\textbf{NAFNet+scal.\\ vs NAFNet}} & "
               "\\multicolumn{3}{c}{\\textbf{NAFNet+scal.+aug vs NAFNet+aug}}\\\\\n"
               "\\cmidrule(lr){2-4}\\cmidrule(l){5-7}\n"
               "\\textbf{Dataset} & \\textbf{Verdict} & \\textbf{PSNR, trained level} & \\textbf{Seed-level 95\\%} & "
               "\\textbf{Verdict} & \\textbf{PSNR, trained level} & \\textbf{Seed-level 95\\%}\\\\\n\\midrule\n"
               + "\n".join(first) + "\n\\bottomrule\n\\end{tabular}")
    panel_b = ("\\begin{tabular}{@{}llllll@{}}\n\\toprule\n"
               "\\textbf{Dataset} & \\textbf{Down-scaling in E/E} & \\textbf{in E/E (IN)} & \\textbf{Mechanism} & "
               "\\textbf{NAFNet against E/E (IN)} & \\textbf{Reading}\\\\\n\\midrule\n"
               + "\n".join(second) + "\n\\bottomrule\n\\end{tabular}")
    note = ("(a)~PSNR, trained level: difference in dB with its 95\\% bootstrap interval, then its seed-level "
            "interval; the condition is that both lie above $-0.20$~dB. By modality (XR: radiographs), without "
            f"augmentation: {by_modality('Q1')}; with augmentation: {by_modality('Q2')}. Equal parameter counts: "
            f"{yes('parameters_equal')}; run times within 2\\%: {yes('time_within_tolerance')}{times}. "
            f"Outcome: \\emph{{{claim['outcome']}}}. "
            "(b)~Verdicts of the four contrasts and the reading per dataset. By modality: "
            + ", ".join(f"{m} {v}" for m, v in claim["mechanism_by_modality"].items())
            + f". Outcome: \\emph{{{claim['mechanism_outcome']}}}.")
    return ("\\begin{table}[!htbp]\n\\caption{Transfer Study: The Two Outcomes Defined in Advance}\n"
            "\\label{tab:supp-tr-outcomes}\n\\centering\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n"
            "\\parbox{\\linewidth}{\\centering (a) Robustness at no cost in NAFNet}\\\\[3pt]\n" + panel_a
            + "\\\\[8pt]\n\\parbox{\\linewidth}{\\centering (b) The mechanism}\\\\[3pt]\n" + panel_b + "\n"
            f"\\par\\smallskip\\begin{{minipage}}{{0.95\\linewidth}}\\scriptsize {note}\\end{{minipage}}\n"
            "\\end{table}\n")


def largest_time_difference(bench: pd.DataFrame) -> tuple[float, float]:
    """Largest difference (%) of the median training and inference time, scaled against unscaled NAFNet.

    Medians per arm within a dataset and card model, as in the cost condition of the analysis."""
    columns = ["train_seconds_per_1000_updates", "inference_seconds_per_image"]
    worst = np.zeros(2)
    for _, group in bench.groupby(["train_dataset", "gpu_model"]):
        if set(group.groupby("arm")["repeat"].nunique()) != {3}:
            sys.exit("the timing benchmark does not have three repeats per arm")
        median = group.groupby("arm")[columns].median()
        for first, reference in (("nafnetscal", "nafnet"), ("nafnetscalaug", "nafnetaug")):
            ratio = (median.loc[first] / median.loc[reference]).to_numpy()
            worst = np.maximum(worst, 100.0 * np.abs(ratio - 1.0))
    return float(worst[0]), float(worst[1])


def compute_table(a: Analysis) -> str:
    blocks = []
    for dataset, spec in DATASETS.items():
        rows = [group(spec["long"], 6)]
        for r in a.compute[a.compute["train_dataset"] == dataset].to_dict("records"):
            rows.append(" & ".join([
                ARMS[r["arm"]], str(int(r["runs"])), num(r["n_parameters_generator"] / 1e6, 2),
                str(r["learning_rate_multipliers"]), num(r["train_gpu_hours_mean"], 2),
                num(r["inference_seconds_per_image_mean"], 1, scale=1000.0)]) + "\\\\")
        blocks.append(rows)
    cards = " ".join(a.compute["gpu_models"].astype(str))          # card names, each starting with "NVIDIA"
    models = sorted({m.strip() for m in re.split(r"\s+(?=NVIDIA )", cards) if m.strip()})
    header = ("\\textbf{Arm} & \\textbf{Runs} & \\textbf{Parameters} & \\textbf{Rate factor} & "
              "\\textbf{Training} & \\textbf{Inference}")
    note = ("All runs, valid or not. Parameters of the generator in millions. Rate factor: the selected multiple of "
            "the learning rate of the main text, the same for both arms of a pair. Training: GPU hours per run. "
            "Inference: milliseconds per image. Hardware included " + " and ".join(models).replace("_", "\\_")
            + " GPUs.")
    return table("Transfer Study: Parameters, Learning Rates and Run Times", "tab:supp-tr-compute", "lccccc",
                 header, with_rules(blocks), note, size="\\scriptsize")


def revival_table(a: Analysis) -> str | None:
    p = a.predictions[a.predictions["explanation"] != "expectation"]
    if p.empty:
        return None
    name = {"intensity_range": "compressed intensity range", "noise_scale_texture": "texture at the noise scale",
            "input_noise": "noisy training input", "hierarchy": "hierarchical structure"}
    body = []
    for r in p.to_dict("records"):
        body.append(" & ".join([DATASETS[r["dataset"]]["long"], name.get(r["explanation"], r["explanation"]),
                                "benefit" if r["sign"] == "+" else "none",
                                r["observed_verdict"] if isinstance(r["observed_verdict"], str) else "undecided",
                                r["result"]]) + "\\\\")
    header = ("\\textbf{Dataset} & \\textbf{Explanation} & \\textbf{It would predict} & \\textbf{Observed (C1 vs C0)} & "
              "\\textbf{Pattern}")
    return table("Transfer Study: Earlier Explanations of a Curvature Benefit Against the Curvature Contrast",
                 "tab:supp-tr-revival", "lllll", header, body,
                 "An explanation would be taken up again only if every dataset met its pattern and a benefit was seen "
                 "where it predicts one.", size="\\scriptsize")


# ---------------------------------------------------------------------------------------------- numbers


def numbers(a: Analysis) -> dict:
    out: dict = {"claim": a.manifest["claim"], "valid_runs": a.manifest["valid_runs"],
                 "planned_runs": a.manifest["planned_runs"], "script_sha256": a.manifest["script_sha256"],
                 "contrasts": {}, "external": {}, "arms": {}}
    if a.timing is not None:
        train, inference = largest_time_difference(a.timing)
        out["timing_benchmark_largest_difference_percent"] = {"training": train, "inference": inference}
    keys = ("estimate", "boot_low", "boot_high", "seed_low", "seed_high", "p_adjusted", "delta", "n_seeds", "n_units")
    clean = lambda row: {k: (float(row[k]) if finite(row.get(k)) else None) for k in keys}
    for test_set in a.test_sets:
        target = out["contrasts"] if test_set in DATASETS else out["external"]
        target[test_set] = {}
        for contrast in list(TESTED) + list(DESCRIPTIVE):
            row = a.cell(test_set, contrast)
            if row is None:
                continue
            entry = clean(row)
            if contrast in TESTED:
                entry["verdict"] = a.paper_verdict(test_set, contrast)
                entry["absolute_psnr_harder"] = clean(a.cell(test_set, contrast, "abs_psnr_harder"))
                entry["psnr_trained"] = clean(a.cell(test_set, contrast, "psnr_trained"))
                if test_set in DATASETS:
                    entry["prediction"] = a.prediction_result(test_set, contrast)
            target[test_set][contrast] = entry
    for r in a.arms[a.arms["train_dataset"] == a.arms["test_set"]].to_dict("records"):
        out["arms"].setdefault(r["train_dataset"], {})[r["arm"]] = {
            k: (float(v) if finite(v) else None) for k, v in r.items() if k.endswith("__mean") or k == "valid_seeds"}
    bad = a.runs[a.runs["valid"].astype(str) != "True"]
    out["invalid_runs"] = [{"dataset": r["train_dataset"], "arm": r["arm"], "seed": int(r["seed"]),
                            "reason": r["reason"] if isinstance(r["reason"], str) else ""}
                           for r in bad.to_dict("records")]
    results = [a.prediction_result(d, c) for d in DATASETS for c in TESTED]
    out["predictions"] = {k: results.count(k) for k in ("confirmed", "not confirmed", "undecided")}
    return out


# ---------------------------------------------------------------------------------------------- figures


def contrasts_figure(a: Analysis, path: Path) -> None:
    """Estimate, both intervals and margin of the seven tested contrasts, one panel per dataset."""
    order = list(TESTED)
    y_of = {c: y for c, y in zip(order, (7.0, 6.0, 5.0, 4.0, 3.0, 1.7, 0.4))}
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.2), sharey=True)
    marker = {"confirmed": dict(marker="o", markerfacecolor=INK, markeredgecolor="white", markeredgewidth=0.5),
              "undecided": dict(marker="o", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=0.8),
              "not confirmed": dict(marker="X", markerfacecolor=INK, markeredgecolor="white", markeredgewidth=0.4,
                                    markersize=5.0)}
    for ax, (dataset, spec) in zip(axes, DATASETS.items()):
        rows = {c: a.cell(dataset, c) for c in order}
        shown = [v for r in rows.values() for v in (r["boot_low"], r["boot_high"], r["estimate"]) if finite(v)]
        shown += [s * r["delta"] for r in rows.values() if finite(r["delta"]) for s in (-1.0, 1.0)] + [0.0]
        span = max(shown) - min(shown) or 1.0
        low, high = min(shown) - 0.08 * span, max(shown) + 0.08 * span
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
        for contrast, r in rows.items():
            y = y_of[contrast]
            if finite(r["delta"]):
                ax.fill_betweenx([y - 0.36, y + 0.36], -r["delta"], r["delta"], color=BAND, lw=0, zorder=0)
            if not finite(r["estimate"]):
                ax.text(0, y, "no valid pair", ha="center", va="center", fontsize=5.6, color=MUTED)
                continue
            if finite(r["seed_low"]) and finite(r["seed_high"]):
                ax.plot([max(r["seed_low"], low), min(r["seed_high"], high)], [y, y], color=SOFT, lw=0.8,
                        solid_capstyle="round", zorder=2)
                for end, cut, mark in ((r["seed_low"], low, "<"), (r["seed_high"], high, ">")):
                    if (mark == "<" and end < cut) or (mark == ">" and end > cut):      # interval cut at the edge
                        ax.plot([cut], [y], mark, color=SOFT, markersize=3.0, zorder=2, clip_on=False)
            ax.plot([r["boot_low"], r["boot_high"]], [y, y], color=INK, lw=1.8, solid_capstyle="round", zorder=3)
            ax.plot([r["estimate"]], [y], ls="", color=INK, zorder=4,
                    **{"markersize": 3.8, **marker[a.prediction_result(dataset, contrast)]})
        ax.set_xlim(low, high)
        ax.set_ylim(-0.3, 7.7)
        ax.set_title(f"{spec['short']}\n{int(rows['Q1']['n_units'])} {spec['unit']}", pad=3, linespacing=1.15)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.locator_params(axis="x", nbins=5)
    axes[0].set_yticks([y_of[c] for c in order], [TESTED[c][0] for c in order])
    for tick in axes[0].get_yticklabels():
        tick.set_color(INK)
    # Placed as text, so that the layout below does not reserve room for it twice.
    fig.text(0.5, 0.125, "Difference in PSNR lost at the unseen levels (dB); positive favors the scaled network "
             "(last row: C1)", ha="center", va="center", fontsize=7.5)
    handles = [
        Line2D([], [], ls="", color=INK, label="prediction confirmed", **{"markersize": 3.8, **marker["confirmed"]}),
        Line2D([], [], ls="", color=INK, label="not confirmed", **{"markersize": 3.8, **marker["not confirmed"]}),
        Line2D([], [], ls="", color=INK, label="undecided", **{"markersize": 3.8, **marker["undecided"]}),
        Line2D([], [], color=INK, lw=1.8, label="bootstrap 95% interval"),
        Line2D([], [], color=SOFT, lw=0.8, label="seed-level 95% interval"),
        Patch(facecolor=BAND, edgecolor="none", label=r"within the margin $\pm\delta_{\mathrm{T}}$")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=6.0, handlelength=1.6,
               columnspacing=1.0, handletextpad=0.5, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.8)
    fig.savefig(path, metadata=PDF_METADATA)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def levels_figure(a: Analysis, path: Path) -> None:
    """Mean PSNR per test level over the valid seeds: each pair of arms on each dataset."""
    pairs = (("NAFNet", "nafnet", "nafnetscal"), ("NAFNet+aug", "nafnetaug", "nafnetscalaug"),
             ("E/E", "lnunet", "lnunetscal"), ("E/E (IN)", "innorm", "innormscal"), ("C0 and C1", "r0", "r1reduced"))
    fig, axes = plt.subplots(len(DATASETS), len(pairs), figsize=(7.16, 5.6), sharey="row", sharex="row")
    t = a.levels[a.levels["train_dataset"] == a.levels["test_set"]]
    for row, (dataset, spec) in enumerate(DATASETS.items()):
        own = t[t["train_dataset"] == dataset]
        if set(own["level"]) != set(spec["levels"]):
            sys.exit(f"levels of {dataset} differ from the fixed list: {sorted(set(own['level']))}")
        x = np.arange(len(spec["levels"]))
        at = spec["levels"].index(spec["trained"])
        for col, (title, first, second) in enumerate(pairs):
            ax = axes[row, col]
            ax.axvline(at, color=MUTED, lw=0.6, ls=":")
            styles = (FLAT, CURVED) if first == "r0" else (WITHOUT, WITH)
            curve = lambda arm, column: own[own["arm"] == arm].set_index("level")[column].reindex(spec["levels"])
            present = [arm for arm in (first, second) if (own["arm"] == arm).any()]
            if present:
                ax.plot(x, curve(present[0], "psnr_db_input").to_numpy(), color=SOFT, lw=0.9, ls=":",
                        label="degraded input")
            for arm, style in zip((first, second), styles):
                if arm in present:
                    ax.plot(x, curve(arm, "psnr_db").to_numpy(), color=style["color"], marker=style["marker"],
                            ls=style["ls"], label=style["label"], markeredgecolor="white", markeredgewidth=0.4)
            ax.set_xticks(x, spec["ticks"], fontsize=6.0)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if row == 0:
                ax.set_title(title, pad=3)
            if col == 0:
                ax.set_ylabel(f"{spec['short']}\nPSNR (dB)")
            if col == len(pairs) // 2:
                ax.set_xlabel(spec["axis"], fontsize=6.5, labelpad=1.5)
    scaling = [Line2D([], [], color=s["color"], marker=s["marker"], ls=s["ls"], label=s["label"],
                      markeredgecolor="white", markeredgewidth=0.4) for s in (WITHOUT, WITH)]
    scaling.append(Line2D([], [], color=SOFT, lw=0.9, ls=":", label="degraded input"))
    scaling.append(Line2D([], [], color=MUTED, lw=0.6, ls=":", label="trained level"))
    fig.legend(handles=scaling, loc="upper left", ncol=4, frameon=False, fontsize=6.5, handlelength=2.2,
               bbox_to_anchor=(0.06, 1.0))
    curvature = [Line2D([], [], color=s["color"], marker=s["marker"], ls=s["ls"], label=s["label"],
                        markeredgecolor="white", markeredgewidth=0.4) for s in (FLAT, CURVED)]
    fig.legend(handles=curvature, loc="upper right", ncol=2, frameon=False, fontsize=6.5, handlelength=2.2,
               bbox_to_anchor=(0.995, 1.0), title="last column", title_fontsize=6.5, alignment="right")
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.9, w_pad=0.6)
    fig.savefig(path, metadata=PDF_METADATA)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timing", type=Path, help="timing_benchmark.csv that the analysis read")
    args = parser.parse_args()
    a = Analysis(args.analysis, args.timing)
    a.check()
    tables = {"M_transfer_results": main_table(a), "S_results": results_table(a), "S_arms": arms_table(a),
              "S_secondary": secondary_table(a), "S_descriptive": descriptive_table(a),
              "S_external": external_table(a), "S_outcomes": outcomes_table(a), "S_invalid": invalid_table(a),
              "S_compute": compute_table(a), "S_revival": revival_table(a)}
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    for name, text in tables.items():
        if text is not None:
            (args.out / "tables" / f"{name}.tex").write_text(text)
    (args.out / "numbers.json").write_text(json.dumps(numbers(a), indent=1, sort_keys=True) + "\n")
    contrasts_figure(a, args.out / "fig_transfer_contrasts_v2.pdf")
    levels_figure(a, args.out / "fig_supp_transfer_levels_v2.pdf")
    claim = a.manifest["claim"]
    print(f"valid runs: {a.manifest['valid_runs']} of {a.manifest['planned_runs']}")
    print(f"robustness at no cost in NAFNet: {claim['outcome']}; mechanism: {claim['mechanism_outcome']}")
    print("written:", ", ".join(sorted(name for name, text in tables.items() if text is not None)),
          "numbers.json and two figures")


if __name__ == "__main__":
    main()
