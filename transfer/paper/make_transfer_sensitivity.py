"""Supplement table of the all-seed sensitivity analysis of the transfer study (post hoc).

Reads two folders with the tables of `analyse_pilot.py`: the fixed analysis, and the same analysis without its
validity rule (`sensitivity_all_seeds.py`, all completed runs). Writes

    <out>/tables/S_sensitivity.tex     the contrasts and arms that the validity rule changes, in both analyses
    <out>/numbers_sensitivity.json     the numbers and verdicts that the text quotes

No statistic is computed here: every value is copied from the two sets of analysis tables. The script stops if a
contrast with the same seeds in both analyses differs between them.

Usage:  python make_transfer_sensitivity.py --fixed DIR --all-seeds DIR --out DIR
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_transfer_results import (ARMS, DATASETS, EXTERNAL, GUARDED, NULLS, PRIMARY, TESTED, Analysis,  # noqa: E402
                                   estimate_interval, finite, group, interval, num, table, with_rules)

MEASURES = (PRIMARY, "abs_psnr_harder", "psnr_trained")
STATISTICS = ("estimate", "boot_low", "boot_high", "seed_low", "seed_high")
TESTED_FAMILIES = ("primary", "curvature", "secondary")
# measure -> (name in the note, factor applied to the printed values)
OTHER_MEASURES = {"loss_ssim": ("SSIM lost at the unseen levels", 100.0),
                  "loss_ms_ssim": ("MS-SSIM lost at the unseen levels", 100.0),
                  "abs_psnr_harder": ("mean PSNR over the harder levels", 1.0),
                  "task_harder": ("task measure at the harder levels", 100.0),
                  PRIMARY: ("PSNR lost at the unseen levels", 1.0)}


def seeds_of(row: dict) -> str:
    return row["paired_seeds"] if isinstance(row["paired_seeds"], str) else ""


def changed_contrasts(fixed: Analysis, every: Analysis) -> list[tuple[str, str]]:
    """Tested contrasts on the four datasets whose seeds differ; the others must agree to the last digit."""
    changed = []
    for dataset in DATASETS:
        for contrast in TESTED:
            if seeds_of(fixed.cell(dataset, contrast)) != seeds_of(every.cell(dataset, contrast)):
                changed.append((dataset, contrast))
                continue
            if fixed.paper_verdict(dataset, contrast) != every.paper_verdict(dataset, contrast):
                sys.exit(f"{dataset} {contrast}: same seeds, different verdicts")
            for measure in MEASURES:
                a, b = fixed.cell(dataset, contrast, measure), every.cell(dataset, contrast, measure)
                if any(finite(a[s]) != finite(b[s]) or (finite(a[s]) and a[s] != b[s]) for s in STATISTICS):
                    sys.exit(f"{dataset} {contrast} {measure}: same seeds, different statistics")
    return changed


def named_verdict(row: dict) -> str:
    """The verdict of one row of T3 in the words of the tables (no guard: used for the tests outside the table)."""
    text = lambda value: value if isinstance(value, str) else "undecided"
    if row["contrast"] in NULLS:
        return {"null": "null", "effect": "effect"}.get(text(row["null_verdict"]), "undecided")
    names = {"yes": "helps", "no": "does not help"} if row["contrast"] in GUARDED else {"yes": "positive", "no": "none"}
    return names.get(text(row["verdict"]), "undecided")


def other_verdict_changes(fixed: Analysis, every: Analysis) -> list[dict]:
    """Tests that the table does not list (other measures, external test sets) whose verdict differs."""
    changes = []
    if len(fixed.contrasts) != len(every.contrasts):
        sys.exit("the two analyses have different numbers of contrast rows")
    for a in fixed.contrasts.to_dict("records"):
        b = every.cell(a["test_set"], a["contrast"], a["measure"])
        if b is None or b["train_dataset"] != a["train_dataset"]:
            sys.exit(f"no matching row in the all-seed analysis: {a['test_set']} {a['contrast']} {a['measure']}")
        listed = a["test_set"] in DATASETS and a["contrast"] in TESTED and a["measure"] == PRIMARY
        if a["family"] not in TESTED_FAMILIES or listed or named_verdict(a) == named_verdict(b):
            continue
        if a["measure"] not in OTHER_MEASURES or a["contrast"] not in TESTED:
            sys.exit(f"verdict change in a row without a name: {a['test_set']} {a['contrast']} {a['measure']}")
        changes.append({"test_set": a["test_set"], "contrast": a["contrast"], "measure": a["measure"],
                        "family": a["family"],
                        **{name: {**{s: r[s] for s in STATISTICS}, "seeds": int(r["n_seeds"]),
                                  "verdict": named_verdict(r)} for name, r in (("valid", a), ("all", b))}})
    return changes


def change_sentence(change: dict) -> str:
    name, factor = OTHER_MEASURES[change["measure"]]
    place = DATASETS[change["test_set"]]["long"] if change["test_set"] in DATASETS else EXTERNAL[change["test_set"]][0]

    def values(r: dict) -> str:
        scaled = {s: r[s] * factor for s in STATISTICS}
        return (f"{num(scaled['estimate'], sign=True)} {interval(scaled['boot_low'], scaled['boot_high'])} "
                f"{interval(scaled['seed_low'], scaled['seed_high'])}, $n={r['seeds']}$")
    unit = ", values multiplied by 100" if factor != 1.0 else ""
    return (f"the {TESTED[change['contrast']][0].lower()} contrast on {place} for the {name}, from "
            f"{change['valid']['verdict']} ({values(change['valid'])}) to {change['all']['verdict']} "
            f"({values(change['all'])}; estimate with its bootstrap and seed-level intervals{unit})")


def contrast_row(a: Analysis, dataset: str, contrast: str, label: str, name: str) -> str:
    row = a.cell(dataset, contrast)
    cells = [label, name, str(int(row["n_seeds"])), num(row["estimate"], sign=True),
             interval(row["boot_low"], row["boot_high"]), interval(row["seed_low"], row["seed_high"]),
             estimate_interval(a.cell(dataset, contrast, "abs_psnr_harder")),
             estimate_interval(a.cell(dataset, contrast, "psnr_trained")), a.paper_verdict(dataset, contrast)]
    return " & ".join(cells) + "\\\\"


def arm_means(a: Analysis, dataset: str, arm: str) -> dict:
    t = a.arms
    hit = t[(t["train_dataset"] == dataset) & (t["test_set"] == dataset) & (t["arm"] == arm)]
    if len(hit) != 1:
        sys.exit(f"expected one row of T2 for {dataset} {arm}, found {len(hit)}")
    return hit.iloc[0].to_dict()


def excluded_runs(fixed: Analysis) -> list[dict]:
    runs = fixed.runs
    return runs[~runs["valid"].astype(str).str.lower().eq("true")].to_dict("records")


def sensitivity_table(fixed: Analysis, every: Analysis) -> tuple[str, dict]:
    changed = changed_contrasts(fixed, every)
    blocks, numbers = [], {"contrasts": {}, "arms": {}}
    for dataset, spec in DATASETS.items():
        rows = []
        for contrast, (label, _, _) in TESTED.items():
            if (dataset, contrast) not in changed:
                continue
            rows += [contrast_row(fixed, dataset, contrast, label, "valid"),
                     contrast_row(every, dataset, contrast, "", "all")]
            numbers["contrasts"][f"{dataset}|{contrast}"] = {
                name: {**{m: {s: a.cell(dataset, contrast, m)[s] for s in STATISTICS} for m in MEASURES},
                       "seeds": int(a.cell(dataset, contrast)["n_seeds"]),
                       "margin": a.cell(dataset, contrast)["delta"],
                       "verdict": a.paper_verdict(dataset, contrast)}
                for name, a in (("valid", fixed), ("all", every))}
        if rows:
            blocks.append([group(spec["long"], 9)] + rows)
    header = ("\\textbf{Contrast} & \\textbf{Seeds} & \\textbf{$n$} & \\textbf{Est.} & \\textbf{Bootstrap 95\\%} & "
              "\\textbf{Seed-level 95\\%} & \\textbf{Mean PSNR, harder levels} & \\textbf{PSNR, trained level} & "
              "\\textbf{Verdict}")
    arm_rows = []
    for dataset, arm in sorted({(r["train_dataset"], r["arm"]) for r in excluded_runs(fixed)},
                               key=lambda k: (list(DATASETS).index(k[0]), list(ARMS).index(k[1]))):
        f, e = arm_means(fixed, dataset, arm), arm_means(every, dataset, arm)
        arm_rows.append(f"{DATASETS[dataset]['long']}, {ARMS[arm]}: {num(f['psnr_trained__mean'])} "
                        f"({int(f['valid_seeds'])}) and {num(e['psnr_trained__mean'])} ({int(e['valid_seeds'])})")
        numbers["arms"][f"{dataset}|{arm}"] = {
            name: {"seeds": int(r["valid_seeds"]), "psnr_trained": r["psnr_trained__mean"],
                   "loss_psnr": r["loss_psnr__mean"], "abs_psnr_harder": r["abs_psnr_harder__mean"]}
            for name, r in (("valid", f), ("all", e))}
    verdict_changes = [f"{TESTED[c][0].lower()} on {DATASETS[d]['long']}, from {v['valid']['verdict']} to "
                       f"{v['all']['verdict']}" for (d, c), v in
                       (((k.split('|')[0], k.split('|')[1]), v) for k, v in numbers["contrasts"].items())
                       if v["valid"]["verdict"] != v["all"]["verdict"]]
    margins = {}
    for dataset in DATASETS:
        for contrast in TESTED:
            a, b = fixed.cell(dataset, contrast)["delta"], every.cell(dataset, contrast)["delta"]
            if finite(a) and finite(b) and a != b:
                margins[f"{dataset}|{contrast}"] = {"valid": a, "all": b}
    numbers["margins_that_differ"] = margins
    others = other_verdict_changes(fixed, every)
    numbers["verdict_changes_outside_the_table"] = others
    tested = fixed.contrasts[fixed.contrasts["family"].isin(TESTED_FAMILIES)]
    outside = int(len(tested)) - len(DATASETS) * len(TESTED)
    numbers["tests_outside_the_table"] = outside
    outcomes = {name: (a.manifest["claim"]["outcome"], a.manifest["claim"]["mechanism_outcome"])
                for name, a in (("valid", fixed), ("all", every))}
    numbers.update(runs_valid=int(fixed.manifest["valid_runs"]), runs_all=int(every.manifest["valid_runs"]),
                   outcomes=outcomes, verdict_changes=verdict_changes,
                   curvature={name: a.manifest["claim"]["curvature_by_dataset"]
                              for name, a in (("valid", fixed), ("all", every))})
    note = ("Post hoc. Seeds: \\emph{valid}, the fixed analysis, in which a run enters only if its PSNR at the "
            "trained level exceeds that of the unmodified input; \\emph{all}, the same analysis with this rule "
            f"switched off, so that all {numbers['runs_all']} runs enter. $n$: paired seeds. Est.: difference in "
            "the PSNR lost at the unseen levels (dB), with its two intervals; the next two columns give the "
            "difference in dB with its bootstrap interval. The table lists every tested contrast whose seeds "
            "differ between the two analyses; all other tested contrasts have the same estimates, intervals and "
            "verdicts in both. Margins, the correction "
            "for multiple tests and the verdict rules were applied anew to all runs. Of the "
            f"{outside} other tests (the other measures and the external test sets), "
            + ("none changes its verdict. " if not others else
               f"{len(others)} change{'s its' if len(others) == 1 else ' their'} verdict: "
               + "; ".join(change_sentence(c) for c in others) + ". ")
            + "Mean PSNR at the trained "
            "level in dB (seeds) of the arms with an excluded run, valid seeds and then all seeds: "
            + "; ".join(arm_rows) + ".")
    text = table("Transfer Study: Sensitivity of the Tested Contrasts to the Validity Rule (Post Hoc)",
                 "tab:supp-tr-sensitivity", "llccccccl", header, with_rules(blocks), note, size="\\scriptsize",
                 fit=True, sep="3pt")
    return text, numbers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fixed", required=True, type=Path)
    parser.add_argument("--all-seeds", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    fixed, every = Analysis(args.fixed), Analysis(args.all_seeds)
    fixed.check()
    every.check()
    text, numbers = sensitivity_table(fixed, every)
    (args.out / "tables").mkdir(parents=True, exist_ok=True)
    (args.out / "tables" / "S_sensitivity.tex").write_text(text)
    (args.out / "numbers_sensitivity.json").write_text(json.dumps(numbers, indent=2, sort_keys=True, default=str)
                                                       + "\n")
    print(f"written: {args.out / 'tables' / 'S_sensitivity.tex'}")
    print("outcomes (robustness at no cost, mechanism):", numbers["outcomes"])
    print("verdicts that change:", numbers["verdict_changes"] or "none")
    print("verdicts that change outside the table:",
          [f"{c['test_set']} {c['contrast']} {c['measure']}" for c in numbers["verdict_changes_outside_the_table"]]
          or "none", "of", numbers["tests_outside_the_table"], "tests")


if __name__ == "__main__":
    main()
