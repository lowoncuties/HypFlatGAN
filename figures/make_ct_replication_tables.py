"""Paired replication of the low-dose CT comparison (C0 vs C1, new seeds 3001-3005): rows for the supplement.

The replication was fixed before its runs and is analysed on its own (never pooled with the earlier CT runs). This
generator imports the analysis script of the replication (analysis/r1_controls/analyse_ct_confirm.py) and uses its
loaders, validity rule, collapse indicator and readings; it recomputes the contrast and stops unless it reproduces
analysis/r1_controls/ct_confirm_inference.csv, the file that script writes.

Writes into tables/:
  supp_tab_seeds_lodopab.tex   the ten runs are inserted into panel (a) of the per-seed LoDoPaB-CT table, as rows
                               "C0 (repl.)" and "C1 (repl.)" in the format of the rows around them, with one sentence
                               in the note (idempotent: earlier inserted rows are replaced)
  ct_repl_runs.csv, ct_repl_contrasts.csv   the numbers behind the rows; make_supplement_assembled.py takes the row
                               of the comparisons table from ct_repl_contrasts.csv
Usage (from the repository root, after figures/make_supplement_tables.py and figures/make_complete_tables.py and
before figures/make_supplement_assembled.py): python figures/make_ct_replication_tables.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tables"
SA = REPO / "analysis"
R1 = SA / "r1_controls"
sys.path[:0] = [str(R1), str(SA)]

import analyse_ct_confirm as cc  # noqa: E402
from analyse_l0_lodopab import TASK, collapse_rates, unit_table  # noqa: E402
from analyse_r1_controls import compare, endpoints  # noqa: E402

ARMS = (("c0", "C0"), ("c1", "C1"))
# Run counts before the replication (supplement Section S-I): trained, evaluated on the test set, invalid, analysed.
BEFORE = dict(trained=148, evaluated=145, invalid=14, analysed=131)
# The sentence of the note goes before the double-dagger footnote, whatever the wording of the sentence before it.
NOTE_AT = re.compile(r"(seeds come from later (?:sets|blocks)(?: \(Table~\\ref\{tab:supp-blocks\}\))?\.) "
                     r"(?=\$\^\{\\ddagger\}\$)")
NOTE_ADD = ("C0 (repl.) and C1 (repl.): the paired replication on new seeds, the same in both arms, fixed before its "
            "runs and not pooled with the rows above.")


def per_seed(m: pd.DataFrame) -> pd.DataFrame:
    """Per seed, as in the per-seed tables: clean PSNR, degradation AUC, PSNR at sigma = 75, mean absolute PSNR
    over sigma > 0, and the fraction of the fixed slice sample below the noisy input at sigma = 75."""
    t = unit_table(m)
    e = endpoints(t)
    c = collapse_rates(m)
    return pd.DataFrame({"clean": e.clean.groupby("seed").mean(), "auc": e.deg_auc.groupby("seed").mean(),
                         "p75": t[t.severity_order == 7].groupby("seed").psnr_db.mean(),
                         "absm": t[t.severity_order > 0].groupby("seed").psnr_db.mean(),
                         "below": c[c.arm == "flat"].set_index("seed").below})


def row(lab: str, r) -> str:
    return (f"{lab} & {r.seed} & {r.clean:.2f} & {r.auc:.2f} & {r.p75:.2f} & {r.below:.2f} & "
            f"{'collapse' if r.collapse else 'no'}\\\\")


def insert_rows(runs: pd.DataFrame) -> None:
    """Panel (a) of the per-seed table: the C0 rows of the replication follow the C0 rows (left half), the C1 rows
    follow the last block of the right half."""
    p = OUT / "supp_tab_seeds_lodopab.tex"
    lines = p.read_text().split("\n")
    keep = []
    for ln in lines:  # idempotent: drop rows of an earlier call and the space before them
        if "(repl.) & " in ln:
            if keep and keep[-1] == r"\addlinespace[2pt]":
                keep.pop()
            continue
        keep.append(ln)
    lines = keep
    end_a = next(i for i, ln in enumerate(lines) if "(b) DIV2K and fastMRI" in ln)
    for lab, after in (("C0", "C0 & "), ("C1", "C2 & ")):
        at = max(i for i, ln in enumerate(lines[:end_a]) if ln.startswith(after)) + 1
        # The half ends here, or the rows of the down-scaling test follow (make_ct_downscaling_tables.py).
        assert lines[at].startswith((r"\bottomrule", r"\addlinespace[2pt]")), lines[at]
        block = [r"\addlinespace[2pt]"] + [row(f"{lab} (repl.)", r) for r in runs[runs.arm == lab].itertuples()]
        lines[at:at] = block
        end_a += len(block)
    text = "\n".join(lines)
    if NOTE_ADD not in text:
        assert len(NOTE_AT.findall(text)) == 1, len(NOTE_AT.findall(text))
        text = NOTE_AT.sub(lambda m: m.group(1) + " " + NOTE_ADD + " ", text)
    p.write_text(text)


def main() -> None:
    ident = cc.identity_psnr()
    data = {a: cc.load(a, cc.SEEDS) for a, _ in ARMS}
    runs = []
    for a, lab in ARMS:
        s = per_seed(data[a])
        for seed in cc.SEEDS:
            r = s.loc[seed]
            runs.append(dict(arm=lab, seed=seed, clean=r.clean, auc=r.auc, p75=r.p75, below=r.below, absm=r.absm,
                             valid=bool(r.clean > ident), collapse=bool(r.below > 0.5)))
    runs = pd.DataFrame(runs)
    assert runs.valid.all(), "an invalid run: the pair must be dropped as the protocol says; extend this generator"
    pairs = list(cc.SEEDS)
    # The same code reproduces a row of the existing table (C0, seed 1005: 35.56, 8.82, 14.59, 0.00).
    chk = per_seed(cc.load("c0", (1005,))).loc[1005]
    assert (f"{chk.clean:.2f}", f"{chk.auc:.2f}", f"{chk.p75:.2f}", f"{chk.below:.2f}") == \
           ("35.56", "8.82", "14.59", "0.00"), chk.to_dict()

    e0, e1 = endpoints(unit_table(data["c0"])), endpoints(unit_table(data["c1"]))
    res = pd.DataFrame(compare(e0, e1, cc.NAME, TASK)).set_index("endpoint")
    ref = pd.read_csv(R1 / "ct_confirm_inference.csv").set_index("endpoint")
    for ep in ("clean", "deg_auc"):
        for col in ("estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"):
            assert abs(res.loc[ep, col] - ref.loc[ep, col]) < 1e-4, (ep, col, res.loc[ep, col], ref.loc[ep, col])
    auc, clean = res.loc["deg_auc"], res.loc["clean"]
    k = {lab: int(runs[runs.arm == lab].collapse.sum()) for _, lab in ARMS}
    primary = cc.primary_reading(auc, len(pairs))
    rule_b = cc.delta_rule(auc.boot_lo, auc.boot_hi, k["C0"])
    rule_r = cc.delta_rule(auc.re_lo, auc.re_hi, k["C0"])
    assert primary.startswith("NOT CONFIRMED") and rule_b == rule_r == "RETAINED", (primary, rule_b, rule_r)
    absm = float(runs[runs.arm == "C0"].absm.mean() - runs[runs.arm == "C1"].absm.mean())

    runs.to_csv(OUT / "ct_repl_runs.csv", index=False, float_format="%.4f")
    con = pd.DataFrame([
        dict(measure="deg_auc", estimate=auc.estimate, boot_lo=auc.boot_lo, boot_hi=auc.boot_hi, re_lo=auc.re_lo,
             re_hi=auc.re_hi, n=len(pairs)),
        dict(measure="clean", estimate=clean.estimate, boot_lo=clean.boot_lo, boot_hi=clean.boot_hi,
             re_lo=clean.re_lo, re_hi=clean.re_hi, n=len(pairs)),
        dict(measure="abs_mean", estimate=absm, n=len(pairs))])
    con.to_csv(OUT / "ct_repl_contrasts.csv", index=False, float_format="%.4f")
    insert_rows(runs)

    # ---- collapse counts over the earlier CT runs and the replication (arm summaries of make_complete_tables.py)
    g = pd.read_csv(OUT / "glance_summary.csv")
    g = g[g.task == TASK].set_index("arm")
    flat = (int(g.loc["C0", "collapsed"] + g.loc["C0 (repl.)", "collapsed"]),
            int(g.loc["C0", "valid"] + g.loc["C0 (repl.)", "valid"]))
    curved = (int(g.loc["C1", "collapsed"] + g.loc["C1 (repl.)", "collapsed"] + g.loc["H/E", "collapsed"]),
              int(g.loc["C1", "valid"] + g.loc["C1 (repl.)", "valid"] + g.loc["H/E", "valid"]))
    assert abs(g.loc["C1 (repl.)", "auc"] - g.loc["C0 (repl.)", "auc"] - auc.estimate) < 5e-4
    assert flat[0] == 1 and curved[0] == 0, (flat, curved)
    after = {key: v + (0 if key == "invalid" else len(runs)) for key, v in BEFORE.items()}

    print("wrote the replication rows into supp_tab_seeds_lodopab.tex; ct_repl_runs.csv, "
          "ct_repl_contrasts.csv")
    print(f"AUC {auc.estimate:.2f} [{auc.boot_lo:.2f}, {auc.boot_hi:.2f}] ({auc.re_lo:.2f}, {auc.re_hi:.2f}); "
          f"clean {clean.estimate:.2f}; mean PSNR {absm:.2f}; collapse C0 {flat}, C1 and H/E {curved}; runs {after}")
    print("readings:", primary, "| delta_L rule:", rule_b, "/", rule_r)


if __name__ == "__main__":
    main()
