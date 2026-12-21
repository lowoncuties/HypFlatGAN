"""Down-scaling test on low-dose CT (LoDoPaB-CT), E/E and E/E+scal. on seeds 3001-3005: rows for the supplement.

The test was fixed before its runs and is analysed on its own (never pooled with the earlier CT runs). Its two arms
are trained on the seeds of the paired replication, whose C0 and C1 runs serve as reference arms. This generator
imports the analysis script of the test (analysis/r1_controls/analyse_downscaling_ct.py) and uses its loaders,
validity rule, collapse indicator and readings; it recomputes the contrasts and stops unless it reproduces
analysis/r1_controls/downscaling_ct_inference.csv, the file that script writes.

Writes into tables/:
  supp_tab_seeds_lodopab.tex   the ten runs are inserted into panel (a) of the per-seed LoDoPaB-CT table, as rows
                               "E/E" (seeds 3001-3005) after the rows "C0 (repl.)" in its left half and "E/E+scal."
                               after the rows "C1 (repl.)" in its right half, in the format of the rows around them,
                               with one sentence in the note (idempotent: earlier inserted rows are replaced)
  ct_downscaling_runs.csv, ct_downscaling_arms.csv, ct_downscaling_contrasts.csv   the numbers behind the rows: one
                               row per new run, arm summaries over the valid seeds (the two new arms and the two
                               reference arms), and the paired contrasts with both intervals;
                               make_supplement_assembled.py takes the rows of the comparisons table from
                               ct_downscaling_contrasts.csv
It also prints the rows and the readings fixed before the runs.
Usage (from the repository root, after figures/make_complete_tables.py and figures/make_ct_replication_tables.py and
before figures/make_supplement_assembled.py): python figures/make_ct_downscaling_tables.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tables"
SA = REPO / "analysis"
R1 = SA / "r1_controls"
sys.path[:0] = [str(R1), str(SA)]

import analyse_a7cdf as a  # noqa: E402
import analyse_downscaling_ct as dc  # noqa: E402
from analyse_l0_lodopab import collapse_rates, unit_table  # noqa: E402
from analyse_r1_controls import endpoints  # noqa: E402

ARMS = ("ee", "ee_scal", "c0", "c1")
# Arm labels of the complete arm table (make_complete_tables.py), to check the arm summaries against it.
GLANCE = {"ee": "E/E (new seeds)", "ee_scal": "E/E+scal.", "c0": "C0 (repl.)", "c1": "C1 (repl.)"}
# The rows of each new arm follow the rows of the replication in the same half of the panel.
AFTER = (("E/E", "C0 (repl.) & "), ("E/E+scal.", "C1 (repl.) & "))
# The sentence of the note follows the one on the replication.
NOTE_AT = ("C0 (repl.) and C1 (repl.): the paired replication on new seeds, the same in both arms, fixed before its "
           "runs and not pooled with the rows above.")
NOTE_ADD = ("E/E seeds 3001--3005 and E/E+scal.: the test of the down-scaling on the seeds of the replication, fixed "
            "before its runs and not pooled with the rows above.")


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


def row(r) -> str:
    status = r"\textbf{invalid}" if not r.valid else ("collapse" if r.collapse else "no")
    return f"{r.arm} & {r.seed} & {r.clean:.2f} & {r.auc:.2f} & {r.p75:.2f} & {r.below:.2f} & {status}\\\\"


def insert_rows(runs: pd.DataFrame) -> None:
    """Panel (a) of the per-seed table: the E/E rows follow the C0 rows of the replication (left half), the
    E/E+scal. rows the C1 rows of the replication (right half)."""
    p = OUT / "supp_tab_seeds_lodopab.tex"
    lines = p.read_text().split("\n")
    end_a = next(i for i, ln in enumerate(lines) if "(b) DIV2K and fastMRI" in ln)
    mine = tuple(f"{lab} & {seed} & " for lab, _ in AFTER for seed in dc.SEEDS)
    keep = []
    for i, ln in enumerate(lines):  # idempotent: drop rows of an earlier call and the space before them
        if i < end_a and ln.startswith(mine):
            if keep and keep[-1] == r"\addlinespace[2pt]":
                keep.pop()
            continue
        keep.append(ln)
    lines = keep
    end_a = next(i for i, ln in enumerate(lines) if "(b) DIV2K and fastMRI" in ln)
    for lab, after in AFTER:
        at = max(i for i, ln in enumerate(lines[:end_a]) if ln.startswith(after)) + 1
        assert lines[at].startswith(r"\bottomrule"), lines[at]
        block = [r"\addlinespace[2pt]"] + [row(r) for r in runs[runs.arm == lab].itertuples()]
        lines[at:at] = block
        end_a += len(block)
    text = "\n".join(lines)
    if NOTE_ADD not in text:
        assert text.count(NOTE_AT) == 1, text.count(NOTE_AT)
        text = text.replace(NOTE_AT, NOTE_AT + " " + NOTE_ADD)
    p.write_text(text)


def tex(v: float, sign: bool = False) -> str:
    s = f"{v:+.2f}" if sign else f"{v:.2f}"
    return s.replace("-", "$-$")


def main() -> None:
    ident = a.identity(dc.C)
    # The same code reproduces a row of the existing per-seed table (C0 (repl.), seed 3001: 34.89, 7.92, 15.50, 0.00).
    chk = per_seed(dc.load("c0", (3001,))).loc[3001]
    assert (f"{chk.clean:.2f}", f"{chk.auc:.2f}", f"{chk.p75:.2f}", f"{chk.below:.2f}") == \
           ("34.89", "7.92", "15.50", "0.00"), chk.to_dict()

    runs, e = [], {}
    for arm in ARMS:
        m = dc.load(arm, dc.SEEDS)
        s = per_seed(m)
        for seed in dc.SEEDS:
            r = s.loc[seed]
            runs.append(dict(arm=dc.LABEL[arm], seed=seed, clean=r.clean, auc=r.auc, p75=r.p75, below=r.below,
                             absm=r.absm, valid=bool(r.clean > ident), collapse=bool(r.below > 0.5)))
        ok = [seed for seed in dc.SEEDS if s.loc[seed, "clean"] > ident]
        e[arm] = endpoints(unit_table(m[m.seed.isin(ok)]))
    runs = pd.DataFrame(runs)
    v = runs[runs.valid]
    arms = v.groupby("arm", sort=False).agg(valid=("seed", "size"), collapsed=("collapse", "sum"), auc=("auc", "mean"),
                                            p75=("p75", "mean"), clean=("clean", "mean"), absm=("absm", "mean"))
    arms["trained"] = runs.groupby("arm", sort=False).size()
    arms["collapsed_all"] = runs.groupby("arm", sort=False).collapse.sum()

    ref = pd.read_csv(R1 / "downscaling_ct_inference.csv")
    rows = []
    for x, y, name in dc.CONTRASTS:
        res, shared = dc.paired(e, x, y, name)
        res = res.set_index("endpoint")
        want = ref[ref.comparison == f"{name} {shared}"].set_index("endpoint")
        for ep in ("clean", "deg_auc"):
            for col in ("estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"):
                assert abs(res.loc[ep, col] - want.loc[ep, col]) < 1e-4, (name, ep, col)
        pair = runs[runs.seed.isin(shared)].set_index(["arm", "seed"]).absm
        absm = float(pair[dc.LABEL[x]].mean() - pair[dc.LABEL[y]].mean())
        auc, clean = res.loc["deg_auc"], res.loc["clean"]
        rows.append(dict(contrast=name.replace("downscaling_ct ", ""), seeds=" ".join(map(str, shared)), n=len(shared),
                         auc=auc.estimate, auc_boot_lo=auc.boot_lo, auc_boot_hi=auc.boot_hi, auc_re_lo=auc.re_lo,
                         auc_re_hi=auc.re_hi, abs_mean=absm, clean=clean.estimate, clean_boot_lo=clean.boot_lo,
                         clean_boot_hi=clean.boot_hi, clean_re_lo=clean.re_lo, clean_re_hi=clean.re_hi))
    con = pd.DataFrame(rows).set_index("contrast")
    k = int(arms.loc[dc.LABEL["ee_scal"], "collapsed"])
    d1, d2 = con.loc["E/E+scal. vs E/E"], con.loc["E/E+scal. vs C0"]
    readings = {"D1 the down-scaling alone protects E/E (E/E+scal. vs E/E), bootstrap interval":
                dc.reading_d1(d1.auc_boot_lo, d1.auc_boot_hi, int(d1.n), k),
                "D1, random-effects interval": dc.reading_d1(d1.auc_re_lo, d1.auc_re_hi, int(d1.n), k),
                "D2 E/E+scal. keeps the robustness of the flat network (E/E+scal. vs C0), bootstrap interval":
                dc.reading_d2(d2.auc_boot_lo, d2.auc_boot_hi, int(d2.n), k),
                "D2, random-effects interval": dc.reading_d2(d2.auc_re_lo, d2.auc_re_hi, int(d2.n), k)}
    assert list(readings.values()) == ["UNDECIDED"] * 4, readings
    con["reading_boot"], con["reading_re"] = "", ""
    con.loc[d1.name, ["reading_boot", "reading_re"]] = list(readings.values())[:2]
    con.loc[d2.name, ["reading_boot", "reading_re"]] = list(readings.values())[2:]
    new = runs[runs.arm.isin([dc.LABEL[arm] for arm in dc.NEW])]
    new.to_csv(OUT / "ct_downscaling_runs.csv", index=False, float_format="%.4f")
    arms.to_csv(OUT / "ct_downscaling_arms.csv", float_format="%.4f")
    con.to_csv(OUT / "ct_downscaling_contrasts.csv", float_format="%.4f")
    insert_rows(new)

    # ---- the rows of the complete arm table (arm summaries of make_complete_tables.py) are these arm summaries
    g = pd.read_csv(OUT / "glance_summary.csv")
    g = g[g.task == dc.C].set_index("arm")
    for arm in ARMS:
        r, s = arms.loc[dc.LABEL[arm]], g.loc[GLANCE[arm]]
        assert (int(s.valid), int(s.total), int(s.collapsed)) == (int(r.valid), int(r.trained), int(r.collapsed)), arm
        assert max(abs(s.auc - r.auc), abs(s.p75 - r.p75), abs(s.clean - r.clean)) < 5e-4, arm

    print(f"identity map {ident:.2f} dB\n--- per-seed rows")
    for r in new.itertuples():
        print(row(r))
    print("--- arm rows (valid seeds)")
    for lab, r in arms.iterrows():
        seeds = f"{r.valid:.0f}" if r.valid == r.trained else f"{r.valid:.0f} of {r.trained:.0f}"
        print(f"{lab} & {seeds} & {r.collapsed:.0f}/{r.valid:.0f} & {r.auc:.2f} & {r.p75:.1f} & {r.clean:.2f}"
              f"   | abs mean {r.absm:.2f} | collapsed of all trained {r.collapsed_all:.0f}/{r.trained:.0f}")
    print("--- comparison rows")
    for name, r in con.iterrows():
        print(f"LoDoPaB-CT & {name} (new seeds) & {tex(r.auc, True)} & [{tex(r.auc_boot_lo)}, {tex(r.auc_boot_hi)}] & "
              f"({tex(r.auc_re_lo)}, {tex(r.auc_re_hi)}) & -- & {tex(r.abs_mean, True)} & {tex(r.clean, True)} & "
              f"[{tex(r.clean_boot_lo)}, {tex(r.clean_boot_hi)}] & ({tex(r.clean_re_lo)}, {tex(r.clean_re_hi)}) & "
              f"{r.n:.0f}\\\\   % seeds {r.seeds}")
    print("--- readings")
    for name, val in readings.items():
        print(f"{name}: {val}")


if __name__ == "__main__":
    main()
