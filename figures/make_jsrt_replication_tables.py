"""Replication on bone suppression (JSRT), C0, C1, E/E and E/E+scal. on new seeds 3001-3005: rows for the supplement.

The replication was fixed before its runs and is analysed on its own (never pooled with the earlier JSRT runs). This
generator imports the analysis script of the replication (analysis/r1_controls/analyse_replication_jsrt.py) and uses
its loaders, validity rule, collapse indicator and readings; it recomputes the contrasts and stops unless it
reproduces analysis/r1_controls/replication_jsrt_inference.csv, the file that script writes.

Writes into tables/:
  supp_tab_seeds_jsrt_a7.tex   the 20 runs are inserted into the per-seed table of the later JSRT runs, as rows
                               "C0 (repl.)" and "C1 (repl.)" at the end of its left half and "E/E (repl.)" and
                               "E/E+scal. (repl.)" at the end of its right half, in the format of the rows around
                               them, with one sentence in the note (idempotent: earlier inserted rows are replaced)
  jsrt_repl_runs.csv, jsrt_repl_arms.csv, jsrt_repl_contrasts.csv   the numbers behind the rows: one row per run, arm
                               summaries over the valid seeds, and the paired contrasts with both intervals;
                               make_supplement_assembled.py takes the rows of the comparisons table from
                               jsrt_repl_contrasts.csv
It also prints the rows and the readings fixed before the runs.
Usage (from the repository root, after figures/make_supplement_tables.py and figures/make_complete_tables.py and
before figures/make_supplement_assembled.py): python figures/make_jsrt_replication_tables.py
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
import analyse_replication_jsrt as rj  # noqa: E402
from analyse_l0_lodopab import unit_table  # noqa: E402
from analyse_r1_controls import collapse, endpoints  # noqa: E402

ARMS = ("c0", "c1", "ee", "ee_scal")
CONTRASTS = (("c0", "c1", "replication C0 vs C1"), ("ee_scal", "ee", "replication E/E+scal. vs E/E"),
             ("ee_scal", "c0", "replication E/E+scal. vs C0"), ("c0", "ee", "replication C0 vs E/E"),
             ("c1", "ee", "replication C1 vs E/E"))
# The sentence of the note follows the one on the added seeds of C0 and C1.
NOTE_AT = "C0 and C1: the five added seeds of each."
NOTE_ADD = ("(repl.): the replication on five new seeds, the same in all four arms, fixed before its runs and not "
            "pooled with the rows above.")


def per_seed(m: pd.DataFrame, label: str) -> pd.DataFrame:
    """Per seed, as in the per-seed tables: clean PSNR, degradation AUC, PSNR at sigma = 75, mean absolute PSNR over
    sigma > 0, and the fraction of test radiographs below the noisy input at sigma = 75."""
    t = unit_table(m)
    e = endpoints(t)
    c = collapse(label, t, task=a.J).set_index("seed").below_identity_sigma75
    return pd.DataFrame({"clean": e.clean.groupby("seed").mean(), "auc": e.deg_auc.groupby("seed").mean(),
                         "p75": t[t.severity_order == 7].groupby("seed").psnr_db.mean(),
                         "absm": t[t.severity_order > 0].groupby("seed").psnr_db.mean(), "below": c})


def row(r) -> str:
    status = r"\textbf{invalid}" if not r.valid else ("collapse" if r.collapse else "no")
    lab = f"{r.arm} (repl.)".replace(". (", ".\\ (")
    return f"{lab} & {r.seed} & {r.clean:.2f} & {r.auc:.2f} & {r.p75:.2f} & {r.below:.2f} & {status}\\\\"


def insert_rows(runs: pd.DataFrame) -> None:
    """Per-seed table of the later JSRT runs: the C0 and C1 rows of the replication close the left half, the E/E and
    E/E+scal. rows the right half."""
    p = OUT / "supp_tab_seeds_jsrt_a7.tex"
    keep = []
    for ln in p.read_text().split("\n"):  # idempotent: drop rows of an earlier call and the space before them
        if "(repl.) & " in ln:
            if keep and keep[-1] == r"\addlinespace[2pt]":
                keep.pop()
            continue
        keep.append(ln)
    ends = [i for i, ln in enumerate(keep) if ln.startswith(r"\bottomrule")]
    assert len(ends) == 2, ends
    for at, labs in ((ends[1], ("E/E", "E/E+scal.")), (ends[0], ("C0", "C1"))):  # right half first: ends[0] stays valid
        block = []
        for lab in labs:
            block += [r"\addlinespace[2pt]"] + [row(r) for r in runs[runs.arm == lab].itertuples()]
        keep[at:at] = block
    text = "\n".join(keep)
    if NOTE_ADD not in text:
        assert text.count(NOTE_AT) == 1, text.count(NOTE_AT)
        text = text.replace(NOTE_AT, NOTE_AT + " " + NOTE_ADD)
    p.write_text(text)


def tex(v: float, sign: bool = False) -> str:
    s = f"{v:+.2f}" if sign else f"{v:.2f}"
    return s.replace("-", "$-$")


def main() -> None:
    ident = a.identity(a.J)
    # The same code reproduces a row of the existing per-seed table (C0, seed 1001: 33.05, 5.14, 20.04, 0.00).
    chk = per_seed(rj.load("c0", (1001,)), "C0").loc[1001]
    assert (f"{chk.clean:.2f}", f"{chk.auc:.2f}", f"{chk.p75:.2f}", f"{chk.below:.2f}") == \
           ("33.05", "5.14", "20.04", "0.00"), chk.to_dict()

    runs, e = [], {}
    for arm in ARMS:
        m = rj.load(arm, rj.SEEDS)
        s = per_seed(m, rj.LABEL[arm])
        for seed in rj.SEEDS:
            r = s.loc[seed]
            runs.append(dict(arm=rj.LABEL[arm], seed=seed, clean=r.clean, auc=r.auc, p75=r.p75, below=r.below,
                             absm=r.absm, valid=bool(r.clean > ident), collapse=bool(r.below > 0.5)))
        ok = [seed for seed in rj.SEEDS if s.loc[seed, "clean"] > ident]
        e[arm] = endpoints(unit_table(m[m.seed.isin(ok)]))
    runs = pd.DataFrame(runs)
    v = runs[runs.valid]
    arms = v.groupby("arm", sort=False).agg(valid=("seed", "size"), collapsed=("collapse", "sum"), auc=("auc", "mean"),
                                            p75=("p75", "mean"), clean=("clean", "mean"), absm=("absm", "mean"))
    arms["trained"] = runs.groupby("arm", sort=False).size()
    arms["collapsed_all"] = runs.groupby("arm", sort=False).collapse.sum()

    ref = pd.read_csv(R1 / "replication_jsrt_inference.csv")
    rows = []
    for x, y, name in CONTRASTS:
        res, shared = rj.paired(e, x, y, name)
        res = res.set_index("endpoint")
        want = ref[ref.comparison == f"{name} {shared}"].set_index("endpoint")
        for ep in ("clean", "deg_auc"):
            for col in ("estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"):
                assert abs(res.loc[ep, col] - want.loc[ep, col]) < 1e-4, (name, ep, col)
        pair = runs[runs.seed.isin(shared)].set_index(["arm", "seed"]).absm
        absm = float(pair[rj.LABEL[x]].mean() - pair[rj.LABEL[y]].mean())
        auc, clean = res.loc["deg_auc"], res.loc["clean"]
        rows.append(dict(contrast=name.replace("replication ", ""), seeds=" ".join(map(str, shared)), n=len(shared),
                         auc=auc.estimate, auc_boot_lo=auc.boot_lo, auc_boot_hi=auc.boot_hi, auc_re_lo=auc.re_lo,
                         auc_re_hi=auc.re_hi, abs_mean=absm, clean=clean.estimate, clean_boot_lo=clean.boot_lo,
                         clean_boot_hi=clean.boot_hi, clean_re_lo=clean.re_lo, clean_re_hi=clean.re_hi))
    con = pd.DataFrame(rows).set_index("contrast")
    k = {arm: int(arms.loc[rj.LABEL[arm], "collapsed"]) for arm in ARMS}
    n = {arm: int(arms.loc[rj.LABEL[arm], "valid"]) for arm in ARMS}

    class Auc:
        def __init__(self, r):
            self.boot_lo, self.re_lo = r.auc_boot_lo, r.auc_re_lo

    c01, cse = con.loc["C0 vs C1"], con.loc["E/E+scal. vs E/E"]
    readings = {"R1 curvature not needed (C0 vs C1)": rj.reading_r1(Auc(c01), int(c01.n), k["c0"]),
                "R1, rule of the paper on the bootstrap interval": a.rule(c01.auc_boot_lo, c01.auc_boot_hi, k["c0"], rj.DELTA),
                "R1, rule of the paper on the random-effects interval": a.rule(c01.auc_re_lo, c01.auc_re_hi, k["c0"], rj.DELTA),
                "R2 the Euclidean generator collapses (E/E)": rj.reading_r2(k["ee"], n["ee"]),
                "R3 the down-scaling alone protects E/E (E/E+scal. vs E/E)": rj.reading_r3(Auc(cse), int(cse.n), k["ee_scal"])}
    assert list(readings.values()) == ["NOT RESOLVED", "retained", "inconclusive", "NOT RESOLVED", "NOT RESOLVED"], \
        readings
    runs.to_csv(OUT / "jsrt_repl_runs.csv", index=False, float_format="%.4f")
    arms.to_csv(OUT / "jsrt_repl_arms.csv", float_format="%.4f")
    con.assign(reading="").to_csv(OUT / "jsrt_repl_contrasts.csv", float_format="%.4f")
    insert_rows(runs)

    # ---- the rows of the complete arm table (arm summaries of make_complete_tables.py) are these arm summaries
    g = pd.read_csv(OUT / "glance_summary.csv")
    g = g[g.task == a.J].set_index("arm")
    for lab, r in arms.iterrows():
        s = g.loc[f"{lab} (repl.)".replace(". (", ".\\ (")]
        assert (int(s.valid), int(s.total), int(s.collapsed)) == (int(r.valid), int(r.trained), int(r.collapsed)), lab
        assert max(abs(s.auc - r.auc), abs(s.p75 - r.p75), abs(s.clean - r.clean)) < 5e-4, lab

    print(f"identity map {ident:.2f} dB\n--- per-seed rows")
    for r in runs.itertuples():
        print(row(r))
    print("--- arm rows (valid seeds)")
    for lab, r in arms.iterrows():
        seeds = f"{r.valid:.0f}" if r.valid == r.trained else f"{r.valid:.0f} of {r.trained:.0f}"
        print(f"{lab} (repl.) & {seeds} & {r.collapsed:.0f}/{r.valid:.0f} & {r.auc:.2f} & {r.p75:.1f} & {r.clean:.2f}"
              f"   | abs mean {r.absm:.2f} | collapsed of all trained {r.collapsed_all:.0f}/{r.trained:.0f}")
    print("--- comparison rows")
    for name, r in con.iterrows():
        print(f"JSRT & {name} (replication) & {tex(r.auc, True)} & [{tex(r.auc_boot_lo)}, {tex(r.auc_boot_hi)}] & "
              f"({tex(r.auc_re_lo)}, {tex(r.auc_re_hi)}) & -- & {tex(r.abs_mean, True)} & {tex(r.clean, True)} & "
              f"[{tex(r.clean_boot_lo)}, {tex(r.clean_boot_hi)}] & ({tex(r.clean_re_lo)}, {tex(r.clean_re_hi)}) & "
              f"{r.n:.0f}\\\\   % seeds {r.seeds}")
    print("--- readings")
    for name, val in readings.items():
        print(f"{name}: {val}")


if __name__ == "__main__":
    main()
