"""Amendment 7a primary analysis, prepared before its last run (post hoc wiring; the reading rule is
fixed in protocols/followups/r1c_amendment7_r2_runs.md).

C0 (LoDoPaB-CT, seeds 1001-1005) - C1 (R = 1, reduced trainer, valid seeds among 1004 and 1006-1011),
degradation AUC and clean PSNR, with test patients paired and seeds unpaired (crossed_unpaired.py).
The script refuses to produce the primary reading until five valid C1 seeds exist, or until the
replacement rule of 7a is exhausted; with --interim it prints a labelled interim table and writes nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import gaussian_endpoints, unit_table, valid_seeds
from crossed_unpaired import unpaired_crossed

TASK = "lodopab_ct_exploratory"
C0_SEEDS = [1001, 1002, 1003, 1004, 1005]


def matrices(arm: str, seeds: list[int], col: str) -> np.ndarray:
    e = gaussian_endpoints(unit_table(TASK, arm))
    e = e[e.index.get_level_values("seed").isin(seeds)]
    return e[col].unstack("unit").sort_index().to_numpy(np.float64)


def run() -> pd.DataFrame:
    c1 = [s for s in valid_seeds(TASK, "c1") if s != 1005]
    rows = []
    for ep, sign in (("clean", 1.0), ("deg_auc", -1.0)):  # positive favours C0
        a, b = sign * matrices("c0", C0_SEEDS, ep), sign * matrices("c1", c1, ep)
        r = unpaired_crossed(a, b, f"{TASK}|mean_within_independent_unit|{ep}|psnr_db|c0_vs_c1_unpaired_a7")
        rows.append(dict(comparison="C0 - C1 (7a)", endpoint=ep, c1_seeds=" ".join(map(str, c1)), **r))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    interim = "--interim" in sys.argv
    n_valid = len([s for s in valid_seeds(TASK, "c1") if s != 1005])
    if n_valid < 5 and not interim:
        sys.exit(f"7a primary analysis not run: {n_valid} valid C1 seeds (target 5); use --interim to inspect")
    t = run()
    print(("INTERIM (not the Amendment 7a reading)\n" if n_valid < 5 else "") + t.to_string(index=False))
    if n_valid >= 5:
        Path("results").mkdir(exist_ok=True)
        t.to_csv("results/a7a_c0_vs_c1.csv", index=False, float_format="%.4f")
