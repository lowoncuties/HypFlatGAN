"""Item 5 (post hoc): Holm adjustment of the r2_mechanism C0-vs-C1 permutation tests.

The family is every C0-vs-C1 test in r2_mechanism/results/m1_c0_vs_c1.csv: 2 tasks x 3 noise levels x
3 measures (gain, mid band, high band) = 18 exact two-sample permutation tests on seed means. Holm is
applied to the full family of 18 and, separately, within each task (9 each). V1 uses
seed_robust_inference.holm; V2 is an independent step-down implementation; both must agree.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common_r2r as cr
from seed_robust_inference import holm


def holm_v2(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p, kind="stable"); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adj[idx] = running
    return adj


def main() -> None:
    t = pd.read_csv(cr.SA / "r2_mechanism/results/m1_c0_vs_c1.csv")
    t["test"] = t.task + "|s" + t.sigma.astype(str) + "|" + t.measure
    p = dict(zip(t.test, t.perm_p))
    v1 = holm(p)
    t["holm_all18"] = t.test.map(v1)
    t["holm_all18_v2"] = holm_v2(t.perm_p.to_numpy())
    assert np.allclose(t.holm_all18, t.holm_all18_v2), "Holm V1/V2 disagree"
    t["holm_within_task"] = np.nan
    for task, g in t.groupby("task"):
        t.loc[g.index, "holm_within_task"] = holm_v2(g.perm_p.to_numpy())
        v1t = holm(dict(zip(g.test, g.perm_p)))
        assert np.allclose(t.loc[g.index, "holm_within_task"], g.test.map(v1t)), "within-task V1/V2 disagree"
    out = t[["task", "sigma", "measure", "diff_c0_minus_c1", "perm_p", "holm_all18", "holm_within_task", "n_c0", "n_c1"]]
    out.to_csv(cr.HERE / "results/holm_mechanism.csv", index=False, float_format="%.4f")
    print(out.to_string(index=False))
    # smallest attainable exact two-sided p for 5 vs 5 and 3 vs 3 label permutations
    from math import comb
    print("min attainable p: 5v5 =", 2 / comb(10, 5), " 3v3 =", 2 / comb(6, 3))


if __name__ == "__main__":
    main()
