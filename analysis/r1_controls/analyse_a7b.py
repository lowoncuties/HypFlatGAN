"""Amendment 7b (protocols/followups/r1c_amendment7_r2_runs.md; Deviation 4): JSRT seed extension.

C0 (R = 0) and C1 (R = 1, reduced-form trainer), seeds 1001-1008. Validity (section 5.1) per run;
invalid runs are reported and excluded, with no replacement. Primary: C0 - C1, paired crossed
bootstrap over the shared seeds; C0 - H/E and C0 - E/E paired over the shared seeds 1001-1003,
with the unpaired crossed version over all valid C0 seeds as sensitivity (Deviation 4). Reading:
curvature rule at delta = 1.9 dB (collapse condition over all C0 seeds), sensitivity at 1.1 dB;
a conclusion is unqualified only where the random-effects interval agrees (Deviation 4).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

import analyse_ablations as ab
from analyse_r1_controls import collapse, compare, endpoints, unit_table_confirmatory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "r2_sensitivity"))
from crossed_unpaired import unpaired_crossed  # noqa: E402

ab.SEEDS = tuple(range(1001, 1009))
DELTA, DELTA_SENS = 1.9, 1.1


def cp(k: int, n: int) -> str:
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return f"{k}/{n} [{lo:.2f}, {hi:.2f}]"


def rule(lo: float, hi: float, n_coll: int, delta: float) -> str:
    if lo > -delta and n_coll == 0:
        return "retained"
    if hi < -delta or n_coll >= 2:
        return "lost"
    return "inconclusive"


def matrix(e: pd.DataFrame, ep: str) -> np.ndarray:
    return e[ep].unstack(level=-1).sort_index(axis=1).to_numpy()


def main() -> None:
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    ident = fm[(fm.task == "jsrt_bone") & (fm.severity_order == 0)].drop_duplicates("slice").psnr_input.mean()
    tabs = {"c0": ab.unit_table("r0"), "c1": ab.unit_table("r1reduced")}
    for k, t in tabs.items():
        clean = t[t.severity_order == 0].groupby("seed").psnr_db.mean()
        bad = clean[clean <= ident].index.tolist()
        print(f"validity {k}: identity {ident:.2f} dB; clean {clean.round(2).to_dict()}; invalid {bad}")
        tabs[k] = t[~t.seed.isin(bad)]
    tabs["he"], tabs["ee"] = unit_table_confirmatory("he"), unit_table_confirmatory("ee")
    e = {k: endpoints(t) for k, t in tabs.items()}
    col = pd.concat([collapse(k, t) for k, t in tabs.items()])
    n = col.assign(c=col.below_identity_sigma75 > 0.5).groupby("arm").c.agg(["sum", "count"]).astype(int)
    shared = sorted(set(e["c0"].index.get_level_values("seed")) & set(e["c1"].index.get_level_values("seed")))
    s3 = [1001, 1002, 1003]
    rows = compare(e["c0"].loc[shared], e["c1"].loc[shared], "a7b_c0_vs_c1")
    rows += compare(e["c0"].loc[s3], e["he"], "a7b_c0_vs_he_shared")
    rows += compare(e["c0"].loc[s3], e["ee"], "a7b_c0_vs_ee_shared")
    for other in ("he", "ee"):
        for ep, sign in (("clean", 1.0), ("deg_auc", -1.0)):
            r = unpaired_crossed(sign * matrix(e["c0"], ep), sign * matrix(e[other], ep),
                                 f"jsrt_bone|{ep}|c0_vs_{other}_unpaired_a7b")
            rows.append(dict(comparison=f"a7b_c0_vs_{other}_unpaired_all_c0", endpoint=ep, **r))
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "a7b_inference.csv", index=False, float_format="%.4f")
    col.to_csv(HERE / "a7b_collapse.csv", index=False, float_format="%.4f")
    print("seed-mean AUC:", {k: e[k].deg_auc.groupby("seed").mean().round(2).to_dict() for k in e})
    print("below-identity at sigma 75:", col.pivot(index="arm", columns="seed", values="below_identity_sigma75").round(2).to_dict("index"))
    print("collapse:", {a: cp(int(n.loc[a, "sum"]), int(n.loc[a, "count"])) for a in n.index})
    keep = [c for c in ("comparison", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi") if c in res]
    print(res[keep].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    k_c0 = int(n.loc["c0", "sum"])
    for name in ("a7b_c0_vs_c1", "a7b_c0_vs_he_shared"):
        r = res[(res.comparison == name) & (res.endpoint == "deg_auc")].iloc[0]
        print(f"{name}: delta 1.9 boot {rule(r.boot_lo, r.boot_hi, k_c0, DELTA)}, RE {rule(r.re_lo, r.re_hi, k_c0, DELTA)}; "
              f"delta 1.1 boot {rule(r.boot_lo, r.boot_hi, k_c0, DELTA_SENS)}, RE {rule(r.re_lo, r.re_hi, k_c0, DELTA_SENS)}")


if __name__ == "__main__":
    main()
