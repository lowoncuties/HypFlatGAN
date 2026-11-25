"""Confirmatory LoDoPaB-CT block: C0 (R = 0) vs C1 (R = 1), paired over new seeds 3001-3005.

Protocol: docs/protocol/followup/r1c_confirmatory_ct.md. The script was frozen before any run of the block. The protocol
records the sha256 of the frozen file; this copy differs from it only in where it reads the per-run metrics and the
slice sample, and in this paragraph. It analyses only the ten runs of this block and pools them with no earlier CT run.

No interim looks: unless all ten evaluation outputs are present, the script stops before reading any of them.

Validity (as earlier CT blocks): a run is valid if its mean clean PSNR exceeds the identity map on the fixed
failure-mode slice sample (failure_modes_v1.csv). An invalid run is reported; its pair is dropped from the paired
contrast and no seed is replaced. With fewer than three valid pairs the primary reading is "inconclusive (fewer than
three valid pairs)".

Endpoints and intervals as in the paper (analyse_r1_controls.compare): PSNR averaged within patient (60 units), clean =
Gaussian level 0, degradation AUC over normalized severity; paired crossed bootstrap (official seeds, namespace
"lodopab_ct_exploratory|...|c0_vs_c1_confirmatory_ct") and the crossed random-effects interval.
Orientation: positive favours the first-named arm (C0); for the AUC the estimate is AUC(C1) - AUC(C0), so a negative
value means that C0 degraded more, i.e. curvature carried robustness.

Primary reading (AUC, C0 vs C1):
  bootstrap upper bound < 0 and RE upper bound < 0            -> CONFIRMED: curvature carried part of the robustness
  bootstrap upper bound < 0, RE interval includes 0            -> SUPPORTED BY THE BOOTSTRAP ONLY (not confirmed)
  bootstrap interval includes 0                                -> NOT CONFIRMED
  bootstrap lower bound > 0                                    -> REVERSED (RE agreement reported)
Secondary (delta_L = 2.0 dB curvature rule, each interval): RETAINED if the lower bound > -delta_L and no valid C0 seed
collapses; LOST if the upper bound < -delta_L or at least two valid C0 seeds collapse; otherwise INCONCLUSIVE.
Collapse: below-identity rate > 0.5 at sigma = 75 on the fixed slice sample, replicate 0 (analyse_l0_lodopab).
Descriptive: clean contrast, absolute mean PSNR over sigma > 0, collapse counts with Clopper-Pearson bounds.

Usage: python analyse_ct_confirm.py            (the block; stops unless all ten runs are present)
       python analyse_ct_confirm.py --selftest (reproduces the earlier matched pair C0/C1 seed 1004; no new data read)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import beta

from analyse_l0_lodopab import TASK, collapse_rates, unit_table
from analyse_r1_controls import compare, endpoints

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
SEEDS = (3001, 3002, 3003, 3004, 3005)
DELTA_L = 2.0
PREFIX = {"c0": "lodopab_ct_exploratory_he_followup_r1c_r0_seed",
          "c1": "lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed"}
NAME = "c0_vs_c1_confirmatory_ct"


def path(arm: str, seed: int) -> Path:
    return METRICS / f"{PREFIX[arm]}{seed}_test_metrics.parquet"


def load(arm: str, seeds) -> pd.DataFrame:
    m = pd.concat(pd.read_parquet(path(arm, s)) for s in seeds)
    return m[m.corruption_axis == "gaussian"]


def cp(k: int, n: int) -> str:
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return f"{k}/{n} [{lo:.2f}, {hi:.2f}]"


def identity_psnr() -> float:
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    return float(fm[(fm.task == TASK) & (fm.severity_order == 0)].drop_duplicates("slice").psnr_input.mean())


def primary_reading(r: pd.Series, n_pairs: int) -> str:
    if n_pairs < 3:
        return "INCONCLUSIVE (fewer than three valid pairs)"
    if r.boot_hi < 0:
        return "CONFIRMED: curvature carried part of the robustness" if r.re_hi < 0 else \
               "SUPPORTED BY THE BOOTSTRAP ONLY (RE interval includes 0; not confirmed)"
    if r.boot_lo > 0:
        return "REVERSED" + (" (RE agrees)" if r.re_lo > 0 else " (bootstrap only)")
    return "NOT CONFIRMED (interval includes 0)"


def delta_rule(lo: float, hi: float, n_coll_c0: int) -> str:
    if lo > -DELTA_L and n_coll_c0 == 0:
        return "RETAINED"
    if hi < -DELTA_L or n_coll_c0 >= 2:
        return "LOST"
    return "INCONCLUSIVE"


def selftest() -> None:
    """Reproduce l0_extension_matched.csv (C0 vs C1, seed 1004) with this script's code path."""
    ref = pd.read_csv(HERE / "l0_extension_matched.csv").set_index("endpoint")
    e0, e1 = endpoints(unit_table(load("c0", (1004,)))), endpoints(unit_table(load("c1", (1004,))))
    res = pd.DataFrame(compare(e0, e1, "flat_vs_r1_matched", TASK)).set_index("endpoint")
    for ep in ("clean", "deg_auc"):
        for col in ("estimate", "boot_lo", "boot_hi"):
            assert abs(res.loc[ep, col] - ref.loc[ep, col]) < 1e-4, (ep, col, res.loc[ep, col], ref.loc[ep, col])
    print("selftest passed: reproduces the earlier matched C0/C1 pair (seed 1004):",
          res.loc["deg_auc", ["estimate", "boot_lo", "boot_hi"]].round(4).to_dict())


def main() -> None:
    missing = [path(a, s).name for a in PREFIX for s in SEEDS if not path(a, s).exists()]
    if missing:
        print(f"{len(missing)} of 10 runs not yet present; no analysis before all runs are done (protocol section 4).")
        sys.exit(0)

    ident = identity_psnr()
    data = {a: load(a, SEEDS) for a in PREFIX}
    invalid = {}
    for a, m in data.items():
        clean = unit_table(m).query("severity_order == 0").groupby("seed").psnr_db.mean()
        invalid[a] = sorted(int(s) for s in clean[clean <= ident].index)
        print(f"validity {a}: identity {ident:.2f} dB; seed-mean clean", clean.round(2).to_dict(), "; invalid", invalid[a])
    pairs = [s for s in SEEDS if s not in invalid["c0"] and s not in invalid["c1"]]

    coll = {}
    for a, m in data.items():
        valid = m[~m.seed.isin(invalid[a])]
        c = collapse_rates(valid)
        coll[a] = c[c.arm == "flat"].assign(arm=a)
    n_coll = {a: int((c.below > 0.5).sum()) for a, c in coll.items()}

    e0 = endpoints(unit_table(data["c0"][data["c0"].seed.isin(pairs)]))
    e1 = endpoints(unit_table(data["c1"][data["c1"].seed.isin(pairs)]))
    res = pd.DataFrame(compare(e0, e1, NAME, TASK))
    auc = res[res.endpoint == "deg_auc"].iloc[0]

    absm = {a: unit_table(m[m.seed.isin(pairs)]).query("severity_order > 0").groupby("seed").psnr_db.mean()
            for a, m in data.items()}
    res.to_csv(HERE / "ct_confirm_inference.csv", index=False, float_format="%.4f")
    pd.concat(coll.values()).to_csv(HERE / "ct_confirm_collapse.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print(res.drop(columns=["seeds", "units"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("collapse C0", cp(n_coll["c0"], len(coll["c0"])), "| C1", cp(n_coll["c1"], len(coll["c1"])))
    print("below-identity rate C0", dict(zip(coll["c0"].seed, coll["c0"].below.round(2))),
          "| C1", dict(zip(coll["c1"].seed, coll["c1"].below.round(2))))
    print("absolute mean PSNR over sigma > 0 (seed means): C0", absm["c0"].round(2).to_dict(),
          "| C1", absm["c1"].round(2).to_dict(), f"| difference {absm['c0'].mean() - absm['c1'].mean():.2f} dB")
    print(f"valid pairs: {pairs}")
    print(f"PRIMARY (AUC, C0 vs C1, estimate {auc.estimate:.2f}; bootstrap [{auc.boot_lo:.2f}, {auc.boot_hi:.2f}], "
          f"RE [{auc.re_lo:.2f}, {auc.re_hi:.2f}]): {primary_reading(auc, len(pairs))}")
    print(f"SECONDARY delta_L = {DELTA_L}: bootstrap {delta_rule(auc.boot_lo, auc.boot_hi, n_coll['c0'])}; "
          f"RE {delta_rule(auc.re_lo, auc.re_hi, n_coll['c0'])}")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
