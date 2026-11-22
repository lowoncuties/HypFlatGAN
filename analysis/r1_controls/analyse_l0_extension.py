"""Amendment 4 (protocols/followups/r1c_amendment4_lodopab_extra_seeds.md): extra LoDoPaB-CT seeds.

Post hoc, exploratory. Flat L0 seeds 1001-1005 (R = 0) and matched L1 seeds 1004-1005 (R = 1,
same reduced-form trainer); L1-1005 fails the validity criterion and is replaced by L1-1006
(r1c_deviations.md, Deviation 3), which has no flat partner. Collapse indicator as in analyse_l0_lodopab.py (below-identity rate
> 0.5 at sigma = 75 on the fixed 5-slice-per-patient sample, replicate 0). Counts: k_F over the 5
flat seeds; k_H over H/E 1001-1003 (original implementation, failure_modes_v1.csv) and the valid
L1 seeds of 1004-1006. Readings fixed in Amendment 4: flat-specific (k_H = 0, k_F >= 2); rare, not attributed
(k_H = 0, k_F = 1); not flat-specific (k_H >= 1, k_F <= k_H + 1); more frequent without curvature
(k_H >= 1, k_F >= k_H + 2). Secondary: L0 - L1 on seeds 1004-1005 as matched pairs (paired crossed
bootstrap over 2 seeds, descriptive); L1 against H/E by mean. Exact Clopper-Pearson 95% bounds.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from scipy.stats import beta

from analyse_l0_lodopab import TASK, collapse_rates, load_flat, unit_table
from analyse_r1_controls import compare, endpoints, unit_table_confirmatory

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))


def cp(k: int, n: int) -> str:
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return f"{k}/{n} [{lo:.2f}, {hi:.2f}]"


def main() -> None:
    flat = load_flat((1001, 1002, 1003, 1004, 1005))
    l1 = pd.concat(pd.read_parquet(METRICS / f"lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed{s}_test_metrics.parquet")
                   for s in (1004, 1005, 1006, 1007, 1008, 1009) if (METRICS / f"lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed{s}_test_metrics.parquet").exists())
    l1 = l1[l1.corruption_axis == "gaussian"]
    # Validity (protocol section 5.1): clean PSNR must exceed the identity map; invalid runs are
    # reported and excluded from the collapse counts.
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    ident = fm[(fm.task == TASK) & (fm.severity_order == 0)].drop_duplicates("slice").psnr_input.mean()
    for name, m in (("flat", flat), ("R=1", l1)):
        clean = unit_table(m).query("severity_order == 0").groupby("seed").psnr_db.mean()
        bad = clean[clean <= ident]
        print(f"validity {name}: identity {ident:.2f} dB; invalid seeds", bad.round(2).to_dict())
        if name == "R=1":
            l1 = l1[~l1.seed.isin(bad.index)]
        else:
            flat = flat[~flat.seed.isin(bad.index)]
    cf = collapse_rates(flat)
    c1 = collapse_rates(l1)
    he = cf[cf.arm == "he"]
    k_f = int((cf[cf.arm == "flat"].below > 0.5).sum()); n_f = int((cf.arm == "flat").sum())
    k_h = int((he.below > 0.5).sum()) + int((c1[c1.arm == "flat"].below > 0.5).sum())
    n_h = len(he) + int((c1.arm == "flat").sum())
    if k_h == 0:
        reading = "FLAT-SPECIFIC" if k_f >= 2 else "RARE, NOT ATTRIBUTED" if k_f == 1 else "NO COLLAPSE"
    else:
        reading = "NOT FLAT-SPECIFIC" if k_f <= k_h + 1 else "MORE FREQUENT WITHOUT CURVATURE"
    e_f, e_1 = endpoints(unit_table(flat)), endpoints(unit_table(l1))
    shared = sorted(set(e_1.index.get_level_values("seed")) & {1004, 1005})
    pair = pd.DataFrame(compare(e_f.loc[shared], e_1.loc[shared], "flat_vs_r1_matched", TASK))  # matched seeds only
    e_he = endpoints(unit_table_confirmatory("he", TASK))
    s75 = lambda m: unit_table(m).query("severity_order == 7").groupby("seed").psnr_db.mean().round(1).to_dict()  # noqa: E731
    pair.to_csv(HERE / "l0_extension_matched.csv", index=False, float_format="%.4f")
    pd.concat([cf.assign(source="flat+original"), c1.replace({"arm": {"flat": "r1"}}).assign(source="r1")]).to_csv(
        HERE / "l0_extension_collapse.csv", index=False, float_format="%.4f")
    print(f"collapse counts: flat k_F = {cp(k_f, n_f)}; curvature k_H = {cp(k_h, n_h)} -> {reading}")
    print("below-input rate flat:", dict(zip(cf[cf.arm == 'flat'].seed, cf[cf.arm == 'flat'].below.round(2))),
          "| R=1:", dict(zip(c1[c1.arm == 'flat'].seed, c1[c1.arm == 'flat'].below.round(2))))
    print("PSNR at sigma 75: flat", s75(flat), "| R=1", s75(l1))
    print("seed-mean AUC: flat", e_f.deg_auc.groupby('seed').mean().round(2).to_dict(), "| R=1",
          e_1.deg_auc.groupby('seed').mean().round(2).to_dict(), "| H/E", e_he.deg_auc.groupby('seed').mean().round(2).to_dict())
    print("seed-mean clean: R=1", e_1.clean.groupby('seed').mean().round(2).to_dict(), "| H/E", e_he.clean.groupby('seed').mean().round(2).to_dict())
    print(pair.drop(columns=["seeds", "units"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
