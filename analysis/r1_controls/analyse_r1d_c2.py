"""R1-D (H/E + noise augmentation, reduced form R = 1) and C2 (flat endpoint R = 0 on DIV2K), 3 seeds each.

Post hoc follow-ups, protocol protocols/followups/r1c_flat_endpoint_radial_sweep_v1.md: section 7 (Amendment 1,
R1-D) and section 5.5 (C2, descriptive, no directional hypothesis). Inputs: the evaluator's test_metrics.parquet per
run (copied to data/metrics/, sha256 equal to the server copies). Endpoints, intervals and the collapse indicator are
those of analyse_r1_controls.py, reused unchanged. Orientation: positive favours the first-named arm.
R1-D readings (delta = 1.9 AUC): Complementary if the R1-D - R1-A AUC interval lies above 0 and the clean PSNR
interval lies above -0.20 dB; Subsumed if the AUC interval lies within +-delta or entirely below 0; else Inconclusive.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from analyse_r1_controls import collapse, compare, endpoints, unit_table_confirmatory, unit_table_followup

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
DELTA = 1.9
SEEDS = (1001, 1002, 1003)


def unit_table(prefix: str) -> pd.DataFrame:
    m = pd.concat(pd.read_parquet(METRICS / f"{prefix}{s}_test_metrics.parquet") for s in SEEDS)
    m = m[m.corruption_axis == "gaussian"]
    return (m.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
             .agg(psnr_db=("psnr_db", "mean"), normalized_severity=("normalized_severity", "first")))


def row(res: pd.DataFrame, name: str, ep: str) -> pd.Series:
    return res[(res.comparison == name) & (res.endpoint == ep)].iloc[0]


def main() -> None:
    # R1-D: the 2x2 on JSRT.
    d, a = unit_table("jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed"), unit_table_followup("noiseaug")
    ee, he = unit_table_confirmatory("ee"), unit_table_confirmatory("he")
    e_d, e_a, e_ee, e_he = endpoints(d), endpoints(a), endpoints(ee), endpoints(he)
    res = pd.DataFrame(compare(e_d, e_a, "heaug_vs_eeaug") + compare(e_d, e_he, "heaug_vs_he")
                       + compare(e_d, e_ee, "heaug_vs_ee") + compare(e_he, e_ee, "he_vs_ee"))
    col = pd.concat([collapse("he+aug (R1-D)", d), collapse("ee+aug (R1-A)", a)])
    auc, clean = row(res, "heaug_vs_eeaug", "deg_auc"), row(res, "heaug_vs_eeaug", "clean")
    if auc.boot_lo > 0 and clean.boot_lo > -0.20:
        reading = "COMPLEMENTARY"
    elif (auc.boot_lo > -DELTA and auc.boot_hi < DELTA) or auc.boot_hi < 0:
        reading = "SUBSUMED"
    else:
        reading = "INCONCLUSIVE"
    inter = auc.estimate - row(res, "he_vs_ee", "deg_auc").estimate

    # C2: flat endpoint on DIV2K, descriptive against both original arms.
    c2 = unit_table("div2k_he_followup_r1c_r0_seed")
    ee2, he2 = unit_table_confirmatory("ee", "div2k"), unit_table_confirmatory("he", "div2k")
    e_c2, e_ee2, e_he2 = endpoints(c2), endpoints(ee2), endpoints(he2)
    res2 = pd.DataFrame(compare(e_c2, e_he2, "flat_vs_he", "div2k") + compare(e_c2, e_ee2, "flat_vs_ee", "div2k")
                        + compare(e_he2, e_ee2, "he_vs_ee", "div2k"))
    col2 = pd.concat([collapse(arm, t, "div2k") for arm, t in (("flat (C2)", c2), ("he", he2), ("ee", ee2))])

    out = pd.concat([res.assign(dataset="jsrt_bone"), res2.assign(dataset="div2k")])
    out.to_csv(HERE / "r1d_c2_inference.csv", index=False, float_format="%.4f")
    pd.concat([col.assign(dataset="jsrt_bone"), col2.assign(dataset="div2k")]).to_csv(
        HERE / "r1d_c2_collapse.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    fmt = lambda v: f"{v:.2f}"  # noqa: E731
    print(out.drop(columns=["seeds", "units", "re_df"]).to_string(index=False, float_format=fmt))
    for c in (col, col2):
        print(c.pivot(index="arm", columns="seed", values="below_identity_sigma75").to_string(float_format=fmt))
    print(f"R1-D - R1-A AUC [{auc.boot_lo:.2f}, {auc.boot_hi:.2f}] (RE [{auc.re_lo:.2f}, {auc.re_hi:.2f}]), clean "
          f"[{clean.boot_lo:.2f}, {clean.boot_hi:.2f}] -> {reading}; interaction (descriptive) {inter:+.2f}")


if __name__ == "__main__":
    main()
