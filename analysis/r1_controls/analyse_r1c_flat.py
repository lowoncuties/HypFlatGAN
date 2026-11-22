"""R1-C C0: exact flat endpoint F~_0 (reduced-form trainer, R = 0) on JSRT, 3 seeds, vs the confirmatory arms.

Post hoc follow-up, protocol protocols/followups/r1c_flat_endpoint_radial_sweep_v1.md (sections 4, 5.1, 5.3).
Inputs: the evaluator's test_metrics.parquet per flat seed (copied to data/metrics/, sha256 equal to the server
copies). Endpoints, intervals and the collapse indicator are those of analyse_r1_controls.py, reused unchanged;
bootstrap namespaces are extended with "flat_vs_he" / "flat_vs_ee". Orientation: positive favours the flat model.
Decision (section 5.3, delta = 1.9 AUC): Retained if the bootstrap interval for flat - H/E lies above -delta and
no seed collapses; Lost if it lies below -delta or >= 2 of 3 seeds collapse; otherwise Inconclusive.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from analyse_r1_controls import collapse, compare, endpoints, unit_table_confirmatory

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
DELTA = 1.9
SEEDS = (1001, 1002, 1003)


def unit_table_flat() -> pd.DataFrame:
    m = pd.concat(pd.read_parquet(METRICS / f"jsrt_bone_he_followup_r1c_r0_fold0_seed{s}_test_metrics.parquet")
                  for s in SEEDS)
    m = m[m.corruption_axis == "gaussian"]
    return (m.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
             .agg(psnr_db=("psnr_db", "mean"), normalized_severity=("normalized_severity", "first")))


def c1_check() -> None:
    """Section 5.2: C1 (reduced form, R = 1) - H/E, seed 1001, AUC within +-delta and no collapse."""
    m = pd.read_parquet(METRICS / "jsrt_bone_he_followup_r1c_r1reduced_fold0_seed1001_test_metrics.parquet")
    m = m[m.corruption_axis == "gaussian"]
    c1 = (m.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
           .agg(psnr_db=("psnr_db", "mean"), normalized_severity=("normalized_severity", "first")))
    he = unit_table_confirmatory("he")
    e_c1, e_he = endpoints(c1), endpoints(he)
    e_he1 = e_he.loc[[1001]]
    assert e_c1.index.equals(e_he1.index), "C1 and H/E seed 1001 are not paired"
    d_auc = float((e_he1.deg_auc - e_c1.deg_auc).mean())  # positive favours C1
    d_clean = float((e_c1.clean - e_he1.clean).mean())
    below = float(collapse("c1", c1).below_identity_sigma75.iloc[0])
    he_seed_auc = e_he.deg_auc.groupby("seed").mean()
    ok = abs(d_auc) <= DELTA and below <= 0.5
    print(f"C1 check: C1 - H/E (seed 1001) AUC {d_auc:+.2f} (oriented, positive favours C1), clean {d_clean:+.2f} dB, "
          f"below-identity at sigma 75 {below:.2f}; H/E AUC by seed " + " ".join(f"{v:.2f}" for v in he_seed_auc)
          + f" -> {'PASS' if ok else 'FAIL'}")


def main() -> None:
    flat, ee, he = unit_table_flat(), unit_table_confirmatory("ee"), unit_table_confirmatory("he")
    e_flat, e_ee, e_he = endpoints(flat), endpoints(ee), endpoints(he)
    assert e_flat.index.equals(e_he.index), "flat and H/E unit tables are not paired"
    res = pd.DataFrame(compare(e_flat, e_he, "flat_vs_he") + compare(e_flat, e_ee, "flat_vs_ee"))
    col = pd.concat([collapse("flat", flat), collapse("he (confirmatory)", he), collapse("ee (confirmatory)", ee)])

    # Validity 5.1: clean PSNR above the identity map (input radiograph vs target, failure_modes_v1.csv).
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    ident = fm[(fm.task == "jsrt_bone") & (fm.severity_order == 0)].drop_duplicates("slice").psnr_input.mean()
    clean = e_flat.clean.groupby("seed").mean()

    auc = res[(res.comparison == "flat_vs_he") & (res.endpoint == "deg_auc")].iloc[0]
    n_coll = int((col[col.arm == "flat"].below_identity_sigma75 > 0.5).sum())
    if auc.boot_lo > -DELTA and n_coll == 0:
        reading = "RETAINED" + (" (equivalent)" if auc.boot_hi < DELTA else "")
    elif auc.boot_hi < -DELTA or n_coll >= 2:
        reading = "LOST"
    else:
        reading = "INCONCLUSIVE"

    res.to_csv(HERE / "r1c_flat_inference.csv", index=False, float_format="%.4f")
    col.to_csv(HERE / "r1c_flat_collapse.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(res.drop(columns=["seeds", "units"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(col.pivot(index="arm", columns="seed", values="below_identity_sigma75").to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"validity: identity clean PSNR {ident:.2f} dB; flat clean per seed "
          + " ".join(f"{v:.2f}" for v in clean) + f" -> {'PASS' if (clean > ident).all() else 'FAIL'}")
    print(f"flat - H/E AUC interval [{auc.boot_lo:.2f}, {auc.boot_hi:.2f}] (RE [{auc.re_lo:.2f}, {auc.re_hi:.2f}]); "
          f"collapsed seeds {n_coll}/3; delta {DELTA} -> {reading}")
    c1_check()


if __name__ == "__main__":
    main()
