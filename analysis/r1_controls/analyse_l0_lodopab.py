"""L0: exact flat endpoint F~_0 (reduced-form trainer, R = 0) on LoDoPaB-CT, vs the original E/E and H/E arms.

Post hoc, exploratory follow-up; protocol protocols/followups/r1c_amendment3_lodopab_flat.md. Inputs: the evaluator's
test_metrics.parquet per seed (copied to data/metrics/, sha256 equal to the server copies); the seeds present are used
and the reading is printed as PREVIEW until all three exist.
Endpoints as in protocol section 4 with the patient as the independent unit (60 units): PSNR averaged within patient,
clean = Gaussian level 0, degradation AUC = trapezoid area of (clean - PSNR) over normalised severity. The confirmatory
LoDoPaB H/E - E/E AUC effect is reproduced first. Intervals: the paired crossed bootstrap (namespaces extended with the
arm names) and the crossed random-effects interval. Orientation: positive favours the flat model.
Collapse indicator: below-identity rate > 0.5 at sigma = 75 on the fixed slice sample of failure_modes_extract.py
(5 evenly spaced slices per patient, replicate 0), with input PSNR from failure_modes_v1.csv; the reference E/E and
H/E rates are recomputed from the same table.
Readings (delta_L = 2.0): Retained if the interval for flat - H/E lies above -delta_L and no seed collapses; Lost if it
lies below -delta_L or >= 2 of 3 seeds collapse; otherwise Inconclusive.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from analyse_r1_controls import GEN, compare, endpoints, unit_table_confirmatory

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
TASK = "lodopab_ct_exploratory"
DELTA_L = 2.0
PREFIX = "lodopab_ct_exploratory_he_followup_r1c_r0_seed"


PRIMARY = (1001, 1002, 1003)  # Amendment 3 reading; seeds 1004-1005 belong to Amendment 4


def load_flat(seeds=PRIMARY) -> pd.DataFrame:
    paths = [METRICS / f"{PREFIX}{s}_test_metrics.parquet" for s in seeds]
    paths = [q for q in paths if q.exists()]
    m = pd.concat(pd.read_parquet(p) for p in paths)
    return m[m.corruption_axis == "gaussian"]


def unit_table(m: pd.DataFrame) -> pd.DataFrame:
    return (m.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
             .agg(psnr_db=("psnr_db", "mean"), normalized_severity=("normalized_severity", "first")))


def collapse_rates(m: pd.DataFrame) -> pd.DataFrame:
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    fm = fm[(fm.task == TASK) & (fm.severity_order == 7)]
    inp = fm.drop_duplicates("slice").set_index("slice").psnr_input
    top = m[(m.severity_order == 7) & (m.replicate == 0) & m.source_unit_id.isin(inp.index)].copy()
    top["below"] = top.psnr_db.to_numpy() < inp.reindex(top.source_unit_id).to_numpy()
    flat = top.groupby("seed").agg(below=("below", "mean"), n=("below", "size")).reset_index().assign(arm="flat")
    ref = (fm.assign(below=fm.psnr_pred < fm.psnr_input).groupby(["arm", "seed"])
             .agg(below=("below", "mean"), n=("below", "size")).reset_index())
    return pd.concat([flat, ref])[["arm", "seed", "below", "n"]]


def main() -> None:
    ee, he = unit_table_confirmatory("ee", TASK), unit_table_confirmatory("he", TASK)
    e_ee, e_he = endpoints(ee), endpoints(he)
    p = pd.read_parquet(GEN / "paired_unit_effects.parquet")
    p = p[(p.dataset == TASK) & (p.metric == "psnr_db") & (p.aggregation == "mean_within_independent_unit")
          & (p.endpoint == "normalized_degradation_auc") & (p.corruption_axis == "gaussian")]
    ref = p.set_index(["seed", "independent_unit_id"]).oriented_effect.sort_index()
    mine = (e_ee.deg_auc - e_he.deg_auc).sort_index()
    err = float(np.max(np.abs(ref.to_numpy() - mine.to_numpy())))
    print(f"reproduction of confirmatory LoDoPaB H/E-E/E AUC effect: max abs diff {err:.2e}, mean {mine.mean():.4f}")
    assert err < 1e-6, "AUC definition does not reproduce the confirmatory analysis"

    m = load_flat()
    seeds = sorted(m.seed.unique())
    e_l0 = endpoints(unit_table(m))
    e_he_s, e_ee_s = e_he.loc[seeds], e_ee.loc[seeds]
    assert e_l0.index.equals(e_he_s.index), "flat and H/E unit tables are not paired"
    res = pd.DataFrame(compare(e_l0, e_he_s, "flat_vs_he", TASK) + compare(e_l0, e_ee_s, "flat_vs_ee", TASK))
    col = collapse_rates(m)

    auc = res[(res.comparison == "flat_vs_he") & (res.endpoint == "deg_auc")].iloc[0]
    flat_rates = col[col.arm == "flat"].below
    n_coll = int((flat_rates > 0.5).sum())
    if auc.boot_lo > -DELTA_L and n_coll == 0:
        reading = "RETAINED" + (" (equivalent)" if auc.boot_hi < DELTA_L else "")
    elif auc.boot_hi < -DELTA_L or n_coll >= 2:
        reading = "LOST"
    else:
        reading = "INCONCLUSIVE"
    if len(seeds) < 3:
        reading = f"PREVIEW ({len(seeds)} seeds): {reading}"

    res.to_csv(HERE / "l0_lodopab_inference.csv", index=False, float_format="%.4f")
    col.to_csv(HERE / "l0_lodopab_collapse.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(res.drop(columns=["seeds", "units"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(col.pivot(index="arm", columns="seed", values="below").to_string(float_format=lambda v: f"{v:.2f}"))
    print("PSNR at sigma 75 (unit mean) by seed: flat", unit_table(m).query("severity_order == 7").groupby("seed").psnr_db.mean().round(1).tolist(),
          "he", he.query("severity_order == 7").groupby("seed").psnr_db.mean().round(1).tolist(),
          "ee", ee.query("severity_order == 7").groupby("seed").psnr_db.mean().round(1).tolist())
    print(f"flat - H/E AUC [{auc.boot_lo:.2f}, {auc.boot_hi:.2f}] (RE [{auc.re_lo:.2f}, {auc.re_hi:.2f}]); "
          f"collapsed seeds {n_coll}/{len(seeds)}; delta_L {DELTA_L} -> {reading}")


if __name__ == "__main__":
    main()
