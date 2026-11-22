"""Ingredient ablations of the flat endpoint on JSRT, each against C0 (paired by seed).

Post hoc follow-ups: A1 free biases and A2 standard scaling (protocols/followups/
r1c_amendment2_ingredient_ablation.md, A2 reinstated by Amendment 5), A3 Kaiming initialization
and A4 all three (Amendment 6). Inputs: test_metrics.parquet per run in data/metrics/ (sha256 equal
to the server copies). Endpoints, intervals and the collapse indicator are those of
analyse_r1_controls.py. Readings (delta = 1.9): necessary if the interval for X - C0 lies below
-delta or >= 2 of 3 seeds collapse; not necessary if it lies above -delta and no seed collapses;
else inconclusive. A4 is also read as "reproduces E/E" (>= 2 collapses and interval below -delta)
or "does not" (no collapse and interval above -delta). Arms with fewer than 3 seeds are PREVIEW.
Validity (protocol section 5.1, applied per run as for the LoDoPaB-CT runs): a seed whose clean PSNR does not exceed
that of the identity map is reported and excluded from the reading (A2 seed 1001: stuck at its start until update
46,600; see l1_seed1005_diagnosis/results/stuck_starts).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from analyse_r1_controls import collapse, compare, endpoints

HERE = Path(__file__).resolve().parent
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
DELTA = 1.9
SEEDS = (1001, 1002, 1003)
ARMS = {"a1": "a1freebias", "a2": "a2stdscale", "a3": "a3kaiming", "a4": "a4euclidend"}


def unit_table(tag: str) -> pd.DataFrame | None:
    paths = [METRICS / f"jsrt_bone_he_followup_r1c_{tag}_fold0_seed{s}_test_metrics.parquet" for s in SEEDS]
    paths = [p for p in paths if p.exists()]
    if not paths:
        return None
    m = pd.concat(pd.read_parquet(p) for p in paths)
    m = m[m.corruption_axis == "gaussian"]
    return (m.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
             .agg(psnr_db=("psnr_db", "mean"), normalized_severity=("normalized_severity", "first")))


def main() -> None:
    c0 = unit_table("r0")
    e_c0 = endpoints(c0)
    rows, cols, readings = [], [collapse("c0", c0)], []
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    ident = fm[(fm.task == "jsrt_bone") & (fm.severity_order == 0)].drop_duplicates("slice").psnr_input.mean()
    for arm, tag in ARMS.items():
        t = unit_table(tag)
        if t is None:
            continue
        n_run = t.seed.nunique()
        clean = t.query("severity_order == 0").groupby("seed").psnr_db.mean()
        bad = clean[clean <= ident]
        if len(bad):
            readings.append(f"validity {arm}: identity {ident:.2f} dB; invalid seeds excluded {bad.round(2).to_dict()}")
            t = t[~t.seed.isin(bad.index)]
        e = endpoints(t)
        seeds = sorted(e.index.get_level_values("seed").unique())
        rows += compare(e, e_c0.loc[seeds], f"{arm}_vs_c0")
        col = collapse(arm, t); cols.append(col)
        auc = rows[-1]  # compare() returns clean then deg_auc
        n_coll = int((col.below_identity_sigma75 > 0.5).sum())
        if auc["boot_hi"] < -DELTA or n_coll >= 2:
            reading = "NECESSARY"
        elif auc["boot_lo"] > -DELTA and n_coll == 0:
            reading = "NOT NECESSARY"
        else:
            reading = "INCONCLUSIVE"
        if arm == "a4":
            reading += (" | reproduces E/E" if (n_coll >= 2 and auc["boot_hi"] < -DELTA)
                        else " | does not reproduce E/E" if (n_coll == 0 and auc["boot_lo"] > -DELTA)
                        else " | E/E reproduction inconclusive")
        if n_run < 3:
            reading = f"PREVIEW ({len(seeds)} seeds): {reading}"
        elif len(seeds) < 3:
            reading = f"{len(seeds)} valid seeds: {reading}"
        readings.append(f"{arm} - C0 AUC {auc['estimate']:+.2f} [{auc['boot_lo']:.2f}, {auc['boot_hi']:.2f}] "
                        f"(RE [{auc['re_lo']:.2f}, {auc['re_hi']:.2f}]); collapsed {n_coll}/{len(seeds)} -> {reading}")
    res = pd.DataFrame(rows); col = pd.concat(cols)
    res.to_csv(HERE / "a1a2_inference.csv", index=False, float_format="%.4f")
    col.to_csv(HERE / "a1a2_collapse.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(res.drop(columns=["seeds", "units"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(col.pivot(index="arm", columns="seed", values="below_identity_sigma75").to_string(float_format=lambda v: f"{v:.2f}"))
    print("\n".join(readings))


if __name__ == "__main__":
    main()
