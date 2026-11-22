"""R1-A (noise augmentation) and R1-B (constrained-zero biases) JSRT controls vs the confirmatory arms.

Post hoc follow-up. Inputs: the follow-up evaluator's test_metrics.parquet per run (copied to
inputs/, sha256 in inputs/remote_sha256.txt) and the confirmatory unit table. Endpoints follow the
confirmatory analysis: PSNR averaged within independent unit; clean = Gaussian level 0; degradation
AUC = trapezoid area of (clean PSNR - PSNR) over the evaluator's normalized severity (lower = more
robust). The confirmatory H/E - E/E effect is reproduced first as a check. Intervals: the official
paired crossed bootstrap (10,000 replicates, root seed 314159, sha256-derived seeds; namespaces
extended with the arm names) and the seed-level crossed random-effects interval.
Collapse indicator (protocol r1c section 4): below-identity rate at sigma = 75 > 0.5, with input
PSNR taken from failure_modes_v1.csv (replicate 0).
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from seed_robust_inference import crossed_re_interval, official_bootstrap  # noqa: E402

GEN = HERE.parents[1] / "results" / "original_comparison"
METRICS = Path(os.environ.get("HGC_METRICS", Path(__file__).resolve().parents[2] / "data" / "metrics"))
ARMS = {"noiseaug": "R1-A noise augmentation", "biasfree": "R1-B constrained-zero biases"}


def unit_table_followup(tag: str) -> pd.DataFrame:
    frames = [pd.read_parquet(METRICS / f"jsrt_bone_ee_followup_r1_{tag}_fold0_seed{s}_test_metrics.parquet")
              for s in (1001, 1002, 1003)]
    m = pd.concat(frames)
    m = m[m.corruption_axis == "gaussian"]
    return (m.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
             .agg(psnr_db=("psnr_db", "mean"), normalized_severity=("normalized_severity", "first")))


def unit_table_confirmatory(model: str, dataset: str = "jsrt_bone") -> pd.DataFrame:
    u = pd.read_parquet(GEN / "independent_unit_metrics.parquet")
    u = u[(u.dataset == dataset) & (u.corruption_axis == "gaussian") & (u.model_id == model)]
    return u[["seed", "independent_unit_id", "severity_order", "psnr_db", "normalized_severity"]]


def endpoints(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (seed, unit), g in t.groupby(["seed", "independent_unit_id"]):
        g = g.sort_values("severity_order")
        p = g.psnr_db.to_numpy(); x = g.normalized_severity.to_numpy()
        rows.append(dict(seed=seed, unit=unit, clean=p[0], deg_auc=float(np.trapz(p[0] - p, x))))
    return pd.DataFrame(rows).set_index(["seed", "unit"]).sort_index()


def compare(a: pd.DataFrame, b: pd.DataFrame, name: str, dataset: str = "jsrt_bone") -> list[dict]:
    """Oriented so that positive favours arm a: clean = a - b (PSNR), AUC = b - a (degradation)."""
    out = []
    for ep, sign in (("clean", 1.0), ("deg_auc", -1.0)):
        d = sign * (a[ep] - b[ep])
        mat = d.unstack("unit").sort_index().to_numpy(np.float64)
        boot = official_bootstrap(mat, f"{dataset}|mean_within_independent_unit|{ep}|psnr_db|{name}")
        lo, hi = np.quantile(boot, [0.025, 0.975])
        re_lo, re_hi, df, _ = crossed_re_interval(mat)
        out.append(dict(comparison=name, endpoint=ep, estimate=mat.mean(), boot_lo=lo, boot_hi=hi,
                        re_lo=re_lo, re_hi=re_hi, re_df=df,
                        seed_means=" ".join(f"{v:.2f}" for v in mat.mean(axis=1)),
                        seeds=mat.shape[0], units=mat.shape[1]))
    return out


def collapse(tag_or_model: str, t: pd.DataFrame, task: str = "jsrt_bone") -> pd.DataFrame:
    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    inp = fm[(fm.task == task) & (fm.severity_order == 7)].drop_duplicates("slice").set_index("slice").psnr_input
    top = t[t.severity_order == 7].copy()
    top["below"] = top.psnr_db.to_numpy() < inp.reindex(top.independent_unit_id).to_numpy()
    r = top.groupby("seed").below.mean().rename("below_identity_sigma75").reset_index()
    r.insert(0, "arm", tag_or_model)
    return r


def main() -> None:
    ee, he = unit_table_confirmatory("ee"), unit_table_confirmatory("he")
    e_ee, e_he = endpoints(ee), endpoints(he)
    # Reproduction check against the confirmatory paired table.
    p = pd.read_parquet(GEN / "paired_unit_effects.parquet")
    p = p[(p.dataset == "jsrt_bone") & (p.metric == "psnr_db") & (p.aggregation == "mean_within_independent_unit")
          & (p.endpoint == "normalized_degradation_auc") & (p.corruption_axis == "gaussian")]
    ref = p.set_index(["seed", "independent_unit_id"]).oriented_effect.sort_index()
    mine = (e_ee.deg_auc - e_he.deg_auc).sort_index()
    err = float(np.max(np.abs(ref.to_numpy() - mine.to_numpy())))
    print(f"reproduction of confirmatory H/E-E/E AUC effect: max abs diff {err:.2e}, mean {mine.mean():.4f}")
    assert err < 1e-6, "AUC definition does not reproduce the confirmatory analysis"

    rows, coll = [], [collapse("ee (confirmatory)", ee), collapse("he (confirmatory)", he)]
    rows += compare(e_he, e_ee, "he_vs_ee")
    for tag in ARMS:
        t = unit_table_followup(tag); e = endpoints(t)
        rows += compare(e, e_ee, f"{tag}_vs_ee") + compare(e, e_he, f"{tag}_vs_he")
        coll.append(collapse(tag, t))
    res = pd.DataFrame(rows); col = pd.concat(coll)
    res.to_csv(HERE / "r1_controls_inference.csv", index=False, float_format="%.4f")
    col.to_csv(HERE / "r1_controls_collapse.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(res.drop(columns=["seeds", "units"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(col.pivot(index="arm", columns="seed", values="below_identity_sigma75").to_string(float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
