"""Post hoc: summarise the JSRT bone-suppression metric (README.md) from server_out/.

Writes results/arm_summary.csv, results/contrasts.csv and results/validation.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from seed_robust_inference import crossed_re_interval, official_bootstrap  # noqa: E402

IN = HERE / "server_out"
OUT = HERE / "results"
INVALID = {("A2", 1001)}               # failed the validity criterion (paper, Section VI-C)
FLAGGED_ARMS = {"zero-bias"}           # validity flag in the paper (below the identity map)
PRIMARY = 80
CONTRASTS = [("C0", "H/E"), ("C0", "E/E"), ("H/E", "E/E"), ("E/E+aug", "H/E")]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pi = pd.read_csv(IN / "per_image.csv")
    inp = pd.read_csv(IN / "inputs.csv")
    th = json.loads((IN / "thresholds.json").read_text())
    v2 = json.loads((IN / "validation_v2.json").read_text())

    # V3: decoded-PNG full-image PSNR against the evaluator's per-image PSNR.
    v3 = float((pi.psnr_full - pi.psnr_eval).abs().max())
    assert v3 < 0.01, f"V3 failed: {v3}"
    assert v2["max_abs_diff"] < 1e-9, f"V2 failed: {v2['max_abs_diff']}"
    # The identity map has ratio 1 by construction.
    ident = inp[inp.arm == "identity"]
    assert np.allclose(ident.ratio, 1.0, atol=1e-12)
    n = pi.groupby(["arm", "seed", "sigma", "threshold"]).size()
    assert (n == 50).all(), "every arm, seed, level and threshold must have 50 images"

    seed_means = pi.groupby(["arm", "seed", "sigma", "threshold"], as_index=False)[
        ["ratio", "psnr_in", "psnr_out", "region_frac"]].mean()
    seed_means["valid"] = [((a, s) not in INVALID) for a, s in zip(seed_means.arm, seed_means.seed)]
    rows = []
    for (arm, sigma, q), g in seed_means.groupby(["arm", "sigma", "threshold"]):
        gv = g[g.valid]
        rows.append(dict(arm=arm, sigma=sigma, threshold=q, ratio=gv.ratio.mean(), psnr_in=gv.psnr_in.mean(),
                         psnr_out=gv.psnr_out.mean(), seeds_used=len(gv),
                         ratio_per_seed=" ".join(f"{s}:{r:.3f}{'' if v else '(invalid)'}"
                                                 for s, r, v in zip(g.seed, g.ratio, g.valid)),
                         flag="validity flag" if arm in FLAGGED_ARMS else ""))
    ref = inp.groupby(["arm", "sigma", "threshold"], as_index=False)[["ratio", "psnr_in", "psnr_out"]].mean()
    for r in ref.itertuples():
        rows.append(dict(arm=r.arm, sigma=r.sigma, threshold=r.threshold, ratio=r.ratio, psnr_in=r.psnr_in,
                         psnr_out=r.psnr_out, seeds_used=0, ratio_per_seed="", flag="reference"))
    summ = pd.DataFrame(rows).sort_values(["threshold", "sigma", "arm"])
    summ.to_csv(OUT / "arm_summary.csv", index=False, float_format="%.4f")

    crows = []
    for a, b in CONTRASTS:
        for sigma in (0, 75):
            for q in (70, 80, 90):
                ta = pi[(pi.arm == a) & (pi.sigma == sigma) & (pi.threshold == q)].set_index(["seed", "source_unit_id"]).ratio
                tb = pi[(pi.arm == b) & (pi.sigma == sigma) & (pi.threshold == q)].set_index(["seed", "source_unit_id"]).ratio
                d = (ta - tb).dropna()
                mat = d.unstack("source_unit_id").sort_index().to_numpy(np.float64)
                name = f"{a}_minus_{b}"
                boot = official_bootstrap(mat, f"jsrt_bone|bone_residual_ratio|sigma{sigma}|p{q}|{name}")
                lo, hi = np.quantile(boot, [0.025, 0.975])
                re_lo, re_hi, df, _ = crossed_re_interval(mat)
                crows.append(dict(contrast=f"{a} - {b}", sigma=sigma, threshold=q, estimate=mat.mean(),
                                  boot_lo=lo, boot_hi=hi, re_lo=re_lo, re_hi=re_hi, re_df=df,
                                  seeds=mat.shape[0], units=mat.shape[1]))
    con = pd.DataFrame(crows)
    con.to_csv(OUT / "contrasts.csv", index=False, float_format="%.4f")
    (OUT / "validation.json").write_text(json.dumps(dict(v2_window=v2, v3_max_abs_psnr_diff_db=v3,
                                                         thresholds=th), indent=2))
    show = summ[(summ.threshold == PRIMARY) & summ.sigma.isin([0, 35, 75])]
    print(show[["arm", "sigma", "ratio", "psnr_in", "psnr_out", "seeds_used", "ratio_per_seed", "flag"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(con.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"V2 max diff {v2['max_abs_diff']:.1e}; V3 max |PSNR - evaluator| {v3:.2e} dB; thresholds",
          {k: v for k, v in th.items() if k.startswith('p')})


if __name__ == "__main__":
    main()
