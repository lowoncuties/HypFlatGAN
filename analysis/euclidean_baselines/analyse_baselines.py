"""Standard and property-augmented Euclidean generators on JSRT (bone suppression), five planned seeds each.

Readings fixed before the runs (docs/protocol/followup/r1c_amendment10_euclidean_baselines.md, blocks 10b and 10c):
  standard U-Net (affine layer normalization, residual output, learning rate chosen on a validation split carved
  from the training set): collapse >= 2/5 -> also collapses; 0/5 -> does not; else inconclusive;
  E/E + feature down-scaling and E/E + calibrated initialization: collapse 0/5 with the AUC contrast against E/E
  above +delta (1.9 dB) -> the property gives the Euclidean generator the robustness; collapse >= 2/5 -> it does
  not; else inconclusive.
Validity is checked per run. The bootstrap interval decides; the random-effects interval is reported.
Writes baselines_inference.csv. Usage (from the repository root): python analysis/euclidean_baselines/analyse_baselines.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path[:0] = [str(ANALYSIS / "r1_controls"), str(ANALYSIS / "r2_sensitivity")]
METRICS = Path(os.environ.get("HGC_METRICS", ANALYSIS.parent / "data" / "metrics"))

import pandas as pd

import analyse_a7cdf as a  # noqa: E402
import analyse_l0_lodopab as l0  # noqa: E402
from analyse_r1_controls import compare, endpoints, unit_table_confirmatory  # noqa: E402

J = a.J
SEEDS5 = range(1001, 1006)


def main() -> None:
    log, rows = [], []
    spec = {"std_unet": "jsrt_bone_ee_followup_r1c_stdunet_lrx03_fold0_seed",
            "ee_down": "jsrt_bone_ee_followup_r1c_eedownscale_fold0_seed",
            "ee_calib": "jsrt_bone_ee_followup_r1c_eecalib_fold0_seed",
            "c0": "jsrt_bone_he_followup_r1c_r0_fold0_seed"}
    e, cnt, absm = {}, {}, {}
    for k, pre in spec.items():
        m = a.valid(a.load(pre, range(1001, 1009) if k == "c0" else SEEDS5), J, k, log)
        cnt[k] = a.n_coll(m, J, k)
        t = l0.unit_table(m)
        e[k] = endpoints(t)
        absm[k] = t[t.severity_order > 0].groupby("seed").psnr_db.mean()
    e["ee"] = endpoints(unit_table_confirmatory("ee"))

    def paired(x, y, name):
        sh = sorted(set(e[x].index.get_level_values("seed")) & set(e[y].index.get_level_values("seed")))
        return compare(e[x].loc[sh], e[y].loc[sh], f"{name} {sh}") if sh else []

    for k in ("std_unet", "ee_down", "ee_calib"):
        rows += paired(k, "ee", f"10 {k} vs E/E") + paired(k, "c0", f"10 {k} vs C0")
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "baselines_inference.csv", index=False, float_format="%.4f")
    print("\n".join(log))
    for k, (kk, n, r) in cnt.items():
        s = e[k].deg_auc.groupby("seed").mean()
        print(f"{k:9s} collapse {a.cp(kk, n)} {r} | AUC mean {s.mean():.2f} {s.round(2).to_dict()} | "
              f"clean {e[k].clean.groupby('seed').mean().round(2).to_dict()} | abs mean PSNR {absm[k].mean():.2f}")
    keep = ["comparison", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"]
    print(res[keep].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    for k in ("std_unet", "ee_down", "ee_calib"):
        kk, n, _ = cnt[k]
        if n < 5:
            print(f"reading {k}: fewer than five valid seeds ({n}); see analyse_added_seeds.py")
            continue
        if k == "std_unet":
            print("reading std_unet:", "also collapses" if kk >= 2 else "does not collapse" if kk == 0 else "inconclusive")
        else:
            r = res[res.comparison.str.startswith(f"10 {k} vs E/E") & (res.endpoint == "deg_auc")].iloc[0]
            gives = kk == 0 and r.boot_lo > 1.9
            print(f"reading {k}:", "gives the robustness" if gives else "does not" if kk >= 2 else "inconclusive")


if __name__ == "__main__":
    main()
