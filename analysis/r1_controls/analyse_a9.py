"""Amendment 9 (protocols/followups/r1c_amendment9_revision_controls.md): revision-readiness controls.

9a/9b: curvature R = 2 on LoDoPaB-CT and JSRT (descriptive over R in {0, 0.5, 1, 2}; R = 2 vs C1 and vs C0).
9c: E/E with affine layer normalization on JSRT (collapse >= 2/3: the Euclidean collapse does not depend on the
non-affine normalization; 0/3: it depends on it; else inconclusive), AUC vs E/E and vs C0, clean vs identity.
9d: extra seeds 1004-1006 for A12 (calibrated initialization only) and A23 (bias tie only); update of the post hoc
collapse rule "collapse iff neither down-scaling nor calibrated initialization".
Validity (section 5.1) per run; invalid runs reported and excluded. Bootstrap decides; RE reported (Deviation 4).
"""
from __future__ import annotations

import pandas as pd
from scipy.stats import fisher_exact

import analyse_a7cdf as a
import analyse_l0_lodopab as l0
from analyse_r1_controls import compare, endpoints, unit_table_confirmatory

J, C, S3 = a.J, a.C, a.S3


def main() -> None:
    log, rows = [], []
    spec = {
        "ct_c0": (C, "lodopab_ct_exploratory_he_followup_r1c_r0_seed", range(1001, 1006)),
        "ct_c1": (C, "lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", (1004, 1005, 1006, 1007, 1008, 1009)),
        "ct_r05": (C, "lodopab_ct_exploratory_he_followup_r1c_r0p5_seed", S3),
        "ct_r2": (C, "lodopab_ct_exploratory_he_followup_r1c_r2_seed", S3),
        "j_c0": (J, "jsrt_bone_he_followup_r1c_r0_fold0_seed", range(1001, 1009)),
        "j_c1": (J, "jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", range(1001, 1009)),
        "j_r05": (J, "jsrt_bone_he_followup_r1c_r0p5_fold0_seed", S3),
        "j_r2": (J, "jsrt_bone_he_followup_r1c_r2_fold0_seed", S3),
        "ee_affine": (J, "jsrt_bone_ee_followup_r1c_affineln_fold0_seed", S3),
        "a12": (J, "jsrt_bone_he_followup_r1c_a12freebiasstdscale_fold0_seed", range(1001, 1007)),
        "a23": (J, "jsrt_bone_he_followup_r1c_a23stdscalekaiming_fold0_seed", range(1001, 1007)),
    }
    e, cnt = {}, {}
    for k, (t, pre, seeds) in spec.items():
        m = a.valid(a.load(pre, seeds), t, k, log)
        cnt[k] = a.n_coll(m, t, k)
        e[k] = endpoints(l0.unit_table(m))
    e["ee"] = endpoints(unit_table_confirmatory("ee"))

    def paired(x, y, name, task=J):
        sh = sorted(set(e[x].index.get_level_values("seed")) & set(e[y].index.get_level_values("seed")))
        return compare(e[x].loc[sh], e[y].loc[sh], f"{name} {sh}", task) if sh else []

    rows += a.unpaired(e["ct_r2"], e["ct_c1"], "9a ct R2 vs C1 (unpaired)", C) + paired("ct_r2", "ct_c0", "9a ct R2 vs C0", C)
    rows += paired("j_r2", "j_c1", "9b jsrt R2 vs C1") + paired("j_r2", "j_c0", "9b jsrt R2 vs C0")
    rows += paired("ee_affine", "ee", "9c EE-affine vs EE") + paired("ee_affine", "j_c0", "9c EE-affine vs C0")
    res = pd.DataFrame(rows)
    res.to_csv(a.HERE / "a9_inference.csv", index=False, float_format="%.4f")
    print("\n".join(log))
    for k, (kk, n, r) in cnt.items():
        print(f"collapse {k}: {a.cp(kk, n)} {r}")
    for k in ("ct_c0", "ct_r05", "ct_c1", "ct_r2", "j_c0", "j_r05", "j_c1", "j_r2", "ee_affine", "a12", "a23"):
        s = e[k].deg_auc.groupby("seed").mean()
        print(f"AUC {k:9s} mean {s.mean():.2f} per seed {s.round(2).to_dict()}")
    keep = ["comparison", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"]
    print(res[keep].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    k_aff = cnt["ee_affine"][0]
    print("9c reading:", "collapse does not depend on non-affine LN" if k_aff >= 2 else "depends on it" if k_aff == 0 else "inconclusive")
    # 9d: post hoc collapse rule over all valid factorial seeds (C0 cell uses seeds 1001-1003 as in the paper's table)
    cells = {"c0": ("jsrt_bone_he_followup_r1c_r0_fold0_seed", S3, True, True),
             "a1": ("jsrt_bone_he_followup_r1c_a1freebias_fold0_seed", S3, True, True),
             "a2": ("jsrt_bone_he_followup_r1c_a2stdscale_fold0_seed", S3, False, True),
             "a3": ("jsrt_bone_he_followup_r1c_a3kaiming_fold0_seed", S3, True, False),
             "a12": ("jsrt_bone_he_followup_r1c_a12freebiasstdscale_fold0_seed", range(1001, 1007), False, True),
             "a13": ("jsrt_bone_he_followup_r1c_a13freebiaskaiming_fold0_seed", S3, True, False),
             "a23": ("jsrt_bone_he_followup_r1c_a23stdscalekaiming_fold0_seed", range(1001, 1007), False, False),
             "a4": ("jsrt_bone_he_followup_r1c_a4euclidend_fold0_seed", S3, False, False)}
    cons = incons = 0; tab = [[0, 0], [0, 0]]
    for k, (pre, seeds, d, i) in cells.items():
        m = a.valid(a.load(pre, seeds), J, k, [])
        _, _, r = a.n_coll(m, J, k)
        pred = not (d or i)
        for s, v in r.items():
            col = v > 0.5
            cons += col == pred; incons += col != pred
            tab[int(pred)][int(col)] += 1
        print(f"factorial {k}: down={d} init={i} rates {r}")
    print(f"9d rule 'collapse iff neither': consistent {cons}, inconsistent {incons}; Fisher p = {fisher_exact(tab)[1]:.2e}")


if __name__ == "__main__":
    main()
