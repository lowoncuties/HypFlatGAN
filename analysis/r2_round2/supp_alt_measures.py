"""Post hoc: the remaining contrasts of the all-comparisons table under the two alternative robustness measures.

The supplementary sensitivity table (measures panel) lists the main contrasts under the mean absolute PSNR over
sigma > 0 and the degradation AUC with levels at sigma/75 (the planned spacing). The earlier contrasts come from
r2_sensitivity/results/item2_3_measures.csv and the later key contrasts from results/v77_key_measures.csv. This script
computes the remaining rows of the all-comparisons table with the same endpoint and interval code as v77_extras.py
(paired crossed bootstrap and RE interval; unpaired crossed bootstrap where the arms share at most one seed), so that
every contrast of that table is also given under both alternative measures. Not used for any verdict.

Excluded: the zero-bias control (failed control), the two-seed A12 and A23 rows of the first block (superseded by the
all-valid-seed rows in v77_key_measures.csv), the one-seed matched LoDoPaB-CT C0 vs C1 contrast (descriptive) and
fastMRI (Rician axis, whose levels are already placed at sigma/50).

Check: the primary degradation AUC and the clean PSNR of every row must reproduce the estimate of the all-comparisons
table's source CSV to 0.005 dB; the script stops otherwise.
Output: results/supp_alt_measures.csv. Usage: <project .venv>/bin/python supp_alt_measures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
R1 = HERE.parent / "r1_controls"
R2S = HERE.parent / "r2_sensitivity"
sys.path[:0] = [str(R1), str(R2S), str(HERE.parent), str(HERE)]
import common as cm  # noqa: E402
from v77_extras import J, C, S3, ends, follow, paired, unpaired  # noqa: E402

OUT = HERE / "results"
C1_CT = (1004, 1005, 1006, 1007, 1008, 1009)


def main() -> None:
    e = {
        "j_he": ends(cm.unit_table(J, "he")), "j_ee": ends(cm.unit_table(J, "ee")),
        "j_eeaug": ends(cm.unit_table(J, "eeaug")),
        "j_heaug": ends(follow("jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed", S3, J)),
        "j_c0": ends(follow("jsrt_bone_he_followup_r1c_r0_fold0_seed", range(1001, 1009), J)),
        "j_c0s3": ends(follow("jsrt_bone_he_followup_r1c_r0_fold0_seed", S3, J)),
        "j_c1s3": ends(follow("jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", S3, J)),
        "j_c0l1": ends(follow("jsrt_bone_he_followup_r1c_r0l1only_fold0_seed", S3, J)),
        "j_eel1": ends(follow("jsrt_bone_ee_followup_r1c_l1only_fold0_seed", S3, J)),
        "j_a13": ends(follow("jsrt_bone_he_followup_r1c_a13freebiaskaiming_fold0_seed", S3, J)),
        "j_r05": ends(follow("jsrt_bone_he_followup_r1c_r0p5_fold0_seed", S3, J)),
        "j_r2": ends(follow("jsrt_bone_he_followup_r1c_r2_fold0_seed", S3, J)),
        "c_c0": ends(follow("lodopab_ct_exploratory_he_followup_r1c_r0_seed", S3, C)),
        "c_c1": ends(follow("lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", C1_CT, C)),
        "c_r05": ends(follow("lodopab_ct_exploratory_he_followup_r1c_r0p5_seed", S3, C)),
        "c_r2": ends(follow("lodopab_ct_exploratory_he_followup_r1c_r2_seed", S3, C)),
    }
    # (name, x, y, task, kind, source csv, source comparison, source dataset filter)
    specs = [
        ("JSRT E/E+aug vs E/E", "j_eeaug", "j_ee", J, "p", "r1_controls_inference.csv", "noiseaug_vs_ee", None),
        ("JSRT C1+aug vs H/E", "j_heaug", "j_he", J, "p", "r1d_c2_inference.csv", "heaug_vs_he", "jsrt_bone"),
        ("JSRT C1+aug vs E/E", "j_heaug", "j_ee", J, "p", "r1d_c2_inference.csv", "heaug_vs_ee", "jsrt_bone"),
        ("JSRT C0 vs H/E (all C0 seeds)", "j_c0", "j_he", J, "u", "a7b_inference.csv", "a7b_c0_vs_he_unpaired_all_c0", None),
        ("JSRT C0 (L1) vs C0", "j_c0l1", "j_c0s3", J, "p", "a7cdf_inference.csv", "7c c0_l1 - c0 [1001, 1002, 1003]", None),
        ("JSRT E/E (L1) vs E/E", "j_eel1", "j_ee", J, "p", "a7cdf_inference.csv", "7c ee_l1 - ee [1001, 1002, 1003]", None),
        ("JSRT A13 vs C0", "j_a13", "j_c0s3", J, "p", "a7cdf_inference.csv", "7d a13 - c0 [1001, 1002, 1003]", None),
        ("JSRT C0.5 vs C0", "j_r05", "j_c0s3", J, "p", "a7cdf_inference.csv", "7f jsrt r05 - c0 [1001, 1002, 1003]", None),
        ("JSRT C0.5 vs C1", "j_r05", "j_c1s3", J, "p", "a7cdf_inference.csv", "7f jsrt r05 - c1 [1001, 1002, 1003]", None),
        ("JSRT C2 vs C0", "j_r2", "j_c0s3", J, "p", "a9_inference.csv", "9b jsrt R2 vs C0 [1002, 1003]", None),
        ("JSRT C2 vs C1", "j_r2", "j_c1s3", J, "p", "a9_inference.csv", "9b jsrt R2 vs C1 [1002, 1003]", None),
        ("CT C0.5 vs C0", "c_r05", "c_c0", C, "p", "a7cdf_inference.csv", "7f ct r05 - c0 [1001, 1002, 1003]", None),
        ("CT C0.5 vs C1", "c_r05", "c_c1", C, "u", "a7cdf_inference.csv", "7f ct r05 - c1 (unpaired)", None),
        ("CT C2 vs C0", "c_r2", "c_c0", C, "p", "a9_inference.csv", "9a ct R2 vs C0 [1001, 1002, 1003]", None),
        ("CT C2 vs C1", "c_r2", "c_c1", C, "u", "a9_inference.csv", "9a ct R2 vs C1 (unpaired)", None),
    ]
    rows, bad = [], []
    for name, x, y, task, kind, src, comp, ds in specs:
        for tag, hb in (("deg_auc", False), ("deg_auc_phys", False), ("abs_mean", True), ("clean", True)):
            r = unpaired(e[x], e[y], name, task, tag, hb) if kind == "u" else paired(e[x], e[y], name, task, tag, hb)
            rows.append(r)
            if tag in ("deg_auc", "clean"):
                s = pd.read_csv(R1 / src)
                if ds is not None:
                    s = s[s.dataset == ds]
                ref = s[(s.comparison == comp) & (s.endpoint == tag)].estimate.iloc[0]
                if abs(ref - r["estimate"]) > 0.005:
                    bad.append(f"{name} {tag}: {r['estimate']:.4f} vs source {ref:.4f}")
    if bad:
        raise SystemExit("estimates do not reproduce the all-comparisons table:\n" + "\n".join(bad))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "supp_alt_measures.csv", index=False, float_format="%.4f")
    show = res[res.endpoint.isin(["deg_auc", "deg_auc_phys", "abs_mean"])]
    print(show[["comparison", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi", "design"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("primary AUC and clean PSNR estimates reproduce the all-comparisons table (max diff <= 0.005 dB)")


if __name__ == "__main__":
    main()
