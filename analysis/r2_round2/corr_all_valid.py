"""Post hoc: clean fit vs robustness correlations on all valid seeds of the families (item 1/7 of analyse_round2.py).

analyse_round2.py computed the correlations before the last training block, so its robust family lacked the two
valid A12 seeds of that block (1004 and 1006). This script recomputes the same correlations, with the same family
definitions, seed summaries, validity rule and collapse indicator, on all valid seeds of the listed arms (A12 and A23
on seeds 1001-1006, as in v77_extras.factorial_v77). It adds the non-collapsed subset of the JSRT robust family, which
is the set the main text describes, and the two-cluster split at 34.5 dB on both sets. The round-2 outputs
(correlations.csv, two_mode_split.csv) are left unchanged.

Families (unchanged): JSRT robust family H/E, C0, C1, A1-A3, A12, A13, R=0.5, C0-L1; E/E family E/E, E/E-L1,
E/E+aug, zero-bias (whose seeds are all invalid); LoDoPaB-CT robust family H/E, C0, C1, R=0.5. Arms run only in the
last block (C2, E/E with affine normalization) are not members of these families.
Outputs: results/corr_all_valid.csv, results/two_mode_all_valid.csv. Usage: <project .venv>/bin/python corr_all_valid.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "r1_controls"), str(HERE.parent / "r2_sensitivity"), str(HERE.parent)]
import analyse_round2 as ar  # noqa: E402
import common_r2r as cr  # noqa: E402

J, C = cr.J, cr.C
OUT = HERE / "results"


def main() -> None:
    for arm in ("a12", "a23"):
        folder, prefix, _ = cr.FOLLOW[(J, arm)]
        cr.FOLLOW[(J, arm)] = (folder, prefix, tuple(range(1001, 1007)))
    s = pd.concat([cr.seed_summary(J, a) for a in ar.ROBUST_FAMILY + ar.EE_FAMILY]
                  + [cr.seed_summary(C, a) for a in ("he", "c0", "c1", "r05")], ignore_index=True)
    v = s[s.valid]
    fam = v[(v.task == J) & v.arm.isin([cr.NAME[a] for a in ar.ROBUST_FAMILY])]
    eef = v[(v.task == J) & v.arm.isin([cr.NAME[a] for a in ar.EE_FAMILY])]
    ct = v[(v.task == C) & v.arm.isin([cr.NAME[a] for a in ("he", "c0", "c1", "r05")])]
    sets = [("JSRT robust family, all valid seeds", fam),
            ("JSRT robust family, valid non-collapsed seeds", fam[~fam.collapsed]),
            ("JSRT C0", fam[fam.arm == "C0"]),
            ("JSRT C1 non-collapsed", fam[(fam.arm == "C1") & ~fam.collapsed]),
            ("JSRT H/E", fam[fam.arm == "H/E"]),
            ("JSRT E/E family", eef),
            ("LoDoPaB-CT robust family", ct)]
    corr = pd.DataFrame([ar.corr_row(d, lab) for lab, d in sets])
    corr.to_csv(OUT / "corr_all_valid.csv", index=False, float_format="%.3f")
    split = []
    for lab, d in sets[:2]:
        for name, part in (("clean >= 34.5", d[d.clean >= 34.5]), ("clean < 34.5", d[d.clean < 34.5])):
            split.append(dict(set=lab, mode=name, n=len(part), auc_min=part.deg_auc.min(), auc_max=part.deg_auc.max()))
    pd.DataFrame(split).to_csv(OUT / "two_mode_all_valid.csv", index=False, float_format="%.3f")
    print(corr.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(pd.DataFrame(split).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("robust-family seeds by arm:", fam.groupby("arm").seed.apply(list).to_dict())


if __name__ == "__main__":
    main()
