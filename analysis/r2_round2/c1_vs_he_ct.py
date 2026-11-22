"""Post hoc (final review, 2026-11-17): retrained hyperbolic generator (C1) vs the original H/E on LoDoPaB-CT.

Chosen after every result was known; it changes no prespecified verdict. The reduced-form trainer was checked
against H/E on JSRT (Amendment 6), not on CT, and C1 on CT shares no seed with H/E (C1: valid seeds 1004,
1006-1009; H/E: 1001-1003). Design as in Amendment 7a / Deviation 4: test units paired, seeds unpaired
(crossed bootstrap, 10,000 replicates; crossed random-effects interval). Positive favours C1.
Measures: degradation AUC (sign-flipped so positive = C1 degraded less), clean PSNR, mean PSNR over sigma > 0,
PSNR at sigma = 75.
"""
from __future__ import annotations

import pandas as pd

from common_r2r import C, arm_endpoints, unpaired

MEASURES = ("deg_auc", "clean", "abs_mean", "p75")


def main() -> None:
    e_c1 = arm_endpoints(C, "c1")  # valid seeds only: 1005 excluded by the section 5.1 rule
    e_he = arm_endpoints(C, "he")
    units_c1 = set(e_c1.index.get_level_values("unit")); units_he = set(e_he.index.get_level_values("unit"))
    assert units_c1 == units_he, "C1 and H/E must share the same test units"
    seeds = sorted(set(e_c1.index.get_level_values("seed")))
    assert seeds == [1004, 1006, 1007, 1008, 1009], seeds
    rows = [unpaired(e_c1, e_he, m, "c1_vs_he_unpaired_ct", C)[0] for m in MEASURES]
    out = pd.DataFrame(rows).assign(arm_a="C1", arm_b="H/E", c1_seeds=" ".join(map(str, seeds)),
                                    he_seeds=" ".join(map(str, sorted(set(e_he.index.get_level_values("seed"))))))
    out.to_csv("results/c1_vs_he_ct.csv", index=False, float_format="%.4f")
    print(out[["endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi", "seeds", "units"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("seed means AUC: C1", e_c1.deg_auc.groupby("seed").mean().round(2).to_dict(),
          "| H/E", e_he.deg_auc.groupby("seed").mean().round(2).to_dict())


if __name__ == "__main__":
    main()
