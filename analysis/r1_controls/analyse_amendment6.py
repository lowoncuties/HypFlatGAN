"""Amendment 6 readings that analyse_ablations.py does not cover (post hoc; protocols/followups/
r1c_amendment6_c1_seeds_and_init.md).

1. Same-trainer curvature contrast C0 - C1 (flat endpoint vs reduced form at R = 1, seeds 1001-1003,
   paired by seed), read with the protocol section 5.3 rule (delta = 1.9): Retained if the interval
   lies above -delta and no C0 seed collapses; Lost if it lies below -delta or >= 2 of 3 C0 seeds
   collapse; else Inconclusive. Combined with the primary C0 - H/E reading by the disagreement rule.
2. A4 - E/E (original implementation), reported next to A4 - C0 (analyse_ablations.py).
3. Validity (section 5.1) of the new runs: clean PSNR above the identity map.
Orientation: positive favours the first-named arm. Intervals: paired crossed bootstrap (decides) and
crossed random-effects interval, from analyse_r1_controls.compare.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from analyse_ablations import unit_table
from analyse_r1_controls import collapse, compare, endpoints, unit_table_confirmatory

HERE = Path(__file__).resolve().parent
DELTA = 1.9


def section53(auc: dict, n_coll: int) -> str:
    if auc["boot_lo"] > -DELTA and n_coll == 0:
        return "RETAINED" + (" (equivalent)" if auc["boot_hi"] < DELTA else "")
    if auc["boot_hi"] < -DELTA or n_coll >= 2:
        return "LOST"
    return "INCONCLUSIVE"


def main() -> None:
    c0, c1, a4 = unit_table("r0"), unit_table("r1reduced"), unit_table("a4euclidend")
    ee, he = unit_table_confirmatory("ee"), unit_table_confirmatory("he")
    e = {k: endpoints(t) for k, t in dict(c0=c0, c1=c1, a4=a4, ee=ee, he=he).items()}
    for k in ("c1", "a4", "ee", "he"):
        assert e[k].index.equals(e["c0"].index), f"{k} not paired with C0"

    rows = (compare(e["c0"], e["c1"], "c0_vs_c1") + compare(e["c0"], e["he"], "flat_vs_he")
            + compare(e["c1"], e["he"], "c1_vs_he") + compare(e["a4"], e["ee"], "a4_vs_ee")
            + compare(e["a4"], e["c0"], "a4_vs_c0"))
    res = pd.DataFrame(rows)
    col = pd.concat([collapse(k, t) for k, t in dict(c0=c0, c1=c1, a4=a4, ee=ee, he=he).items()])
    n = col.assign(c=col.below_identity_sigma75 > 0.5).groupby("arm").c.sum().astype(int)

    auc = lambda name: res[(res.comparison == name) & (res.endpoint == "deg_auc")].iloc[0]
    r_c1, r_he = section53(auc("c0_vs_c1"), n["c0"]), section53(auc("flat_vs_he"), n["c0"])
    if r_c1.startswith("RETAINED") and r_he.startswith("RETAINED"):
        combined = "curvature is not necessary (both Retained)"
    elif "LOST" in (r_c1, r_he):
        combined = "claim withdrawn (a reading is Lost)"
    else:
        combined = "curvature was not shown to be necessary (state both readings)"

    fm = pd.read_csv(HERE.parent / "failure_modes_v1.csv.gz")
    ident = fm[(fm.task == "jsrt_bone") & (fm.severity_order == 0)].drop_duplicates("slice").psnr_input.mean()
    inp75 = fm[(fm.task == "jsrt_bone") & (fm.severity_order == 7)].drop_duplicates("slice").psnr_input.mean()
    res.to_csv(HERE / "amendment6_inference.csv", index=False, float_format="%.4f")
    col.to_csv(HERE / "amendment6_collapse.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print(res.drop(columns=["seeds", "units"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(col.pivot(index="arm", columns="seed", values="below_identity_sigma75").to_string(float_format=lambda v: f"{v:.2f}"))
    for k, t in dict(c1=c1, a4=a4).items():
        clean = t.query("severity_order == 0").groupby("seed").psnr_db.mean()
        print(f"validity {k}: clean by seed {clean.round(2).to_dict()} vs identity {ident:.2f} -> "
              f"{'all valid' if (clean > ident).all() else 'INVALID ' + str(clean[clean <= ident].index.tolist())}")
    for k, t in dict(c0=c0, c1=c1, a4=a4, ee=ee, he=he).items():
        p75 = t.query("severity_order == 7").groupby("seed").psnr_db.mean()
        print(f"PSNR at sigma 75 {k}: {p75.round(1).tolist()} (mean {p75.mean():.1f}; input {inp75:.1f}; gain {p75.mean() - inp75:+.1f})")
    a = auc("c0_vs_c1"); h = auc("flat_vs_he")
    print(f"C0 - C1 AUC {a.estimate:+.2f} [{a.boot_lo:.2f}, {a.boot_hi:.2f}] (RE [{a.re_lo:.2f}, {a.re_hi:.2f}]); "
          f"C0 collapsed {n['c0']}/3, C1 {n['c1']}/3 -> {r_c1}")
    print(f"C0 - H/E AUC {h.estimate:+.2f} [{h.boot_lo:.2f}, {h.boot_hi:.2f}] -> {r_he}")
    print(f"disagreement rule: {combined}")
    x = auc("a4_vs_ee")
    print(f"A4 - E/E AUC {x.estimate:+.2f} [{x.boot_lo:.2f}, {x.boot_hi:.2f}] (RE [{x.re_lo:.2f}, {x.re_hi:.2f}]); "
          f"A4 collapsed {n['a4']}/3, E/E {n['ee']}/3")


if __name__ == "__main__":
    main()
