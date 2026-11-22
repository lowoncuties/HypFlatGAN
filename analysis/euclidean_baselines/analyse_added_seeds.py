"""Euclidean generators, remaining blocks (docs/protocol/followup/r1c_amendment10_euclidean_baselines.md).

E/E + calibrated initialization, all planned seeds (1001-1005; block 10c). An invalid run is excluded with no
replacement. The reading ("0 of 5 valid seeds collapse and the bootstrap interval of the arm vs E/E above +delta ->
the property gives the Euclidean generator the robustness; at least 2 of 5 collapse -> it does not; otherwise
inconclusive") is applied as written: with fewer than five valid seeds the first branch cannot hold, so the reading
is "does not" if at least two valid seeds collapse and "inconclusive" otherwise.

Evaluator check (block 10a): the original E/E and E/E+aug seed-1001 checkpoints re-evaluated with the evaluator of
these runs must reproduce the stored per-image metrics to 1e-4 dB before new and original seeds are pooled.

E/E and E/E+aug on JSRT to 8 seeds (block 10a): collapse counts with exact bounds; C0 vs E/E paired over the shared
seeds; the pooled two-task Fisher test E/E vs H/E. Every statistic with and without E/E seed 1001 (clean PSNR below
the identity map in the original comparison).
E/E on LoDoPaB-CT to 8 seeds (block 10d): collapse counts; C0 vs E/E paired over the shared seeds 1001-1005.
Collapse = below-identity rate > 0.5 at sigma = 75 (JSRT: unit means over replicates; LoDoPaB-CT: replicate 0, as
for the earlier CT arms). Intervals: paired crossed bootstrap and crossed random effects (analyse_r1_controls).
Positive estimates favour the first-named arm.
Writes added_seeds_inference.csv. Usage (from the repository root): python analysis/euclidean_baselines/analyse_added_seeds.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
sys.path[:0] = [str(ANALYSIS / "r1_controls"), str(ANALYSIS / "r2_sensitivity")]
METRICS = Path(os.environ.get("HGC_METRICS", ANALYSIS.parent / "data" / "metrics"))

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

import analyse_a7cdf as a  # noqa: E402
import analyse_l0_lodopab as l0  # noqa: E402
from analyse_r1_controls import collapse, compare, endpoints, unit_table_confirmatory  # noqa: E402

J, C = a.J, a.C
# Optional: folder with the original per-case metrics of the CT E/E seeds (only for re-deriving the stored CT
# collapse rates). The JSRT E/E seed-1001 original used by the evaluator check is among the per-run metrics.
ORIG = Path(sys.argv[1]) if len(sys.argv) > 1 else None


def unit_followup_r1(tag: str, seeds) -> pd.DataFrame:
    m = pd.concat(pd.read_parquet(METRICS / f"jsrt_bone_ee_followup_r1_{tag}_fold0_seed{s}_test_metrics.parquet")
                  for s in seeds)
    return m[m.corruption_axis == "gaussian"]


def abs_measures(t: pd.DataFrame) -> pd.DataFrame:
    """Per seed: mean PSNR over sigma > 0 and PSNR at sigma = 75 (unit means)."""
    g = t[t.severity_order > 0].groupby(["seed", "independent_unit_id"]).psnr_db.mean().groupby("seed").mean()
    s75 = t[t.severity_order == 7].groupby("seed").psnr_db.mean()
    return pd.DataFrame({"abs_mean_psnr": g, "psnr_sigma75": s75})


def abs_endpoints(t: pd.DataFrame) -> pd.DataFrame:
    """Unit-level absolute measures in the layout compare() expects (column 'clean' = the measure, higher = better)."""
    out = {}
    for name, sel in (("abs_mean_psnr", t.severity_order > 0), ("psnr_sigma75", t.severity_order == 7)):
        out[name] = (t[sel].groupby(["seed", "independent_unit_id"]).psnr_db.mean()
                     .rename_axis(["seed", "unit"]).sort_index())
    return pd.DataFrame(out)


def contrasts(ea, eb, ta, tb, name, dataset):
    rows = compare(ea, eb, name, dataset)
    aa, ab = abs_endpoints(ta), abs_endpoints(tb)
    for col in ("abs_mean_psnr", "psnr_sigma75"):
        fa = pd.DataFrame({"clean": aa[col], "deg_auc": aa[col]})
        fb = pd.DataFrame({"clean": ab[col], "deg_auc": ab[col]})
        r = [x for x in compare(fa, fb, f"{name} [{col}]", dataset) if x["endpoint"] == "clean"][0]
        r["endpoint"] = col
        rows.append(r)
    return rows


def shared(*frames):
    s = set.intersection(*(set(f.index.get_level_values("seed")) for f in frames))
    return sorted(s)


def main() -> None:
    log, rows = [], []
    # ---- evaluator check -------------------------------------------------------------------------------
    key = ["source_unit_id", "corruption", "corruption_axis", "severity_order", "replicate"]
    check = {}
    if True:
        pairs = {"ee_1001": ("a10eq_jsrt_bone_ee_m7_seed1001_test_metrics.parquet",
                             "jsrt_bone_ee_m7_generator_confirmatory_fold0_seed1001_test_metrics.parquet"),
                 "eeaug_1001": ("a10eq_jsrt_bone_ee_noiseaug_seed1001_test_metrics.parquet",
                                "jsrt_bone_ee_followup_r1_noiseaug_fold0_seed1001_test_metrics.parquet")}
        for k, (n, o) in pairs.items():
            x, y = pd.read_parquet(METRICS / n), pd.read_parquet(METRICS / o)
            mm = x.merge(y, on=key, suffixes=("_n", "_o"))
            d = float((mm.psnr_db_n - mm.psnr_db_o).abs().max())
            check[k] = (len(mm) == len(x) == len(y)) and d <= 1e-4
            log.append(f"evaluator check {k}: {len(mm)}/{len(x)} cases matched, max |dPSNR| = {d:.2g} dB -> "
                       f"{'PASS' if check[k] else 'FAIL'}")
    pool_ok = all(check.values()) if check else False

    # ---- 10c E/E + calibrated initialization -------------------------------------------------------------
    mc = a.valid(a.load("jsrt_bone_ee_followup_r1c_eecalib_fold0_seed", range(1001, 1006)), J, "ee_calib", log)
    kc, nc, rc = a.n_coll(mc, J, "ee_calib")
    tc = l0.unit_table(mc); ec = endpoints(tc)
    ee3 = unit_table_confirmatory("ee"); e_ee3 = endpoints(ee3)
    m_c0 = a.valid(a.load("jsrt_bone_he_followup_r1c_r0_fold0_seed", range(1001, 1009)), J, "c0_jsrt", log)
    t_c0 = l0.unit_table(m_c0); e_c0 = endpoints(t_c0)
    sh = shared(ec, e_ee3)
    rows += contrasts(ec.loc[sh], e_ee3.loc[sh], tc[tc.seed.isin(sh)], ee3[ee3.seed.isin(sh)],
                      f"10c ee_calib vs E/E {sh}", J)
    sh = shared(ec, e_c0)
    rows += contrasts(ec.loc[sh], e_c0.loc[sh], tc[tc.seed.isin(sh)], t_c0[t_c0.seed.isin(sh)],
                      f"10c ee_calib vs C0 {sh}", J)

    # ---- 10a E/E and E/E+aug to 8 seeds (JSRT) ------------------------------------------------------------
    m_new = a.valid(a.load("jsrt_bone_ee_followup_r1c_ee_fold0_seed", range(1004, 1009)), J, "ee_new", log)
    t_ee = pd.concat([ee3, l0.unit_table(m_new)[ee3.columns]])
    clean_orig = ee3[ee3.severity_order == 0].groupby("seed").psnr_db.mean()
    log.append(f"validity ee_orig (rule not applied in the 28-model comparison): clean {clean_orig.round(2).to_dict()} "
               f"(identity {a.identity(J):.2f})")
    e_ee = endpoints(t_ee)
    coll_ee = collapse("ee", t_ee)
    m_aug_new = a.valid(a.load("jsrt_bone_ee_followup_r1c_noiseaug_fold0_seed", range(1004, 1009)), J, "eeaug_new", log)
    m_aug_old = unit_followup_r1("noiseaug", (1001, 1002, 1003))
    a.valid(m_aug_old, J, "eeaug_orig", log)
    t_aug = pd.concat([l0.unit_table(m_aug_old), l0.unit_table(m_aug_new)])
    e_aug = endpoints(t_aug)
    coll_aug = collapse("eeaug", t_aug)

    def count(coll, drop=()):
        c = coll[~coll.seed.isin(drop)]
        return int((c.below_identity_sigma75 > 0.5).sum()), len(c)

    for drop, tag in (((), "all"), ((1001,), "without seed 1001")):
        k, n = count(coll_ee, drop)
        log.append(f"10a E/E collapse ({tag}): {a.cp(k, n)}; rates {coll_ee.set_index('seed').below_identity_sigma75.round(2).to_dict()}")
    k, n = count(coll_aug)
    log.append(f"10a E/E+aug collapse: {a.cp(k, n)}; rates {coll_aug.set_index('seed').below_identity_sigma75.round(2).to_dict()}")
    for drop, tag in (((), ""), ((1001,), " excl 1001")):
        sh = [s for s in shared(e_c0, e_ee) if s not in drop]
        rows += contrasts(e_c0.loc[sh], e_ee.loc[sh], t_c0[t_c0.seed.isin(sh)], t_ee[t_ee.seed.isin(sh)],
                          f"10a C0 vs E/E{tag} {sh}", J)
    # E/E+aug vs C1+aug over 1001-1003 (unchanged seeds; reported for completeness)
    m_c1aug = a.valid(a.load("jsrt_bone_he_followup_r1d_r1reduced_noiseaug_fold0_seed", (1001, 1002, 1003)), J,
                      "c1aug", log)
    t_c1aug = l0.unit_table(m_c1aug); e_c1aug = endpoints(t_c1aug)
    sh = shared(e_aug, e_c1aug)
    rows += contrasts(e_aug.loc[sh], e_c1aug.loc[sh], t_aug[t_aug.seed.isin(sh)], t_c1aug[t_c1aug.seed.isin(sh)],
                      f"10a E/E+aug vs C1+aug {sh}", J)
    # E/E+aug vs E/E over all shared seeds (descriptive)
    sh = shared(e_aug, e_ee)
    rows += contrasts(e_aug.loc[sh], e_ee.loc[sh], t_aug[t_aug.seed.isin(sh)], t_ee[t_ee.seed.isin(sh)],
                      f"10a E/E+aug vs E/E {sh}", J)

    # ---- 10b/10c arms against the pooled E/E (protocol 10b: paired over shared seeds; unpaired over all valid
    #      E/E seeds after 10a). For 10c this is a sensitivity check of the reading applied on E/E 1001-1003.
    arms = {"std_unet": "jsrt_bone_ee_followup_r1c_stdunet_lrx03_fold0_seed",
            "ee_down": "jsrt_bone_ee_followup_r1c_eedownscale_fold0_seed"}
    tt = {k: l0.unit_table(a.valid(a.load(p, range(1001, 1006)), J, k, [])) for k, p in arms.items()}
    tt["ee_calib"] = tc
    for k, t in tt.items():
        ek = endpoints(t)
        sh = shared(ek, e_ee)
        rows += contrasts(ek.loc[sh], e_ee.loc[sh], t[t.seed.isin(sh)], t_ee[t_ee.seed.isin(sh)],
                          f"10 {k} vs pooled E/E paired {sh}", J)
        for drop, tag in (((), "all valid"), ((1001,), "excl 1001")):
            eb = e_ee[~e_ee.index.get_level_values("seed").isin(drop)]
            rows += a.unpaired(ek, eb, f"10 {k} vs pooled E/E unpaired ({tag}, {eb.index.get_level_values('seed').nunique()} seeds)", J)

    # ---- 10d E/E on LoDoPaB-CT to 8 seeds -------------------------------------------------------------------
    mct_new = a.valid(a.load("lodopab_ct_exploratory_ee_followup_r1c_ee_seed", range(1004, 1009)), C, "ee_ct_new", log)
    ct3 = unit_table_confirmatory("ee", C)
    clean_ct = ct3[ct3.severity_order == 0].groupby("seed").psnr_db.mean()
    log.append(f"validity ee_ct_orig: clean {clean_ct.round(2).to_dict()} (identity {a.identity(C):.2f})")
    t_ct = pd.concat([ct3, l0.unit_table(mct_new)[ct3.columns]])
    e_ct = endpoints(t_ct)
    r_new = l0.collapse_rates(mct_new)
    r_new = dict(zip(r_new[r_new.arm == "flat"].seed, r_new[r_new.arm == "flat"].below))
    fm = pd.read_csv(ANALYSIS / "failure_modes_v1.csv.gz")
    top = fm[(fm.task == C) & (fm.severity_order == 7) & (fm.arm == "ee")]
    r_old = top.assign(b=top.psnr_pred < top.psnr_input).groupby("seed").b.mean().to_dict()
    if ORIG is not None:  # the CT collapse computation reproduces the stored original rates
        mo = pd.concat(pd.read_parquet(ORIG / f"lodopab_ct_ee_m7_generator_confirmatory_seed{s}.parquet")
                       for s in (1001, 1002, 1003))
        ro = l0.collapse_rates(mo[mo.corruption_axis == "gaussian"])
        ro = dict(zip(ro[ro.arm == "flat"].seed, ro[ro.arm == "flat"].below))
        log.append(f"10d collapse recomputed on original E/E CT seeds {dict((s, round(v, 3)) for s, v in ro.items())} "
                   f"vs stored {dict((s, round(v, 3)) for s, v in r_old.items())}")
    rates_ct = {**r_old, **r_new}
    k_ct = sum(v > 0.5 for v in rates_ct.values())
    log.append(f"10d E/E CT collapse: {a.cp(k_ct, len(rates_ct))}; rates {dict((s, round(v, 2)) for s, v in sorted(rates_ct.items()))}")
    m_c0ct = a.valid(a.load("lodopab_ct_exploratory_he_followup_r1c_r0_seed", range(1001, 1006)), C, "c0_ct", log)
    t_c0ct = l0.unit_table(m_c0ct); e_c0ct = endpoints(t_c0ct)
    sh = shared(e_c0ct, e_ct)
    rows += contrasts(e_c0ct.loc[sh], e_ct.loc[sh], t_c0ct[t_c0ct.seed.isin(sh)], t_ct[t_ct.seed.isin(sh)],
                      f"10d C0 vs E/E (CT) {sh}", C)

    # ---- pooled two-task Fisher test, E/E vs H/E ------------------------------------------------------------
    he = fm[(fm.task.isin([J, C])) & (fm.severity_order == 7) & (fm.arm == "he")]
    k_he = int((he.assign(b=he.psnr_pred < he.psnr_input).groupby(["task", "seed"]).b.mean() > 0.5).sum())
    n_he = he.groupby(["task", "seed"]).ngroups
    k_j, n_j = count(coll_ee)
    k_j1, n_j1 = count(coll_ee, (1001,))
    for tag, (kk, nn) in {"original (E/E 5 of 6)": (5, 6),
                          "after 10a (JSRT 8 + CT 3)": (k_j + 2, n_j + 3),
                          "after 10a and 10d (JSRT 8 + CT 8)": (k_j + k_ct, n_j + len(rates_ct)),
                          "after 10a and 10d, without JSRT E/E 1001": (k_j1 + k_ct, n_j1 + len(rates_ct))}.items():
        p = fisher_exact([[kk, nn - kk], [k_he, n_he - k_he]])[1]
        log.append(f"pooled Fisher E/E vs H/E, {tag}: E/E {kk}/{nn}, H/E {k_he}/{n_he}, two-sided p = {p:.2g}")

    # ---- readings -----------------------------------------------------------------------------------------
    res = pd.DataFrame(rows)
    res.to_csv(HERE / "added_seeds_inference.csv", index=False, float_format="%.4f")
    r = res[res.comparison.str.startswith("10c ee_calib vs E/E") & (res.endpoint == "deg_auc")].iloc[0]
    if nc >= 5:
        reading = ("gives the robustness" if kc == 0 and r.boot_lo > 1.9 else "does not" if kc >= 2 else "inconclusive")
    else:
        reading = "does not" if kc >= 2 else "inconclusive"
    print("\n".join(log))
    s = ec.deg_auc.groupby("seed").mean()
    print(f"10c ee_calib: collapse {a.cp(kc, nc)} {rc} | AUC {s.round(2).to_dict()} mean {s.mean():.2f} | clean "
          f"{ec.clean.groupby('seed').mean().round(2).to_dict()} | abs {abs_measures(tc).round(2).to_dict('index')}")
    print(f"reading 10c ee_calib ({nc} valid of 5 planned): {reading}")
    print(f"10a pooling allowed by the evaluator check: {pool_ok}")
    for nm, e in (("E/E JSRT", e_ee), ("E/E+aug JSRT", e_aug), ("E/E CT", e_ct)):
        print(f"{nm}: AUC per seed {e.deg_auc.groupby('seed').mean().round(2).to_dict()} | clean "
              f"{e.clean.groupby('seed').mean().round(2).to_dict()}")
    keep = ["comparison", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi", "seeds"]
    print(res[keep].to_string(index=False, float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
