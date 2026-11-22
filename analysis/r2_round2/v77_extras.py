"""Post hoc additions for manuscript v7.7 (internal review, points R1-R3). Not protocol verdicts.

1. Key contrasts under three measures: degradation AUC with equally spaced levels (primary, j/7), the
   planned spacing sigma/75 (protocol deviation check) and mean absolute PSNR over sigma > 0.
   Rows already computed elsewhere are reused from their CSVs; missing rows are computed here with the
   same interval code (paired crossed bootstrap and RE; unpaired crossed bootstrap where seeds differ).
2. Pooled two-sided Fisher test of the original collapse counts over both medical tasks.
3. E/E validity sensitivity: the original JSRT E/E seed whose clean PSNR is below the identity map is
   dropped and H/E vs E/E recomputed on the two remaining seeds.
4. Collapse rates of the runs excluded as invalid, and the post hoc factorial rule with them included.
5. A12 and A23 vs C0 on all valid seeds (1001-1006).
6. The 2^3 property factorial of round 2 (analyse_round2.factorial) recomputed with the Amendment 9 seeds of A12
   and A23 (1001-1006); same cells, validity, collapse indicator, cell-mean effects and bootstrap. The round-2
   outputs (factorial_*.csv, seed_summary.csv) are left unchanged; this writes v77_factorial_*.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
R1 = HERE.parent / "r1_controls"
R2S = HERE.parent / "r2_sensitivity"
sys.path[:0] = [str(R1), str(R2S), str(HERE.parent)]
import analyse_a7cdf as a7  # noqa: E402
import analyse_l0_lodopab as l0  # noqa: E402
import common as cm  # noqa: E402
from crossed_unpaired import unpaired_crossed  # noqa: E402

J, C, S3 = a7.J, a7.C, a7.S3
OUT = HERE / "results"


def ends(t: pd.DataFrame) -> pd.DataFrame:
    return cm.gaussian_endpoints(t)


def follow(prefix: str, seeds, task: str, valid_only: bool = True) -> pd.DataFrame:
    m = a7.load(prefix, seeds)
    if valid_only:
        m = a7.valid(m, task, prefix, [])
    return l0.unit_table(m)


def paired(ea, eb, name, task, tag, higher_better):
    sh = sorted(set(ea.index.get_level_values("seed")) & set(eb.index.get_level_values("seed")))
    r = cm.interval(ea.loc[sh][tag], eb.loc[sh][tag], name, task, tag, higher_better)
    r["design"] = f"paired {len(sh)} seeds"
    return r


def unpaired(ea, eb, name, task, tag, higher_better):
    sign = 1.0 if higher_better else -1.0
    ma = ea[tag].unstack("unit").sort_index(axis=1).to_numpy()
    mb = eb[tag].unstack("unit").sort_index(axis=1).to_numpy()
    r = unpaired_crossed(sign * ma, sign * mb, f"{task}|{tag}|{name}|v77")
    r.update(task=cm.LABEL[task], comparison=name, endpoint=tag, design=f"unpaired {ma.shape[0]}+{mb.shape[0]}")
    return r


def main() -> None:
    OUT.mkdir(exist_ok=True)
    e = {
        "j_he": ends(cm.unit_table(J, "he")), "j_ee": ends(cm.unit_table(J, "ee")),
        "j_c0": ends(follow("jsrt_bone_he_followup_r1c_r0_fold0_seed", range(1001, 1009), J)),
        "j_c1": ends(follow("jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", range(1001, 1009), J)),
        "j_c0l1": ends(follow("jsrt_bone_he_followup_r1c_r0l1only_fold0_seed", S3, J)),
        "j_eel1": ends(follow("jsrt_bone_ee_followup_r1c_l1only_fold0_seed", S3, J)),
        "j_eeaff": ends(follow("jsrt_bone_ee_followup_r1c_affineln_fold0_seed", S3, J)),
        "j_a12": ends(follow("jsrt_bone_he_followup_r1c_a12freebiasstdscale_fold0_seed", range(1001, 1007), J)),
        "j_a23": ends(follow("jsrt_bone_he_followup_r1c_a23stdscalekaiming_fold0_seed", range(1001, 1007), J)),
        "c_he": ends(cm.unit_table(C, "he")),
        "c_c0": ends(follow("lodopab_ct_exploratory_he_followup_r1c_r0_seed", range(1001, 1006), C)),
        "c_c1": ends(follow("lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", (1004, 1005, 1006, 1007, 1008, 1009), C)),
    }
    rows = []
    specs = [("JSRT H/E vs E/E", "j_he", "j_ee", J, "p"), ("JSRT C0 vs H/E", "j_c0", "j_he", J, "p3"),
             ("JSRT C0 vs C1 (8 seeds)", "j_c0", "j_c1", J, "p"), ("JSRT C0 vs E/E", "j_c0", "j_ee", J, "p3"),
             ("CT C0 vs H/E", "c_c0", "c_he", C, "p3"), ("CT C0 vs C1", "c_c0", "c_c1", C, "u"),
             ("JSRT C0 (L1) vs E/E (L1)", "j_c0l1", "j_eel1", J, "p"),
             ("JSRT E/E-affine vs E/E", "j_eeaff", "j_ee", J, "p"), ("JSRT E/E-affine vs C0", "j_eeaff", "j_c0", J, "p3"),
             ("JSRT A12 vs C0 (all valid)", "j_a12", "j_c0", J, "p"), ("JSRT A23 vs C0 (all valid)", "j_a23", "j_c0", J, "p")]
    for name, x, y, task, kind in specs:
        ex, ey = e[x], e[y]
        if kind == "p3":
            ex = ex.loc[ex.index.get_level_values("seed").isin(S3)]
        for tag, hb in (("deg_auc", False), ("deg_auc_phys", False), ("abs_mean", True), ("clean", True)):
            rows.append(unpaired(ex, ey, name, task, tag, hb) if kind == "u" else paired(ex, ey, name, task, tag, hb))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "v77_key_measures.csv", index=False, float_format="%.4f")
    show = res[res.endpoint.isin(["deg_auc", "deg_auc_phys", "abs_mean"])]
    print(show[["comparison", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi", "design"]]
          .to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    # 2. pooled Fisher (original comparison): E/E 3/3 JSRT + 2/3 CT; H/E 0/3 + 0/3
    p = fisher_exact([[5, 1], [0, 6]])[1]
    print(f"pooled Fisher E/E 5/6 vs H/E 0/6: p = {p:.4f}")
    # 3. E/E validity sensitivity (JSRT): drop the E/E seed below the identity map
    ident = a7.identity(J)
    ee_clean = e["j_ee"].clean.groupby("seed").mean()
    keep = ee_clean[ee_clean > ident].index.tolist()
    print(f"E/E JSRT clean by seed {ee_clean.round(2).to_dict()} identity {ident:.3f} -> valid {keep}")
    r = paired(e["j_he"], e["j_ee"].loc[e["j_ee"].index.get_level_values("seed").isin(keep)], "JSRT H/E vs E/E (valid E/E seeds)", J, "deg_auc", False)
    print(f"H/E vs E/E on valid E/E seeds {keep}: {r['estimate']:.2f} [{r['boot_lo']:.2f}, {r['boot_hi']:.2f}] RE [{r['re_lo']:.2f}, {r['re_hi']:.2f}]")
    pd.DataFrame([r]).to_csv(OUT / "v77_ee_validity_sensitivity.csv", index=False, float_format="%.4f")
    # 4. excluded runs: collapse at sigma 75 and clean PSNR
    excl = [("JSRT A2-1001", "jsrt_bone_he_followup_r1c_a2stdscale_fold0_seed", 1001, J),
            ("JSRT A12-1001", "jsrt_bone_he_followup_r1c_a12freebiasstdscale_fold0_seed", 1001, J),
            ("JSRT A12-1005", "jsrt_bone_he_followup_r1c_a12freebiasstdscale_fold0_seed", 1005, J),
            ("JSRT A23-1002", "jsrt_bone_he_followup_r1c_a23stdscalekaiming_fold0_seed", 1002, J),
            ("JSRT A23-1005", "jsrt_bone_he_followup_r1c_a23stdscalekaiming_fold0_seed", 1005, J),
            ("JSRT C1-1005", "jsrt_bone_he_followup_r1c_r1reduced_fold0_seed", 1005, J),
            ("JSRT R2-1001", "jsrt_bone_he_followup_r1c_r2_fold0_seed", 1001, J),
            ("CT C1-1005", "lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", 1005, C)]
    er = []
    for name, pre, s, task in excl:
        m = a7.load(pre, (s,))
        k, n, rates = a7.n_coll(m, task, name)
        clean = l0.unit_table(m).query("severity_order == 0").psnr_db.mean()
        er.append(dict(run=name, clean=clean, identity=a7.identity(task), below_input_sigma75=list(rates.values())[0]))
    er = pd.DataFrame(er)
    er.to_csv(OUT / "v77_excluded_runs.csv", index=False, float_format="%.4f")
    print(er.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    # factorial rule with excluded seeds included (cells lacking both down-scaling and calibration: A23, A4)
    print("rule incl. excluded: A23 excluded seeds collapsed:",
          {r.run: bool(r.below_input_sigma75 > 0.5) for r in er.itertuples() if "A23" in r.run},
          "| A2/A12 excluded seeds collapsed:", {r.run: bool(r.below_input_sigma75 > 0.5) for r in er.itertuples() if "A2-" in r.run or "A12" in r.run})



def factorial_v77() -> None:
    """Item 6: round-2 factorial with A12 and A23 seeds 1001-1006 (C0 cell on seeds 1001-1003, as in round 2)."""
    import analyse_round2 as ar
    import common_r2r as cr
    for arm in ("a12", "a23"):
        folder, prefix, _ = cr.FOLLOW[(J, arm)]
        cr.FOLLOW[(J, arm)] = (folder, prefix, tuple(range(1001, 1007)))
    s = pd.read_csv(OUT / "seed_summary.csv")
    s = s[~((s.task == J) & s.arm.isin([cr.NAME["a12"], cr.NAME["a23"]]))]
    s = pd.concat([s] + [cr.seed_summary(J, a) for a in ("a12", "a23")], ignore_index=True)
    label = "C0 seeds 1001-1003, A12/A23 seeds 1001-1006"
    rows = []
    for arm, (b, d, i) in ar.CELLS.items():
        g = s[(s.task == J) & (s.arm == cr.NAME[arm])]
        if arm == "c0":
            g = g[g.seed.isin(S3)]
        rows += [dict(arm=cr.NAME[arm], b=b, d=d, i=i, seed=int(r.seed), valid=bool(r.valid), collapsed=bool(r.collapsed),
                      clean=r.clean, deg_auc=r.deg_auc, p75=r.p75) for r in g.itertuples()]
    t = pd.DataFrame(rows); v = t[t.valid]
    coll = pd.DataFrame([dict(c0_set=label, arm=cr.NAME[arm], b=b, d=d, i=i, valid_seeds=int((v.arm == cr.NAME[arm]).sum()),
                              invalid_seeds=int((~t[t.arm == cr.NAME[arm]].valid).sum()),
                              collapsed=int(v[v.arm == cr.NAME[arm]].collapsed.sum()), predicted_collapse=bool(d == 0 and i == 0),
                              mean_auc=v[v.arm == cr.NAME[arm]].deg_auc.mean(), mean_p75=v[v.arm == cr.NAME[arm]].p75.mean(),
                              mean_clean=v[v.arm == cr.NAME[arm]].clean.mean()) for arm, (b, d, i) in ar.CELLS.items()])
    eff = []
    for rule, pred in {"collapse iff neither d nor i": lambda r: r.d == 0 and r.i == 0,
                       "collapse iff no i": lambda r: r.i == 0, "collapse iff no d": lambda r: r.d == 0,
                       "collapse iff no b": lambda r: r.b == 0}.items():
        ok = sum(bool(pred(r)) == bool(r.collapsed) for r in v.itertuples())
        eff.append(dict(c0_set=label, kind="pattern", effect=rule, estimate=ok, boot_lo=np.nan, boot_hi=np.nan,
                        note=f"{ok} of {len(v)} valid seeds consistent"))
    neither, dori = v[(v.d == 0) & (v.i == 0)], v[(v.d == 1) | (v.i == 1)]
    table = [[int(neither.collapsed.sum()), int((~neither.collapsed).sum())],
             [int(dori.collapsed.sum()), int((~dori.collapsed).sum())]]
    eff.append(dict(c0_set=label, kind="fisher", effect="collapse: neither d nor i vs d or i",
                    estimate=fisher_exact(table)[1], boot_lo=np.nan, boot_hi=np.nan, note=f"table {table}"))
    for y in ("deg_auc", "p75"):
        est = ar.cell_effects({arm: v[v.arm == cr.NAME[arm]][y].mean() for arm in ar.CELLS})
        vals = {arm: v[v.arm == cr.NAME[arm]][y].to_numpy() for arm in ar.CELLS}
        rng = np.random.Generator(np.random.PCG64(cr.derived_seed(f"round2|factorial|{label}|{y}")))
        reps = {k: [] for k in ar.EFFECTS}
        for _ in range(ar.BOOT_ADJ):
            bm = {arm: vals[arm][rng.integers(0, len(vals[arm]), len(vals[arm]))].mean() for arm in ar.CELLS}
            for k, val in ar.cell_effects(bm).items():
                reps[k].append(val)
        for k in ar.EFFECTS:
            lo, hi = np.quantile(reps[k], [0.025, 0.975])
            eff.append(dict(c0_set=label, kind=f"effect_{y}", effect=k, estimate=est[k], boot_lo=lo, boot_hi=hi,
                            note="with factor minus without (unweighted cell means); AUC: positive = more degradation"))
    coll.to_csv(OUT / "v77_factorial_cells.csv", index=False, float_format="%.3f")
    pd.DataFrame(eff).to_csv(OUT / "v77_factorial_effects.csv", index=False, float_format="%.4f")
    print(coll.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(pd.DataFrame(eff).to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
    factorial_v77()
