"""Round-2 reviewer requests (post hoc, 2026-11-17). See README.md for definitions and caveats.

Items: 1 clean fit vs robustness (correlations, absolute measures, clean-adjusted AUC); 2 low-noise cost and
clipping; 3 the 2^3 property factorial; 6 task x curvature interaction; 7 within-arm correlations;
8 A13 on absolute measures; 9 E/E baseline quality. Items 4 (provenance) and 5 (Holm) are separate files.
Run with the project .venv: ../../../../.venv/bin/python analyse_round2.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import common_r2r as cr
from common_r2r import C, J, S3

OUT = cr.HERE / "results"
OUT.mkdir(exist_ok=True)
JSRT_ARMS = ["he", "ee", "c0", "c1", "a1", "a2", "a3", "a4", "a12", "a13", "a23", "r05", "c0l1", "eel1",
             "eeaug", "c1aug", "zerobias"]
CT_ARMS = ["he", "ee", "c0", "c1", "r05"]
ROBUST_FAMILY = ["he", "c0", "c1", "a1", "a2", "a3", "a12", "a13", "r05", "c0l1"]  # reviewer B's set
EE_FAMILY = ["ee", "eel1", "eeaug", "zerobias"]
BOOT_ADJ = 10_000


# ---------------------------------------------------------------- item 1/7: per-seed summaries, correlations
def seed_summaries() -> pd.DataFrame:
    rows = [cr.seed_summary(J, a) for a in JSRT_ARMS] + [cr.seed_summary(C, a) for a in CT_ARMS]
    s = pd.concat(rows, ignore_index=True)
    s.to_csv(OUT / "seed_summary.csv", index=False, float_format="%.4f")
    return s


def corr_row(d: pd.DataFrame, label: str) -> dict:
    r = dict(set=label, n=len(d))
    if len(d) >= 3:
        for y in ("deg_auc", "p75", "abs_mean"):
            r[f"pearson_clean_{y}"] = stats.pearsonr(d.clean, d[y])[0]
            r[f"spearman_clean_{y}"] = stats.spearmanr(d.clean, d[y])[0]
    return r


def correlations(s: pd.DataFrame) -> pd.DataFrame:
    v = s[s.valid]
    rows = []
    for task, arms in ((J, JSRT_ARMS), (C, CT_ARMS)):
        for a in arms:
            d = v[(v.task == task) & (v.arm == cr.NAME[a])]
            rows.append(corr_row(d, f"{cr.c2.LABEL[task]} {cr.NAME[a]}"))
            nc = d[~d.collapsed]
            if len(nc) != len(d):
                rows.append(corr_row(nc, f"{cr.c2.LABEL[task]} {cr.NAME[a]} non-collapsed"))
    fam = v[(v.task == J) & v.arm.isin([cr.NAME[a] for a in ROBUST_FAMILY])]
    rows.append(corr_row(fam, "JSRT robust family (H/E, C0, C1, A1-A3, A12, A13, R=0.5, C0-L1), valid"))
    rows.append(corr_row(fam[~fam.collapsed], "JSRT robust family, valid non-collapsed"))
    nonaug = v[(v.task == J) & ~v.arm.isin(["E/E+aug", "C1+aug"]) & ~v.collapsed]
    rows.append(corr_row(nonaug, "JSRT all non-augmented valid non-collapsed seeds (incl. E/E family)"))
    eef = v[(v.task == J) & v.arm.isin([cr.NAME[a] for a in EE_FAMILY])]
    rows.append(corr_row(eef, "JSRT E/E family (E/E, E/E-L1, E/E+aug, zero-bias), valid"))
    ct = v[(v.task == C) & v.arm.isin(["H/E", "C0", "C1", "R=0.5"])]
    rows.append(corr_row(ct, "LoDoPaB-CT robust family (H/E, C0, C1, R=0.5), valid"))
    rows.append(corr_row(ct[~ct.collapsed], "LoDoPaB-CT robust family, valid non-collapsed"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "correlations.csv", index=False, float_format="%.3f")
    # reviewer B's two-mode split at 34.5 dB
    hi, lo = fam[fam.clean >= 34.5], fam[fam.clean < 34.5]
    split = pd.DataFrame([dict(mode="clean >= 34.5", n=len(hi), auc_min=hi.deg_auc.min(), auc_max=hi.deg_auc.max(),
                               auc_mean=hi.deg_auc.mean()),
                          dict(mode="clean < 34.5", n=len(lo), auc_min=lo.deg_auc.min(), auc_max=lo.deg_auc.max(),
                               auc_mean=lo.deg_auc.mean())])
    split.to_csv(OUT / "two_mode_split.csv", index=False, float_format="%.3f")
    return out


# ---------------------------------------------------------------- item 1/8: key contrasts, absolute measures
KEY = [  # (name, task, arm a, arm b, seed restriction a, seed restriction b, design)
    ("a7b_c0_vs_c1", J, "c0", "c1", None, None, "paired"),
    ("flat_vs_he", J, "c0", "he", S3, None, "paired"),
    ("c0_vs_ee", J, "c0", "ee", S3, None, "paired"),
    ("c0_vs_c1_unpaired_a7", C, "c0", "c1", None, None, "unpaired"),
    ("7d a13 - c0 [1001, 1002, 1003]", J, "a13", "c0", None, S3, "paired"),
    ("7c c0_l1 - ee_l1 [1001, 1002, 1003]", J, "c0l1", "eel1", None, None, "paired"),
]
MEASURES = ["deg_auc", "clean", "abs_mean", "p75"]


def key_contrasts() -> tuple[pd.DataFrame, dict]:
    rows, boots = [], {}
    for name, task, a, b, sa, sb, design in KEY:
        ea, eb = cr.arm_endpoints(task, a, sa), cr.arm_endpoints(task, b, sb)
        for m in MEASURES:
            if design == "paired":
                r = cr.paired(ea, eb, m, name, task)
            else:
                r, boot = cr.unpaired(ea, eb, m, name, task)
                boots[(name, m)] = boot
            r.update(arm_a=cr.NAME[a], arm_b=cr.NAME[b])
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "key_contrasts.csv", index=False, float_format="%.4f")
    return out, boots


def ancova(xa, ya, xb, yb) -> tuple[float, float]:
    """Adjusted difference in y (a - b) at equal x, pooled within-arm slope. Returns (diff, slope)."""
    sxx = np.sum((xa - xa.mean()) ** 2) + np.sum((xb - xb.mean()) ** 2)
    if sxx <= 1e-12:
        return np.nan, np.nan
    sxy = np.sum((xa - xa.mean()) * (ya - ya.mean())) + np.sum((xb - xb.mean()) * (yb - yb.mean()))
    beta = sxy / sxx
    return float((ya.mean() - yb.mean()) - beta * (xa.mean() - xb.mean())), float(beta)


def adjusted_auc() -> pd.DataFrame:
    rows = []
    for name, task, a, b, sa, sb, _ in KEY:
        ga = cr.arm_endpoints(task, a, sa).groupby("seed").mean()
        gb = cr.arm_endpoints(task, b, sb).groupby("seed").mean()
        xa, ya, xb, yb = ga.clean.to_numpy(), ga.deg_auc.to_numpy(), gb.clean.to_numpy(), gb.deg_auc.to_numpy()
        diff, beta = ancova(xa, ya, xb, yb)
        rng = np.random.Generator(np.random.PCG64(cr.derived_seed(f"round2|ancova|{task}|{name}")))
        reps = []
        for _ in range(BOOT_ADJ):
            ia = rng.integers(0, len(xa), len(xa)); ib = rng.integers(0, len(xb), len(xb))
            reps.append(ancova(xa[ia], ya[ia], xb[ib], yb[ib])[0])
        reps = np.array(reps); ok = np.isfinite(reps)
        lo, hi = np.quantile(-reps[ok], [0.025, 0.975])
        rows.append(dict(task=cr.c2.LABEL[task], comparison=name, arm_a=cr.NAME[a], arm_b=cr.NAME[b],
                         seeds_a=len(xa), seeds_b=len(xb), unadjusted_favours_a=float(yb.mean() - ya.mean()),
                         clean_diff_a_minus_b=float(xa.mean() - xb.mean()), within_slope_auc_per_db_clean=beta,
                         adjusted_favours_a=-diff, boot_lo=lo, boot_hi=hi, boot_valid_reps=int(ok.sum())))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "adjusted_auc.csv", index=False, float_format="%.4f")
    return out


# ---------------------------------------------------------------- item 2: low-noise cost, clipping
LEVEL_CONTRASTS = [("he_vs_ee", J, "he", "ee", None, None), ("c0_vs_ee", J, "c0", "ee", S3, None),
                   ("c1_vs_ee", J, "c1", "ee", S3, None), ("c0_vs_he", J, "c0", "he", S3, None),
                   ("he_vs_ee", C, "he", "ee", None, None), ("c0_vs_ee", C, "c0", "ee", None, None),
                   ("c1_vs_ee", C, "c1", "ee", None, None)]


def per_level() -> tuple[pd.DataFrame, pd.DataFrame]:
    means = []
    for task, arms in ((J, ["he", "ee", "c0", "c1"]), (C, ["he", "ee", "c0", "c1"])):
        for a in arms:
            e = cr.arm_endpoints(task, a).groupby("seed").mean()
            row = dict(task=cr.c2.LABEL[task], arm=cr.NAME[a], seeds=len(e), clean=e.clean.mean())
            for j, sg in enumerate(cr.c2.SIGMA[1:], start=1):
                row[f"loss_s{int(sg)}"] = e[f"L{j}"].mean(); row[f"psnr_s{int(sg)}"] = e[f"P{j}"].mean()
            means.append(row)
    means = pd.DataFrame(means)
    means.to_csv(OUT / "per_level_means.csv", index=False, float_format="%.3f")
    rows = []
    for name, task, a, b, sa, sb in LEVEL_CONTRASTS:
        ea, eb = cr.arm_endpoints(task, a, sa), cr.arm_endpoints(task, b, sb)
        shared = set(ea.index.get_level_values("seed")) & set(eb.index.get_level_values("seed"))
        for m in ["auc_le25"] + [f"L{j}" for j in range(1, 8)] + [f"P{j}" for j in range(1, 8)]:
            if shared:
                r = cr.paired(ea, eb, m, f"r2r_{name}", task)
            else:
                r, _ = cr.unpaired(ea, eb, m, f"r2r_{name}", task)
            r.update(arm_a=cr.NAME[a], arm_b=cr.NAME[b],
                     sigma=int(cr.c2.SIGMA[int(m[1:])]) if m[0] in "LP" else "<=25")
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "per_level_contrasts.csv", index=False, float_format="%.4f")
    return means, out


def clip_moments(x: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For y = clip(x + e, 0, 1), e ~ N(0, s^2): clip probability, E[y - x], E[(y - x)^2] (closed form)."""
    a, b = -x / s, (1 - x) / s
    Pa, Pb, pa, pb = stats.norm.cdf(a), stats.norm.cdf(b), stats.norm.pdf(a), stats.norm.pdf(b)
    mid = Pb - Pa
    ey = x * mid + s * (pa - pb) + (1 - Pb)
    ey2 = x ** 2 * mid + 2 * x * s * (pa - pb) + s ** 2 * (mid + a * pa - b * pb) + (1 - Pb)
    return Pa + (1 - Pb), ey - x, ey2 - 2 * x * ey + x ** 2


def clipping() -> pd.DataFrame:
    """Expected clipping per sigma from the M3 intensity histograms (10-image subsets, 32 bins of 8 levels;
    each bin is spread uniformly over its 8 grey levels). Validated in validate_round2.py against the
    measured subset clipping fractions and effective noise means (sigma 15/35/75)."""
    h = pd.read_csv(cr.SA / "r2_mechanism/results/m3_histograms.csv")
    rows = []
    for task, g in h.groupby("task"):
        levels, weights = [], []
        for _, r in g.iterrows():
            lv = np.arange(int(round(r.bin_lo * 255)), int(round(r.bin_lo * 255)) + 8) / 255
            levels.append(lv[lv <= 1.0]); weights.append(np.full((lv <= 1.0).sum(), r.fraction / (lv <= 1.0).sum()))
        x, w = np.concatenate(levels), np.concatenate(weights); w = w / w.sum()
        for sg in cr.c2.SIGMA[1:]:
            pc, sh, mse = clip_moments(x, sg / 255)
            bias2 = np.sum(w * sh) ** 2
            rows.append(dict(task=cr.c2.LABEL[task], sigma=int(sg), clip_fraction=float(np.sum(w * pc)),
                             mean_shift_8bit=float(np.sum(w * sh) * 255), input_rmse_8bit=float(np.sqrt(np.sum(w * mse)) * 255),
                             share_of_input_mse_from_mean_shift=float(bias2 / np.sum(w * mse)),
                             psnr_of_uniform_shift_db=float(20 * np.log10(255 / max(np.sum(w * sh) * 255, 1e-9)))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "clipping.csv", index=False, float_format="%.4f")
    return out


def brightening() -> pd.DataFrame:
    """PSNR under the evaluator's multiplicative brightening (x1.2/1.35/1.5) vs clean, per arm (3 seeds)."""
    rows = []
    for task in (J, C):
        for a in ("ee", "he", "c0"):
            t = cr.c2.unit_table(task, a, axis="brightness_brightening")
            t = t[t.seed.isin(S3)]
            g = t.groupby(["seed", "severity_order"]).psnr_db.mean().unstack()
            for lvl in (1, 2, 3):
                rows.append(dict(task=cr.c2.LABEL[task], arm=cr.NAME[a], factor={1: 1.2, 2: 1.35, 3: 1.5}[lvl],
                                 psnr=g[lvl].mean(), loss_vs_clean=(g[0] - g[lvl]).mean(),
                                 loss_min=(g[0] - g[lvl]).min(), loss_max=(g[0] - g[lvl]).max()))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "brightening.csv", index=False, float_format="%.3f")
    return out


# ---------------------------------------------------------------- item 3: 2^3 factorial
CELLS = {"c0": (1, 1, 1), "a1": (0, 1, 1), "a2": (1, 0, 1), "a3": (1, 1, 0),
         "a12": (0, 0, 1), "a13": (0, 1, 0), "a23": (1, 0, 0), "a4": (0, 0, 0)}  # (bias tie, down-scaling, cal. init)
EFFECTS = {"b": (1, 0, 0), "d": (0, 1, 0), "i": (0, 0, 1), "bd": (1, 1, 0), "bi": (1, 0, 1), "di": (0, 1, 1),
           "bdi": (1, 1, 1)}


def factorial_seed_table(c0_seeds=S3) -> pd.DataFrame:
    s = pd.read_csv(OUT / "seed_summary.csv")
    rows = []
    for arm, (b, d, i) in CELLS.items():
        g = s[(s.task == J) & (s.arm == cr.NAME[arm])]
        if arm == "c0":
            g = g[g.seed.isin(c0_seeds)]
        for _, r in g.iterrows():
            rows.append(dict(arm=cr.NAME[arm], b=b, d=d, i=i, seed=int(r.seed), valid=bool(r.valid),
                             collapsed=bool(r.collapsed), clean=r.clean, deg_auc=r.deg_auc, p75=r.p75,
                             abs_mean=r.abs_mean))
    return pd.DataFrame(rows)


def cell_effects(cell_means: dict) -> dict:
    """Unweighted cell-mean contrasts: main effect = mean(cells with factor) - mean(cells without);
    interaction effects via the +-1 product codes (difference of averages of the two product classes)."""
    out = {}
    for eff, mask in EFFECTS.items():
        sgn = {arm: np.prod([(1 if CELLS[arm][k] else -1) for k in range(3) if mask[k]]) for arm in CELLS}
        out[eff] = np.mean([cell_means[a] for a in CELLS if sgn[a] > 0]) - np.mean([cell_means[a] for a in CELLS if sgn[a] < 0])
    return out


def factorial() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows_coll, rows_eff = [], []
    for label, c0s in (("C0 seeds 1001-1003", S3), ("C0 seeds 1001-1008", cr.S8)):
        t = factorial_seed_table(c0s)
        v = t[t.valid]
        for arm, (b, d, i) in CELLS.items():
            g = v[v.arm == cr.NAME[arm]]
            rows_coll.append(dict(c0_set=label, arm=cr.NAME[arm], b=b, d=d, i=i, valid_seeds=len(g),
                                  invalid_seeds=int((~t[t.arm == cr.NAME[arm]].valid).sum()),
                                  collapsed=int(g.collapsed.sum()), predicted_collapse=bool(d == 0 and i == 0),
                                  mean_auc=g.deg_auc.mean(), mean_p75=g.p75.mean(), mean_clean=g.clean.mean()))
        # exact pattern checks over valid seeds
        for rule, pred in {"collapse iff neither d nor i": lambda r: r.d == 0 and r.i == 0,
                           "collapse iff no i": lambda r: r.i == 0, "collapse iff no d": lambda r: r.d == 0,
                           "collapse iff no b": lambda r: r.b == 0,
                           "collapse iff neither b nor d": lambda r: r.b == 0 and r.d == 0,
                           "collapse iff neither b nor i": lambda r: r.b == 0 and r.i == 0}.items():
            ok = sum(bool(pred(r)) == bool(r.collapsed) for _, r in v.iterrows())
            rows_eff.append(dict(c0_set=label, kind="pattern", effect=rule, estimate=ok, boot_lo=np.nan,
                                 boot_hi=np.nan, note=f"{ok} of {len(v)} valid seeds consistent"))
        dori = v[(v.d == 1) | (v.i == 1)]; neither = v[(v.d == 0) & (v.i == 0)]
        table = [[int(neither.collapsed.sum()), int((~neither.collapsed).sum())],
                 [int(dori.collapsed.sum()), int((~dori.collapsed).sum())]]
        p = stats.fisher_exact(table)[1]
        rows_eff.append(dict(c0_set=label, kind="fisher", effect="collapse: neither d nor i vs d or i",
                             estimate=p, boot_lo=np.nan, boot_hi=np.nan, note=f"table {table}"))
        # factorial effects on AUC and p75, bootstrap over seeds within cells
        for y in ("deg_auc", "p75"):
            cm = {arm: v[v.arm == cr.NAME[arm]][y].mean() for arm in CELLS}
            est = cell_effects(cm)
            rng = np.random.Generator(np.random.PCG64(cr.derived_seed(f"round2|factorial|{label}|{y}")))
            vals = {arm: v[v.arm == cr.NAME[arm]][y].to_numpy() for arm in CELLS}
            reps = {k: [] for k in EFFECTS}
            for _ in range(BOOT_ADJ):
                bm = {arm: vals[arm][rng.integers(0, len(vals[arm]), len(vals[arm]))].mean() for arm in CELLS}
                for k, val in cell_effects(bm).items():
                    reps[k].append(val)
            for k in EFFECTS:
                lo, hi = np.quantile(reps[k], [0.025, 0.975])
                rows_eff.append(dict(c0_set=label, kind=f"effect_{y}", effect=k, estimate=est[k], boot_lo=lo, boot_hi=hi,
                                     note="with factor minus without (unweighted cell means); AUC: positive = more degradation"))
    coll, eff = pd.DataFrame(rows_coll), pd.DataFrame(rows_eff)
    coll.to_csv(OUT / "factorial_cells.csv", index=False, float_format="%.3f")
    eff.to_csv(OUT / "factorial_effects.csv", index=False, float_format="%.4f")
    # bias-tie pairs among non-collapsing cells (paired over shared valid seeds; positive favours the arm WITH the tie)
    rows = []
    for with_b, without_b in (("c0", "a1"), ("a2", "a12"), ("a3", "a13")):
        ea, eb = cr.arm_endpoints(J, with_b, S3), cr.arm_endpoints(J, without_b, S3)
        for m in ("deg_auc", "p75", "clean"):
            r = cr.paired(ea, eb, m, f"r2r_bias_{with_b}_vs_{without_b}", J)
            r.update(with_tie=cr.NAME[with_b], without_tie=cr.NAME[without_b]); rows.append(r)
    pairs = pd.DataFrame(rows)
    pairs.to_csv(OUT / "factorial_bias_pairs.csv", index=False, float_format="%.4f")
    return coll, eff, pairs


# ---------------------------------------------------------------- item 6: task x curvature interaction
def interaction(boots_ct: dict) -> pd.DataFrame:
    rows = []
    ej, ej1 = cr.arm_endpoints(J, "c0"), cr.arm_endpoints(J, "c1")
    shared = sorted(set(ej.index.get_level_values("seed")) & set(ej1.index.get_level_values("seed")))
    for m in ("deg_auc", "abs_mean", "p75", "clean"):
        higher = m != "deg_auc"
        d = (ej.loc[shared, m] - ej1.loc[shared, m]) if higher else (ej1.loc[shared, m] - ej.loc[shared, m])
        mat = d.unstack("unit").sort_index().to_numpy(np.float64)
        bj = cr.c2.official_bootstrap(mat, f"{J}|mean_within_independent_unit|{m}|psnr_db|a7b_c0_vs_c1")
        _, _, dfj, sej = cr.c2.crossed_re_interval(mat)
        estj = float(mat.mean())
        bc = boots_ct[("c0_vs_c1_unpaired_a7", m)]
        ec, ec1 = cr.arm_endpoints(C, "c0"), cr.arm_endpoints(C, "c1")
        sign = 1.0 if higher else -1.0
        estc, sec, dfc = cr.unpaired_re(sign * cr.matrix(ec, m), sign * cr.matrix(ec1, m))
        diff = estj - estc
        lo, hi = np.quantile(bj - bc, [0.025, 0.975])
        se = np.sqrt(sej ** 2 + sec ** 2); df = se ** 4 / (sej ** 4 / dfj + sec ** 4 / dfc)
        t = stats.t.ppf(0.975, df)
        rows.append(dict(endpoint=m, jsrt_c0_minus_c1=estj, ct_c0_minus_c1=estc, interaction_jsrt_minus_ct=diff,
                         boot_lo=lo, boot_hi=hi, re_lo=diff - t * se, re_hi=diff + t * se, re_df=df,
                         note="positive = removing curvature helps more (hurts less) on JSRT than on CT"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "interaction.csv", index=False, float_format="%.4f")
    return out


# ---------------------------------------------------------------- item 9: E/E baseline quality
def ee_baseline() -> pd.DataFrame:
    ident = cr.c2.identity_clean(J)
    rows = []
    for a, seeds in (("ee", None), ("he", None), ("c0", S3), ("c0", cr.S8), ("c1", S3), ("c1", cr.S8),
                     ("eel1", None), ("eeaug", None), ("c0l1", None)):
        g = cr.arm_endpoints(J, a, seeds).groupby("seed").clean.mean()
        rows.append(dict(kind="arm", arm=cr.NAME[a], seeds=" ".join(map(str, g.index)), clean_mean=g.mean(),
                         clean_min=g.min(), clean_max=g.max(), minus_identity=g.mean() - ident))
    ee = cr.arm_endpoints(J, "ee")
    for a, seeds in (("he", None), ("c0", S3), ("c1", S3), ("eel1", None), ("eeaug", None)):
        r = cr.paired(cr.arm_endpoints(J, a, seeds), ee, "clean", f"r2r_clean_{a}_vs_ee", J)
        r.update(kind="paired clean vs E/E", arm=cr.NAME[a]); rows.append(r)
    out = pd.DataFrame(rows)
    out["identity_clean"] = ident
    out.to_csv(OUT / "ee_baseline.csv", index=False, float_format="%.4f")
    return out


def main() -> None:
    s = seed_summaries()
    corr = correlations(s)
    key, boots = key_contrasts()
    adj = adjusted_auc()
    means, lvl = per_level()
    clip = clipping()
    bright = brightening()
    coll, eff, pairs = factorial()
    inter = interaction(boots)
    eeb = ee_baseline()
    pd.set_option("display.width", 250)
    f = lambda v: f"{v:.2f}"  # noqa: E731
    print(corr.to_string(index=False, float_format=f))
    print(pd.read_csv(OUT / "two_mode_split.csv").to_string(index=False))
    print(key[["task", "comparison", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi", "design"]].to_string(index=False, float_format=f))
    print(adj.to_string(index=False, float_format=f))
    print(means.to_string(index=False, float_format=f))
    print(lvl[["task", "comparison", "sigma", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"]].to_string(index=False, float_format=f))
    print(clip.to_string(index=False, float_format=f)); print(bright.to_string(index=False, float_format=f))
    print(coll.to_string(index=False, float_format=f)); print(eff.to_string(index=False, float_format=f))
    print(pairs[["comparison", "endpoint", "estimate", "boot_lo", "boot_hi", "re_lo", "re_hi"]].to_string(index=False, float_format=f))
    print(inter.to_string(index=False, float_format=f)); print(eeb.to_string(index=False, float_format=f))


if __name__ == "__main__":
    main()
