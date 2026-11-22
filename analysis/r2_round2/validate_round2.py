"""Second, independent checks (V2) for the round-2 statistics. Writes results/validation.json.

1. Paired and unpaired contrasts reproduce the existing analysis CSVs exactly (same bootstrap namespaces).
2. Pearson/Spearman: scipy vs a hand-rolled implementation (average ranks for ties).
3. Clean-adjusted AUC: pooled within-arm slope formula (analyse_round2.ancova) vs least squares on [1, arm, clean].
4. Factorial: unweighted cell-mean contrasts vs least squares on the saturated effect-coded model.
5. Clipping: closed-form moments vs Monte Carlo; histogram-based subset estimates vs the measured subset
   clipping fractions and effective noise means (r2_mechanism M3, sigma 15/35/75).
6. Unpaired replicates reproduce crossed_unpaired.unpaired_crossed.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from scipy import stats

import analyse_round2 as ar
import common_r2r as cr
from crossed_unpaired import unpaired_crossed

RES = cr.HERE / "results"
out: dict = {}

# 1. reproduction of existing CSVs
key = pd.read_csv(RES / "key_contrasts.csv")
refs = {
    ("a7b_c0_vs_c1", "deg_auc"): (cr.R1 / "a7b_inference.csv", "a7b_c0_vs_c1"),
    ("a7b_c0_vs_c1", "clean"): (cr.R1 / "a7b_inference.csv", "a7b_c0_vs_c1"),
    ("7d a13 - c0 [1001, 1002, 1003]", "deg_auc"): (cr.R1 / "a7cdf_inference.csv", "7d a13 - c0 [1001, 1002, 1003]"),
    ("7c c0_l1 - ee_l1 [1001, 1002, 1003]", "deg_auc"): (cr.R1 / "a7cdf_inference.csv", "7c c0_l1 - ee_l1 [1001, 1002, 1003]"),
    ("c0_vs_c1_unpaired_a7", "deg_auc"): (cr.SA / "r2_sensitivity/results/a7a_c0_vs_c1.csv", "C0 - C1 (7a)"),
    ("c0_vs_c1_unpaired_a7", "clean"): (cr.SA / "r2_sensitivity/results/a7a_c0_vs_c1.csv", "C0 - C1 (7a)"),
}
rep = []
for (name, ep), (path, refname) in refs.items():
    a = key[(key.comparison == name) & (key.endpoint == ep)].iloc[0]
    r = pd.read_csv(path); r = r[(r.comparison == refname) & (r.endpoint == ep)].iloc[0]
    d = max(abs(a.estimate - r.estimate), abs(a.boot_lo - r.boot_lo), abs(a.boot_hi - r.boot_hi),
            abs(a.re_lo - r.re_lo), abs(a.re_hi - r.re_hi))
    rep.append(dict(comparison=name, endpoint=ep, reference=path.name, max_abs_diff=float(d)))
out["reproduction"] = rep
# flat_vs_he against the amendment-6 inference file, if present
a6 = cr.R1 / "amendment6_inference.csv"
if a6.exists():
    r = pd.read_csv(a6); r = r[(r.comparison == "flat_vs_he") & (r.endpoint == "deg_auc")]
    if len(r):
        a = key[(key.comparison == "flat_vs_he") & (key.endpoint == "deg_auc")].iloc[0]
        out["reproduction"].append(dict(comparison="flat_vs_he", endpoint="deg_auc", reference=a6.name,
                                        max_abs_diff=float(max(abs(a.estimate - r.estimate.iloc[0]),
                                                               abs(a.boot_lo - r.boot_lo.iloc[0]),
                                                               abs(a.boot_hi - r.boot_hi.iloc[0])))))


# 2. correlations
def ranks(v):
    order = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[order] = np.arange(1, len(v) + 1)
    for val in np.unique(v):
        idx = v == val
        r[idx] = r[idx].mean()
    return r


def pearson(x, y):
    x = x - x.mean(); y = y - y.mean()
    return float(np.sum(x * y) / np.sqrt(np.sum(x * x) * np.sum(y * y)))


s = pd.read_csv(RES / "seed_summary.csv"); s = s[s.valid]
fam = s[(s.task == cr.J) & s.arm.isin([cr.NAME[a] for a in ar.ROBUST_FAMILY])]
c0 = s[(s.task == cr.J) & (s.arm == "C0")]
corr = {}
for label, d in (("robust_family", fam), ("C0_8", c0)):
    x, y = d.clean.to_numpy(), d.deg_auc.to_numpy()
    corr[label] = dict(n=len(d), pearson_scipy=float(stats.pearsonr(x, y)[0]), pearson_v2=pearson(x, y),
                       spearman_scipy=float(stats.spearmanr(x, y)[0]), spearman_v2=pearson(ranks(x), ranks(y)))
out["correlations"] = corr

# 3. ANCOVA
anc = []
for name, task, a, b, sa, sb, _ in ar.KEY:
    ga = cr.arm_endpoints(task, a, sa).groupby("seed").mean(); gb = cr.arm_endpoints(task, b, sb).groupby("seed").mean()
    diff, _ = ar.ancova(ga.clean.to_numpy(), ga.deg_auc.to_numpy(), gb.clean.to_numpy(), gb.deg_auc.to_numpy())
    X = np.column_stack([np.ones(len(ga) + len(gb)), np.r_[np.ones(len(ga)), np.zeros(len(gb))],
                         np.r_[ga.clean.to_numpy(), gb.clean.to_numpy()]])
    coef = np.linalg.lstsq(X, np.r_[ga.deg_auc.to_numpy(), gb.deg_auc.to_numpy()], rcond=None)[0]
    anc.append(dict(comparison=name, formula=diff, lstsq=float(coef[1]), abs_diff=float(abs(diff - coef[1]))))
out["ancova"] = anc

# 4. factorial
t = ar.factorial_seed_table(cr.S3); v = t[t.valid]
cm = {arm: v[v.arm == cr.NAME[arm]].deg_auc.mean() for arm in ar.CELLS}
eff = ar.cell_effects(cm)
rows, yv = [], []
for arm, (b, d, i) in ar.CELLS.items():
    xb, xd, xi = (2 * b - 1, 2 * d - 1, 2 * i - 1)
    rows.append([1, xb, xd, xi, xb * xd, xb * xi, xd * xi, xb * xd * xi]); yv.append(cm[arm])
coef = np.linalg.lstsq(np.array(rows, float), np.array(yv), rcond=None)[0]
names = ["b", "d", "i", "bd", "bi", "di", "bdi"]
out["factorial"] = [dict(effect=k, cell_mean_contrast=float(eff[k]), two_times_lstsq_coef=float(2 * coef[j + 1]),
                         abs_diff=float(abs(eff[k] - 2 * coef[j + 1]))) for j, k in enumerate(names)]

# 5. clipping
rng = np.random.default_rng(20261117)
mc = []
for x0, sg in itertools.product((0.0, 0.02, 0.2, 0.5, 0.98), (5, 25, 75)):
    pc, sh, mse = ar.clip_moments(np.array([x0]), sg / 255)
    e = rng.normal(0, sg / 255, 400_000); y = np.clip(x0 + e, 0, 1)
    mc.append(dict(x=x0, sigma=sg, clip_cf=float(pc[0]), clip_mc=float(np.mean((x0 + e < 0) | (x0 + e > 1))),
                   shift_cf=float(sh[0]), shift_mc=float(np.mean(y - x0)), mse_cf=float(mse[0]), mse_mc=float(np.mean((y - x0) ** 2))))
out["clip_closed_form_vs_mc_max_abs"] = {k: float(max(abs(r[f"{k}_cf"] - r[f"{k}_mc"]) for r in mc)) for k in ("clip", "shift", "mse")}
clip = pd.read_csv(RES / "clipping.csv")
m3 = pd.read_csv(cr.SA / "r2_mechanism/results/m3_task_stats.csv")
full = pd.read_csv(cr.SA / "r2_mechanism/results/m3_task_stats_full.csv")
cmp = []
for task, lab in ((cr.J, "JSRT"), (cr.C, "LoDoPaB-CT")):
    for sg in (15, 35, 75):
        est = clip[(clip.task == lab) & (clip.sigma == sg)].iloc[0]
        sub = m3[m3.task == task]; fl = full[full.task == task]
        cmp.append(dict(task=lab, sigma=sg, clip_hist_estimate=float(est.clip_fraction),
                        clip_measured_subset=float(sub[f"clip_frac_sigma{sg}"].mean()),
                        clip_measured_all_test=float(fl[f"clip_frac_sigma{sg}"].mean()), n_all_test=int(fl[f"clip_frac_sigma{sg}"].notna().sum()),
                        shift_hist_estimate_8bit=float(est.mean_shift_8bit),
                        shift_measured_subset_8bit=float(sub[f"eff_noise_mean_sigma{sg}"].mean())))
out["clip_vs_measured"] = cmp

# 6. unpaired reproduction
ea, eb = cr.arm_endpoints(cr.C, "c0"), cr.arm_endpoints(cr.C, "c1")
a, b = -cr.matrix(ea, "deg_auc"), -cr.matrix(eb, "deg_auc")
ns = f"{cr.C}|mean_within_independent_unit|deg_auc|psnr_db|c0_vs_c1_unpaired_a7"
ref = unpaired_crossed(a, b, ns); boot = cr.unpaired_boot(a, b, ns)
est, se, df = cr.unpaired_re(a, b)
out["unpaired_reproduction"] = dict(boot_lo_diff=float(abs(np.quantile(boot, 0.025) - ref["boot_lo"])),
                                    boot_hi_diff=float(abs(np.quantile(boot, 0.975) - ref["boot_hi"])),
                                    re_se_diff=float(abs(se - ref["re_se"])), re_df_diff=float(abs(df - ref["re_df"])))

(RES / "validation.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
