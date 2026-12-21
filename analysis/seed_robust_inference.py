"""Seed-robust sensitivity analyses of the eight primary decisions (post hoc, round-1 review).

For each task it computes the primary paired effects from the terminal per-unit metrics and
reports them under four interval constructions:

1. the official paired crossed bootstrap. The official replicate stream is reproduced
   exactly from the recorded derived seeds, which also gives bootstrap p-values for the
   non-inferiority and robustness tests;
2. a seed-level t-interval on the per-seed paired means (n_seeds - 1 df);
3. a crossed random-effects interval (seed x unit, balanced two-way layout with one
   observation per cell). Var(mean) = (MS_seed + MS_unit - MS_resid) / (S U), with
   Satterthwaite df. In this balanced design that is the small-sample (Kenward-Roger type)
   interval;
4. Holm adjustment across the four robustness tests, and separately across the four
   non-inferiority tests.

It also reports:
- the full-range degradation area in the planned physical coordinate sigma/sigma_max (the
  ordinal coordinate was used by the original analysis);
- the absolute-PSNR area, using the identity Delta_AUC = area(PSNR_H - PSNR_E) - Delta_clean;
- DIV2K fidelity inside its trained noise range (sigma = 15 and 25).

Nothing here replaces the prespecified decisions; it shows which of them depend on the
interval construction. Run from the repository root with .venv/bin/python.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GEN = Path(__file__).resolve().parents[1] / "results" / "original_comparison"
OUT = Path(__file__).resolve().parent
REPLICATES = 10_000
ROOT_SEED = 314159
AXIS = {"div2k": "gaussian", "jsrt_bone": "gaussian", "lodopab_ct_exploratory": "gaussian",
        "fastmri": "rician"}
SIGMA = {"gaussian": [0, 5, 10, 15, 25, 35, 50, 75], "rician": [0, 5, 10, 15, 25, 35, 50]}
LABEL = {"div2k": "DIV2K", "jsrt_bone": "JSRT", "lodopab_ct_exploratory": "LoDoPaB-CT",
         "fastmri": "fastMRI"}
MARGIN = -0.20


def derived_seed(namespace: str) -> int:
    material = f"hypergan-post-m4-generator-bootstrap-v1|{ROOT_SEED}|{namespace}"
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big")


def official_bootstrap(matrix: np.ndarray, namespace: str) -> np.ndarray:
    """Replicates exactly as in analysis/post_m4_generator.py::_crossed_bootstrap."""
    rng = np.random.Generator(np.random.PCG64(derived_seed(namespace)))
    out = np.empty(REPLICATES)
    for i in range(REPLICATES):
        s = rng.integers(0, matrix.shape[0], size=matrix.shape[0])
        u = rng.integers(0, matrix.shape[1], size=matrix.shape[1])
        out[i] = np.mean(matrix[s[:, None], u[None, :]], dtype=np.float64)
    return out


def crossed_re_interval(matrix: np.ndarray) -> tuple[float, float, float, float]:
    S, U = matrix.shape
    if S < 2 or U < 2:
        # A crossed interval requires replication along both axes.
        return (np.nan,) * 4
    grand = matrix.mean()
    seed_means, unit_means = matrix.mean(axis=1), matrix.mean(axis=0)
    ms_s = U * np.sum((seed_means - grand) ** 2) / (S - 1)
    ms_u = S * np.sum((unit_means - grand) ** 2) / (U - 1)
    resid = matrix - seed_means[:, None] - unit_means[None, :] + grand
    ms_e = np.sum(resid ** 2) / ((S - 1) * (U - 1))
    combo = max(ms_s + ms_u - ms_e, ms_s / U)  # guard: never below the seed term alone
    se = np.sqrt(combo / (S * U))
    df = combo ** 2 / (ms_s ** 2 / (S - 1) + ms_u ** 2 / (U - 1) + ms_e ** 2 / ((S - 1) * (U - 1)))
    t = stats.t.ppf(0.975, df)
    return grand - t * se, grand + t * se, float(df), float(se)


def seed_t_interval(matrix: np.ndarray) -> tuple[float, float]:
    m = matrix.mean(axis=1)
    half = stats.t.ppf(0.975, len(m) - 1) * m.std(ddof=1) / np.sqrt(len(m))
    return m.mean() - half, m.mean() + half


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, running, adjusted = len(items), 0.0, {}
    for rank, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[key] = running
    return adjusted


def main() -> None:
    paired = pd.read_parquet(GEN / "paired_unit_effects.parquet")
    paired = paired[(paired.aggregation == "mean_within_independent_unit") & (paired.metric == "psnr_db")]
    units = pd.read_parquet(GEN / "independent_unit_metrics.parquet")
    rows, p_rob, p_ni = [], {}, {}
    for ds, axis in AXIS.items():
        for endpoint in ("clean", "normalized_degradation_auc"):
            sel = paired[(paired.dataset == ds) & (paired.endpoint == endpoint)
                         & (paired.corruption_axis == ("nominal" if endpoint == "clean" else axis))]
            mat = sel.pivot(index="seed", columns="independent_unit_id", values="oriented_effect").sort_index()
            matrix = mat.to_numpy(np.float64)
            ns = f"{ds}|mean_within_independent_unit|{'clean' if endpoint == 'clean' else 'auc|' + axis}|psnr_db|ee|he"
            boot = official_bootstrap(matrix, ns)
            lo_b, hi_b = np.quantile(boot, [0.025, 0.975])
            lo_t, hi_t = seed_t_interval(matrix)
            lo_r, hi_r, df_r, _ = crossed_re_interval(matrix)
            if endpoint == "clean":
                p = min(1.0, 2 * float(np.mean(boot <= MARGIN)))  # two-sided-equivalent NI p
                p_ni[ds] = p
            else:
                p = min(1.0, 2 * min(float(np.mean(boot <= 0)), float(np.mean(boot >= 0))))
                p_rob[ds] = p
            rows.append(dict(task=LABEL[ds], endpoint=endpoint, estimate=matrix.mean(),
                             boot_lo=lo_b, boot_hi=hi_b, seed_t_lo=lo_t, seed_t_hi=hi_t,
                             re_lo=lo_r, re_hi=hi_r, re_df=df_r, boot_p=p,
                             seeds=matrix.shape[0], units=matrix.shape[1]))
    table = pd.DataFrame(rows)
    hr, hn = holm(p_rob), holm(p_ni)
    inv = {v: k for k, v in LABEL.items()}
    table["holm_p"] = [hn[inv[t]] if e == "clean" else hr[inv[t]] for t, e in zip(table.task, table.endpoint)]

    # Physical-coordinate full area, absolute-PSNR area and DIV2K in-range fidelity.
    extra = []
    for ds, axis in AXIS.items():
        part = units[(units.dataset == ds) & (units.corruption_axis == axis)]
        wide = part.pivot_table(index=["seed", "independent_unit_id"], columns=["model_id", "severity_order"],
                                values="psnr_db")
        sig = np.array(SIGMA[axis], dtype=float)
        x_phys = sig / sig[-1]
        ee = wide["ee"].to_numpy(); he = wide["he"].to_numpy()
        d = he - ee
        auc_phys = np.trapz((ee[:, :1] - ee), x_phys, axis=1) - np.trapz((he[:, :1] - he), x_phys, axis=1)
        abs_area_phys = np.trapz(d, x_phys, axis=1)
        idx = wide.index
        def agg(v):
            s = pd.Series(v, index=idx).groupby(level=0).mean().to_numpy()
            m = pd.Series(v, index=idx).unstack(level=1).to_numpy()
            lo, hi, df, _ = crossed_re_interval(m)
            return float(m.mean()), float(lo), float(hi), float(s.min()), float(s.max())
        rec = dict(task=LABEL[ds])
        rec["auc_physical"] = agg(auc_phys)
        rec["abs_area_physical"] = agg(abs_area_phys)
        if ds == "div2k":
            for k in (3, 4):  # sigma 15 and 25
                rec[f"psnr_diff_sigma{int(sig[k])}"] = agg(d[:, k])
        extra.append(rec)

    lines = ["# Seed-robust sensitivity of the primary decisions (post hoc)", "",
             "Intervals: official crossed bootstrap (reproduced exactly); seed-level t; "
             "crossed random effects (balanced ANOVA, Satterthwaite df). Holm across the four "
             "tasks within each endpoint family. Non-inferiority margin -0.20 dB.", "",
             "| Task | Endpoint | Estimate | Bootstrap 95% | Seed-level t 95% | Crossed RE 95% (df) | p (boot) | Holm p |",
             "| --- | --- | ---: | --- | --- | --- | ---: | ---: |"]
    for r in table.itertuples():
        lines.append(f"| {r.task} | {r.endpoint} | {r.estimate:+.3f} | [{r.boot_lo:.3f}, {r.boot_hi:.3f}] | "
                     f"[{r.seed_t_lo:.3f}, {r.seed_t_hi:.3f}] | [{r.re_lo:.3f}, {r.re_hi:.3f}] ({r.re_df:.1f}) | "
                     f"{r.boot_p:.4f} | {r.holm_p:.4f} |")
    lines += ["", "## Planned coordinate, absolute area and DIV2K in-range fidelity",
              "Each entry: estimate, crossed-RE 95% interval, per-seed range.", ""]
    for rec in extra:
        for k, v in rec.items():
            if k == "task":
                continue
            lines.append(f"- {rec['task']} {k}: {v[0]:+.3f} [{v[1]:.3f}, {v[2]:.3f}]; seeds {v[3]:+.3f} to {v[4]:+.3f}")
    (OUT / "seed_robust_inference.md").write_text("\n".join(lines) + "\n")
    table.to_csv(OUT / "seed_robust_inference.csv", index=False, float_format="%.6f")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
