"""Summaries and figures for the post hoc mechanism analysis (runs locally on the fetched server outputs).

Seed-level statistics: each seed contributes the mean over the 10 subset images. C0 vs C1 is described by the
seed means and an exact two-sample permutation p-value over seed means (exploratory, two-sided, difference in
means).
"""
from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FormatStrFormatter, NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NODATE = {"CreationDate": None}  # PDF metadata without a date, so reruns reproduce the files

HERE = Path(__file__).resolve().parent.parent
RES, FIG = HERE / "results", HERE / "figures"
TASK_LABEL = {"jsrt_bone": "JSRT (bone suppression)", "lodopab_ct_exploratory": "LoDoPaB-CT"}
ARM_LABEL = {"ee": "E/E", "he": "H/E", "c0": "C0 (flat)", "c1": "C1 (R=1)"}
COLOR = {"ee": "#b9b8b1", "he": "#2a78d6", "c0": "#eb6834", "c1": "#1baf7a"}
MARK = {"ee": "s", "he": "o", "c0": "^", "c1": "D"}


def perm_p(a: np.ndarray, b: np.ndarray) -> float:
    pooled = np.concatenate([a, b]); n = len(a); obs = abs(a.mean() - b.mean())
    diffs = [abs(pooled[list(i)].mean() - np.delete(pooled, list(i)).mean())
             for i in itertools.combinations(range(len(pooled)), n)]
    return float(np.mean(np.array(diffs) >= obs - 1e-12))


def m1() -> pd.DataFrame:
    m = pd.read_csv(RES / "m1_noise_transfer.csv")
    cols = ["gain", "band_low", "band_mid", "band_high", "gain_dark", "gain_rest", "sat_out",
            "mean_shift_out_8bit", "psnr_out", "psnr_in"]
    seed = m.groupby(["task", "arm", "seed", "sigma"])[cols].mean().reset_index()
    seed.to_csv(RES / "m1_seed_means.csv", index=False)
    summ = seed.groupby(["task", "arm", "sigma"])[cols].agg(["mean", "min", "max"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(RES / "m1_summary.csv", index=False, float_format="%.4f")
    rows = []
    for (task, sigma), g in seed.groupby(["task", "sigma"]):
        for col in ("gain", "band_mid", "band_high"):
            a = g[g.arm == "c0"][col].to_numpy(); b = g[g.arm == "c1"][col].to_numpy()
            rows.append(dict(task=task, sigma=sigma, measure=col, c0_mean=a.mean(), c0_min=a.min(), c0_max=a.max(),
                             c1_mean=b.mean(), c1_min=b.min(), c1_max=b.max(), diff_c0_minus_c1=a.mean() - b.mean(),
                             perm_p=perm_p(a, b), n_c0=len(a), n_c1=len(b)))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "m1_c0_vs_c1.csv", index=False, float_format="%.4f")
    return seed


def fig_m1(seed: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=False)
    for ax, task in zip(axes, TASK_LABEL):
        g = seed[seed.task == task]
        for arm in ("ee", "he", "c0", "c1"):
            h = g[g.arm == arm]
            for s, hs in h.groupby("seed"):
                ax.plot(hs.sigma, hs.gain, color=COLOR[arm], lw=0.6, alpha=0.5)
            mean = h.groupby("sigma").gain.mean()
            ax.plot(mean.index, mean.values, color=COLOR[arm], marker=MARK[arm], lw=1.6, ms=4, label=ARM_LABEL[arm])
        ax.set_title(TASK_LABEL[task], fontsize=8); ax.set_xlabel("Gaussian noise $\\sigma$ (8-bit)", fontsize=8)
        ax.set_xticks([15, 35, 75]); ax.tick_params(labelsize=7); ax.set_yscale("log")
        ax.axhline(1.0, color="k", lw=0.6, ls=":")
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g")); ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks([0.3, 0.5, 1, 2, 3]); ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Noise gain $\\|f(x+n)-f(x)\\|/\\|n\\|$", fontsize=8)
    axes[1].legend(fontsize=6.5, ncol=2, loc="upper left", frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig_m1_noise_gain.pdf", metadata=NODATE); fig.savefig(FIG / "fig_m1_noise_gain.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3))
    bands = ("band_low", "band_mid", "band_high")
    for ax, task in zip(axes, TASK_LABEL):
        g = seed[(seed.task == task) & (seed.sigma == 75)]
        width = 0.2
        for i, arm in enumerate(("ee", "he", "c0", "c1")):
            h = g[g.arm == arm]
            vals = [h[b].mean() for b in bands]
            ax.bar(np.arange(3) + (i - 1.5) * width, vals, width, color=COLOR[arm], label=ARM_LABEL[arm])
            for j, b in enumerate(bands):
                ax.scatter(np.full(len(h), j + (i - 1.5) * width), h[b], s=4, color="k", zorder=3)
        ax.set_xticks(range(3)); ax.set_xticklabels(["low\n(<1/8)", "mid\n(1/8-1/4)", "high\n(>1/4)"], fontsize=7)
        ax.set_yscale("log"); ax.axhline(1.0, color="k", lw=0.6, ls=":"); ax.tick_params(labelsize=7)
        ax.set_title(f"{TASK_LABEL[task]}, $\\sigma=75$", fontsize=8); ax.grid(alpha=0.3, lw=0.4, axis="y")
    axes[0].set_ylabel("Output/input noise power", fontsize=8)
    axes[1].legend(fontsize=6.5, ncol=2, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig_m1_bands.pdf", metadata=NODATE); fig.savefig(FIG / "fig_m1_bands.png", dpi=200)
    plt.close(fig)


def m2() -> pd.DataFrame | None:
    files = [RES / f"m2_layer_stats_{t}.csv" for t in TASK_LABEL]
    if not all(f.exists() for f in files):
        return None
    m = pd.concat(pd.read_csv(f) for f in files)
    cols = [c for c in m.columns if c not in ("task", "seed", "image", "sigma", "layer")]
    seed = m.groupby(["task", "seed", "sigma", "layer"])[cols].mean().reset_index()
    seed.to_csv(RES / "m2_seed_means.csv", index=False)
    summ = seed.groupby(["task", "sigma", "layer"])[cols].agg(["mean", "min", "max"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(RES / "m2_summary.csv", index=False, float_format="%.4f")
    return seed


def fig_m2(seed: pd.DataFrame) -> None:
    order = ([f"enc{i}.{p}" for i in range(4) for p in ("first", "second")] + ["bottleneck.first", "bottleneck.second"]
             + [f"dec{i}.{p}" for i in range(4) for p in ("first", "second")] + ["head"])
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for ax, (col, lab) in zip(axes, (("s_p90", "patch radius $s$ (90th pct.)"),
                                     ("d_norm", "departure from flat, after LN"))):
        for task, ls in (("jsrt_bone", "-"), ("lodopab_ct_exploratory", "--")):
            for sigma, col_ in ((0, "#2a78d6"), (75, "#eb6834")):
                g = seed[(seed.task == task) & (seed.sigma == sigma)]
                if col not in g:
                    continue
                y = g.groupby("layer")[col].mean().reindex(order)
                ax.plot(range(len(order)), y.values, ls=ls, color=col_, marker="o", ms=2.5, lw=1,
                        label=f"{'JSRT' if task == 'jsrt_bone' else 'CT'}, $\\sigma$={sigma}")
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=90, fontsize=5.5)
        ax.set_ylabel(lab, fontsize=8); ax.tick_params(axis="y", labelsize=7); ax.grid(alpha=0.3, lw=0.4)
    axes[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig_m2_layers.pdf", metadata=NODATE); fig.savefig(FIG / "fig_m2_layers.png", dpi=200)
    plt.close(fig)


def fig_m3() -> None:
    h = pd.read_csv(RES / "m3_histograms.csv")
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for task, col in (("jsrt_bone", "#2a78d6"), ("lodopab_ct_exploratory", "#eb6834")):
        g = h[h.task == task]
        ax.step(g.bin_lo * 255, g.fraction, where="post", color=col, label=TASK_LABEL[task])
    for s in (15, 35, 75):
        ax.axvline(s, color="k", lw=0.5, ls=":")
    ax.set_xlabel("clean input intensity (8-bit); dotted: noise $\\sigma$", fontsize=7)
    ax.set_ylabel("fraction of pixels", fontsize=7); ax.tick_params(labelsize=7); ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig(FIG / "fig_m3_histograms.pdf", metadata=NODATE); fig.savefig(FIG / "fig_m3_histograms.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    s1 = m1(); fig_m1(s1); fig_m3()
    s2 = m2()
    if s2 is not None:
        fig_m2(s2)
    print(pd.read_csv(RES / "m1_c0_vs_c1.csv").round(3).to_string(index=False))
