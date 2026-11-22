"""Supplementary Fig. S1 (the LoDoPaB-CT seeds), rebuilt from the per-run test metrics, and the loaders and styles
shared with make_fig_noise_curves.py (Fig. 2).

Inputs (read only):
  * original E/E and H/E arms: results/original_comparison/independent_unit_metrics.parquet
  * follow-up runs: data/metrics/<run_id>_test_metrics.parquet (or $HGC_METRICS)
  * noisy-input PSNR: analysis/failure_modes_v1.csv.gz
Usage (from the repository root): python figures/make_figures_tnnls.py   (writes figures/out/fig_lodopab_seeds.*)
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[1]
ANALYSIS = REPO / "analysis"
R1 = ANALYSIS / "r1_controls"
FM = ANALYSIS / "failure_modes_v1.csv.gz"
GEN = REPO / "results" / "original_comparison"
METRICS = Path(os.environ.get("HGC_METRICS", REPO / "data" / "metrics"))
OUTDIR = HERE / "out"
SIGMA = [0, 5, 10, 15, 25, 35, 50, 75]
SEEDS = (1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009)  # LoDoPaB-CT follow-up seeds
JSRT_SEEDS = (1001, 1002, 1003)  # JSRT figure: the prespecified three seeds of the first block

# Fixed entity colours (validated categorical palette, light mode); identity is also carried by
# marker and line style so that the figures survive grayscale printing.
STYLE = {
    "ee": dict(color="#eb6834", marker="o", ls="-", label="E/E"),
    "he": dict(color="#2a78d6", marker="s", ls="-", label="H/E"),
    "flat": dict(color="#1baf7a", marker="^", ls="-", label=r"C0 (flat, $R=0$)"),
    "r1": dict(color="#2a78d6", marker="s", ls="--", label=r"C1 ($R=1$)"),
    "eeaug": dict(color="#eb6834", marker="o", ls="--", label="E/E+aug"),
    "heaug": dict(color="#2a78d6", marker="s", ls="--", label=r"C1+aug ($R=1$)"),
    "a1": dict(color="#6250d6", marker="D", ls="-", label="A1 no bias tie"),
    "a2": dict(color="#eda100", marker="v", ls="-", label="A2 no down-scaling"),
    "a3": dict(color="#008300", marker="P", ls="--", label="A3 no calibration"),
    "eeref": dict(color="#b9b8b1", marker="o", ls="-", label="E/E (reference)"),
    "a4": dict(color="#e34948", marker="X", ls="-.", label="A4 none of the three"),
}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "lines.linewidth": 1.2, "lines.markersize": 3.2, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
})


def unit_table(paths: list[Path]) -> pd.DataFrame | None:
    paths = [p for p in paths if p.exists()]
    if not paths:
        return None
    m = pd.concat(pd.read_parquet(p) for p in paths)
    m = m[m.corruption_axis == "gaussian"]
    return (m.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
             .agg(psnr_db=("psnr_db", "mean")))


def confirmatory(model: str, dataset: str) -> pd.DataFrame:
    u = pd.read_parquet(GEN / "independent_unit_metrics.parquet")
    u = u[(u.dataset == dataset) & (u.corruption_axis == "gaussian") & (u.model_id == model)]
    return u[["seed", "independent_unit_id", "severity_order", "psnr_db"]]


def followup(prefix: str, folder: str = "inputs_r1c", seeds=SEEDS) -> pd.DataFrame | None:
    return unit_table([METRICS / f"{prefix}{s}_test_metrics.parquet" for s in seeds])


def curve(t: pd.DataFrame) -> pd.Series:
    """Mean PSNR per level: units averaged within seed, then seeds averaged."""
    return t.groupby(["seed", "severity_order"]).psnr_db.mean().groupby("severity_order").mean()


def input_curve(task: str) -> pd.Series:
    fm = pd.read_csv(FM)
    fm = fm[fm.task == task].drop_duplicates(["slice", "severity_order"])
    return fm.groupby("severity_order").psnr_input.mean()


def style_axes(ax, ylabel: bool) -> None:
    ax.set_xticks(range(8), SIGMA)
    ax.set_xlabel(r"Gaussian noise $\sigma$ (8-bit)")
    if ylabel:
        ax.set_ylabel("Test PSNR (dB)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def valid_only(t: pd.DataFrame | None, ident0: float) -> pd.DataFrame | None:
    """Drop seeds that fail the prespecified validity criterion (clean PSNR not above the identity map)."""
    if t is None:
        return None
    clean = t[t.severity_order == 0].groupby("seed").psnr_db.mean()
    return t[t.seed.isin(clean[clean > ident0].index)]


def fig_lodopab() -> None:
    task = "lodopab_ct_exploratory"
    ident = input_curve(task)
    orig = {"ee": confirmatory("ee", task), "he": confirmatory("he", task)}
    red = {"flat": followup("lodopab_ct_exploratory_he_followup_r1c_r0_seed"),
           "r1": followup("lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed")}
    # Runs that fail the prespecified validity criterion (clean PSNR below the identity map) are
    # not drawn: R = 1 seed 1005 did not train and was replaced by seed 1006 (see the LoDoPaB-CT
    # results section).
    for key, t in red.items():
        if t is not None:
            clean = t[t.severity_order == 0].groupby("seed").psnr_db.mean()
            red[key] = t[t.seed.isin(clean[clean > ident[0]].index)]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.0), sharey=True)
    for i, (ax, (title, group)) in enumerate(zip(axes, [("(a) Original arms", orig),
                                                       ("(b) Reduced-form arms", red)])):
        ax.plot(ident.index, ident.values, color=INK, ls=":", lw=1.0, label="Noisy input")
        for key, t in group.items():
            if t is None:
                continue
            st = STYLE[key]
            per_seed = t.groupby(["seed", "severity_order"]).psnr_db.mean().unstack(0)
            collapsed = [sd for sd in per_seed.columns if key == "flat" and per_seed[sd].iloc[-1] < ident.iloc[-1]]
            first = next(sd for sd in per_seed.columns if sd not in collapsed)
            name = {"flat": "C0 (flat)", "r1": r"C1 ($R=1$)"}.get(key, st["label"])
            for sd in per_seed.columns:
                ax.plot(per_seed.index, per_seed[sd].values, color=st["color"],
                        ls="--" if sd in collapsed else st["ls"], lw=0.9,
                        marker=st["marker"], markersize=2.4, markeredgecolor="white", markeredgewidth=0.3,
                        label=f"{name} (per seed)" if sd == first else None)
        ax.set_title(title, loc="left")
        style_axes(ax, ylabel=(i == 0))
        ax.legend(frameon=False, loc="upper right", handlelength=2.0, fontsize=6.0)
    axes[0].set_ylim(0, 50)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_lodopab_seeds")


def save(fig, name: str) -> None:
    fig.savefig(OUTDIR / f"{name}.pdf", metadata={"CreationDate": None})  # no date: reruns reproduce the file
    fig.savefig(OUTDIR / f"{name}.png", dpi=220)
    plt.close(fig)
    print("wrote", name)


if __name__ == "__main__":
    fig_lodopab()
