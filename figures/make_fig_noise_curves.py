"""Fig. 2: test PSNR under Gaussian noise, four panels (two rows).

  (a) bone suppression, removing curvature: E/E, H/E, C0 (first three seeds per arm);
  (b) low-dose CT, removing curvature: E/E, C1, C0 (all valid seeds per arm of the earlier runs), and C1 and C0 of
      the paired replication on new seeds as separate curves (dotted, open markers; never pooled);
  (c) bone suppression, the three properties: C0, the variants that keep two properties, the variant
      that keeps none, E/E, and E/E with only the feature down-scaling (first three seeds per arm);
  (d) low-dose CT, down-scaling: E/E, E/E with only the feature down-scaling, and C0, each on the five seeds of the
      paired replication (3001-3005); E/E and E/E+scal. are the runs of the down-scaling test on low-dose CT.
Mean over seeds of the per-seed mean PSNR; shading: range over seeds. Same inputs, loaders and validity rule as
figures/make_figures_tnnls.py, which is imported.
Usage (from the repository root): python figures/make_fig_noise_curves.py   (writes figures/out/)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures_tnnls as mf  # noqa: E402

plt = mf.plt
J3 = mf.JSRT_SEEDS
CT = "lodopab_ct_exploratory"
STYLE = dict(mf.STYLE)
STYLE.update({
    "flat": dict(STYLE["flat"], label="C0 (flat)"),
    "r1": dict(STYLE["r1"], label="C1"),
    "two": dict(color="#6250d6", marker=None, ls="-", label="two properties kept"),
    "a4": dict(STYLE["a4"], label="no property kept"),
    # E/E keeps its colour and marker of panels (a) and (b); E/E+scal. gets its own colour.
    "eeref": dict(STYLE["ee"], label="E/E"),
    "eescal": dict(color="#eda100", marker="v", ls="--", label="E/E+scal."),
})
# Paired replication on low-dose CT: the colours and markers of C0 and C1, dotted lines and open markers.
STYLE["flat_repl"] = dict(STYLE["flat"], ls=":", label="C0, replication")
STYLE["r1_repl"] = dict(STYLE["r1"], ls=":", label="C1, replication")
REPLICATION_SEEDS = (3001, 3002, 3003, 3004, 3005)
EARLIER_C0 = (1001, 1002, 1003, 1004, 1005)
EARLIER_C1 = (1004, 1005, 1006, 1007, 1008, 1009)


def draw(ax, key: str, t: pd.DataFrame, band: bool = True, label: bool = True, lw: float | None = None,
         hollow: bool = False) -> None:
    st = STYLE[key]
    per_seed = t.groupby(["seed", "severity_order"]).psnr_db.mean().unstack("severity_order")
    c = per_seed.mean(axis=0)
    if band:
        ax.fill_between(per_seed.columns, per_seed.min(axis=0), per_seed.max(axis=0), color=st["color"],
                        alpha=0.13, lw=0)
    ax.plot(c.index, c.values, color=st["color"], marker=st["marker"], ls=st["ls"],
            label=st["label"] if label else None,
            **(dict(markerfacecolor="white", markeredgecolor=st["color"], markeredgewidth=0.7) if hollow else
               dict(markeredgecolor="white", markeredgewidth=0.4)),
            **({"lw": lw} if lw else {}))


def main() -> None:
    ident_j, ident_c = mf.input_curve("jsrt_bone"), mf.input_curve(CT)
    v = mf.valid_only
    ee_j, he_j = mf.confirmatory("ee", "jsrt_bone"), mf.confirmatory("he", "jsrt_bone")
    c0_j = v(mf.followup("jsrt_bone_he_followup_r1c_r0_fold0_seed", seeds=J3), ident_j[0])
    two = [v(mf.followup(f"jsrt_bone_he_followup_r1c_{a}_fold0_seed", seeds=J3), ident_j[0])
           for a in ("a1freebias", "a2stdscale", "a3kaiming")]
    a4 = v(mf.followup("jsrt_bone_he_followup_r1c_a4euclidend_fold0_seed", seeds=J3), ident_j[0])
    scal = v(mf.followup("jsrt_bone_ee_followup_r1c_eedownscale_fold0_seed", seeds=J3), ident_j[0])
    # Low-dose CT: the three planned E/E seeds and all valid follow-up seeds of C0 and C1.
    ee_c = mf.confirmatory("ee", CT)
    c0_c = v(mf.followup("lodopab_ct_exploratory_he_followup_r1c_r0_seed", seeds=EARLIER_C0), ident_c[0])
    c1_c = v(mf.followup("lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", seeds=EARLIER_C1), ident_c[0])
    # The paired replication on new seeds is drawn on its own.
    c0_r = v(mf.followup("lodopab_ct_exploratory_he_followup_r1c_r0_seed", seeds=REPLICATION_SEEDS), ident_c[0])
    c1_r = v(mf.followup("lodopab_ct_exploratory_he_followup_r1c_r1reduced_seed", seeds=REPLICATION_SEEDS),
             ident_c[0])
    # Panel (d): the down-scaling test on low-dose CT, on the seeds of the replication.
    ee_n = v(mf.followup("lodopab_ct_exploratory_ee_followup_r1c_ee_seed", seeds=REPLICATION_SEEDS), ident_c[0])
    scal_n = v(mf.followup("lodopab_ct_exploratory_ee_followup_r1c_eedownscale_seed", seeds=REPLICATION_SEEDS),
               ident_c[0])

    fig, axes = plt.subplots(2, 2, figsize=(7.16, 3.7), sharey=True)
    ax = axes[0, 0]
    ax.plot(ident_j.index, ident_j.values, color=mf.INK, ls=":", lw=1.0, label="Noisy input")
    for k, t in (("ee", ee_j), ("he", he_j), ("flat", c0_j)):
        draw(ax, k, t)
    ax.set_title("(a) Bone suppression, curvature", loc="left")
    ax = axes[0, 1]
    ax.plot(ident_c.index, ident_c.values, color=mf.INK, ls=":", lw=1.0, label="Noisy input")
    for k, t in (("ee", ee_c), ("r1", c1_c), ("flat", c0_c)):
        draw(ax, k, t)
    for k, t in (("r1_repl", c1_r), ("flat_repl", c0_r)):
        draw(ax, k, t, band=False, lw=0.9, hollow=True)
    ax.set_title("(b) Low-dose CT, curvature", loc="left")
    ax = axes[1, 0]
    ax.plot(ident_j.index, ident_j.values, color=mf.INK, ls=":", lw=1.0, label="Noisy input")
    draw(ax, "eeref", ee_j, band=False)
    draw(ax, "flat", c0_j, band=False)
    for i, t in enumerate(two):
        draw(ax, "two", t, band=False, label=(i == 0), lw=0.7)
    draw(ax, "a4", a4)
    draw(ax, "eescal", scal)
    ax.set_title("(c) Bone suppression, properties", loc="left")
    ax = axes[1, 1]
    ax.plot(ident_c.index, ident_c.values, color=mf.INK, ls=":", lw=1.0, label="Noisy input")
    draw(ax, "eeref", ee_n)
    draw(ax, "flat", c0_r, band=False)
    draw(ax, "eescal", scal_n)
    ax.set_title("(d) Low-dose CT, down-scaling", loc="left")
    for i, ax in enumerate(axes.flat):
        mf.style_axes(ax, ylabel=(i % 2 == 0))
        ax.legend(frameon=False, loc="lower left", ncol=1, handlelength=2.0, fontsize=6.2, labelspacing=0.25,
                  borderaxespad=0.2)
    for ax in axes[0]:
        ax.set_xlabel("")
    axes[0, 0].set_ylim(0, 38)
    fig.tight_layout(w_pad=0.8, h_pad=0.9)
    out = mf.OUTDIR
    fig.savefig(out / "fig_noise_curves.pdf", metadata={"CreationDate": None})
    fig.savefig(out / "fig_noise_curves.png", dpi=220)
    plt.close(fig)
    seeds = {"ee_j": ee_j, "he_j": he_j, "c0_j": c0_j, "a4": a4, "eescal": scal, "ee_c": ee_c, "c0_c": c0_c,
             "c1_c": c1_c, "c0_repl": c0_r, "c1_repl": c1_r, "ee_new": ee_n, "eescal_new": scal_n}
    print({k: sorted(t.seed.unique().tolist()) for k, t in seeds.items()})
    print("two-kept seeds:", [sorted(t.seed.unique().tolist()) for t in two])


if __name__ == "__main__":
    main()
