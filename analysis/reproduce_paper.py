"""Regenerate the core analyses, tables and figures from the per-run metrics.

Usage (from the repository root):
    python analysis/reproduce_paper.py            # analyses, then tables and figures
    python analysis/reproduce_paper.py --tables   # only tables and figures

Both read the per-run test metrics from data/metrics/ (or $HGC_METRICS); see data/README.md.
Each step writes into its own folder. Compare the regenerated files with the versions in the
repository, for example with `git status` and `git diff --stat`.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
A = REPO / "analysis"

# (working directory, script) in dependency order.
ANALYSES = [
    (A, "seed_robust_inference.py"),
    (A / "r1_controls", "analyse_r1_controls.py"),
    (A / "r1_controls", "analyse_r1c_flat.py"),
    (A / "r1_controls", "analyse_r1d_c2.py"),
    (A / "r1_controls", "analyse_l0_lodopab.py"),
    (A / "r1_controls", "analyse_ablations.py"),
    (A / "r1_controls", "analyse_l0_extension.py"),
    (A / "r1_controls", "analyse_amendment6.py"),
    (A / "r1_controls", "analyse_a7b.py"),
    (A / "r1_controls", "analyse_a7cdf.py"),
    (A / "r1_controls", "analyse_a9.py"),
    (A / "r1_controls", "analyse_ct_confirm.py"),
    (A / "r1_controls", "analyse_replication_jsrt.py"),
    (A / "r1_controls", "analyse_downscaling_ct.py"),
    (A / "r2_sensitivity", "prepare_7a.py"),
    (A / "r2_sensitivity", "analyse_r2_sensitivity.py"),
    (A / "r2_sensitivity", "validate_crossed_unpaired.py"),
    (A / "r2_bone_metric", "analyse_bone_metric.py"),
    (A / "r2_mechanism" / "scripts", "analyse_mech.py"),
    (A / "r2_round2", "analyse_round2.py"),
    (A / "r2_round2", "validate_round2.py"),
    (A / "r2_round2", "holm_mechanism.py"),
    (A / "r2_round2", "c1_vs_he_ct.py"),
    (A / "r2_round2", "v77_extras.py"),
    (A / "r2_round2", "supp_alt_measures.py"),
    (A / "r2_round2", "corr_all_valid.py"),
    (A / "euclidean_baselines", "analyse_baselines.py"),
    (A / "euclidean_baselines", "analyse_added_seeds.py"),
]
TABLES_AND_FIGURES = [
    (REPO / "figures", "make_figures_tnnls.py"),
    (REPO / "figures", "make_supplement_tables.py"),
    (REPO / "figures", "make_supplement_sensitivity.py"),
    (REPO / "figures", "make_supplement_mechanism.py"),
    (REPO / "figures", "make_supplement_round2.py"),
    (REPO / "figures", "harmonize_contrast_labels.py"),
    (REPO / "figures", "make_euclidean_tables.py"),
    (REPO / "figures", "make_complete_tables.py"),
    (REPO / "figures", "make_ct_replication_tables.py"),
    (REPO / "figures", "make_jsrt_replication_tables.py"),
    (REPO / "figures", "make_ct_downscaling_tables.py"),
    (REPO / "figures", "make_main_tables.py"),
    (REPO / "figures", "make_supplement_assembled.py"),
    (REPO / "figures", "make_fig_noise_curves.py"),
]


def run(cwd: Path, script: str) -> None:
    print(f"== {cwd.relative_to(REPO)}/{script}", flush=True)
    env = dict(os.environ, PYTHONHASHSEED="0", MPLBACKEND="Agg")
    subprocess.run([sys.executable, script], cwd=cwd, env=env, check=True,
                   stdout=subprocess.DEVNULL if "--quiet" in sys.argv else None)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tables", action="store_true", help="only regenerate tables and figures")
    p.add_argument("--quiet", action="store_true", help="hide the per-script output")
    args = p.parse_args()
    steps = ([] if args.tables else ANALYSES) + TABLES_AND_FIGURES
    metrics = Path(os.environ.get("HGC_METRICS", REPO / "data" / "metrics")).resolve()
    manifest = REPO / "data" / "metrics_SHA256SUMS.txt"
    expected = [line.split(maxsplit=1)[1] for line in manifest.read_text().splitlines()]
    missing = [name for name in expected if not (metrics / name).is_file()]
    if missing:
        sys.exit(f"Missing {len(missing)} of {len(expected)} metrics files in {metrics} "
                 f"(including {missing[0]}). See data/README.md.")
    os.environ["HGC_METRICS"] = str(metrics)
    for cwd, script in steps:
        run(cwd, script)
    print(f"Completed {len(steps)} analysis and rendering steps.")


if __name__ == "__main__":
    main()
