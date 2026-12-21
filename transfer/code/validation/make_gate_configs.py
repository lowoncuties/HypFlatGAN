"""Write configurations for the 20 JSRT implementation checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from validation.gate_analysis import ARMS, SEEDS, run_id

ROOT = Path(__file__).resolve().parents[1]
DATA = {
    "dataset": "jsrt_bone",
    # the 241 image pairs, extracted from the first study's archive (data/raw/jsrt_bone/*.zip); files are verified by SHA-256
    "train_root": "data/raw/jsrt_bone",
    "train_manifest": "data/manifests/jsrt_bone/confirmatory_outer_fold0_train_v1.parquet",
    "train_partition": "train",
    "test_root": "data/raw/locked_test/jsrt_bone/data",
    "test_manifest": "data/manifests/locked_test/jsrt_bone/manifest.parquet",
    "test_partition": "test",
    "decode_workers": 16,
}
# The first study's recipe; the batch of 8 runs in one pass (same update as four microbatches of two).
RECIPE = {"microbatch_size": 8}
EVALUATION = {"corruption_profile": "gaussian_axis", "stochastic_replicates": 5, "metric_workers": 12}


def materialize(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        for arm in ARMS:
            name = run_id(arm, seed)
            content = {
                "run_id": name,
                "arm": arm,
                "seed": seed,
                "data": DATA,
                "recipe": RECIPE,
                "evaluation": EVALUATION,
            }
            (output / f"{name}.yaml").write_text(
                yaml.safe_dump(content, sort_keys=False), encoding="utf-8"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "configs/gate")
    materialize(parser.parse_args().output)
