"""Evaluate one trained run on its locked test set (JSRT, LoDoPaB-CT or DIV2K; one CUDA GPU).

Usage (from the repository root):
    python scripts/evaluate.py --run <run_id> --checkpoint <checkpoint> --output evaluation/

Settings are those of the paper: tiles of 256 with overlap 128, the "paper" corruption profile
(Gaussian, Poisson, speckle, brightness, contrast), five stochastic replicates per corrupted
input, predictions saved. The locked test data are read from data/raw/locked_test/<dataset>/data
with the manifest data/manifests/locked_test/<dataset>/manifest.parquet (see data/README.md).
The fastMRI runs of the original comparison use hypergan_exp.evaluation.fastmri_locked instead.
Runs with a patch in configs/RUNS.csv (the three zero-bias controls) load a patched copy of src/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from run_source import REPO, hyperjax_root, lookup, run_source


def protocol_for(run: dict[str, str]) -> Path:
    records = REPO / "docs/protocol"
    if run["block"] == "original comparison":
        return records / "original_comparison/post_m4_generator_evaluation_plan_v1.yaml"
    if run["block"] == "follow-up (down-scaling test)":
        return records / "followup/r1c_downscaling_ct.md"
    if run["block"] == "follow-up (paired replication)":
        plan = "r1c_replication_jsrt.md" if run["dataset"] == "jsrt_bone" else "r1c_confirmatory_ct.md"
        return records / "followup" / plan
    return records / "followup/r1c_flat_endpoint_radial_sweep_v1.md"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run_id from configs/RUNS.csv")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--output", required=True, type=Path, help="parent folder for evaluation outputs"
    )
    parser.add_argument(
        "--protocol", type=Path, help="protocol record whose SHA-256 is stored with the results"
    )
    parser.add_argument(
        "--device",
        default=None,
        help="required GPU name substring (the paper used 'NVIDIA RTX A6000'); default: any",
    )
    args = parser.parse_args()
    run = lookup(args.run)
    if run["dataset"] == "fastmri":
        parser.error("Use hypergan_exp.evaluation.fastmri_locked for fastMRI.")
    if run["block"] == "follow-up (learning-rate selection)":
        parser.error("Learning-rate trials only use the validation partition.")
    args.protocol = args.protocol or protocol_for(run)
    hyperjax = hyperjax_root()
    with TemporaryDirectory() as work:
        source = run_source(run, Path(work))
        os.environ.update(HYPERGAN_EXPERIMENT_ROOT=str(REPO), HYPERGAN_HYPERJAX_ROOT=str(hyperjax))
        sys.path[:0] = [str(hyperjax / "src"), str(source)]
        evaluate(args, run)


def evaluate(args: argparse.Namespace, run: dict[str, str]) -> None:
    from hypergan_exp.evaluation.phase1 import TilingSpec, _execute_evaluation
    from hypergan_exp.phase1_config import load_phase1_config

    config = load_phase1_config(REPO / run["config"])
    dataset = config.experiment.dataset
    locked = REPO / "data" / "raw" / "locked_test" / dataset
    manifest = REPO / "data" / "manifests" / "locked_test" / dataset / "manifest.parquet"
    context = {
        "schema": "hypergan-followup-r1-posthoc-locked-evaluation-context-v1",
        "label": "locked-test evaluation (reproduction)",
        "protocol_path": str(args.protocol.relative_to(REPO))
        if args.protocol.is_relative_to(REPO)
        else str(args.protocol),
        "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        "training_identity": config.experiment.id,
        "generator_implementation": config.model.generator.implementation,
        "radial_scale_R": config.model.generator.radial_scale_R,
        "flat_ablation": config.model.generator.flat_ablation,
    }
    result = _execute_evaluation(
        config=config,
        checkpoint=args.checkpoint,
        output=(args.output / args.run / "artifacts").resolve(),
        tiling=TilingSpec(tile_size=256, overlap=128, batch_size=16),
        gaussian_severities_8bit=(0.0,),
        corruption_profile="paper",
        stochastic_replicates=5,
        metric_workers=16,
        inference_pipeline_depth=3,
        save_predictions=True,
        required_device_substring=args.device,
        data_root=str(locked / "data"),
        manifest=str(manifest),
        split="test",
        locked_test_authorized=True,
        frozen_protocol=context,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
