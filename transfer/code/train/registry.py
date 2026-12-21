"""Run registry and result tables, regenerated from what the runs stored.

``python -m train.registry --runs <directory of run directories> --output <directory>`` writes

``registry.csv``       one row per run: identifiers, hashes (configuration, code, environment, HypTorch, manifests),
                       seed, device, status, updates, training hours, peak memory, parameter count,
                       learning-rate selection, and the per-run endpoints of the evaluation
``table_arms.csv``     one row per arm: seeds, valid seeds, collapsed seeds, and means over valid seeds of clean
                       and degraded PSNR, SSIM and MS-SSIM, degradation AUC, training hours and inference time
``table_levels.csv``   one row per arm and test level: mean PSNR, SSIM and MS-SSIM over seeds and images

Nothing is cached: every table is computed from ``run.json``, ``evaluation/summary.json`` and
``evaluation/test_metrics.parquet`` of the runs found.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {}


def registry(root: Path) -> pd.DataFrame:
    rows = []
    for directory in sorted(path for path in root.iterdir() if (path / "run.json").is_file()):
        run = _read(directory / "run.json")
        training = _read(directory / "training_status.json")
        summary = _read(directory / "evaluation" / "summary.json")
        psnr, ssim, ms_ssim = summary.get("psnr_db", {}), summary.get("ssim", {}), summary.get("ms_ssim", {})
        rows.append({
            "run_id": run.get("run_id", directory.name), "arm": run.get("arm"), "dataset": run.get("dataset"), "seed": run.get("seed"),
            "status": "FAILED" if (directory / "FAILED").is_file() else ("EVALUATED" if summary else training.get("status", "RUNNING")),
            "config_sha256": run.get("config_sha256"), "code_source_sha256": run.get("code", {}).get("source_sha256"),
            "code_commit": run.get("code", {}).get("commit"), "environment_lock_sha256": run.get("environment", {}).get("lock_sha256"),
            "hyptorch_base_commit": run.get("hyptorch", {}).get("base_commit"), "hyptorch_source_sha256": run.get("hyptorch", {}).get("source_sha256"),
            "train_manifest_sha256": run.get("data", {}).get("train_manifest_sha256"), "test_manifest_sha256": summary.get("test_manifest_sha256"),
            "device": run.get("device", {}).get("name"), "torch": run.get("environment", {}).get("torch"),
            "updates_done": run.get("updates_done"), "training_gpu_hours": run.get("training_gpu_hours"),
            "peak_memory_reserved_gib": (run.get("peak_memory_reserved_bytes") or 0) / 2**30 or None,
            "parameters_generator": run.get("parameters", {}).get("generator"),
            "learning_rate_selection": run.get("learning_rate_selection"),
            "microbatch_size": run.get("config", {}).get("recipe", {}).get("microbatch_size"),
            "clean_psnr_db": psnr.get("clean"), "degradation_auc_db": psnr.get("degradation_auc"),
            "degraded_mean_psnr_db": psnr.get("absolute_mean_under_degradation"),
            "clean_ssim": ssim.get("clean"), "degraded_mean_ssim": ssim.get("absolute_mean_under_degradation"),
            "clean_ms_ssim": ms_ssim.get("clean"), "degraded_mean_ms_ssim": ms_ssim.get("absolute_mean_under_degradation"),
            "identity_psnr_db": summary.get("identity_psnr_db"), "valid": summary.get("valid"), "collapsed": summary.get("collapsed"),
            "below_identity_rate_strongest_level": summary.get("below_identity_rate_strongest_level"),
            "inference_seconds_per_image": summary.get("inference_seconds_per_image_median"),
            "final_checkpoint_sha256": summary.get("checkpoint_sha256"),
        })
    return pd.DataFrame(rows)


def arm_table(runs: pd.DataFrame) -> pd.DataFrame:
    evaluated = runs[runs["status"] == "EVALUATED"]
    rows = []
    for (dataset, arm), group in evaluated.groupby(["dataset", "arm"]):
        valid = group[group["valid"] == True]  # noqa: E712
        row = {"dataset": dataset, "arm": arm, "seeds": len(group), "valid_seeds": len(valid), "collapsed_valid_seeds": int((valid["collapsed"] == True).sum()),  # noqa: E712
               "parameters_generator": group["parameters_generator"].iloc[0], "learning_rate_selection": group["learning_rate_selection"].iloc[0]}
        for column in ("clean_psnr_db", "degraded_mean_psnr_db", "degradation_auc_db", "clean_ssim", "degraded_mean_ssim", "clean_ms_ssim",
                       "degraded_mean_ms_ssim", "training_gpu_hours", "inference_seconds_per_image"):
            row[column] = valid[column].mean() if len(valid) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def level_table(root: Path, runs: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for row in runs[runs["status"] == "EVALUATED"].itertuples():
        path = root / row.run_id / "evaluation" / "test_metrics.parquet"
        if path.is_file():
            metrics = pd.read_parquet(path)
            keys = [key for key in ("corruption_axis", "severity_order", "severity_label", "degradation", "level") if key in metrics.columns]
            level = metrics.groupby(keys, as_index=False, dropna=False).agg(psnr_db=("psnr_db", "mean"), ssim=("ssim", "mean"), ms_ssim=("ms_ssim", "mean"),
                                                                           psnr_input_db=("psnr_input_db", "mean"))
            level.insert(0, "seed", row.seed)
            level.insert(0, "arm", row.arm)
            level.insert(0, "dataset", row.dataset)
            frames.append(level)
    if not frames:
        return pd.DataFrame()
    table = pd.concat(frames, ignore_index=True)
    keys = [key for key in ("dataset", "arm", "corruption_axis", "severity_order", "severity_label", "degradation", "level") if key in table.columns]
    return table.groupby(keys, as_index=False, dropna=False).agg(seeds=("seed", "nunique"), psnr_db=("psnr_db", "mean"), ssim=("ssim", "mean"),
                                                                 ms_ssim=("ms_ssim", "mean"), psnr_input_db=("psnr_input_db", "mean"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    root, output = Path(arguments.runs), Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    runs = registry(root)
    runs.to_csv(output / "registry.csv", index=False)
    arm_table(runs).to_csv(output / "table_arms.csv", index=False, float_format="%.4f")
    level_table(root, runs).to_csv(output / "table_levels.csv", index=False, float_format="%.4f")
    print(f"{len(runs)} runs; wrote registry.csv, table_arms.csv and table_levels.csv to {output}")


if __name__ == "__main__":
    main()
