"""Evaluate a trained run: ``python -m train.evaluate --config <yaml> --run <run directory>``.

The EMA generator of the last checkpoint is applied to every test image by overlapping tiles.  Outputs, in
``<run directory>/evaluation/``:

``test_metrics.parquet``     one row per test image, test condition and noise realization: PSNR, SSIM, MS-SSIM,
                             MSE, MAE and gradient error of the prediction; PSNR of the test input
                             (``psnr_input_db``); inference time; hashes of input and prediction
``summary.json``             per-run endpoints (clean, degradation AUC, absolute mean under degradation,
                             collapse, validity), inference time per image, parameter count
``probes.json``              layer statistics, bias-to-kernel scale and noise transfer per frequency band, for
                             every stored checkpoint (see ``train.probes``)
``predictions/``             8-bit predictions of a fixed subset of test images at fixed levels
``evaluation_status.json``   ``COMPLETED`` with the SHA-256 of every output

Test conditions: ``gaussian_axis`` (first study: sigma 0, 5, 10, 15, 25, 35, 50, 75 on the 8-bit scale, five
realizations per level), ``paper`` (its full grid) or ``manifest`` (the test manifest lists stored degraded
inputs, one row per image, level and realization).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from models import build_generator, parameter_count

from .config import RunConfig, load_config
from .corruptions import CorruptionCase, apply_corruption, gaussian_axis_cases, paper_corruption_cases
from .data import PairedImages, sha256_file
from .endpoints import below_identity_rate, endpoints, unit_table
from .metrics import MetricSpec, image_metrics, psnr_db
from .probes import probe
from .provenance import code_version, device_record, environment, hyptorch_version, set_determinism
from .run import load_arrays, utc_now, write_json
from .tiling import TilingSpec, tiled_inference

LEVEL_FIELDS = ("degradation", "level", "level_value", "replicate")


def array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode())
    digest.update(str(contiguous.shape).encode())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def load_generator(config: RunConfig, checkpoint: Path, device: torch.device) -> torch.nn.Module:
    generator, _ = build_generator(config.spec, initialize=False)
    load_arrays(checkpoint, generator)
    return generator.to(device).eval()


def make_apply(generator: torch.nn.Module, device: torch.device):
    @torch.no_grad()
    def apply(batch: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(batch, -1, 1))).to(device)
        return np.moveaxis(generator(tensor).cpu().numpy(), 1, -1)

    return apply


def _cases(profile: str) -> tuple[CorruptionCase, ...]:
    if profile == "gaussian_axis":
        return gaussian_axis_cases()
    if profile == "paper":
        return paper_corruption_cases()
    raise ValueError(f"unknown corruption profile {profile!r}")


def _measure(prediction: np.ndarray, target: np.ndarray, corrupted: np.ndarray, base: dict) -> dict:
    row = dict(base)
    row.update(image_metrics(prediction, target, MetricSpec()))
    row["psnr_input_db"] = psnr_db(corrupted, target)
    row["prediction_sha256"] = array_sha256(prediction)
    return row


def _save_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.rint(np.clip(image[..., 0], 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").save(path)


def summarize(metrics: pd.DataFrame, profile: str) -> dict[str, object]:
    """Per-run endpoints from the per-image rows (one seed)."""

    summary: dict[str, object] = {"rows": int(len(metrics)), "units": int(metrics["independent_unit_id"].nunique())}
    if profile == "manifest":
        levels = metrics.groupby(["degradation", "level"], as_index=False).agg(
            psnr_db=("psnr_db", "mean"), ssim=("ssim", "mean"), ms_ssim=("ms_ssim", "mean"), psnr_input_db=("psnr_input_db", "mean"))
        summary["levels"] = levels.to_dict(orient="records")
        return summary
    axis = "gaussian"
    top = int(metrics.loc[metrics["corruption_axis"] == axis, "severity_order"].max())
    clean_rows = metrics[(metrics["corruption_axis"] == axis) & (metrics["severity_order"] == 0)]
    identity = float(clean_rows.drop_duplicates("independent_unit_id")["psnr_input_db"].mean())
    for value in ("psnr_db", "ssim", "ms_ssim"):
        table = unit_table(metrics, value=value, axis=axis)
        per_unit = endpoints(table, value=value)
        summary[value] = {"clean": float(per_unit["clean"].mean()), "degradation_auc": float(per_unit["deg_auc"].mean()),
                          "absolute_mean_under_degradation": float(per_unit["abs_mean"].mean()),
                          "by_level": {int(order): float(group[value].mean()) for order, group in table.groupby("severity_order")}}
    noisy_input = metrics[(metrics["corruption_axis"] == axis) & (metrics["severity_order"] == top) & (metrics["replicate"] == 0)]
    noisy_input = noisy_input.drop_duplicates("independent_unit_id").set_index("independent_unit_id")["psnr_input_db"]
    rate = float(below_identity_rate(unit_table(metrics, axis=axis), noisy_input, top).iloc[0])
    summary.update({
        "identity_psnr_db": identity,
        "valid": bool(summary["psnr_db"]["clean"] > identity),
        "below_identity_rate_strongest_level": rate,
        "collapsed": bool(rate > 0.5),
        "input_psnr_strongest_level_db": float(noisy_input.mean()),
    })
    return summary


def evaluate(config: RunConfig, run: Path, *, device: torch.device) -> int:
    determinism = set_determinism()
    if device.type == "cuda":
        torch.zeros(1, device=device)  # the process appears on the GPU before the images are decoded
    output = run / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    settings = config.evaluation
    record = json.loads((run / "run.json").read_text())
    final_step = int(record["updates_done"])
    checkpoint = run / "checkpoints" / f"step_{final_step:07d}" / "generator_ema.npz"
    generator = load_generator(config, checkpoint, device)
    apply = make_apply(generator, device)
    tiling = TilingSpec(settings.tile_size, settings.overlap, settings.tile_batch_size)
    tiling.validate()

    data = config.data
    images = PairedImages(root=data.test_root, manifest=data.test_manifest, dataset=data.dataset,
                          partition=data.test_partition, decode_workers=data.decode_workers)
    frame = images.frame.set_index("source_unit_id", drop=False)
    count = images.count if settings.max_units == 0 else min(settings.max_units, images.count)
    profile = settings.corruption_profile
    cases = (None,) if profile == "manifest" else _cases(profile)
    saved_units = set(images.source_ids[: settings.saved_prediction_units])

    rows: list[dict] = []
    pending: deque = deque()
    clean_seconds: list[float] = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=settings.metric_workers) as executor:
        for position in range(count):
            source_id = images.source_ids[position]
            manifest_row = frame.loc[source_id]
            unit = str(manifest_row["patient_id"]) if "patient_id" in frame.columns else source_id
            source = images.sources[position].astype(np.float32) / np.float32(255.0)
            target = images.targets[position].astype(np.float32) / np.float32(255.0)
            for case in cases:
                replicates = (0,) if case is None or not case.stochastic else range(settings.stochastic_replicates)
                for replicate in replicates:
                    base = {"dataset": data.dataset, "model_id": config.arm, "run_id": config.run_id, "seed": config.seed,
                            "checkpoint_step": final_step, "partition": data.test_partition, "source_unit_id": source_id,
                            "independent_unit_id": unit}
                    if case is None:
                        corrupted = source
                        base.update({field: manifest_row[field] for field in LEVEL_FIELDS if field in frame.columns})
                        base.update({"corruption": "stored", "corruption_axis": "stored", "key_sha256": None})
                        label, clean = f"{base.get('degradation', 'stored')}_{base.get('level', 'level')}", False
                    else:
                        result = apply_corruption(source, case, dataset=data.dataset, protocol_version=config.protocol_version,
                                                  source_unit_id=source_id, replicate=replicate)
                        corrupted = result.image
                        base.update({"corruption": case.corruption, "corruption_axis": case.axis, "severity": case.severity,
                                     "severity_label": case.severity_label, "severity_order": case.severity_order,
                                     "normalized_severity": case.normalized_severity,
                                     "severity_8bit": case.severity if case.corruption == "gaussian" else np.nan,
                                     "replicate": replicate, "key_sha256": result.key_sha256,
                                     "clipping_fraction": result.clipping_fraction})
                        label, clean = f"{case.axis}_{case.severity_label}_replicate_{replicate}", case.severity_order == 0 and case.axis == "gaussian"
                    base["corrupted_input_sha256"] = array_sha256(corrupted)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    inference_started = time.perf_counter()
                    prediction, report = tiled_inference(corrupted, apply, tiling)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    base["inference_seconds"] = time.perf_counter() - inference_started
                    base["tile_count"] = report["tile_count"]
                    if clean:
                        clean_seconds.append(base["inference_seconds"])
                    if source_id in saved_units and (case is None or (replicate == 0 and case.axis == "gaussian"
                                                                      and case.severity_order in settings.saved_prediction_severity_orders)):
                        _save_png(output / "predictions" / label / f"{source_id}.png", prediction)
                    pending.append(executor.submit(_measure, prediction, target, corrupted, base))
                    while len(pending) >= 2 * settings.metric_workers:
                        rows.append(pending.popleft().result())
            if position == 0 or (position + 1) % 5 == 0 or position + 1 == count:
                print(f"evaluated {position + 1}/{count} images, {time.perf_counter() - started:.0f} s", flush=True)
        while pending:
            rows.append(pending.popleft().result())

    order = [column for column in ("corruption_axis", "severity_order", "degradation", "level", "replicate", "source_unit_id") if column in rows[0]]
    metrics = pd.DataFrame(rows).sort_values(order).reset_index(drop=True)
    metrics.to_parquet(output / "test_metrics.parquet", index=False)

    summary = summarize(metrics, profile)
    summary.update({
        "run_id": config.run_id, "arm": config.arm, "seed": config.seed, "dataset": data.dataset,
        "checkpoint_step": final_step, "checkpoint_sha256": sha256_file(checkpoint),
        "parameters_generator": parameter_count(generator),
        "inference_seconds_per_image_median": float(np.median(clean_seconds)) if clean_seconds else None,
        "inference_note": "one test image by overlapping tiles, including padding and blending on the CPU",
        "evaluation_wall_seconds": time.perf_counter() - started,
        "training_gpu_hours": record.get("training_gpu_hours"),
        "corruption_profile": profile, "stochastic_replicates": settings.stochastic_replicates,
        "test_manifest_sha256": sha256_file(data.test_manifest), "test_images": count,
        "config_sha256": config.hash(), "code": code_version(), "hyptorch": hyptorch_version(),
        "environment": environment(), "device": device_record(device), "determinism": determinism,
    })
    write_json(output / "summary.json", summary)

    # Probes on a fixed batch: central crops of the first test images, clean and with the strongest test noise.
    crop = config.recipe.crop_size
    clean_crops, noisy_crops = [], []
    strongest = None if profile == "manifest" else max((case for case in cases if case.axis == "gaussian"), key=lambda case: case.severity_order)
    for position in range(min(settings.probe_units, count)):
        source = images.sources[position].astype(np.float32) / np.float32(255.0)
        top, left = (source.shape[0] - crop) // 2, (source.shape[1] - crop) // 2
        clean_crops.append(source[top : top + crop, left : left + crop])
        if strongest is not None:
            noisy = apply_corruption(source, strongest, dataset=data.dataset, protocol_version=config.protocol_version,
                                     source_unit_id=images.source_ids[position], replicate=0).image
            noisy_crops.append(noisy[top : top + crop, left : left + crop])
    to_tensor = lambda crops: torch.from_numpy(np.ascontiguousarray(np.moveaxis(np.stack(crops), -1, 1))).to(device)  # noqa: E731
    clean_batch = to_tensor(clean_crops)
    noisy_batch = to_tensor(noisy_crops) if noisy_crops else clean_batch
    probes: dict[str, object] = {"probe_units": list(images.source_ids[: len(clean_crops)]), "crop": "central", "checkpoints": {}}
    for directory in sorted((run / "checkpoints").glob("step_*")):
        probes["checkpoints"][directory.name] = {
            which: probe(load_generator(config, directory / f"{which}.npz", device), clean_batch, noisy_batch)
            for which in ("generator_ema", "generator")
        }
    write_json(output / "probes.json", probes)

    hashes = {path.relative_to(output).as_posix(): sha256_file(path) for path in sorted(output.rglob("*")) if path.is_file() and path.name != "evaluation_status.json"}
    write_json(output / "evaluation_status.json", {"status": "COMPLETED", "time_utc": utc_now(), "sha256": hashes})
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", default="cuda")
    arguments = parser.parse_args()
    sys.exit(evaluate(load_config(arguments.config), Path(arguments.run), device=torch.device(arguments.device)))


if __name__ == "__main__":
    main()
