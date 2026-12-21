"""Evaluate a run of the pilot protocol: ``python -m train.pilot_evaluate --config <yaml> --run <run directory>``.

The averaged generator of the last update is applied to every row of every test set of the configuration (the
internal test set and the prepared external ones) by the first study's tiled inference, and measured by the
first study's metric code.  Outputs in the run directory, in the formats of ``pilot/protocol_pilot_v1.md``,
section 10:

``metrics__<test_set>.csv``   one row per test row of the manifest: ``source_unit_id``, ``patient_id``, ``level``,
                              ``replicate``, ``psnr_db``, ``ssim``, ``ms_ssim`` and the same three for the
                              identity map (the stored input against the reference) with the suffix ``_input``
``diagnostics.csv``           the stored quantities of section 9 (``train.diagnostics``) for every stored
                              checkpoint, and the ladder gain at the last one
``run.json``                  gains ``test_manifest_sha256`` (per test set), ``evaluation_gpu_hours`` and
                              ``inference_seconds_per_image`` (median over the trained-level rows of the
                              internal test set; one image by overlapping tiles)
``evaluation_status.json``    ``COMPLETED`` with the SHA-256 of every output

A tuning run (``pilot.kind: tuning``) is scored instead: ``validation_score.json`` holds the PSNR of the averaged
generator on the validation partition at the trained level, the mean over units of the mean over a unit's
images.  No test image is read.

Probe batch of the stored quantities: the central crops of the first validation rows in manifest order.  Ladder
gain: the central crops of the first test images (by ``sample_id``) that the internal test manifest holds at the
trained level, and the first realization of the same images at every harder level.

The task-relevant measures (``task__<test_set>.csv``) are not computed here: their tools run in other
environments (``code/data/README.md``).  ``restorer`` gives that stage the restored images of a run.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import RunConfig, TestSet, load_config
from .data import PairedImages, decode_verified, sha256_file
from .diagnostics import checkpoint_rows, ladder_rows
from .evaluate import load_generator, make_apply
from .metrics import MetricSpec, ms_ssim, psnr_db, ssim_components
from .provenance import code_version, device_record, environment, hyptorch_version, set_determinism
from .run import utc_now, write_json
from .tiling import TilingSpec, tiled_inference

METRIC_COLUMNS = ("source_unit_id", "patient_id", "level", "replicate", "psnr_db", "ssim", "ms_ssim", "psnr_db_input", "ssim_input", "ms_ssim_input")
DIAGNOSTIC_COLUMNS = ("checkpoint", "quantity", "site", "band", "value")
LEVEL_PATTERN = re.compile(r"^(alpha_|noise_x|dose_)([0-9.]+)$")
SPEC = MetricSpec()


def three_metrics(image: np.ndarray, reference: np.ndarray) -> tuple[float, float, float]:
    """PSNR (data range 1), SSIM and MS-SSIM of the first study's metric code."""

    return psnr_db(image, reference), ssim_components(image, reference, SPEC)[0], ms_ssim(image, reference, SPEC)


def _measure(prediction: np.ndarray, source: np.ndarray, target: np.ndarray, base: dict) -> dict:
    row = dict(base)
    row["psnr_db"], row["ssim"], row["ms_ssim"] = three_metrics(prediction, target)
    row["psnr_db_input"], row["ssim_input"], row["ms_ssim_input"] = three_metrics(source, target)
    return row


def harder_levels(levels: list[str], trained: str) -> list[str]:
    """Levels harder than the trained one: a larger residual scale or noise factor, or a smaller dose."""

    kind, value = LEVEL_PATTERN.match(trained).groups()
    harder = []
    for level in levels:
        match = LEVEL_PATTERN.match(level)
        if match is None or match.group(1) != kind:
            raise ValueError(f"level {level!r} is not on the ladder of {trained!r}")
        if (float(match.group(2)) < float(value)) if kind == "dose_" else (float(match.group(2)) > float(value)):
            harder.append(level)
    return sorted(harder, key=lambda level: float(LEVEL_PATTERN.match(level).group(2)), reverse=kind == "dose_")


def unit_interval(image_uint8: np.ndarray) -> np.ndarray:
    return image_uint8.astype(np.float32) / np.float32(255.0)


def central_crops(arrays: list[np.ndarray], crop: int, device: torch.device) -> torch.Tensor:
    crops = []
    for array in arrays:
        top, left = (array.shape[0] - crop) // 2, (array.shape[1] - crop) // 2
        if top < 0 or left < 0:
            raise ValueError("a probe image is smaller than the crop")
        crops.append(unit_interval(array[top : top + crop, left : left + crop]))
    return torch.from_numpy(np.ascontiguousarray(np.moveaxis(np.stack(crops), -1, 1))).to(device)


def _rows(manifest: str, dataset: str, partition: str) -> pd.DataFrame:
    frame = pd.read_parquet(manifest)
    return frame[(frame["dataset"] == dataset) & (frame["partition"] == partition)]


def probe_batch(config: RunConfig, device: torch.device) -> tuple[torch.Tensor, list[str]]:
    """Central crops of the first validation rows in manifest order (inputs at the trained level)."""

    data = config.data
    rows = _rows(data.train_manifest, data.dataset, config.pilot.validation_partition).head(config.pilot.probe_images)
    if len(rows) < config.pilot.probe_images:
        raise ValueError("the validation partition has fewer rows than the probe batch")
    sources = [decode_verified(Path(data.train_root) / row.source_relpath, row.source_sha256) for row in rows.itertuples()]
    return central_crops(sources, config.recipe.crop_size, device), [str(value) for value in rows["source_unit_id"]]


def ladder_batches(config: RunConfig, test_set: TestSet, device: torch.device) -> tuple[torch.Tensor, dict[str, torch.Tensor], str]:
    """Trained-level crops of the first test images and the same crops at every harder level (first realization)."""

    rows = _rows(test_set.manifest, test_set.dataset, test_set.partition)
    training = _rows(config.data.train_manifest, config.data.dataset, config.data.train_partition)
    trained_levels = sorted(set(training["level"]))
    if len(trained_levels) != 1:
        raise ValueError(f"the training partition holds the levels {trained_levels}; one trained level is required")
    trained = trained_levels[0]
    first = rows[(rows["level"] == trained) & (rows["replicate"] == 0)].sort_values("sample_id").head(config.pilot.probe_images)
    samples = list(first["sample_id"])

    def batch(level: str) -> torch.Tensor:
        part = rows[(rows["level"] == level) & (rows["replicate"] == 0)].set_index("sample_id").loc[samples]
        arrays = [decode_verified(Path(test_set.root) / row.source_relpath, row.source_sha256) for row in part.itertuples()]
        return central_crops(arrays, config.recipe.crop_size, device)

    harder = harder_levels([level for level in sorted(set(rows["level"])) if level != trained], trained)
    return batch(trained), {level: batch(level) for level in harder}, trained


def evaluate_test_set(config: RunConfig, test_set: TestSet, apply, tiling: TilingSpec, device: torch.device) -> tuple[pd.DataFrame, list[float], list[str]]:
    """Metric table of one test set, and the inference seconds and the level of its rows in table order."""

    settings = config.evaluation
    images = PairedImages(root=test_set.root, manifest=test_set.manifest, dataset=test_set.dataset, partition=test_set.partition,
                          decode_workers=config.data.decode_workers)
    frame = images.frame
    count = images.count if settings.max_units == 0 else min(settings.max_units, images.count)
    rows: list[dict] = []
    pending: deque = deque()
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=settings.metric_workers) as executor:
        for position in range(count):
            record = frame.iloc[position]
            source = unit_interval(images.sources[position])
            target = unit_interval(images.targets[position])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            tick = time.perf_counter()
            prediction, _ = tiled_inference(source, apply, tiling)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            base = {"source_unit_id": str(record["source_unit_id"]), "patient_id": str(record["patient_id"]), "level": str(record["level"]),
                    "replicate": int(record["replicate"]), "inference_seconds": time.perf_counter() - tick}
            pending.append(executor.submit(_measure, prediction, source, target, base))
            while len(pending) >= 2 * settings.metric_workers:
                rows.append(pending.popleft().result())
            if position == 0 or (position + 1) % 500 == 0 or position + 1 == count:
                print(f"{test_set.name}: {position + 1}/{count} rows, {time.perf_counter() - started:.0f} s", flush=True)
        while pending:
            rows.append(pending.popleft().result())
    table = pd.DataFrame(rows).sort_values("source_unit_id").reset_index(drop=True)
    return table[list(METRIC_COLUMNS)], list(table["inference_seconds"]), list(table["level"])


def _generator(config: RunConfig, run: Path, step: int, device: torch.device) -> torch.nn.Module:
    return load_generator(config, run / "checkpoints" / f"step_{step:07d}" / "generator_ema.npz", device)


def restorer(config: RunConfig, run: Path, device: torch.device):
    """A function that restores one 8-bit image ``(H, W)`` with the averaged generator of the last update of a run.

    The image is restored as in the evaluation (tiled inference, clipped to ``[0, 1]``) and returned as 8-bit codes,
    ``rint(255 x)``, the form in which a restored image enters a task-relevant measure.
    """

    record = json.loads((run / "run.json").read_text())
    tiling = TilingSpec(config.evaluation.tile_size, config.evaluation.overlap, config.evaluation.tile_batch_size)
    tiling.validate()
    apply = make_apply(_generator(config, run, int(record["updates_done"]), device), device)

    def restore(image_uint8: np.ndarray) -> np.ndarray:
        if image_uint8.dtype != np.uint8 or image_uint8.ndim != 2:
            raise ValueError("an 8-bit one-channel image is required")
        prediction, _ = tiled_inference(unit_interval(image_uint8[..., None]), apply, tiling)
        return np.rint(prediction[..., 0] * 255.0).astype(np.uint8)

    return restore


def evaluate_run(config: RunConfig, run: Path, device: torch.device) -> dict[str, object]:
    record = json.loads((run / "run.json").read_text())
    final_step = int(record["updates_done"])
    tiling = TilingSpec(config.evaluation.tile_size, config.evaluation.overlap, config.evaluation.tile_batch_size)
    tiling.validate()
    generator = _generator(config, run, final_step, device)
    apply = make_apply(generator, device)
    manifests: dict[str, str] = {}
    rows_written: dict[str, int] = {}
    inference: float | None = None
    for index, test_set in enumerate(config.pilot.test_sets):
        table, seconds, levels = evaluate_test_set(config, test_set, apply, tiling, device)
        table.to_csv(run / f"metrics__{test_set.name}.csv", index=False)
        manifests[test_set.name] = sha256_file(test_set.manifest)
        rows_written[test_set.name] = int(len(table))
        if index == 0:  # the internal test set
            probes, harder, trained = ladder_batches(config, test_set, device)
            at_trained = [value for value, level in zip(seconds, levels, strict=True) if level == trained]
            inference = float(np.median(at_trained))

    images, probe_units = probe_batch(config, device)
    diagnostics: list[dict[str, object]] = []
    for directory in sorted((run / "checkpoints").glob("step_*")):
        step = int(directory.name.split("_")[1])
        diagnostics += checkpoint_rows(_generator(config, run, step, device), images, step)
    diagnostics += ladder_rows(generator, probes, harder, final_step)
    pd.DataFrame(diagnostics)[list(DIAGNOSTIC_COLUMNS)].to_csv(run / "diagnostics.csv", index=False)
    return {"test_manifest_sha256": manifests, "inference_seconds_per_image": inference, "test_rows": rows_written,
            "probe_units": probe_units, "ladder_levels": list(harder), "evaluated_update": final_step}


def score_tuning_run(config: RunConfig, run: Path, device: torch.device) -> dict[str, object]:
    """Validation PSNR of the averaged generator of a tuning run, at the trained level."""

    record = json.loads((run / "run.json").read_text())
    final_step = int(record["updates_done"])
    tiling = TilingSpec(config.evaluation.tile_size, config.evaluation.overlap, config.evaluation.tile_batch_size)
    tiling.validate()
    apply = make_apply(_generator(config, run, final_step, device), device)
    data = config.data
    images = PairedImages(root=data.train_root, manifest=data.train_manifest, dataset=data.dataset, partition=config.pilot.validation_partition,
                          decode_workers=data.decode_workers)
    values = []
    for position in range(images.count):
        prediction, _ = tiled_inference(unit_interval(images.sources[position]), apply, tiling)
        values.append(psnr_db(prediction, unit_interval(images.targets[position])))
    table = pd.DataFrame({"patient_id": [str(value) for value in images.frame["patient_id"]], "psnr_db": values})
    score = float(table.groupby("patient_id")["psnr_db"].mean().mean())
    return {"validation_psnr_db": score, "validation_images": int(images.count), "validation_units": int(table["patient_id"].nunique()),
            "evaluated_update": final_step, "train_manifest_sha256": sha256_file(data.train_manifest)}


def evaluate(config: RunConfig, run: Path, *, device: torch.device) -> int:
    if config.pilot is None:
        raise ValueError("this evaluator runs configurations of the pilot protocol (use train.evaluate for the gate)")
    determinism = set_determinism()
    if device.type == "cuda":
        torch.zeros(1, device=device)  # the process appears on the GPU before the images are decoded
    started = time.perf_counter()
    tuning = config.pilot.kind == "tuning"
    result = score_tuning_run(config, run, device) if tuning else evaluate_run(config, run, device)
    hours = (time.perf_counter() - started) / 3600.0
    provenance = {"config_sha256": config.hash(), "code": code_version(), "hyptorch": hyptorch_version(), "environment": environment(),
                  "device": device_record(device), "determinism": determinism, "evaluation_gpu_hours": hours}
    record_path = run / "run.json"
    record = json.loads(record_path.read_text())
    if tuning:
        score = {"train_dataset": config.data.dataset, "arm": config.arm, "multiplier": config.pilot.learning_rate_multiplier,
                 "gpu_hours": float(record.get("train_gpu_hours") or 0.0) + hours, **result}
        write_json(run / "validation_score.json", {**score, **provenance})
        outputs = ["validation_score.json"]
    else:
        record.update({"test_manifest_sha256": result["test_manifest_sha256"], "evaluation_gpu_hours": hours,
                       "inference_seconds_per_image": result["inference_seconds_per_image"],
                       "evaluation": {**{key: result[key] for key in ("test_rows", "probe_units", "ladder_levels", "evaluated_update")}, **provenance}})
        write_json(record_path, record)
        outputs = [f"metrics__{test_set.name}.csv" for test_set in config.pilot.test_sets] + ["diagnostics.csv", "run.json"]
    write_json(run / "evaluation_status.json", {"status": "COMPLETED", "time_utc": utc_now(), "sha256": {name: sha256_file(run / name) for name in outputs}})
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
