"""Timing benchmark of the pilot protocol (section 6, "Cost") for one dataset and arm on one GPU.

``python -m validation.timing_benchmark --config configs/pilot/runs/<dataset>__<arm>__seed4001.yaml --output <dir>``

Three repeats.  In each the arm is built and initialized as in a run of the configuration's seed and trained
for 1,000 updates with the trainer's own loop and batches, in the proportion of a run: 50 reconstruction
updates, then 950 joint updates; the time is that of the update loop.  Then the averaged generator restores a
fixed list of test images (the first 16 trained-level images of the internal test set by ``sample_id``, whole
images by overlapping tiles, after one untimed image); the inference time of the repeat is the median.  Before
the first repeat three reconstruction and three joint updates run untimed on a separate copy of the networks, so
that the start-up of the GPU libraries is in no repeat.

Writes ``<dir>/timing_benchmark.csv`` with the columns of the protocol's section 10 (``train_dataset``,
``gpu_model``, ``arm``, ``repeat``, ``train_seconds_per_1000_updates``, ``inference_seconds_per_image``),
``benchmark.json`` (environment, peak memory, the image list) and ``benchmark_status.json``.  The GPU must be
otherwise idle; the queue starts this job only on a GPU without another process.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from models import build_discriminator, build_generator
from train.config import RunConfig, load_config
from train.data import BatchStream, PairedImages, decode_verified
from train.evaluate import make_apply
from train.pilot_evaluate import unit_interval
from train.provenance import code_version, device_record, environment, hyptorch_version, set_determinism
from train.run import calibration_images, noise_generator, uses_quarter_turns, utc_now, write_json
from train.seeding import SeedRegistry
from train.step import Trainer
from train.tiling import TilingSpec, tiled_inference

UPDATES = 1000
REPEATS = 3
IMAGES = 16


def fixed_test_images(config: RunConfig, count: int) -> tuple[list[np.ndarray], list[str]]:
    """The first trained-level test images of the internal test set by ``sample_id`` (first realization)."""

    test_set = config.pilot.test_sets[0]
    frame = pd.read_parquet(test_set.manifest)
    frame = frame[(frame["dataset"] == test_set.dataset) & (frame["partition"] == test_set.partition)]
    training = pd.read_parquet(config.data.train_manifest)
    trained = training[(training["dataset"] == config.data.dataset) & (training["partition"] == config.data.train_partition)]["level"].iloc[0]
    rows = frame[(frame["level"] == trained) & (frame["replicate"] == 0)].sort_values("sample_id").head(count)
    images = [unit_interval(decode_verified(Path(test_set.root) / row.source_relpath, row.source_sha256)) for row in rows.itertuples()]
    return images, [str(value) for value in rows["source_unit_id"]]


def build_trainer(config: RunConfig, images: PairedImages, device: torch.device) -> Trainer:
    seeds = SeedRegistry.for_run(config.seed)
    generator, _ = build_generator(config.spec, seed_generator=seeds.torch_generator("model_initialization_seed", "generator"),
                                   calibration_images=calibration_images(config, images, seeds), calibration_device=device)
    discriminator = build_discriminator(seed_generator=seeds.torch_generator("model_initialization_seed", "discriminator"))
    return Trainer(generator, discriminator, config.recipe, device)


def warm_up(config: RunConfig, images: PairedImages, device: torch.device, updates: int = 3) -> None:
    seeds = SeedRegistry.for_run(config.seed)
    recipe = config.recipe
    trainer = build_trainer(config, images, device)
    for step in range(2 * updates):
        batch = images.build_batch(step=step, batch_size=recipe.batch_size, crop_size=recipe.crop_size, data_order_seed=seeds.data_order_seed,
                                   augmentation_seed=seeds.augmentation_seed, quarter_turns=uses_quarter_turns(config))
        condition, target, _ = trainer.prepare(batch.source, batch.target, noise_generator(seeds, recipe, step))
        (trainer.reconstruction_update if step < updates else trainer.joint_update)(condition, target)
    torch.cuda.synchronize(device)
    del trainer
    torch.cuda.empty_cache()


def one_repeat(config: RunConfig, images: PairedImages, test_images: list[np.ndarray], device: torch.device, updates: int) -> dict[str, float]:
    seeds = SeedRegistry.for_run(config.seed)
    recipe = config.recipe
    trainer = build_trainer(config, images, device)
    reconstruction = round(updates * recipe.reconstruction_warmup_updates / recipe.total_updates)
    stream = BatchStream(images, start_step=0, steps=updates, batch_size=recipe.batch_size, crop_size=recipe.crop_size,
                         data_order_seed=seeds.data_order_seed, augmentation_seed=seeds.augmentation_seed, quarter_turns=uses_quarter_turns(config))
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    try:
        for batch in stream:
            condition, target, _ = trainer.prepare(batch.source, batch.target, noise_generator(seeds, recipe, batch.step))
            if batch.step < reconstruction:
                trainer.reconstruction_update(condition, target)
            else:
                trainer.joint_update(condition, target)
    finally:
        stream.close()
    torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_reserved(device) / 1e9

    apply = make_apply(trainer.ema.eval(), device)
    tiling = TilingSpec(config.evaluation.tile_size, config.evaluation.overlap, config.evaluation.tile_batch_size)
    tiled_inference(test_images[0], apply, tiling)
    seconds = []
    for image in test_images:
        torch.cuda.synchronize(device)
        tick = time.perf_counter()
        tiled_inference(image, apply, tiling)
        torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - tick)
    del trainer
    torch.cuda.empty_cache()
    return {"train_seconds_per_1000_updates": train_seconds * 1000.0 / updates, "inference_seconds_per_image": float(np.median(seconds)),
            "peak_memory_gb": peak, "reconstruction_updates": reconstruction, "joint_updates": updates - reconstruction}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--updates", type=int, default=UPDATES)
    parser.add_argument("--images", type=int, default=IMAGES)
    arguments = parser.parse_args()
    config = load_config(arguments.config)
    output = Path(arguments.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    determinism = set_determinism()
    torch.zeros(1, device=device)
    data = config.data
    images = PairedImages(root=data.train_root, manifest=data.train_manifest, dataset=data.dataset, partition=data.train_partition,
                          decode_workers=data.decode_workers)
    test_images, test_ids = fixed_test_images(config, arguments.images)
    gpu_model = device_record(device)["name"]
    rows, details = [], []
    warm_up(config, images, device)
    for repeat in range(arguments.repeats):
        result = one_repeat(config, images, test_images, device, arguments.updates)
        rows.append({"train_dataset": data.dataset, "gpu_model": gpu_model, "arm": config.arm, "repeat": repeat,
                     "train_seconds_per_1000_updates": result["train_seconds_per_1000_updates"],
                     "inference_seconds_per_image": result["inference_seconds_per_image"]})
        details.append(result)
        print(f"{data.dataset} {config.arm} repeat {repeat}: {result['train_seconds_per_1000_updates']:.1f} s per 1000 updates, "
              f"{result['inference_seconds_per_image']:.3f} s per image", flush=True)
    pd.DataFrame(rows).to_csv(output / "timing_benchmark.csv", index=False)
    write_json(output / "benchmark.json", {"config_sha256": config.hash(), "repeats": details, "test_images": test_ids, "updates": arguments.updates,
                                           "device": device_record(device), "environment": environment(), "determinism": determinism,
                                           "code": code_version(), "hyptorch": hyptorch_version()})
    write_json(output / "benchmark_status.json", {"status": "COMPLETED", "time_utc": utc_now()})
    sys.exit(0)


if __name__ == "__main__":
    main()
