"""Smoke training of the pilot arms on a dataset: the protocol's criteria, time per update and peak memory.

``python -m validation.pilot_smoke --datasets m4raw_denoise --output validation/smoke_pilot_<card>.json``

For every dataset and arm the run configuration of seed 4001 (``configs/pilot/runs``) is loaded, the generator
is built and initialized as in a run (arms ``r0`` and ``r1reduced`` after the calibrated initialization), and
the trainer's own steps run on the first training batches: ``--reconstruction`` reconstruction updates, then
``--joint`` joint updates, batch 8.

Criteria (``pilot/protocol_pilot_v1.md``, section 11, point 3): finite losses and parameters at every update, and
a mean reconstruction loss over the last 20 reconstruction updates below that over the first 20.

Timing: the median over the updates of a phase after the first three; a run of 100,000 updates is 5,000
reconstruction updates and 95,000 joint updates at these medians.  Memory is the peak that PyTorch allocated and
reserved in this process.  Also timed: the generator on one batch of eight 256-pixel tiles in evaluation mode
(median of ten passes after two).  The entries have the fields of ``validation/smoke_rtx4090.json`` plus the
dataset and the criteria.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from models import PILOT_ARMS, build_discriminator, build_generator, parameter_count
from train.config import RunConfig, load_config
from train.data import PairedImages
from train.provenance import code_version, device_record, environment, hyptorch_version, set_determinism
from train.run import calibration_images, noise_generator, uses_quarter_turns
from train.seeding import SeedRegistry
from train.step import Trainer
from validation.make_pilot_configs import DATASETS, run_id

ROOT = Path(__file__).resolve().parents[1]
SEED = 4001
UNTIMED = 3
WINDOW = 20


def _finite(metrics: dict[str, object]) -> bool:
    return all(math.isfinite(value) for value in metrics.values() if isinstance(value, float))


def measure(config: RunConfig, images: PairedImages, device: torch.device, reconstruction: int, joint: int,
            compile_mode: str | None = None) -> dict[str, object]:
    seeds = SeedRegistry.for_run(config.seed)
    recipe = config.recipe
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    generator, report = build_generator(config.spec, seed_generator=seeds.torch_generator("model_initialization_seed", "generator"),
                                        calibration_images=calibration_images(config, images, seeds), calibration_device=device)
    discriminator = build_discriminator(seed_generator=seeds.torch_generator("model_initialization_seed", "discriminator"))
    build_seconds = time.perf_counter() - started
    initialization_peak = torch.cuda.max_memory_allocated(device) / 2**30
    torch.cuda.empty_cache()
    trainer = Trainer(generator, discriminator, recipe, device, compile_mode=compile_mode)
    result: dict[str, object] = {
        "dataset": config.data.dataset, "arm": config.arm, "model": PILOT_ARMS[config.arm][0], "seed": config.seed,
        "microbatch_size": recipe.microbatch_size, "gaussian_sigma_max_8bit": recipe.gaussian_sigma_max_8bit,
        "parameters_generator": parameter_count(generator), "parameters_discriminator": parameter_count(discriminator),
        "initialization_policy": report["policy"], "build_and_initialization_seconds": build_seconds,
        "initialization_peak_allocated_gib": initialization_peak, "compile_mode": compile_mode,
    }
    finite_at_every_update = trainer.parameters_finite()
    losses: dict[str, list[float]] = {}
    step = 0
    for phase, function, updates in (("reconstruction", trainer.reconstruction_update, reconstruction), ("joint", trainer.joint_update, joint)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        times, values = [], []
        for _ in range(updates):
            batch = images.build_batch(step=step, batch_size=recipe.batch_size, crop_size=recipe.crop_size, data_order_seed=seeds.data_order_seed,
                                       augmentation_seed=seeds.augmentation_seed, quarter_turns=uses_quarter_turns(config))
            condition, target, _ = trainer.prepare(batch.source, batch.target, noise_generator(seeds, recipe, step))
            torch.cuda.synchronize(device)
            tick = time.perf_counter()
            metrics = function(condition, target)
            torch.cuda.synchronize(device)
            times.append(time.perf_counter() - tick)
            finite_at_every_update = finite_at_every_update and _finite(metrics) and trainer.parameters_finite()
            values.append(metrics["reconstruction_loss"])
            step += 1
        losses[phase] = values
        result[phase] = {
            "updates": updates,
            "seconds_per_update_median": float(np.median(times[UNTIMED:])),
            "seconds_per_update_min": float(np.min(times[UNTIMED:])),
            "first_update_seconds": float(times[0]),
            "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
            "last_reconstruction_loss": values[-1],
        }
    first = float(np.mean(losses["reconstruction"][:WINDOW]))
    last = float(np.mean(losses["reconstruction"][-WINDOW:]))
    result["smoke"] = {
        "finite_losses_and_parameters_at_every_update": bool(finite_at_every_update),
        "reconstruction_loss_mean_first_20": first, "reconstruction_loss_mean_last_20": last,
        "reconstruction_loss_decreased": bool(last < first),
        "passed": bool(finite_at_every_update and last < first),
    }
    result["reconstruction_losses"] = losses["reconstruction"]
    result["joint_reconstruction_losses"] = losses["joint"]

    tiles = torch.rand((8, 1, recipe.crop_size, recipe.crop_size), generator=torch.Generator().manual_seed(0)).to(device)
    trainer.ema.eval()
    passes = []
    with torch.no_grad():
        for _ in range(12):
            torch.cuda.synchronize(device)
            tick = time.perf_counter()
            trainer.ema(tiles)
            torch.cuda.synchronize(device)
            passes.append(time.perf_counter() - tick)
    result["inference_seconds_per_batch_of_8_tiles"] = float(np.median(passes[2:]))

    seconds = (5_000 * result["reconstruction"]["seconds_per_update_median"] + 95_000 * result["joint"]["seconds_per_update_median"])
    result["training_hours_on_this_device"] = seconds / 3600.0
    result["peak_reserved_gib"] = max(result["reconstruction"]["peak_reserved_gib"], result["joint"]["peak_reserved_gib"])
    result["peak_allocated_gib"] = max(result["reconstruction"]["peak_allocated_gib"], result["joint"]["peak_allocated_gib"], initialization_peak)
    # A 24 GB card offers about 23.5 GiB; 22 GiB leaves room for the CUDA context and fragmentation.
    result["fits_24_gib"] = bool(max(result["peak_reserved_gib"], initialization_peak) < 22.0)
    del trainer, generator, discriminator
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--arms", nargs="+", default=list(PILOT_ARMS))
    parser.add_argument("--output", required=True)
    parser.add_argument("--configs", default=str(ROOT / "configs" / "pilot" / "runs"))
    parser.add_argument("--reconstruction", type=int, default=100)
    parser.add_argument("--joint", type=int, default=20)
    parser.add_argument("--compile", default=None, help="mode of torch.compile for generator and discriminator (experiment only)")
    arguments = parser.parse_args()
    if arguments.reconstruction < 2 * WINDOW:
        parser.error(f"the criteria need at least {2 * WINDOW} reconstruction updates")
    device = torch.device("cuda")
    determinism = set_determinism()
    torch.zeros(1, device=device)
    output = Path(arguments.output)
    results = json.loads(output.read_text())["results"] if output.is_file() else []
    for dataset in arguments.datasets:
        first = load_config(Path(arguments.configs) / f"{run_id(dataset, arguments.arms[0], SEED)}.yaml")
        data = first.data
        if not Path(data.train_manifest).is_file():
            print(f"{dataset}: no training manifest at {data.train_manifest}; skipped", flush=True)
            continue
        started = time.perf_counter()
        images = PairedImages(root=data.train_root, manifest=data.train_manifest, dataset=data.dataset, partition=data.train_partition,
                              decode_workers=data.decode_workers)
        print(f"{dataset}: {images.count} training pairs, {images.verified_file_count} files verified, {time.perf_counter() - started:.0f} s", flush=True)
        for arm in arguments.arms:
            config = load_config(Path(arguments.configs) / f"{run_id(dataset, arm, SEED)}.yaml")
            try:
                entry = measure(config, images, device, arguments.reconstruction, arguments.joint, arguments.compile)
            except torch.OutOfMemoryError as error:
                import gc

                gc.collect()
                torch.cuda.empty_cache()
                entry = {"dataset": dataset, "arm": arm, "microbatch_size": config.recipe.microbatch_size, "out_of_memory": str(error)[:200],
                         "fits_24_gib": False, "smoke": {"passed": False}}
            results = [r for r in results if not (r["dataset"] == dataset and r["arm"] == arm)] + [entry]
            if "joint" in entry:
                smoke = entry["smoke"]
                print(f"{dataset:18s} {arm:14s} rec {entry['reconstruction']['seconds_per_update_median']:.3f} s  joint {entry['joint']['seconds_per_update_median']:.3f} s  "
                      f"allocated {entry['peak_allocated_gib']:.2f} GiB reserved {entry['peak_reserved_gib']:.2f} GiB  100k {entry['training_hours_on_this_device']:.1f} h  "
                      f"loss {smoke['reconstruction_loss_mean_first_20']:.4f} -> {smoke['reconstruction_loss_mean_last_20']:.4f}  "
                      f"{'PASS' if smoke['passed'] else 'FAIL'}", flush=True)
            else:
                print(f"{dataset:18s} {arm:14s} OUT OF MEMORY", flush=True)
            output.write_text(json.dumps({
                "device": device_record(device), "environment": environment(), "determinism": determinism, "code": code_version(),
                "hyptorch": hyptorch_version(), "seed": SEED, "reconstruction_updates": arguments.reconstruction, "joint_updates": arguments.joint,
                "untimed_updates": UNTIMED, "criteria_window": WINDOW, "results": results}, indent=2) + "\n")
        del images


if __name__ == "__main__":
    main()
