"""Train one run: ``python -m train.run --config <yaml> --output <run directory>``.

Writes into the run directory:

``run.json``                 configuration and its hash, seeds, code, environment, data and device records,
                             initialization report, parameter counts, timings and peak memory
``train_log.jsonl``          one line per logged update
``checkpoints/step_*/``      generator, EMA generator and discriminator at the fixed updates of the
                             configuration (0 %, 1 %, 10 %, 50 %, 100 % by default), as ``.npz`` arrays; in a
                             pilot run also the state of both optimizers (``optimizers.pt``)
``state_latest.pt``          everything needed to continue (overwritten every ``state_interval`` updates)
``training_status.json``     ``COMPLETED``, or ``FAILED`` with the reason

A run that finds ``state_latest.pt`` continues from it.  The batch of an update and its augmentation noise
depend only on the update index, so a continued run sees the batches of an uninterrupted one.

A run of the pilot protocol (configuration with a ``pilot`` block) also records the fields of the protocol's
``run.json`` (section 10): ``train_dataset``, ``learning_rate_multiplier``, ``train_manifest_sha256``,
``environment_sha256``, ``n_parameters_generator``, ``train_gpu_hours``, ``peak_memory_gb`` (peak memory
reserved by PyTorch, in 10^9 bytes) and ``gpu_model``; the evaluator adds the rest.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from models import build_discriminator, build_generator, parameter_count
from models.nafnet import REFERENCE_COMMIT as NAFNET_REFERENCE_COMMIT

from .config import RunConfig, load_config
from .data import BatchStream, PairedImages, sha256_file, unit_interval_nchw
from .provenance import code_version, device_record, environment, hyptorch_version, set_determinism
from .seeding import SeedRegistry
from .step import Recipe, Trainer


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_arrays(path: Path, module: torch.nn.Module) -> str:
    """State of ``module`` as an ``.npz`` file of arrays; returns the file's SHA-256."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez(temporary, **{name: value.detach().cpu().numpy() for name, value in module.state_dict().items()})
    os.replace(temporary, path)
    return sha256_file(path)


def load_arrays(path: Path, module: torch.nn.Module) -> None:
    with np.load(path, allow_pickle=False) as archive:
        module.load_state_dict({name: torch.from_numpy(archive[name]) for name in archive.files}, strict=True)


def save_checkpoint(output: Path, trainer: Trainer, *, optimizers: bool = False) -> dict[str, str]:
    directory = output / "checkpoints" / f"step_{trainer.step:07d}"
    hashes = {
        "generator": save_arrays(directory / "generator.npz", trainer.generator),
        "generator_ema": save_arrays(directory / "generator_ema.npz", trainer.ema),
        "discriminator": save_arrays(directory / "discriminator.npz", trainer.discriminator),
    }
    if optimizers:
        temporary = directory / "optimizers.pt.tmp"
        torch.save({"step": trainer.step, "generator_optimizer": trainer.generator_optimizer.state_dict(),
                    "discriminator_optimizer": trainer.discriminator_optimizer.state_dict()}, temporary)
        os.replace(temporary, directory / "optimizers.pt")
        hashes["optimizers"] = sha256_file(directory / "optimizers.pt")
    write_json(directory / "sha256.json", hashes)
    return hashes


def uses_quarter_turns(config: RunConfig) -> bool:
    """The first study and the gate draw quarter turns; the pilot protocol trains with crops and flips."""

    return True if config.pilot is None else config.pilot.quarter_turns


def noise_generator(seeds: SeedRegistry, recipe: Recipe, step: int) -> torch.Generator | None:
    """Generator of the Gaussian input noise of update ``step``: a function of the run seed and ``step`` only."""

    if recipe.gaussian_sigma_max_8bit == 0.0:
        return None
    return seeds.torch_generator("training_corruption_seed", "noise", step)


def calibration_images(config: RunConfig, images: PairedImages, seeds: SeedRegistry) -> torch.Tensor | None:
    spec = config.spec
    if spec.initialization != "calibrated":
        return None
    batch = images.build_batch(
        step=0, batch_size=spec.calibration_batch_size, crop_size=config.recipe.crop_size,
        data_order_seed=seeds.initialization_calibration_seed, augmentation_seed=seeds.initialization_calibration_seed,
        quarter_turns=uses_quarter_turns(config),
    )
    return torch.from_numpy(unit_interval_nchw(batch.source))


def protocol_record(config: RunConfig, record: dict) -> dict[str, object]:
    """Training fields of the pilot protocol's ``run.json`` (section 10), from what the run recorded."""

    devices = sorted({segment["device"]["name"] for segment in record.get("segments", [])})
    return {
        "train_dataset": config.data.dataset,
        "kind": config.pilot.kind,
        "learning_rate_multiplier": config.pilot.learning_rate_multiplier,
        "train_manifest_sha256": record["data"]["train_manifest_sha256"],
        "environment_sha256": record["environment"]["lock_sha256"],
        "n_parameters_generator": record["parameters"]["generator"],
        "train_gpu_hours": record.get("training_gpu_hours"),
        "peak_memory_gb": record.get("peak_memory_reserved_bytes", 0) / 1e9,
        "gpu_model": " + ".join(devices),
        "nafnet_reference_commit": NAFNET_REFERENCE_COMMIT if config.spec.family == "nafnet" else None,
    }


def train(config: RunConfig, output: Path, *, device: torch.device, max_updates: int | None = None) -> int:
    output.mkdir(parents=True, exist_ok=True)
    determinism = set_determinism()
    if device.type == "cuda":
        torch.zeros(1, device=device)  # the process appears on the GPU before the images are decoded
    seeds = SeedRegistry.for_run(config.seed)
    recipe = config.recipe
    total = recipe.total_updates if max_updates is None else min(max_updates, recipe.total_updates)

    data = config.data
    images = PairedImages(root=data.train_root, manifest=data.train_manifest, dataset=data.dataset,
                          partition=data.train_partition, decode_workers=data.decode_workers)
    generator, initialization = build_generator(
        config.spec, seed_generator=seeds.torch_generator("model_initialization_seed", "generator"),
        calibration_images=calibration_images(config, images, seeds), calibration_device=device,
    )
    discriminator = build_discriminator(seed_generator=seeds.torch_generator("model_initialization_seed", "discriminator"))
    trainer = Trainer(generator, discriminator, recipe, device)

    state_path = output / "state_latest.pt"
    record_path = output / "run.json"
    record = json.loads(record_path.read_text()) if record_path.is_file() else {}
    resumed_from = None
    if state_path.is_file():
        trainer.load_state(torch.load(state_path, map_location=device, weights_only=True))
        resumed_from = trainer.step
    segments = record.get("segments", [])
    record.update({
        "run_id": config.run_id,
        "arm": config.arm,
        "seed": config.seed,
        "dataset": data.dataset,
        "config": config.resolved(),
        "config_sha256": config.hash(),
        "seeds": seeds.to_dict(),
        "code": code_version(),
        "hyptorch": hyptorch_version(),
        "environment": environment(),
        "determinism": determinism,
        "device": device_record(device),
        "data": {"train_manifest_sha256": sha256_file(data.train_manifest), "train_images": images.count,
                 "train_files_verified": images.verified_file_count},
        "parameters": {"generator": parameter_count(trainer.generator), "discriminator": parameter_count(trainer.discriminator)},
        "learning_rate_selection": config.learning_rate_selection,
        "target_updates": total,
    })
    if resumed_from is None:
        record["initialization"] = initialization
        record["started_utc"] = utc_now()
    write_json(record_path, record)

    checkpoint_steps = {step for step in config.checkpoint_steps() if step <= total} | {total}
    checkpoint_hashes = record.get("checkpoints", {})
    with_optimizers = config.pilot is not None and config.pilot.checkpoint_optimizer
    if trainer.step == 0 and 0 in checkpoint_steps:
        checkpoint_hashes["0"] = save_checkpoint(output, trainer, optimizers=with_optimizers)

    stream = BatchStream(images, start_step=trainer.step, steps=total - trainer.step, batch_size=recipe.batch_size,
                         crop_size=recipe.crop_size, data_order_seed=seeds.data_order_seed, augmentation_seed=seeds.augmentation_seed,
                         quarter_turns=uses_quarter_turns(config))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    log = open(output / "train_log.jsonl", "a", encoding="utf-8")
    started = time.perf_counter()
    start_step = trainer.step
    interval_started, interval_step = started, trainer.step
    status = "COMPLETED"
    reason = None
    nondeterministic: set[str] = set(record.get("nondeterministic_operations", []))
    try:
        for batch in stream:
            assert batch.step == trainer.step
            condition, target, _ = trainer.prepare(batch.source, batch.target, noise_generator(seeds, recipe, batch.step))
            first_of_phase = trainer.step == start_step or trainer.step == recipe.reconstruction_warmup_updates
            if first_of_phase:  # PyTorch warns once per operation that has no deterministic implementation
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    metrics = trainer.update(condition, target)
                nondeterministic |= {str(w.message).split(".")[0] for w in caught if "deterministic" in str(w.message)}
            else:
                metrics = trainer.update(condition, target)
            step = trainer.step
            finite = all(math.isfinite(value) for value in metrics.values() if isinstance(value, float))
            if step == 1 or step % recipe.log_interval == 0 or step == total or not finite:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                metrics.update({"step": step, "seconds_per_update": (now - interval_started) / max(step - interval_step, 1),
                                "elapsed_seconds": now - started})
                interval_started, interval_step = now, step
                log.write(json.dumps(metrics) + "\n")
                log.flush()
                print(f"step={step}/{total} phase={metrics['phase']} g={metrics['generator_loss']:.4f} "
                      f"rec={metrics['reconstruction_loss']:.5f} d={metrics['discriminator_loss']:.4f} "
                      f"s/update={metrics['seconds_per_update']:.4f}", flush=True)
            if not finite:
                status, reason = "FAILED", f"non-finite training value at update {step}"
                break
            if step in checkpoint_steps:
                checkpoint_hashes[str(step)] = save_checkpoint(output, trainer, optimizers=with_optimizers)
            if step % recipe.state_interval == 0 and step != total:
                temporary = state_path.with_suffix(".pt.tmp")
                torch.save(trainer.state(), temporary)
                os.replace(temporary, state_path)
    finally:
        stream.close()
        log.close()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    updates = trainer.step - start_step
    segments.append({
        "from_update": start_step, "to_update": trainer.step, "wall_seconds": elapsed, "ended_utc": utc_now(),
        "device": device_record(device), "hostname": environment()["hostname"],
        "peak_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
        "peak_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None,
    })
    record.update({
        "segments": segments,
        "checkpoints": checkpoint_hashes,
        "updates_done": trainer.step,
        "training_wall_seconds": sum(segment["wall_seconds"] for segment in segments),
        "training_gpu_hours": sum(segment["wall_seconds"] for segment in segments) / 3600.0,
        "seconds_per_update_last_segment": elapsed / max(updates, 1),
        "peak_memory_allocated_bytes": max((segment["peak_memory_allocated_bytes"] or 0) for segment in segments),
        "peak_memory_reserved_bytes": max((segment["peak_memory_reserved_bytes"] or 0) for segment in segments),
        "ended_utc": utc_now(),
        "nondeterministic_operations": sorted(nondeterministic),
    })
    if config.pilot is not None:
        record.update(protocol_record(config, record))
    write_json(record_path, record)
    complete = status == "COMPLETED" and trainer.step == recipe.total_updates
    write_json(output / "training_status.json", {
        "status": status if (complete or status == "FAILED") else "PARTIAL",
        "reason": reason, "updates_done": trainer.step, "target_updates": recipe.total_updates,
        "final_checkpoint_sha256": checkpoint_hashes.get(str(trainer.step)), "time_utc": utc_now(),
    })
    if complete and state_path.is_file():
        state_path.unlink()
    return 0 if status == "COMPLETED" else 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-updates", type=int, default=None, help="stop early (smoke tests only)")
    arguments = parser.parse_args()
    sys.exit(train(load_config(arguments.config), Path(arguments.output), device=torch.device(arguments.device), max_updates=arguments.max_updates))


if __name__ == "__main__":
    main()
