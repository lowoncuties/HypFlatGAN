"""Run one CUDA-only geometry-matrix GAN experiment on cached real images."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np

from hypergan_exp.checkpoint import save_pytree
from hypergan_exp.config import config_hash, resolved_config_yaml
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.data.real import (
    AsyncBatchStream,
    MemoryCachedRealDataset,
    prefetch_to_device,
)
from hypergan_exp.io import write_json_exclusive, write_text_exclusive
from hypergan_exp.models.euclidean_controls import calibrate_euclidean_unet
from hypergan_exp.models.phase1 import build_phase1_models
from hypergan_exp.models.phase1_calibration import (
    calibrate_poincare_unet_on_real_batch,
)
from hypergan_exp.models.reduced_form import reduced_capture_diagnostics
from hypergan_exp.models.toy import poincare_capture_diagnostics
from hypergan_exp.phase1_config import (
    Phase1Config,
    discriminator_receptive_field_pixels,
    load_phase1_config,
)
from hypergan_exp.reporting import (
    collect_environment,
    collect_full_git_state,
    source_tree_hash,
)
from hypergan_exp.seeding import SeedRegistry, stable_hash_hex
from hypergan_exp.tracking import utc_now
from hypergan_exp.training.milestone2 import _verify_hyperjax_provenance
from hypergan_exp.training.phase1_staged_poincare import (
    make_staged_poincare_joint_step,
    make_staged_poincare_reconstruction_step,
)
from hypergan_exp.training.phase1_step import (
    Phase1StepMetrics,
    Phase1TrainState,
    initial_phase1_state,
    make_joint_step,
    make_reconstruction_step,
)

Phase1StepFunction: TypeAlias = Callable[
    [Phase1TrainState, jax.Array, jax.Array, jax.Array],
    tuple[Phase1TrainState, Phase1StepMetrics],
]


def _set_gpu_phase(phase: str) -> None:
    marker = os.environ.get("HYPERGAN_GPU_PHASE_FILE")
    if marker:
        target = Path(marker)
        temporary = target.with_suffix(target.suffix + ".pending")
        temporary.write_text(phase + "\n", encoding="utf-8")
        temporary.replace(target)


def _project_root() -> Path:
    configured = os.environ.get("HYPERGAN_EXPERIMENT_ROOT")
    if configured:
        return Path(configured).resolve()
    working = Path.cwd().resolve()
    if (working / "pyproject.toml").is_file():
        return working
    return Path(__file__).resolve().parents[3]


def _require_cuda(config: Phase1Config) -> tuple[Any, tuple[str, ...]]:
    backend = jax.default_backend()
    devices = jax.devices("gpu") if backend == "gpu" else []
    kinds = tuple(str(device.device_kind) for device in devices)
    required = config.runtime.required_device_substring.upper()
    if backend != config.runtime.required_backend or len(devices) != 1:
        raise RuntimeError(
            "Phase 1 training requires exactly one visible CUDA device and forbids "
            f"CPU fallback; backend={backend!r}, devices={kinds!r}"
        )
    if required not in kinds[0].upper():
        raise RuntimeError(f"CUDA device must contain {required!r}; found {kinds[0]!r}")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must explicitly select the GPU")
    return devices[0], kinds


def _float_metrics(metrics: Any) -> dict[str, float | bool]:
    values = {
        "discriminator_loss": float(metrics.discriminator_loss),
        "generator_loss": float(metrics.generator_loss),
        "adversarial_loss": float(metrics.adversarial_loss),
        "reconstruction_loss": float(metrics.reconstruction_loss),
        "r1_penalty": float(metrics.r1_penalty),
        "generator_gradient_norm": float(metrics.generator_gradient_norm),
        "discriminator_gradient_norm": float(metrics.discriminator_gradient_norm),
        "real_score_mean": float(metrics.real_score_mean),
        "real_score_std": float(metrics.real_score_std),
        "fake_score_mean": float(metrics.fake_score_mean),
        "fake_score_std": float(metrics.fake_score_std),
        "score_margin_mean": float(metrics.score_margin_mean),
        "mean_sigma_8bit": float(metrics.mean_sigma_8bit),
        "all_finite": bool(metrics.all_finite),
    }
    numeric = [float(value) for key, value in values.items() if key != "all_finite"]
    if not bool(values["all_finite"]) or not all(np.isfinite(numeric)):
        raise FloatingPointError(f"non-finite Phase 1 metrics: {values}")
    return values


def _save_checkpoint(output: Path, step: int, state: Any) -> dict[str, str]:
    checkpoint = output / "checkpoints" / f"step_{step:07d}"
    generator = save_pytree(checkpoint / "generator.npz", state.generator_params)
    discriminator = save_pytree(
        checkpoint / "discriminator.npz", state.discriminator_params
    )
    ema = save_pytree(checkpoint / "generator_ema.npz", state.generator_ema_params)
    return {
        "generator_sha256": sha256_file(generator),
        "discriminator_sha256": sha256_file(discriminator),
        "generator_ema_sha256": sha256_file(ema),
    }


def _calibration_batch_report(
    dataset: MemoryCachedRealDataset, batch: Any, seed: int
) -> dict[str, Any]:
    rows = dataset.frame.set_index("source_unit_id", drop=False)
    samples = []
    for position, source_id in enumerate(batch.metadata.source_unit_ids):
        row = rows.loc[source_id]
        source_digest = (
            str(row["source_sha256"])
            if "source_sha256" in rows.columns
            else str(row["source_array_sha256"])
        )
        target_digest = (
            str(row["target_sha256"])
            if "target_sha256" in rows.columns
            else str(row["target_array_sha256"])
        )
        samples.append(
            {
                "position": position,
                "source_unit_id": source_id,
                "source_relpath": str(row["source_relpath"]),
                "target_relpath": str(row["target_relpath"]),
                "source_sha256": source_digest,
                "target_sha256": target_digest,
                "crop_yx": list(batch.metadata.crop_yx[position]),
                "transform": list(batch.metadata.transforms[position]),
            }
        )
    identifier = "sha256:" + stable_hash_hex(
        "phase1-real-calibration-v1", seed, samples
    )
    return {
        "batch_identifier": identifier,
        "seed": seed,
        "sample_count": len(samples),
        "samples": samples,
    }


def _load_training_dataset(config: Phase1Config) -> Any:
    if config.experiment.dataset == "lodopab_ct_exploratory":
        from hypergan_exp.data.lodopab_real import MemoryCachedLodopabDataset

        return MemoryCachedLodopabDataset(
            root=config.data.root,
            manifest=config.data.manifest,
            partition="train",
            decode_workers=config.loader.decode_workers,
        )
    return MemoryCachedRealDataset(
        root=config.data.root,
        manifest=config.data.manifest,
        dataset=config.experiment.dataset,
        partition="train",
        channels=config.data.channels,
        decode_workers=config.loader.decode_workers,
    )


def _record_lodopab_environment(output: Path, project: Path) -> None:
    from hypergan_exp.confirmatory_training_protocol import EXPERIMENT_HASH_SCOPE

    constraints = project / "constraints/a6000-cuda12-ct-py311.txt"
    overlay = Path(sys.prefix) / "ct_overlay_environment.json"
    if not constraints.is_file() or not overlay.is_file():
        raise FileNotFoundError("LoDoPaB training requires the pinned CT overlay")
    overlay_report = json.loads(overlay.read_text(encoding="utf-8"))
    if overlay_report.get("status") != "PASSED":
        raise ValueError("LoDoPaB CT overlay did not pass its environment audit")
    if overlay_report.get("constraints_sha256") != sha256_file(constraints):
        raise ValueError("LoDoPaB CT constraint hash differs from the overlay audit")
    if Path(str(overlay_report.get("experiment_root", ""))).resolve() != project:
        raise ValueError("LoDoPaB CT overlay belongs to a different source tree")
    if overlay_report.get("experiment_source_hash_scope") != list(
        EXPERIMENT_HASH_SCOPE
    ):
        raise ValueError("LoDoPaB CT overlay used an incomplete source-hash scope")
    if overlay_report.get("experiment_source_tree_sha256") != source_tree_hash(
        project, EXPERIMENT_HASH_SCOPE
    ):
        raise ValueError("LoDoPaB CT overlay source hash differs from runtime source")
    write_json_exclusive(
        output / "ct_environment.json",
        {
            "schema": "hypergan-lodopab-training-environment-v1",
            "status": "PASSED",
            "constraints_path": str(constraints.resolve()),
            "constraints_sha256": sha256_file(constraints),
            "overlay_report_path": str(overlay.resolve()),
            "overlay_report_sha256": sha256_file(overlay),
            "loader_source_sha256": sha256_file(
                project / "src/hypergan_exp/data/lodopab_real.py"
            ),
            "overlay": overlay_report,
        },
    )


def execute_phase1(config: Phase1Config, output: str | Path) -> dict[str, Any]:
    output_path = Path(output).resolve()
    output_path.mkdir(parents=True, exist_ok=False)
    _set_gpu_phase("SETUP")
    started_utc = utc_now()
    write_json_exclusive(
        output_path / "run_started.json",
        {"status": "RUNNING", "start_time": started_utc},
    )
    write_text_exclusive(
        output_path / "resolved_config.yaml", resolved_config_yaml(config)
    )
    device, device_kinds = _require_cuda(config)
    project = _project_root()
    configured_hyperjax = os.environ.get("HYPERGAN_HYPERJAX_ROOT")
    hyperjax_root = (
        Path(configured_hyperjax).resolve()
        if configured_hyperjax
        else (project / "third_party/hyperjax").resolve()
    )
    state_report = collect_full_git_state(project, hyperjax_root)
    actual_hyperjax = state_report["hyperjax"]
    actual_hyperjax["provenance_verification"] = _verify_hyperjax_provenance(
        actual_hyperjax,
        hyperjax_root,
        config,
    )
    if (
        actual_hyperjax["is_git_repository"]
        and actual_hyperjax["dirty"]
        and not config.software.dirty_worktree_allowed
    ):
        raise RuntimeError("dirty HyperJAX source is forbidden by the configuration")
    write_json_exclusive(output_path / "git_state.json", state_report)
    write_json_exclusive(
        output_path / "environment.json", collect_environment(project / "uv.lock")
    )
    if config.experiment.dataset == "lodopab_ct_exploratory":
        _record_lodopab_environment(output_path, project)

    manifest = Path(config.data.manifest).resolve()
    write_json_exclusive(
        output_path / "data_manifest_hashes.json",
        {"path": str(manifest), "sha256": sha256_file(manifest)},
    )
    seeds = SeedRegistry.for_development_run(config.experiment.seed)
    write_json_exclusive(output_path / "seed_registry.json", seeds.to_dict())

    print("decoding real training images into RAM", flush=True)
    dataset = _load_training_dataset(config)
    write_json_exclusive(output_path / "data_integrity.json", dataset.integrity_report)
    print(
        f"cached {dataset.count} training samples, "
        f"{dataset.decoded_bytes / 2**30:.3f} GiB "
        f"in {dataset.decode_seconds:.3f}s",
        flush=True,
    )

    models = build_phase1_models(
        config,
        seeds.key("model_initialization_seed", "phase1-generator"),
        seeds.key("model_initialization_seed", "phase1-discriminator"),
    )
    if config.model.generator.initialization == "newton_scaled_kaiming":
        _set_gpu_phase("CALIBRATION")
        calibration_seed = seeds.initialization_calibration_seed
        calibration_batch = dataset.build_batch(
            step=0,
            batch_size=config.model.generator.calibration_batch_size,
            crop_size=config.data.crop_size,
            data_order_seed=calibration_seed,
            augmentation_seed=calibration_seed,
        )
        calibration_batch_provenance = _calibration_batch_report(
            dataset, calibration_batch, calibration_seed
        )
        calibration_inputs = jax.device_put(calibration_batch.source, device).astype(
            jnp.float32
        ) / jnp.asarray(255.0, dtype=jnp.float32)
        print(
            "calibrating every HNN++ convolution on "
            f"{len(calibration_batch.metadata.source_unit_ids)} real training crops",
            flush=True,
        )
        calibration = calibrate_poincare_unet_on_real_batch(
            models.generator_params,
            calibration_inputs,
            spec=models.generator_spec,
            batch_identifier=calibration_batch_provenance["batch_identifier"],
            calibration_seed=calibration_seed,
            max_steps=config.model.generator.calibration_max_steps,
        )
        models = replace(models, generator_params=calibration.params)
        if models.generator_initial_transform is not None:
            # R1-C Amendment 2 (A1): free biases start at the F~_0 values -2 |z_k| r_k.
            models = replace(
                models,
                generator_params=models.generator_initial_transform(
                    models.generator_params
                ),
            )
            print("A1: biases initialized to -2 |z_k| r_k of the calibrated F~_0", flush=True)
        initialization_report = {
            **calibration.report,
            "batch": calibration_batch_provenance,
            "dtype": "float32",
            "backend": jax.default_backend(),
            "device": str(device),
        }
        write_json_exclusive(
            output_path / "initialization_report.json", initialization_report
        )
        converged = sum(
            bool(layer["numerical"]["converged"])
            for layer in calibration.report["layers"]
        )
        finite = all(
            bool(layer["numerical"]["finite"]) for layer in calibration.report["layers"]
        )
        print(
            f"real-data calibration complete: {converged}/"
            f"{calibration.report['layer_count']} converged, finite={finite}",
            flush=True,
        )
        if not finite:
            raise FloatingPointError("non-finite Newton initialization report")
    elif config.model.generator.initialization == "poincare_kaiming":
        write_json_exclusive(
            output_path / "initialization_report.json",
            {
                "policy": "poincare_kaiming",
                "distribution": "normal",
                "kernel_entry_scale": "weight_scale / sqrt(fan_in)",
                "weight_scale": config.model.generator.weight_scale,
                "offset_scale": config.model.generator.offset_scale,
                "calibration": None,
                "dtype": "float32",
                "backend": jax.default_backend(),
                "device": str(device),
            },
        )
    elif config.model.generator.euclidean_calibration:
        # R1-C Amendment 10 (10c): Euclidean counterpart of the Equation 9 calibration on the same
        # real calibration batch as the Newton H/E generator.
        _set_gpu_phase("CALIBRATION")
        calibration_seed = seeds.initialization_calibration_seed
        calibration_batch = dataset.build_batch(
            step=0,
            batch_size=config.model.generator.calibration_batch_size,
            crop_size=config.data.crop_size,
            data_order_seed=calibration_seed,
            augmentation_seed=calibration_seed,
        )
        calibration_batch_provenance = _calibration_batch_report(
            dataset, calibration_batch, calibration_seed
        )
        calibration_inputs = jax.device_put(calibration_batch.source, device).astype(
            jnp.float32
        ) / jnp.asarray(255.0, dtype=jnp.float32)
        generator_config = config.model.generator
        calibrated_params, calibration_report = calibrate_euclidean_unet(
            models.generator_params,
            calibration_inputs,
            spec=models.generator_spec,
            input_scale=(
                float(generator_config.input_tangent_scale)
                if generator_config.feature_down_scaling
                else 1.0
            ),
            down_scaling=generator_config.feature_down_scaling,
            curvature=float(generator_config.curvature),
            max_radial_argument=float(generator_config.max_radial_argument),
        )
        models = replace(models, generator_params=calibrated_params)
        for layer in calibration_report["layers"]:
            print(
                f"calibrated {layer['label']}: scale={layer['scale']:.7g} "
                f"relative_residual={layer['relative_residual']:.3g}",
                flush=True,
            )
        if not all(layer["finite"] for layer in calibration_report["layers"]):
            raise FloatingPointError("non-finite Euclidean calibration")
        write_json_exclusive(
            output_path / "initialization_report.json",
            {
                **calibration_report,
                "batch": calibration_batch_provenance,
                "dtype": "float32",
                "backend": jax.default_backend(),
                "device": str(device),
            },
        )
    else:
        write_json_exclusive(
            output_path / "initialization_report.json",
            {
                "policy": "kaiming",
                "distribution": "normal",
                "nonlinearity": "relu",
                "gain": float(np.sqrt(2.0)),
                "calibration": None,
                "dtype": "float32",
                "backend": jax.default_backend(),
                "device": str(device),
            },
        )
    state = initial_phase1_state(config, models)
    reconstruction_step: Phase1StepFunction
    joint_step: Phase1StepFunction
    reduced_generator = models.generator_implementation == "reduced"
    if models.signed_curvature is None or reduced_generator:
        # Follow-up R1-C: the reduced-form generator uses the same monolithic step as E/E.
        generator_reverse_mode = "monolithic_jit"
        reconstruction_step = jax.jit(make_reconstruction_step(config, models))
        joint_step = jax.jit(make_joint_step(config, models))
    else:
        generator_reverse_mode = "stagewise_cuda_vjp"
        reconstruction_step = make_staged_poincare_reconstruction_step(config, models)
        joint_step = make_staged_poincare_joint_step(config, models)
    total_updates = (
        config.training.reconstruction_warmup_updates
        + config.training.adversarial_updates
    )
    host_stream = AsyncBatchStream(
        dataset,
        start_step=0,
        steps=total_updates,
        batch_size=config.training.batch_size,
        crop_size=config.data.crop_size,
        data_order_seed=seeds.data_order_seed,
        augmentation_seed=seeds.augmentation_seed,
        prefetch_batches=config.loader.host_prefetch_batches,
    )
    device_stream = iter(
        prefetch_to_device(
            iter(host_stream),
            depth=config.loader.device_prefetch_batches,
            device=device,
        )
    )
    noise_root = seeds.key("training_corruption_seed", "phase1-noise")
    compile_seconds: dict[str, float] = {}
    batch_build_seconds: list[float] = []
    consumer_wait_seconds: list[float] = []
    interval_started = time.perf_counter()
    training_started = interval_started
    log_path = output_path / "training_log.jsonl"
    last_batch = None
    with log_path.open("x", encoding="utf-8") as log:
        for step_index in range(total_updates):
            wait_started = time.perf_counter()
            batch = next(device_stream)
            consumer_wait_seconds.append(time.perf_counter() - wait_started)
            batch_build_seconds.append(batch.build_seconds)
            last_batch = batch
            warmup = step_index < config.training.reconstruction_warmup_updates
            function = reconstruction_step if warmup else joint_step
            phase = "reconstruction" if warmup else "adversarial"
            dispatch_started = time.perf_counter()
            first_in_phase = phase not in compile_seconds
            if first_in_phase:
                _set_gpu_phase("COMPILE")
            state, metrics = function(state, batch.source, batch.target, noise_root)
            should_log = (
                first_in_phase
                or (step_index + 1) % config.training.log_interval == 0
                or step_index + 1 == total_updates
            )
            if should_log:
                jax.block_until_ready((state, metrics))
                now = time.perf_counter()
                if first_in_phase:
                    compile_seconds[phase] = now - dispatch_started
                    _set_gpu_phase("TRAINING")
                row = {
                    "step": step_index + 1,
                    "phase": phase,
                    "elapsed_seconds": now - training_started,
                    "interval_seconds": now - interval_started,
                    "source_unit_ids": list(batch.metadata.source_unit_ids),
                    "crop_yx": [list(value) for value in batch.metadata.crop_yx],
                    "transforms": [list(value) for value in batch.metadata.transforms],
                    **_float_metrics(metrics),
                }
                log.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")
                log.flush()
                print(
                    f"step={step_index + 1}/{total_updates} phase={phase} "
                    f"l1={row['reconstruction_loss']:.6f} "
                    f"elapsed={row['elapsed_seconds']:.1f}s",
                    flush=True,
                )
                interval_started = now
            if (
                (step_index + 1) % config.training.checkpoint_interval == 0
                and step_index + 1 != total_updates
            ):
                _set_gpu_phase("CHECKPOINT")
                jax.block_until_ready(state)
                _save_checkpoint(output_path, step_index + 1, state)
                _set_gpu_phase("TRAINING")

    jax.block_until_ready(state)
    _set_gpu_phase("TEARDOWN")
    elapsed = time.perf_counter() - training_started
    steady_updates = total_updates - len(compile_seconds)
    steady_seconds = elapsed - sum(compile_seconds.values())
    checkpoint_hashes = _save_checkpoint(output_path, total_updates, state)
    diagnostics: dict[str, Any] = {
        "all_parameters_finite": all(
            bool(np.all(np.isfinite(np.asarray(leaf))))
            for leaf in jax.tree_util.tree_leaves(
                (state.generator_params, state.discriminator_params)
            )
        ),
        "generator_parameter_count": models.generator_parameter_count,
        "discriminator_parameter_count": models.discriminator_parameter_count,
        "trainable_curvature_parameter_count": 0,
        "capacity_match_requires_terminal_paired_audit": True,
        "discriminator_receptive_field_pixels": (
            discriminator_receptive_field_pixels(config)
        ),
    }
    if models.signed_curvature is not None and last_batch is not None:
        diagnostic_input = last_batch.source[:1].astype(np.float32) / 255.0
        _, capture = models.generator_capture(
            state.generator_ema_params, diagnostic_input
        )
        jax.block_until_ready(capture)
        if reduced_generator:
            diagnostics["generator_implementation"] = "reduced"
            diagnostics.update(
                reduced_capture_diagnostics(
                    capture, models.generator_effective_curvature
                )
            )
        else:
            diagnostics.update(
                poincare_capture_diagnostics(capture, models.signed_curvature)
            )
    if not diagnostics["all_parameters_finite"]:
        raise FloatingPointError("final Phase 1 parameters are non-finite")
    write_json_exclusive(output_path / "diagnostics.json", diagnostics)

    loader_profile = {
        "real_source_count": dataset.count,
        "decoded_bytes": dataset.decoded_bytes,
        "decode_seconds": dataset.decode_seconds,
        "decode_workers": config.loader.decode_workers,
        "host_prefetch_batches": config.loader.host_prefetch_batches,
        "device_prefetch_batches": config.loader.device_prefetch_batches,
        "global_batch_size": config.training.batch_size,
        "microbatch_size": config.training.microbatch_size,
        "gradient_accumulation_steps": (
            config.training.batch_size // config.training.microbatch_size
        ),
        "generator_reverse_mode": generator_reverse_mode,
        "batch_build_mean_seconds": statistics.fmean(batch_build_seconds),
        "batch_build_p95_seconds": float(np.percentile(batch_build_seconds, 95)),
        "consumer_wait_mean_seconds": statistics.fmean(consumer_wait_seconds),
        "consumer_wait_p95_seconds": float(np.percentile(consumer_wait_seconds, 95)),
        "compile_seconds": compile_seconds,
        "training_elapsed_seconds": elapsed,
        "steady_state_updates": steady_updates,
        "steady_state_seconds": steady_seconds,
        "steady_state_images_per_second": (
            steady_updates * config.training.batch_size / max(steady_seconds, 1e-9)
        ),
        "end_to_end_images_per_second": (
            total_updates * config.training.batch_size / max(elapsed, 1e-9)
        ),
    }
    write_json_exclusive(output_path / "loader_profile.json", loader_profile)
    result = {
        "status": "COMPLETED",
        "start_time": started_utc,
        "end_time": utc_now(),
        "config_hash": config_hash(config),
        "dataset": config.experiment.dataset,
        "model_id": config.experiment.model_id,
        "seed": config.experiment.seed,
        "updates": total_updates,
        "backend": jax.default_backend(),
        "device_kinds": list(device_kinds),
        "generator_parameter_count": models.generator_parameter_count,
        "discriminator_parameter_count": models.discriminator_parameter_count,
        "trainable_curvature_parameter_count": 0,
        "discriminator_receptive_field_pixels": (
            discriminator_receptive_field_pixels(config)
        ),
        "checkpoint_hashes": checkpoint_hashes,
        "loader_profile": loader_profile,
    }
    write_json_exclusive(output_path / "run_status.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = execute_phase1(load_phase1_config(args.config), args.output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
