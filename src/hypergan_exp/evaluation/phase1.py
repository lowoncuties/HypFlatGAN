"""Evaluate one Phase 1 EMA checkpoint on real validation images with CUDA.

This development evaluator intentionally has no test-split option. Frozen test
evaluation is a later protocol stage and must use a separate entry point.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from hypergan_exp.checkpoint import load_pytree
from hypergan_exp.config import config_hash
from hypergan_exp.data.checksums import sha256_file
from hypergan_exp.data.real import MemoryCachedRealDataset
from hypergan_exp.evaluation.corruptions import (
    apply_corruption,
    fastmri_rician_cases,
    gaussian_cases,
    paper_corruption_cases,
)
from hypergan_exp.io import write_json_exclusive
from hypergan_exp.models.phase1 import build_phase1_models
from hypergan_exp.phase1_config import Phase1Config, load_phase1_config
from hypergan_exp.reporting import collect_environment, collect_full_git_state
from hypergan_exp.seeding import SeedRegistry
from hypergan_exp.tracking import utc_now
from hypergan_exp.training.milestone2 import _verify_hyperjax_provenance


@dataclass(frozen=True)
class TilingSpec:
    tile_size: int = 256
    overlap: int = 128
    batch_size: int = 8

    def validate(self) -> None:
        if self.tile_size != 256:
            raise ValueError("Phase 1 evaluation uses the trained 256-pixel tile size")
        if self.overlap <= 0 or self.overlap >= self.tile_size:
            raise ValueError("overlap must be positive and smaller than tile_size")
        if self.overlap % 2:
            raise ValueError("overlap must be even for symmetric reflection padding")
        if self.batch_size <= 0:
            raise ValueError("tile batch size must be positive")


@dataclass(frozen=True)
class TiledInferenceTicket:
    height: int
    width: int
    channels: int
    top: int
    left: int
    padded_shape: tuple[int, int, int]
    starts: tuple[tuple[int, int], ...]
    pending_batches: tuple[tuple[int, Any], ...]


@dataclass(frozen=True)
class MetricSpec:
    data_range: float = 1.0
    ssim_window_size: int = 11
    ssim_gaussian_sigma: float = 1.5
    ssim_k1: float = 0.01
    ssim_k2: float = 0.03
    boundary_mode: str = "reflect"
    ms_ssim_weights: tuple[float, ...] = (
        0.0448,
        0.2856,
        0.3001,
        0.2363,
        0.1333,
    )
    sobel_kernel: str = "scipy-3x3-sobel-divided-by-8"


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


def _require_cuda(required_device_substring: str | None) -> Any:
    backend = jax.default_backend()
    devices = jax.devices("gpu") if backend == "gpu" else []
    if backend != "gpu" or len(devices) != 1:
        raise RuntimeError(
            "Phase 1 evaluation requires exactly one visible CUDA device; "
            f"backend={backend!r}, devices={devices!r}"
        )
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must explicitly select the GPU")
    kind = str(devices[0].device_kind)
    if (
        required_device_substring
        and required_device_substring.upper() not in kind.upper()
    ):
        raise RuntimeError(
            f"CUDA device must contain {required_device_substring!r}; found {kind!r}"
        )
    return devices[0]


def _checkpoint_step(path: Path) -> int:
    match = re.fullmatch(r"step_(\d+)", path.parent.name)
    if match is None:
        raise ValueError("checkpoint must be inside a step_<integer> directory")
    return int(match.group(1))


def _axis_padding(
    length: int, tile_size: int, stride: int, border: int
) -> tuple[int, int]:
    minimum = length + 2 * border
    tiled = max(tile_size, minimum)
    remainder = (tiled - tile_size) % stride
    if remainder:
        tiled += stride - remainder
    return border, tiled - length - border


def _tile_window(tile_size: int) -> np.ndarray:
    # Half-sample shift keeps every weight strictly positive, including borders.
    position = np.arange(tile_size, dtype=np.float32) + np.float32(0.5)
    one_dimensional = np.sin(np.pi * position / np.float32(tile_size)) ** 2
    return (one_dimensional[:, None] * one_dimensional[None, :])[..., None]


def _dispatch_tiled_inference(
    image: np.ndarray,
    *,
    compiled_apply: Any,
    model_params: Any,
    device: Any,
    spec: TilingSpec,
) -> TiledInferenceTicket:
    if image.ndim != 3 or image.dtype != np.float32:
        raise ValueError("tiled inference expects one HWC float32 image")
    height, width, channels = image.shape
    stride = spec.tile_size - spec.overlap
    border = spec.overlap // 2
    top, bottom = _axis_padding(height, spec.tile_size, stride, border)
    left, right = _axis_padding(width, spec.tile_size, stride, border)
    padded = np.pad(
        image,
        ((top, bottom), (left, right), (0, 0)),
        mode="reflect",
    )
    starts = tuple(
        (y, x)
        for y in range(0, padded.shape[0] - spec.tile_size + 1, stride)
        for x in range(0, padded.shape[1] - spec.tile_size + 1, stride)
    )
    tile_count = len(starts)
    pending: list[tuple[int, Any]] = []
    for offset in range(0, tile_count, spec.batch_size):
        current = starts[offset : offset + spec.batch_size]
        valid = len(current)
        batch = np.empty(
            (spec.batch_size, spec.tile_size, spec.tile_size, channels),
            dtype=np.float32,
        )
        for index, (y, x) in enumerate(current):
            batch[index] = padded[y : y + spec.tile_size, x : x + spec.tile_size]
        if valid < spec.batch_size:
            batch[valid:] = batch[valid - 1]
        prediction = compiled_apply(model_params, jax.device_put(batch, device))
        # Start the device-to-host transfer as soon as this asynchronous result
        # becomes ready. Waiting until overlap-add collection to initiate the
        # copy leaves the dispatch thread idle between images and created
        # repeatable GPU bubbles on the real DIV2K evaluation workload.
        copy_to_host_async = getattr(prediction, "copy_to_host_async", None)
        if copy_to_host_async is not None:
            copy_to_host_async()
        pending.append((valid, prediction))

    return TiledInferenceTicket(
        height=height,
        width=width,
        channels=channels,
        top=top,
        left=left,
        padded_shape=(
            int(padded.shape[0]),
            int(padded.shape[1]),
            int(padded.shape[2]),
        ),
        starts=starts,
        pending_batches=tuple(pending),
    )


def _collect_tiled_inference(
    ticket: TiledInferenceTicket,
    *,
    spec: TilingSpec,
) -> tuple[np.ndarray, dict[str, Any]]:
    tile_count = len(ticket.starts)

    window = _tile_window(spec.tile_size)
    numerator = np.zeros(ticket.padded_shape, dtype=np.float32)
    denominator = np.zeros(ticket.padded_shape[:2] + (1,), dtype=np.float32)
    start_index = 0
    for valid, device_prediction in ticket.pending_batches:
        prediction = np.asarray(device_prediction, dtype=np.float32)[:valid]
        if not np.all(np.isfinite(prediction)):
            raise FloatingPointError("checkpoint produced a non-finite evaluation tile")
        for local_index in range(valid):
            y, x = ticket.starts[start_index]
            numerator[y : y + spec.tile_size, x : x + spec.tile_size] += (
                prediction[local_index] * window
            )
            denominator[y : y + spec.tile_size, x : x + spec.tile_size] += window
            start_index += 1
    if start_index != tile_count or float(denominator.min()) <= 0.0:
        raise RuntimeError("deterministic overlap-add tiling did not cover the image")
    blended = numerator / denominator
    cropped = blended[
        ticket.top : ticket.top + ticket.height,
        ticket.left : ticket.left + ticket.width,
    ]
    return np.clip(cropped, 0.0, 1.0), {
        "height": ticket.height,
        "width": ticket.width,
        "channels": ticket.channels,
        "tile_count": tile_count,
        "padded_height": ticket.padded_shape[0],
        "padded_width": ticket.padded_shape[1],
    }


def _tiled_inference(
    image: np.ndarray,
    *,
    compiled_apply: Any,
    model_params: Any,
    device: Any,
    spec: TilingSpec,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synchronous compatibility wrapper around dispatch and collection."""
    ticket = _dispatch_tiled_inference(
        image,
        compiled_apply=compiled_apply,
        model_params=model_params,
        device=device,
        spec=spec,
    )
    return _collect_tiled_inference(ticket, spec=spec)


def _ssim_components(
    prediction: np.ndarray, target: np.ndarray, spec: MetricSpec
) -> tuple[float, float]:
    truncate = ((spec.ssim_window_size - 1) / 2) / spec.ssim_gaussian_sigma
    sigma = (spec.ssim_gaussian_sigma, spec.ssim_gaussian_sigma, 0.0)
    kwargs = {"sigma": sigma, "mode": spec.boundary_mode, "truncate": truncate}
    mean_x = ndimage.gaussian_filter(prediction, **kwargs)
    mean_y = ndimage.gaussian_filter(target, **kwargs)
    mean_x_sq = mean_x * mean_x
    mean_y_sq = mean_y * mean_y
    mean_xy = mean_x * mean_y
    variance_x = np.maximum(
        ndimage.gaussian_filter(prediction * prediction, **kwargs) - mean_x_sq,
        0.0,
    )
    variance_y = np.maximum(
        ndimage.gaussian_filter(target * target, **kwargs) - mean_y_sq,
        0.0,
    )
    covariance = ndimage.gaussian_filter(prediction * target, **kwargs) - mean_xy
    c1 = (spec.ssim_k1 * spec.data_range) ** 2
    c2 = (spec.ssim_k2 * spec.data_range) ** 2
    luminance = (2.0 * mean_xy + c1) / (mean_x_sq + mean_y_sq + c1)
    contrast_structure = (2.0 * covariance + c2) / (variance_x + variance_y + c2)
    return (
        float(np.mean(luminance * contrast_structure, dtype=np.float64)),
        float(np.mean(contrast_structure, dtype=np.float64)),
    )


def _downsample_two(image: np.ndarray) -> np.ndarray:
    pad_height = image.shape[0] % 2
    pad_width = image.shape[1] % 2
    if pad_height or pad_width:
        image = np.pad(
            image,
            ((0, pad_height), (0, pad_width), (0, 0)),
            mode="reflect",
        )
    return (
        image[0::2, 0::2] + image[1::2, 0::2] + image[0::2, 1::2] + image[1::2, 1::2]
    ) * np.float32(0.25)


def _ms_ssim(prediction: np.ndarray, target: np.ndarray, spec: MetricSpec) -> float:
    values: list[float] = []
    contrasts: list[float] = []
    current_prediction = prediction
    current_target = target
    for level in range(len(spec.ms_ssim_weights)):
        ssim, contrast = _ssim_components(current_prediction, current_target, spec)
        values.append(ssim)
        contrasts.append(contrast)
        if level + 1 < len(spec.ms_ssim_weights):
            current_prediction = _downsample_two(current_prediction)
            current_target = _downsample_two(current_target)
    product = 1.0
    for contrast, weight in zip(contrasts[:-1], spec.ms_ssim_weights[:-1], strict=True):
        product *= max(contrast, 1e-12) ** weight
    product *= max(values[-1], 1e-12) ** spec.ms_ssim_weights[-1]
    return float(product)


def _metrics(
    prediction: np.ndarray, target: np.ndarray, spec: MetricSpec
) -> dict[str, float | bool]:
    difference = prediction - target
    mse = float(np.mean(difference * difference, dtype=np.float64))
    perfect = mse == 0.0
    psnr = math.inf if perfect else 10.0 * math.log10(spec.data_range**2 / mse)
    ssim, _ = _ssim_components(prediction, target, spec)
    prediction_dx = ndimage.sobel(prediction, axis=1, mode=spec.boundary_mode) / 8.0
    prediction_dy = ndimage.sobel(prediction, axis=0, mode=spec.boundary_mode) / 8.0
    target_dx = ndimage.sobel(target, axis=1, mode=spec.boundary_mode) / 8.0
    target_dy = ndimage.sobel(target, axis=0, mode=spec.boundary_mode) / 8.0
    prediction_gradient = np.hypot(prediction_dx, prediction_dy)
    target_gradient = np.hypot(target_dx, target_dy)
    return {
        "mse": mse,
        "mae": float(np.mean(np.abs(difference), dtype=np.float64)),
        "psnr_db": psnr,
        "psnr_is_infinite": perfect,
        "ssim": ssim,
        "ms_ssim": _ms_ssim(prediction, target, spec),
        "sobel_magnitude_mae": float(
            np.mean(np.abs(prediction_gradient - target_gradient), dtype=np.float64)
        ),
    }


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _save_prediction(path: Path, prediction: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = np.rint(np.clip(prediction, 0.0, 1.0) * 65535.0).astype(np.uint16)
    if encoded.shape[-1] == 1:
        image = Image.fromarray(encoded[..., 0], mode="I;16")
    else:
        # Pillow does not support uint16 RGB PNG portably. Preserve the exact
        # float32 values in a compressed, pickle-free archive instead.
        np.savez_compressed(path.with_suffix(".npz"), prediction=prediction)
        return sha256_file(path.with_suffix(".npz"))
    image.save(path, format="PNG", compress_level=6)
    return sha256_file(path)


def _measure_and_optionally_save(
    *,
    prediction: np.ndarray,
    target: np.ndarray,
    metric_spec: MetricSpec,
    prediction_path: Path | None,
) -> tuple[dict[str, float | bool], str, str | None, str | None]:
    prediction_array_hash = _array_sha256(prediction)
    metrics = _metrics(prediction, target, metric_spec)
    artifact_hash = None
    artifact_relpath = None
    if prediction_path is not None:
        artifact_hash = _save_prediction(prediction_path, prediction)
        actual = (
            prediction_path
            if prediction.shape[-1] == 1
            else prediction_path.with_suffix(".npz")
        )
        artifact_relpath = actual.name
    return metrics, prediction_array_hash, artifact_hash, artifact_relpath


def _collect_measure_and_optionally_save(
    *,
    ticket: TiledInferenceTicket,
    tiling: TilingSpec,
    target: np.ndarray,
    metric_spec: MetricSpec,
    prediction_path: Path | None,
    inference_started: float,
) -> tuple[
    dict[str, float | bool],
    str,
    str | None,
    str | None,
    dict[str, Any],
    float,
]:
    """Collect, stitch, and score one inference ticket off the dispatch thread."""

    prediction, tile_report = _collect_tiled_inference(ticket, spec=tiling)
    inference_seconds = time.perf_counter() - inference_started
    metrics, prediction_hash, artifact_hash, artifact_name = (
        _measure_and_optionally_save(
            prediction=prediction,
            target=target,
            metric_spec=metric_spec,
            prediction_path=prediction_path,
        )
    )
    return (
        metrics,
        prediction_hash,
        artifact_hash,
        artifact_name,
        tile_report,
        inference_seconds,
    )


def _parse_severities(value: str) -> tuple[float, ...]:
    values = tuple(float(item) for item in value.split(",") if item.strip())
    if not values or any(item < 0.0 or item > 255.0 for item in values):
        raise argparse.ArgumentTypeError(
            "severities must be comma-separated values in [0,255]"
        )
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("severities must not repeat")
    return values


def _load_evaluation_dataset(
    config: Phase1Config,
    *,
    root: Path,
    manifest: Path,
    partition: str,
    allow_locked_test: bool,
) -> Any:
    if config.experiment.dataset == "lodopab_ct_exploratory":
        from hypergan_exp.data.lodopab_real import MemoryCachedLodopabDataset

        return MemoryCachedLodopabDataset(
            root=root,
            manifest=manifest,
            partition=partition,
            decode_workers=config.loader.decode_workers,
            allow_locked_test=allow_locked_test,
        )
    return MemoryCachedRealDataset(
        root=root,
        manifest=manifest,
        dataset=config.experiment.dataset,
        partition=partition,
        channels=config.data.channels,
        decode_workers=config.loader.decode_workers,
        allow_locked_test=allow_locked_test,
    )


def _row_digest(row: Any, primary: str, fallback: str) -> str:
    if primary in row.index:
        return str(row[primary])
    if fallback in row.index:
        return str(row[fallback])
    raise ValueError(f"evaluation manifest lacks {primary!r} or {fallback!r}")


def _independent_unit_id(row: Any, source_id: str) -> str:
    """Prefer patient, then group, while treating explicit null fields as absent."""

    for column in ("patient_id", "group_id"):
        if column not in row.index:
            continue
        value = row[column]
        if pd.isna(value):
            continue
        text = str(value).strip()
        if text and text.lower() not in {"none", "nan", "null"}:
            return text
    return source_id


def _execute_evaluation(
    *,
    config: Phase1Config,
    checkpoint: str | Path,
    output: str | Path,
    tiling: TilingSpec,
    gaussian_severities_8bit: tuple[float, ...],
    corruption_profile: str = "gaussian",
    stochastic_replicates: int,
    metric_workers: int,
    inference_pipeline_depth: int,
    save_predictions: bool,
    required_device_substring: str | None,
    data_root: str | Path | None,
    manifest: str | Path | None,
    split: str,
    locked_test_authorized: bool,
    frozen_protocol: dict[str, Any] | None,
) -> dict[str, Any]:
    tiling.validate()
    if (
        stochastic_replicates <= 0
        or metric_workers <= 0
        or inference_pipeline_depth <= 0
    ):
        raise ValueError("replicate, worker, and pipeline counts must be positive")
    if corruption_profile == "gaussian":
        corruption_cases = gaussian_cases(gaussian_severities_8bit)
    elif corruption_profile == "paper":
        corruption_cases = paper_corruption_cases()
    elif corruption_profile == "fastmri_rician":
        if config.experiment.dataset != "fastmri":
            raise ValueError("fastmri_rician profile requires the fastmri dataset")
        corruption_cases = fastmri_rician_cases()
    else:
        raise ValueError(
            "corruption_profile must be 'gaussian', 'paper', or 'fastmri_rician'"
        )
    if split == "test":
        if not locked_test_authorized or frozen_protocol is None:
            raise PermissionError(
                "test evaluation requires a verified frozen-protocol authorization"
            )
    elif split != "validation":
        raise ValueError("evaluation split must be validation or locked test")
    elif locked_test_authorized or frozen_protocol is not None:
        raise ValueError(
            "frozen-test authorization may only be used for the test split"
        )
    output_path = Path(output).resolve()
    output_path.mkdir(parents=True, exist_ok=False)
    _set_gpu_phase("SETUP")
    started_utc = utc_now()
    write_json_exclusive(
        output_path / "evaluation_started.json",
        {"status": "RUNNING", "start_time": started_utc, "split": split},
    )
    device = _require_cuda(required_device_substring)
    project = _project_root()
    hyperjax_root = Path(
        os.environ.get("HYPERGAN_HYPERJAX_ROOT", project / "third_party/hyperjax")
    ).resolve()
    state_report = collect_full_git_state(project, hyperjax_root)
    hyperjax_state = state_report["hyperjax"]
    hyperjax_state["provenance_verification"] = _verify_hyperjax_provenance(
        hyperjax_state, hyperjax_root, config
    )
    if (
        hyperjax_state["is_git_repository"]
        and hyperjax_state["dirty"]
        and not config.software.dirty_worktree_allowed
    ):
        raise RuntimeError("dirty HyperJAX source is forbidden by the configuration")
    write_json_exclusive(output_path / "git_state.json", state_report)
    write_json_exclusive(
        output_path / "environment.json", collect_environment(project / "uv.lock")
    )
    device_kind = str(device.device_kind)
    constraint_name = (
        "v100-cuda11-py311.txt"
        if "V100" in device_kind.upper()
        else "a6000-cuda12-py311.txt"
        if "A6000" in device_kind.upper()
        else None
    )
    constraint_path = (
        project / "constraints" / constraint_name if constraint_name else None
    )

    checkpoint_path = Path(checkpoint).resolve()
    if checkpoint_path.name != "generator_ema.npz" or not checkpoint_path.is_file():
        raise FileNotFoundError("evaluation requires an existing generator_ema.npz")
    step = _checkpoint_step(checkpoint_path)
    seeds = SeedRegistry.for_development_run(config.experiment.seed)
    models = build_phase1_models(
        config,
        seeds.key("model_initialization_seed", "phase1-generator"),
        seeds.key("model_initialization_seed", "phase1-discriminator"),
    )
    ema_params = jax.device_put(
        load_pytree(checkpoint_path, models.generator_params), device
    )
    compiled_apply = jax.jit(models.generator_apply)

    evaluation_data_root = Path(data_root or config.data.root).resolve()
    evaluation_manifest = Path(manifest or config.data.manifest).resolve()
    dataset = _load_evaluation_dataset(
        config,
        root=evaluation_data_root,
        manifest=evaluation_manifest,
        partition=split,
        allow_locked_test=locked_test_authorized,
    )
    write_json_exclusive(output_path / "data_integrity.json", dataset.integrity_report)
    metric_spec = MetricSpec()
    settings = {
        "schema": (
            "hypergan-frozen-test-evaluation-v1"
            if split == "test"
            else "hypergan-phase1-development-evaluation-v2"
        ),
        "split": split,
        "config_hash": config_hash(config),
        "dataset": config.experiment.dataset,
        "model_id": config.experiment.model_id,
        "seed": config.experiment.seed,
        "checkpoint_step": step,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "data_root": str(evaluation_data_root),
        "manifest_path": str(evaluation_manifest),
        "manifest_sha256": sha256_file(evaluation_manifest),
        "tiling": asdict(tiling),
        "metrics": asdict(metric_spec),
        "gaussian_severities_8bit": list(gaussian_severities_8bit),
        "corruption_profile": corruption_profile,
        "corruption_cases": [asdict(case) for case in corruption_cases],
        "stochastic_replicates": stochastic_replicates,
        "metric_workers": metric_workers,
        "inference_pipeline_depth": inference_pipeline_depth,
        "inference_seconds_semantics": (
            "dispatch-to-collection wall time under the asynchronous pipeline"
        ),
        "corruption_key_fields": [
            "dataset",
            "protocol_version",
            "source_unit_id",
            "corruption",
            "severity",
            "replicate",
        ],
        "save_predictions": save_predictions,
        "device": str(device),
        "runtime_constraint_path": (
            str(constraint_path.resolve()) if constraint_path is not None else None
        ),
        "runtime_constraint_sha256": (
            sha256_file(constraint_path)
            if constraint_path is not None and constraint_path.is_file()
            else None
        ),
        "precision": "float32 inference; float64 scalar reductions",
        "frozen_protocol": frozen_protocol,
    }
    write_json_exclusive(output_path / "evaluation_settings.json", settings)

    frame = dataset.frame.set_index("source_unit_id", drop=False)
    metric_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    pending: deque[tuple[Future[Any], dict[str, Any], dict[str, Any]]] = deque()
    pending_inference: deque[dict[str, Any]] = deque()
    started = time.perf_counter()
    total_cases = (
        sum(
            stochastic_replicates if case.stochastic else 1 for case in corruption_cases
        )
        * dataset.count
    )

    def collect_one() -> None:
        future, base, provenance = pending.popleft()
        (
            metrics,
            prediction_array_hash,
            artifact_hash,
            artifact_name,
            tile_report,
            inference_seconds,
        ) = future.result()
        base = {
            **base,
            "inference_seconds": inference_seconds,
            **tile_report,
        }
        artifact_relpath = (
            f"predictions/{provenance['prediction_group']}/{artifact_name}"
            if artifact_name is not None
            else None
        )
        metric_rows.append({**base, **metrics})
        manifest_rows.append(
            {
                **provenance,
                "prediction_array_sha256": prediction_array_hash,
                "prediction_artifact_sha256": artifact_hash,
                "prediction_artifact_relpath": artifact_relpath,
            }
        )

    completed = 0
    first_inference = True

    def collect_inference_one(executor: ThreadPoolExecutor) -> None:
        nonlocal completed
        item = pending_inference.popleft()
        base = item["base"]
        provenance = {
            **{
                key: base[key]
                for key in (
                    "dataset",
                    "model_id",
                    "seed",
                    "checkpoint_step",
                    "partition",
                    "source_unit_id",
                    "independent_unit_id",
                    "corruption",
                    "corruption_axis",
                    "severity",
                    "severity_label",
                    "severity_order",
                    "normalized_severity",
                    "severity_8bit",
                    "replicate",
                )
            },
            "key_material": item["key_material"],
            "key_sha256": item["key_digest"],
            "prediction_group": item["label"],
            "source_sha256": item["source_sha256"],
            "target_sha256": item["target_sha256"],
            "corrupted_input_array_sha256": item["corrupted_input_array_sha256"],
            "clipping_fraction": item["clipping_fraction"],
        }
        pending.append(
            (
                executor.submit(
                    _collect_measure_and_optionally_save,
                    ticket=item["ticket"],
                    tiling=tiling,
                    target=item["target"],
                    metric_spec=metric_spec,
                    prediction_path=item["prediction_path"],
                    inference_started=item["inference_started"],
                ),
                base,
                provenance,
            )
        )
        if len(pending) >= max(2, metric_workers * 2):
            collect_one()
            completed += 1
            if completed == 1 or completed % 10 == 0:
                print(f"{split} cases={completed}/{total_cases}", flush=True)

    with ThreadPoolExecutor(max_workers=metric_workers) as executor:
        for source_id, source_u8, target_u8 in zip(
            dataset.source_ids, dataset.sources, dataset.targets, strict=True
        ):
            row = frame.loc[source_id]
            source = source_u8.astype(np.float32) / np.float32(255.0)
            target = target_u8.astype(np.float32) / np.float32(255.0)
            for case in corruption_cases:
                replicates = range(stochastic_replicates) if case.stochastic else (0,)
                for replicate in replicates:
                    corruption = apply_corruption(
                        source,
                        case,
                        dataset=config.experiment.dataset,
                        protocol_version=config.protocol.version,
                        source_unit_id=source_id,
                        replicate=replicate,
                    )
                    corrupted = corruption.image
                    inference_started = time.perf_counter()
                    if first_inference:
                        _set_gpu_phase("COMPILE")
                    ticket = _dispatch_tiled_inference(
                        corrupted,
                        compiled_apply=compiled_apply,
                        model_params=ema_params,
                        device=device,
                        spec=tiling,
                    )
                    label = f"{case.axis}_{case.severity_label}_replicate_{replicate}"
                    prediction_path = (
                        output_path / "predictions" / label / f"{source_id}.png"
                        if save_predictions
                        else None
                    )
                    base = {
                        "dataset": config.experiment.dataset,
                        "model_id": config.experiment.model_id,
                        "seed": config.experiment.seed,
                        "checkpoint_step": step,
                        "partition": split,
                        "source_unit_id": source_id,
                        "independent_unit_id": _independent_unit_id(row, source_id),
                        "stratum": (
                            str(row["stratum"])
                            if "stratum" in row.index
                            else "not_applicable"
                        ),
                        "corruption": case.corruption,
                        "corruption_axis": case.axis,
                        "severity": case.severity,
                        "severity_label": case.severity_label,
                        "severity_order": case.severity_order,
                        "normalized_severity": case.normalized_severity,
                        "severity_8bit": (
                            case.severity
                            if case.corruption in {"gaussian", "rician"}
                            else np.nan
                        ),
                        "replicate": replicate,
                    }
                    pending_inference.append(
                        {
                            "ticket": ticket,
                            "inference_started": inference_started,
                            "target": target,
                            "prediction_path": prediction_path,
                            "base": base,
                            "label": label,
                            "key_material": corruption.key_material,
                            "key_digest": corruption.key_sha256,
                            "clipping_fraction": corruption.clipping_fraction,
                            "source_sha256": _row_digest(
                                row, "source_sha256", "source_array_sha256"
                            ),
                            "target_sha256": _row_digest(
                                row, "target_sha256", "target_array_sha256"
                            ),
                            "corrupted_input_array_sha256": _array_sha256(corrupted),
                        }
                    )
                    if first_inference:
                        collect_inference_one(executor)
                        _set_gpu_phase("TRAINING")
                        first_inference = False
                    elif len(pending_inference) >= inference_pipeline_depth:
                        collect_inference_one(executor)
        while pending_inference:
            collect_inference_one(executor)
        while pending:
            collect_one()
            completed += 1

    order_columns = [
        "corruption_axis",
        "severity_order",
        "replicate",
        "source_unit_id",
    ]
    metrics_frame = pd.DataFrame(metric_rows).sort_values(order_columns)
    manifest_frame = pd.DataFrame(manifest_rows).sort_values(order_columns)
    metrics_name = f"{split}_metrics.parquet"
    summary_name = f"{split}_summary.parquet"
    metrics_frame.to_parquet(output_path / metrics_name, index=False)
    manifest_frame.to_parquet(output_path / "prediction_manifest.parquet", index=False)
    aggregates = (
        metrics_frame.groupby(
            [
                "corruption",
                "corruption_axis",
                "severity",
                "severity_label",
                "severity_order",
                "normalized_severity",
            ],
            as_index=False,
        )
        .agg(
            independent_unit_count=("independent_unit_id", "nunique"),
            nested_source_count=("source_unit_id", "nunique"),
            case_count=("source_unit_id", "size"),
            psnr_db_mean=("psnr_db", "mean"),
            psnr_db_median=("psnr_db", "median"),
            ssim_mean=("ssim", "mean"),
            ms_ssim_mean=("ms_ssim", "mean"),
            mae_mean=("mae", "mean"),
            sobel_magnitude_mae_mean=("sobel_magnitude_mae", "mean"),
        )
        .sort_values(["corruption_axis", "severity_order"])
    )
    aggregates.to_parquet(output_path / summary_name, index=False)
    elapsed = time.perf_counter() - started
    finite_columns = [
        "mse",
        "mae",
        "ssim",
        "ms_ssim",
        "sobel_magnitude_mae",
    ]
    all_finite = bool(
        np.all(np.isfinite(metrics_frame.loc[:, finite_columns].to_numpy()))
    )
    if not all_finite:
        raise FloatingPointError(f"{split} evaluation produced a non-finite metric")
    _set_gpu_phase("TEARDOWN")
    result = {
        "status": "COMPLETED",
        "start_time": started_utc,
        "end_time": utc_now(),
        "split": split,
        "dataset": config.experiment.dataset,
        "model_id": config.experiment.model_id,
        "seed": config.experiment.seed,
        "checkpoint_step": step,
        "independent_unit_count": int(metrics_frame["independent_unit_id"].nunique()),
        "nested_source_count": dataset.count,
        "case_count": len(metrics_frame),
        "all_finite": all_finite,
        "elapsed_seconds": elapsed,
        "cases_per_second": len(metrics_frame) / max(elapsed, 1e-9),
        "artifacts": {
            name: sha256_file(output_path / name)
            for name in (
                metrics_name,
                summary_name,
                "prediction_manifest.parquet",
                "evaluation_settings.json",
                "data_integrity.json",
            )
        },
        "summary": json.loads(aggregates.to_json(orient="records")),
    }
    write_json_exclusive(output_path / "evaluation_status.json", result)
    return result


def execute_evaluation(
    *,
    config: Phase1Config,
    checkpoint: str | Path,
    output: str | Path,
    tiling: TilingSpec,
    gaussian_severities_8bit: tuple[float, ...],
    corruption_profile: str = "gaussian",
    stochastic_replicates: int,
    metric_workers: int,
    inference_pipeline_depth: int,
    save_predictions: bool,
    required_device_substring: str | None,
    data_root: str | Path | None,
    manifest: str | Path | None,
) -> dict[str, Any]:
    """Run the development evaluator, which is permanently validation-only."""

    return _execute_evaluation(
        config=config,
        checkpoint=checkpoint,
        output=output,
        tiling=tiling,
        gaussian_severities_8bit=gaussian_severities_8bit,
        corruption_profile=corruption_profile,
        stochastic_replicates=stochastic_replicates,
        metric_workers=metric_workers,
        inference_pipeline_depth=inference_pipeline_depth,
        save_predictions=save_predictions,
        required_device_substring=required_device_substring,
        data_root=data_root,
        manifest=manifest,
        split="validation",
        locked_test_authorized=False,
        frozen_protocol=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tile-batch-size", type=int, default=8)
    parser.add_argument("--tile-overlap", type=int, default=128)
    parser.add_argument(
        "--gaussian-severities-8bit",
        type=_parse_severities,
        default=(0.0,),
    )
    parser.add_argument(
        "--corruption-profile",
        choices=("gaussian", "paper", "fastmri_rician"),
        default="gaussian",
    )
    parser.add_argument("--stochastic-replicates", type=int, default=1)
    parser.add_argument("--metric-workers", type=int, default=2)
    parser.add_argument("--inference-pipeline-depth", type=int, default=3)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--required-device-substring")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    result = execute_evaluation(
        config=load_phase1_config(args.config),
        checkpoint=args.checkpoint,
        output=args.output,
        tiling=TilingSpec(overlap=args.tile_overlap, batch_size=args.tile_batch_size),
        gaussian_severities_8bit=args.gaussian_severities_8bit,
        corruption_profile=args.corruption_profile,
        stochastic_replicates=args.stochastic_replicates,
        metric_workers=args.metric_workers,
        inference_pipeline_depth=args.inference_pipeline_depth,
        save_predictions=args.save_predictions,
        required_device_substring=args.required_device_substring,
        data_root=args.data_root,
        manifest=args.manifest,
    )
    print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
