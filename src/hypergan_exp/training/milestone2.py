"""CUDA-only supervised Poincare U-Net sanity training for Milestone 2."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np
import optax
from hyperjax.image.unet import (
    PoincareUNetReferenceSpec,
    apply_poincare_unet_reference,
    apply_poincare_unet_reference_with_intermediates,
    init_poincare_unet_reference,
    poincare_unet_reference_parameter_count,
)
from hyperjax.manifolds import PoincareBall

from hypergan_exp.checkpoint import save_pytree
from hypergan_exp.config import (
    Milestone2Config,
    SoftwareConfig,
    config_hash,
    load_milestone2_config,
    resolved_config_yaml,
)
from hypergan_exp.data.checksums import canonical_pixel_sha256, sha256_file
from hypergan_exp.io import write_json_exclusive, write_text_exclusive
from hypergan_exp.reporting import collect_environment, collect_full_git_state
from hypergan_exp.seeding import SeedRegistry, stable_hash_hex
from hypergan_exp.tracking import (
    RunRegistryRecord,
    append_registry_record,
    create_run_directory,
    utc_now,
)


class _SoftwareProvenanceConfig(Protocol):
    software: SoftwareConfig


@dataclass(frozen=True)
class Milestone2RunResult:
    run_id: str
    run_directory: str
    config_hash: str
    data_hash: str
    backend: str
    device_kinds: tuple[str, ...]
    initial_loss: float
    final_loss: float
    loss_ratio: float
    final_gradient_norm: float
    parameter_count: int
    max_normalized_radius: float
    all_finite: bool
    all_features_in_ball: bool
    jit_max_abs_error: float
    vmap_max_abs_error: float


def _project_root() -> Path:
    configured = os.environ.get("HYPERGAN_EXPERIMENT_ROOT")
    if configured:
        return Path(configured).resolve()
    working_directory = Path.cwd().resolve()
    if (working_directory / "pyproject.toml").is_file():
        return working_directory
    return Path(__file__).resolve().parents[3]


def require_cuda_device(config: Milestone2Config) -> tuple[str, tuple[str, ...]]:
    """Fail closed before model construction unless CUDA/device policy matches."""

    backend = jax.default_backend()
    devices = jax.devices("gpu") if backend == "gpu" else []
    kinds = tuple(str(device.device_kind) for device in devices)
    required = config.training.required_device_substring.upper()
    if backend != config.training.required_backend or not devices:
        raise RuntimeError(
            "Milestone 2 training requires CUDA and forbids CPU fallback; "
            f"backend={backend!r}, devices={kinds!r}"
        )
    if not all(required in kind.upper() for kind in kinds):
        raise RuntimeError(
            "Milestone 2 training requires device descriptions containing "
            f"{config.training.required_device_substring!r}; found {kinds!r}"
        )
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must explicitly select the training GPU"
        )
    return backend, kinds


def _sanity_pair(config: Milestone2Config) -> tuple[jax.Array, jax.Array]:
    model = config.model
    shape = (
        config.training.batch_size,
        model.spatial_size,
        model.spatial_size,
        model.input_channels,
    )
    inputs = jnp.linspace(-1.0, 1.0, int(np.prod(shape)), dtype=jnp.float32).reshape(
        shape
    )
    target = 0.25 * inputs[..., :1] - 0.10 * inputs[..., 1:2] + 0.05
    return inputs, target


def _tree_is_finite(tree: Any) -> bool:
    return all(
        bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(tree)
    )


def _tree_global_norm(tree: Any) -> float:
    squared = sum(jnp.sum(jnp.square(leaf)) for leaf in jax.tree_util.tree_leaves(tree))
    return float(jnp.sqrt(squared))


def _verify_hyperjax_provenance(
    actual: dict[str, Any],
    hyperjax_root: Path,
    config: _SoftwareProvenanceConfig,
) -> dict[str, str]:
    """Verify either the original Git tree or a content-addressed remote replica."""

    expected_commit = config.software.hyperjax_commit
    expected_hash = config.software.hyperjax_source_hash
    if actual["source_tree_hash"] != expected_hash:
        raise RuntimeError("HyperJAX source-tree hash differs from the resolved config")
    if actual["is_git_repository"]:
        if actual["commit"] != expected_commit:
            raise RuntimeError("HyperJAX base commit differs from the resolved config")
        return {"mode": "git", "base_commit": expected_commit}

    replica_path = hyperjax_root / ".hyperjax-replica.json"
    if not replica_path.is_file():
        raise RuntimeError(
            "Non-Git HyperJAX source requires .hyperjax-replica.json provenance"
        )
    replica = json.loads(replica_path.read_text(encoding="utf-8"))
    required = {
        "schema_version": "1.0",
        "base_commit": expected_commit,
        "source_tree_hash": expected_hash,
        "hash_scope": ["src", "pyproject.toml", "uv.lock"],
        "materialization": "rsync-no-git",
    }
    if replica != required:
        raise RuntimeError("HyperJAX replica provenance does not match the config")
    return {"mode": "content-addressed-replica", "base_commit": expected_commit}


def execute_milestone2_run(
    config: Milestone2Config,
    *,
    runs_root: str | Path,
    registry_path: str | Path,
    experiment_root: str | Path | None = None,
    hyperjax_root: str | Path | None = None,
) -> Milestone2RunResult:
    """Train and record the bounded sanity model, with no CPU fallback path."""

    backend, device_kinds = require_cuda_device(config)
    project = Path(experiment_root).resolve() if experiment_root else _project_root()
    hyperjax = (
        Path(hyperjax_root).resolve()
        if hyperjax_root
        else (project / "third_party/hyperjax").resolve()
    )
    state_report = collect_full_git_state(project, hyperjax)
    actual_hyperjax = state_report["hyperjax"]
    actual_hyperjax["provenance_verification"] = _verify_hyperjax_provenance(
        actual_hyperjax, hyperjax, config
    )
    if (
        actual_hyperjax["is_git_repository"]
        and actual_hyperjax["dirty"]
        and not config.software.dirty_worktree_allowed
    ):
        raise RuntimeError("dirty HyperJAX worktree is forbidden by resolved config")

    digest = config_hash(config)
    run_id = f"{config.experiment.id}-{digest[:12]}"
    run_dir = create_run_directory(
        runs_root,
        dataset="synthetic",
        protocol=config.protocol.version,
        model="h_reg",
        loss="mse",
        run_id=run_id,
    )
    start_time = utc_now()
    write_json_exclusive(
        run_dir / "run_started.json",
        {"run_id": run_id, "status": "RUNNING", "start_time": start_time},
    )
    write_text_exclusive(run_dir / "resolved_config.yaml", resolved_config_yaml(config))
    write_json_exclusive(run_dir / "git_state.json", state_report)
    write_json_exclusive(
        run_dir / "environment.json", collect_environment(project / "uv.lock")
    )

    seeds = SeedRegistry.for_development_run(config.experiment.seed)
    write_json_exclusive(run_dir / "seed_registry.json", seeds.to_dict())
    inputs, target = _sanity_pair(config)
    input_hash = canonical_pixel_sha256(np.asarray(inputs))
    target_hash = canonical_pixel_sha256(np.asarray(target))
    data_hash = stable_hash_hex(
        "milestone2-synthetic-affine-reconstruction-v1", input_hash, target_hash
    )
    write_json_exclusive(
        run_dir / "data_manifest_hashes.json",
        {
            "generator": "closed-form deterministic fixture v1",
            "input_pixel_sha256": input_hash,
            "target_pixel_sha256": target_hash,
            "logical_data_sha256": data_hash,
        },
    )

    spec = PoincareUNetReferenceSpec.uniform(
        input_channels=config.model.input_channels,
        output_channels=config.model.output_channels,
        features=config.model.features,
        curvature=-float(config.model.curvature),
        kernel_size=config.model.kernel_size,
        activation=config.model.activation,
        max_radial_argument=float(config.model.max_radial_argument),
        input_tangent_scale=float(config.model.input_tangent_scale),
        weight_scale=float(config.model.weight_scale),
        offset_scale=0.0,
    )
    params = init_poincare_unet_reference(
        seeds.key("model_initialization_seed", "milestone2-poincare-unet"),
        spec,
        dtype=jnp.float32,
    )
    optimizer = optax.sgd(config.optimizer.learning_rate)
    optimizer_state = optimizer.init(params)

    def loss_function(tree: Any) -> jax.Array:
        prediction = apply_poincare_unet_reference(tree, inputs, spec=spec)
        return jnp.mean(jnp.square(prediction - target))

    def eager_step(tree: Any, state: Any) -> tuple[Any, Any, jax.Array, Any]:
        loss, gradient = jax.value_and_grad(loss_function)(tree)
        updates, next_state = optimizer.update(gradient, state, tree)
        return optax.apply_updates(tree, updates), next_state, loss, gradient

    step_function = jax.jit(eager_step)
    initial_loss_array = loss_function(params)
    initial_loss_array.block_until_ready()
    initial_loss = float(initial_loss_array)
    logs = []
    training_start = time.perf_counter()
    for step in range(1, config.training.updates + 1):
        params, optimizer_state, pre_update_loss, gradient = step_function(
            params, optimizer_state
        )
        jax.block_until_ready((params, optimizer_state, pre_update_loss, gradient))
        loss_value = float(pre_update_loss)
        gradient_norm = _tree_global_norm(gradient)
        if not np.isfinite(loss_value) or not np.isfinite(gradient_norm):
            raise FloatingPointError("non-finite value during Milestone 2 training")
        logs.append(
            {
                "step": step,
                "pre_update_loss": loss_value,
                "gradient_global_norm": gradient_norm,
                "backend": backend,
                "device_kinds": list(device_kinds),
            }
        )
    elapsed_seconds = time.perf_counter() - training_start
    final_loss_array = loss_function(params)
    final_gradient = jax.grad(loss_function)(params)
    jax.block_until_ready((final_loss_array, final_gradient))
    final_loss = float(final_loss_array)
    final_gradient_norm = _tree_global_norm(final_gradient)

    prediction, capture = apply_poincare_unet_reference_with_intermediates(
        params, inputs, spec=spec
    )
    compiled_prediction = jax.jit(
        lambda tree, values: apply_poincare_unet_reference(tree, values, spec=spec)
    )(params, inputs)
    vmapped_prediction = jax.vmap(
        lambda value: apply_poincare_unet_reference(
            params, value[jnp.newaxis, ...], spec=spec
        )[0]
    )(inputs)
    jax.block_until_ready(
        (prediction, capture, compiled_prediction, vmapped_prediction)
    )
    jit_error = float(jnp.max(jnp.abs(prediction - compiled_prediction)))
    vmap_error = float(jnp.max(jnp.abs(prediction - vmapped_prediction)))

    manifold = PoincareBall(-float(config.model.curvature))
    point_features = (
        capture.encoder
        + (capture.bottleneck,)
        + capture.decoder
        + capture.skip_transfer
    )
    all_features_in_ball = all(
        bool(jnp.all(manifold.belongs(feature))) for feature in point_features
    )
    max_normalized_radius = max(
        float(
            jnp.max(
                jnp.sqrt(jnp.asarray(config.model.curvature, dtype=jnp.float32))
                * jnp.linalg.norm(feature, axis=-1)
            )
        )
        for feature in point_features
    )
    all_finite = bool(
        _tree_is_finite(params)
        and _tree_is_finite(final_gradient)
        and _tree_is_finite(capture)
        and np.isfinite(final_loss)
        and np.isfinite(final_gradient_norm)
    )
    loss_ratio = final_loss / initial_loss
    if not all_finite:
        raise FloatingPointError(
            "Milestone 2 final model or diagnostics are non-finite"
        )
    if not all_features_in_ball or max_normalized_radius >= 1.0:
        raise FloatingPointError("Milestone 2 feature escaped the Poincare ball")
    if not final_loss < 0.25 * initial_loss:
        raise RuntimeError(
            "Milestone 2 supervised sanity gate failed: "
            f"initial={initial_loss}, final={final_loss}"
        )
    if final_gradient_norm <= 0.0:
        raise RuntimeError("Milestone 2 final gradient must be nonzero")
    if jit_error > 2e-5 or vmap_error > 2e-5:
        raise RuntimeError(
            "Milestone 2 transformation parity failed: "
            f"jit={jit_error}, vmap={vmap_error}"
        )

    write_text_exclusive(
        run_dir / "training_log.jsonl",
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in logs),
    )
    diagnostics = {
        "backend": backend,
        "device_kinds": list(device_kinds),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_ratio": loss_ratio,
        "final_gradient_norm": final_gradient_norm,
        "parameter_count": poincare_unet_reference_parameter_count(spec),
        "max_normalized_radius": max_normalized_radius,
        "all_finite": all_finite,
        "all_features_in_ball": all_features_in_ball,
        "jit_max_abs_error": jit_error,
        "vmap_max_abs_error": vmap_error,
        "training_elapsed_seconds": elapsed_seconds,
    }
    write_json_exclusive(run_dir / "diagnostics.json", diagnostics)
    prediction_path = run_dir / "prediction.npz"
    np.savez_compressed(
        prediction_path,
        input=np.asarray(inputs),
        target=np.asarray(target),
        prediction=np.asarray(prediction),
    )
    checkpoint_path = save_pytree(run_dir / "checkpoint/model.npz", params)
    checkpoint_hash = sha256_file(checkpoint_path)
    write_text_exclusive(
        run_dir / "stdout.log",
        f"completed {run_id} with {config.training.updates} CUDA updates\n",
    )
    write_text_exclusive(run_dir / "stderr.log", "no training stderr captured\n")

    result = Milestone2RunResult(
        run_id=run_id,
        run_directory=str(run_dir),
        config_hash=digest,
        data_hash=data_hash,
        backend=backend,
        device_kinds=device_kinds,
        initial_loss=initial_loss,
        final_loss=final_loss,
        loss_ratio=loss_ratio,
        final_gradient_norm=final_gradient_norm,
        parameter_count=poincare_unet_reference_parameter_count(spec),
        max_normalized_radius=max_normalized_radius,
        all_finite=all_finite,
        all_features_in_ball=all_features_in_ball,
        jit_max_abs_error=jit_error,
        vmap_max_abs_error=vmap_error,
    )
    end_time = utc_now()
    write_json_exclusive(
        run_dir / "run_status.json",
        {
            **asdict(result),
            "status": "COMPLETED",
            "start_time": start_time,
            "end_time": end_time,
            "checkpoint_sha256": checkpoint_hash,
            "prediction_sha256": sha256_file(prediction_path),
        },
    )
    append_registry_record(
        registry_path,
        RunRegistryRecord(
            run_id=run_id,
            protocol_version=config.protocol.version,
            mode=config.protocol.mode,
            dataset="synthetic",
            fold=None,
            model_id="h_reg",
            seed=config.experiment.seed,
            status="COMPLETED",
            start_time=start_time,
            end_time=end_time,
            experiment_commit=state_report["experiment"]["commit"],
            hyperjax_commit=config.software.hyperjax_commit,
            config_hash=digest,
            split_hash=data_hash,
            data_hash=data_hash,
            checkpoint_hash=checkpoint_hash,
            failure_reason=None,
            notes=(
                "Milestone 2 CUDA-only supervised Poincare U-Net sanity run; "
                "not efficacy evidence"
            ),
        ),
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--runs-root", type=Path, default=Path("runs"))
    parser.add_argument(
        "--registry", type=Path, default=Path("results/run_registry.parquet")
    )
    args = parser.parse_args()
    result = execute_milestone2_run(
        load_milestone2_config(args.config),
        runs_root=args.runs_root,
        registry_path=args.registry,
    )
    print(json.dumps(asdict(result), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
