"""Real-data Newton calibration for the uniform-curvature Phase 1 Poincare U-Net."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from hyperjax.image import (
    WeightLens,
    calibrate_norm_preserving_init,
    make_calibration_metadata,
    poincare_beta_skip_fusion,
    poincare_geodesic_bilinear_resize2d,
    poincare_origin_tangent_average_pool2d,
)
from hyperjax.image.unet import (
    PoincareUNetReferenceParams,
    PoincareUNetReferenceSpec,
    UNetConvBlockParams,
)
from hyperjax.manifolds import PoincareBall
from hyperjax.nn.poincare_conv import (
    PoincareHNNPPConv2DParams,
    poincare_conv2d_hnnpp,
    poincare_conv2d_hnnpp_tangent_output,
)
from hyperjax.nn.poincare_tangent import (
    poincare_tangent_layer_norm_coordinates,
)


class _LayerSnapshot(NamedTuple):
    label: str
    params: PoincareHNNPPConv2DParams
    inputs: jax.Array


@dataclass(frozen=True)
class PoincareUNetCalibrationResult:
    params: PoincareUNetReferenceParams
    report: dict[str, Any]


def _block_with_snapshots(
    params: UNetConvBlockParams,
    inputs: jax.Array,
    *,
    label: str,
    manifold: PoincareBall,
    spec: PoincareUNetReferenceSpec,
) -> tuple[jax.Array, tuple[_LayerSnapshot, _LayerSnapshot]]:
    first = params.first
    second = params.second
    if not isinstance(first, PoincareHNNPPConv2DParams) or not isinstance(
        second, PoincareHNNPPConv2DParams
    ):
        raise TypeError("Poincare calibration requires HNN++ convolution blocks")
    first_tangent = poincare_conv2d_hnnpp_tangent_output(
        first, inputs, manifold=manifold, padding="SAME"
    )
    first_tangent = poincare_tangent_layer_norm_coordinates(
        first_tangent,
        manifold=manifold,
        axes=-1,
        epsilon=spec.layer_norm_epsilon,
        max_radial_argument=spec.max_radial_argument,
    )
    first_tangent = jax.nn.relu(first_tangent)
    second_points = manifold.expmap0(first_tangent)
    second_tangent = poincare_conv2d_hnnpp_tangent_output(
        second,
        first_tangent,
        manifold=manifold,
        inputs_are_tangent=True,
        padding="SAME",
    )
    second_tangent = poincare_tangent_layer_norm_coordinates(
        second_tangent,
        manifold=manifold,
        axes=-1,
        epsilon=spec.layer_norm_epsilon,
        max_radial_argument=spec.max_radial_argument,
    )
    output = manifold.expmap0(jax.nn.relu(second_tangent))
    return output, (
        _LayerSnapshot(f"{label}.first", first, inputs),
        _LayerSnapshot(f"{label}.second", second, second_points),
    )


def _capture_layer_inputs(
    params: PoincareUNetReferenceParams,
    inputs: jax.Array,
    spec: PoincareUNetReferenceSpec,
) -> tuple[_LayerSnapshot, ...]:
    """Match the optimized Phase 1 forward and retain pre-scaling inputs once."""

    curvatures = (
        spec.encoder_curvatures
        + (spec.bottleneck_curvature,)
        + spec.decoder_curvatures
    )
    if any(curvature != spec.bottleneck_curvature for curvature in curvatures):
        raise ValueError("Phase 1 calibration currently requires uniform curvature")
    if spec.activation != "relu":
        raise ValueError("Phase 1 calibration currently requires ReLU")
    manifold = PoincareBall(spec.bottleneck_curvature)
    pool_size = (
        (spec.pool_size, spec.pool_size)
        if isinstance(spec.pool_size, int)
        else tuple(spec.pool_size)
    )
    features = manifold.expmap0(spec.input_tangent_scale * inputs)
    snapshots: list[_LayerSnapshot] = []
    encoder_outputs: list[jax.Array] = []
    for level, block in enumerate(params.encoder):
        features, block_snapshots = _block_with_snapshots(
            block,
            features,
            label=f"encoder.{level}",
            manifold=manifold,
            spec=spec,
        )
        snapshots.extend(block_snapshots)
        encoder_outputs.append(features)
        features = poincare_origin_tangent_average_pool2d(
            features,
            manifold=manifold,
            window_size=pool_size,
            stride=pool_size,
            padding="VALID",
        )

    features, block_snapshots = _block_with_snapshots(
        params.bottleneck,
        features,
        label="bottleneck",
        manifold=manifold,
        spec=spec,
    )
    snapshots.extend(block_snapshots)
    for block_index, (block, skip) in enumerate(
        zip(params.decoder, reversed(encoder_outputs), strict=True)
    ):
        features = poincare_geodesic_bilinear_resize2d(
            features, manifold=manifold, output_size=skip.shape[1:3]
        )
        features = poincare_beta_skip_fusion(features, skip, manifold=manifold)
        features, block_snapshots = _block_with_snapshots(
            block,
            features,
            label=f"decoder.{block_index}",
            manifold=manifold,
            spec=spec,
        )
        snapshots.extend(block_snapshots)
    snapshots.append(_LayerSnapshot("output_head", params.output_head, features))
    return tuple(snapshots)


def _report_value(value: Any) -> Any:
    host = np.asarray(jax.device_get(value))

    def json_value(item: Any) -> Any:
        if isinstance(item, list):
            return [json_value(element) for element in item]
        if isinstance(item, float) and not np.isfinite(item):
            return None
        return item

    if host.ndim == 0:
        return json_value(host.item())
    return json_value(host.tolist())


def _replace_layers(
    params: PoincareUNetReferenceParams,
    calibrated: dict[str, PoincareHNNPPConv2DParams],
) -> PoincareUNetReferenceParams:
    def block(label: str, current: UNetConvBlockParams) -> UNetConvBlockParams:
        return UNetConvBlockParams(
            calibrated[f"{label}.first"], calibrated[f"{label}.second"]
        )

    return PoincareUNetReferenceParams(
        encoder=tuple(
            block(f"encoder.{index}", current)
            for index, current in enumerate(params.encoder)
        ),
        bottleneck=block("bottleneck", params.bottleneck),
        decoder=tuple(
            block(f"decoder.{index}", current)
            for index, current in enumerate(params.decoder)
        ),
        output_head=calibrated["output_head"],
    )


def calibrate_poincare_unet_on_real_batch(
    params: PoincareUNetReferenceParams,
    inputs: jax.Array,
    *,
    spec: PoincareUNetReferenceSpec,
    batch_identifier: str,
    calibration_seed: int,
    max_steps: int,
) -> PoincareUNetCalibrationResult:
    """Apply paper Equation 9 to every HNN++ convolution snapshot."""

    started = time.perf_counter()
    snapshots = _capture_layer_inputs(params, inputs, spec)
    jax.block_until_ready(tuple(snapshot.inputs for snapshot in snapshots))
    capture_seconds = time.perf_counter() - started
    manifold = PoincareBall(spec.bottleneck_curvature)
    calibrated: dict[str, PoincareHNNPPConv2DParams] = {}
    layer_reports: list[dict[str, Any]] = []
    for snapshot in snapshots:
        lens = WeightLens(
            label=f"{snapshot.label}.kernel",
            get=lambda convolution: convolution.kernel,
            replace=lambda convolution, kernel: PoincareHNNPPConv2DParams(
                kernel, convolution.offset
            ),
        )

        def solve(
            convolution: PoincareHNNPPConv2DParams, layer_inputs: jax.Array
        ) -> tuple[PoincareHNNPPConv2DParams, Any]:
            return calibrate_norm_preserving_init(
                lambda candidate, points: poincare_conv2d_hnnpp(
                    candidate, points, manifold=manifold, padding="SAME"
                ),
                convolution,
                layer_inputs,
                manifold=manifold,
                weight_lens=lens,
                max_steps=max_steps,
            )

        layer_started = time.perf_counter()
        calibrated_layer, numerical_report = jax.jit(solve)(
            snapshot.params, snapshot.inputs
        )
        jax.block_until_ready((calibrated_layer, numerical_report))
        metadata = make_calibration_metadata(
            snapshot.inputs,
            manifold=manifold,
            weight_lens=lens,
            batch_identifier=batch_identifier,
            prng_seed=calibration_seed,
        )
        calibrated[snapshot.label] = calibrated_layer
        print(
            f"calibrated {snapshot.label}: "
            f"scale={float(numerical_report.final_scale):.7g} "
            f"residual={float(numerical_report.final_residual):.7g} "
            f"converged={bool(numerical_report.converged)}",
            flush=True,
        )
        layer_reports.append(
            {
                "label": snapshot.label,
                "elapsed_seconds": time.perf_counter() - layer_started,
                "metadata": asdict(metadata),
                "numerical": {
                    key: _report_value(value)
                    for key, value in numerical_report._asdict().items()
                },
            }
        )
    result_params = _replace_layers(params, calibrated)
    return PoincareUNetCalibrationResult(
        params=result_params,
        report={
            "policy": "newton_scaled_kaiming",
            "input_snapshot_policy": "official_pre_scaling_layer_inputs",
            "layer_count": len(layer_reports),
            "capture_seconds": capture_seconds,
            "elapsed_seconds": time.perf_counter() - started,
            "layers": layer_reports,
        },
    )
