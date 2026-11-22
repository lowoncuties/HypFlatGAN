"""Euclidean U-Net controls for follow-up R1-C Amendment 10 (post hoc, blocks 10b and 10c).

Three options for the original E/E generator (HyperJAX ``EuclideanUNetReferenceSpec`` U-Net):

* ``residual_output`` (10b): the generator returns clip(input + head, 0, 1) instead of sigmoid(head);
  the 1x1 head kernel and bias start at zero, so the generator is the identity map at initialization.
* ``feature_down_scaling`` (10c): the input is multiplied by ``input_tangent_scale`` and every layer
  normalization output by min(1, m / (sqrt(c) sqrt(C))), with c = ``curvature``, m =
  ``max_radial_argument`` and C the channel count: the constants by which the flat network C0 scales
  its input and its normalized features (HyperJAX ``poincare_tangent_layer_norm_coordinates``).
* ``euclidean_calibration`` (10c): the Euclidean counterpart of paper Equation 9.  Every convolution
  kernel and the head kernel is multiplied by the scale s that makes the mean squared per-pixel norm
  of the layer output equal to that of its input on a real calibration batch, with the layer inputs
  captured once from the uncalibrated network.  With zero biases a Euclidean convolution is linear in
  s, so s = sqrt(mean |x|^2 / mean |W x|^2).

The forward mirrors HyperJAX's Euclidean U-Net path (``euclidean_affine.py`` does the same for the
affine control): convolutions, non-affine layer normalization, ReLU, average pooling, origin-aligned
resize, skip concatenation, 1x1 head.  With every option off it equals HyperJAX's own forward.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from hyperjax.image import unet as _unet

from hypergan_exp.models.euclidean_affine import AffineEuclideanUNetParams

Array = jax.Array


def layer_norm_factor(channels: int, curvature: float, max_radial_argument: float) -> float:
    """min(1, m / (sqrt(c) sqrt(C))), the flat network's factor after a C-channel normalization."""

    return min(1.0, float(max_radial_argument) / (math.sqrt(float(curvature)) * math.sqrt(int(channels))))


def _split(params: Any) -> tuple[Any, tuple[Array, ...] | None, tuple[Array, ...] | None]:
    if isinstance(params, AffineEuclideanUNetParams):
        return params.base, params.gamma, params.beta
    return params, None, None


def apply_control_with_intermediates(
    params: Any,
    image: Array,
    *,
    spec: Any,
    input_scale: float = 1.0,
    down_scaling: bool = False,
    curvature: float = 0.1,
    max_radial_argument: float = 1.0,
) -> tuple[Array, Any]:
    base, gammas, betas = _split(params)
    epsilon, activation = spec.layer_norm_epsilon, spec.activation
    norm_index = [0]

    def normalize(features: Array) -> Array:
        normalized = _unet._euclidean_layer_norm(features, epsilon)
        if down_scaling:
            normalized = normalized * layer_norm_factor(features.shape[-1], curvature, max_radial_argument)
        if gammas is not None:
            normalized = gammas[norm_index[0]] * normalized + betas[norm_index[0]]
        norm_index[0] += 1
        return _unet._activation(normalized, activation)

    def block(block_params: Any, inputs: Array) -> Array:
        features = normalize(_unet.apply_euclidean_conv2d(block_params.first, inputs, padding="SAME"))
        return normalize(_unet.apply_euclidean_conv2d(block_params.second, features, padding="SAME"))

    features = _unet._bhwc_input(image, spec.input_channels)
    if input_scale != 1.0:
        features = input_scale * features
    encoder = []
    for block_params in base.encoder:
        features = block(block_params, features)
        encoder.append(features)
        features = _unet._euclidean_average_pool2d(features, spec.pool_size)
    bottleneck = block(base.bottleneck, features)
    features = bottleneck
    decoder, skips = [], []
    for block_params, skip in zip(base.decoder, reversed(encoder), strict=True):
        features = _unet._euclidean_origin_aligned_resize2d(features, skip.shape[1:3])
        skips.append(skip)
        features = jnp.concatenate((features, skip), axis=-1)
        features = block(block_params, features)
        decoder.append(features)
    output = _unet.apply_euclidean_conv2d(base.output_head, features, padding="SAME")
    capture = _unet.UNetIntermediates(
        encoder=tuple(encoder), bottleneck=bottleneck, decoder=tuple(decoder),
        skip_transfer=tuple(skips), output=output,
    )
    return output, capture


def residual_output(image: Array, raw: Array, channels: int) -> Array:
    """10b: clip(input + head, 0, 1)."""

    return jnp.clip(_unet._bhwc_input(image, channels) + raw, 0.0, 1.0)


def zero_head(params: Any) -> Any:
    """10b: zero 1x1 head kernel and bias (the generator starts as the identity map)."""

    zeroed = lambda tree: jax.tree_util.tree_map(jnp.zeros_like, tree)  # noqa: E731
    if isinstance(params, AffineEuclideanUNetParams):
        return params._replace(base=params.base._replace(output_head=zeroed(params.base.output_head)))
    return params._replace(output_head=zeroed(params.output_head))


def _capture_layer_inputs(base: Any, image: Array, *, spec: Any, input_scale: float, down_scaling: bool,
                          curvature: float, max_radial_argument: float) -> list[tuple[str, Any, Array]]:
    """Inputs of every convolution and of the head, in forward order, from one uncalibrated pass."""

    epsilon, activation = spec.layer_norm_epsilon, spec.activation
    records: list[tuple[str, Any, Array]] = []

    def normalize(features: Array) -> Array:
        normalized = _unet._euclidean_layer_norm(features, epsilon)
        if down_scaling:
            normalized = normalized * layer_norm_factor(features.shape[-1], curvature, max_radial_argument)
        return _unet._activation(normalized, activation)

    def block(label: str, block_params: Any, inputs: Array) -> Array:
        records.append((f"{label}.first", block_params.first, inputs))
        features = normalize(_unet.apply_euclidean_conv2d(block_params.first, inputs, padding="SAME"))
        records.append((f"{label}.second", block_params.second, features))
        return normalize(_unet.apply_euclidean_conv2d(block_params.second, features, padding="SAME"))

    features = _unet._bhwc_input(image, spec.input_channels)
    if input_scale != 1.0:
        features = input_scale * features
    encoder = []
    for index, block_params in enumerate(base.encoder):
        features = block(f"encoder.{index}", block_params, features)
        encoder.append(features)
        features = _unet._euclidean_average_pool2d(features, spec.pool_size)
    features = block("bottleneck", base.bottleneck, features)
    for index, (block_params, skip) in enumerate(zip(base.decoder, reversed(encoder), strict=True)):
        features = _unet._euclidean_origin_aligned_resize2d(features, skip.shape[1:3])
        features = jnp.concatenate((features, skip), axis=-1)
        features = block(f"decoder.{index}", block_params, features)
    records.append(("output_head", base.output_head, features))
    return records


def _mean_squared_norm(array: Array) -> Array:
    return jnp.mean(jnp.sum(jnp.square(array), axis=-1))


def calibrate_euclidean_unet(
    params: Any,
    inputs: Array,
    *,
    spec: Any,
    input_scale: float = 1.0,
    down_scaling: bool = False,
    curvature: float = 0.1,
    max_radial_argument: float = 1.0,
) -> tuple[Any, dict[str, Any]]:
    """Closed-form Euclidean Equation 9: scale each kernel so that mean |out|^2 = mean |in|^2."""

    base, gammas, betas = _split(params)
    records = _capture_layer_inputs(base, inputs, spec=spec, input_scale=input_scale, down_scaling=down_scaling,
                                    curvature=curvature, max_radial_argument=max_radial_argument)
    scales: dict[str, Any] = {}
    layers = []
    for label, conv, layer_inputs in records:
        if bool(jnp.any(conv.bias != 0.0)):
            raise ValueError(f"{label}: Euclidean calibration requires zero biases at initialization")
        target = _mean_squared_norm(layer_inputs)
        output = _mean_squared_norm(_unet.apply_euclidean_conv2d(conv, layer_inputs, padding="SAME"))
        scale = jnp.sqrt(target / output)
        scaled_output = _mean_squared_norm(
            _unet.apply_euclidean_conv2d(conv._replace(kernel=scale * conv.kernel), layer_inputs, padding="SAME")
        )
        scales[label] = scale
        layers.append({
            "label": label,
            "scale": float(scale),
            "target_mean_squared_norm": float(target),
            "unscaled_mean_squared_norm": float(output),
            "residual": float(scaled_output - target),
            "relative_residual": float((scaled_output - target) / target),
            "finite": bool(jnp.isfinite(scale)),
        })

    def rescale(label: str, conv: Any) -> Any:
        return conv._replace(kernel=scales[label].astype(conv.kernel.dtype) * conv.kernel)

    def rescale_block(label: str, block_params: Any) -> Any:
        return block_params._replace(first=rescale(f"{label}.first", block_params.first),
                                     second=rescale(f"{label}.second", block_params.second))

    calibrated = base._replace(
        encoder=tuple(rescale_block(f"encoder.{i}", b) for i, b in enumerate(base.encoder)),
        bottleneck=rescale_block("bottleneck", base.bottleneck),
        decoder=tuple(rescale_block(f"decoder.{i}", b) for i, b in enumerate(base.decoder)),
        output_head=rescale("output_head", base.output_head),
    )
    if gammas is not None:
        calibrated = AffineEuclideanUNetParams(base=calibrated, gamma=gammas, beta=betas)
    report = {
        "policy": "euclidean_closed_form_norm_preserving",
        "residual": "mean |F(x; s W, 0)|^2 - mean |x|^2 per pixel (Euclidean counterpart of paper Equation 9)",
        "input_snapshot_policy": "uncalibrated_layer_inputs_single_pass",
        "layer_count": len(layers),
        "layers": layers,
    }
    return calibrated, report
