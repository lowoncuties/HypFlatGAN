"""Euclidean U-Net control with affine layer normalization (follow-up R1-C Amendment 9, block 9c).

The original E/E generator is HyperJAX's ``EuclideanUNetReferenceSpec`` U-Net, whose layer
normalization is non-affine.  This module evaluates the same network with a standard affine
normalization: after every layer normalization, a learnable per-channel scale gamma and shift
beta (gamma * LN(x) + beta), followed by the same activation.  Everything else (convolutions,
average pooling, origin-aligned resize, skip concatenation, 1x1 head, initialization of the
original parameters) is HyperJAX's own code path.  With the identity initialization
(gamma = 1, beta = 0) the forward output equals the non-affine E/E output.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from hyperjax.image import unet as _unet

Array = jax.Array


class AffineEuclideanUNetParams(NamedTuple):
    base: Any  # EuclideanUNetReferenceParams
    gamma: tuple[Array, ...]  # one per layer normalization, shallow encoder to last decoder
    beta: tuple[Array, ...]


def _norm_channels(spec: Any) -> tuple[int, ...]:
    """Channel count of every layer normalization, in forward order (two per block)."""

    features = tuple(spec.features)
    channels: list[int] = []
    for width in features[:-1]:
        channels += [width, width]
    channels += [features[-1], features[-1]]
    for level in range(len(features) - 2, -1, -1):
        channels += [features[level], features[level]]
    return tuple(channels)


def init_affine_params(base: Any, spec: Any) -> AffineEuclideanUNetParams:
    channels = _norm_channels(spec)
    return AffineEuclideanUNetParams(
        base=base,
        gamma=tuple(jnp.ones((c,), dtype=jnp.float32) for c in channels),
        beta=tuple(jnp.zeros((c,), dtype=jnp.float32) for c in channels),
    )


def affine_parameter_count(spec: Any) -> int:
    return 2 * sum(_norm_channels(spec)) + _unet.euclidean_unet_reference_parameter_count(spec)


def _block(block: Any, inputs: Array, gammas, betas, *, activation: str, epsilon: float) -> Array:
    features = _unet.apply_euclidean_conv2d(block.first, inputs, padding="SAME")
    features = _unet._activation(gammas[0] * _unet._euclidean_layer_norm(features, epsilon) + betas[0], activation)
    features = _unet.apply_euclidean_conv2d(block.second, features, padding="SAME")
    return _unet._activation(gammas[1] * _unet._euclidean_layer_norm(features, epsilon) + betas[1], activation)


def apply_affine_with_intermediates(params: AffineEuclideanUNetParams, image: Array, *, spec: Any):
    base = params.base
    features = _unet._bhwc_input(image, spec.input_channels)
    epsilon, activation = spec.layer_norm_epsilon, spec.activation
    norm = 0
    encoder = []
    for block in base.encoder:
        features = _block(block, features, params.gamma[norm:norm + 2], params.beta[norm:norm + 2],
                          activation=activation, epsilon=epsilon)
        norm += 2
        encoder.append(features)
        features = _unet._euclidean_average_pool2d(features, spec.pool_size)
    bottleneck = _block(base.bottleneck, features, params.gamma[norm:norm + 2], params.beta[norm:norm + 2],
                        activation=activation, epsilon=epsilon)
    norm += 2
    features = bottleneck
    decoder, skips = [], []
    for block, skip in zip(base.decoder, reversed(encoder), strict=True):
        features = _unet._euclidean_origin_aligned_resize2d(features, skip.shape[1:3])
        skips.append(skip)
        features = jnp.concatenate((features, skip), axis=-1)
        features = _block(block, features, params.gamma[norm:norm + 2], params.beta[norm:norm + 2],
                          activation=activation, epsilon=epsilon)
        norm += 2
        decoder.append(features)
    output = _unet.apply_euclidean_conv2d(base.output_head, features, padding="SAME")
    capture = _unet.UNetIntermediates(
        encoder=tuple(encoder), bottleneck=bottleneck, decoder=tuple(decoder),
        skip_transfer=tuple(skips), output=output,
    )
    return output, capture


def apply_affine(params: AffineEuclideanUNetParams, image: Array, *, spec: Any) -> Array:
    return apply_affine_with_intermediates(params, image, spec=spec)[0]
