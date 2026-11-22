"""Capacity-matched E/E and HyperJAX-backed H/E toy model adapters."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from hyperjax.image.conditional_patchgan import (
    EuclideanConditionalPatchGANSpec,
    apply_euclidean_conditional_patchgan,
    euclidean_conditional_patchgan_parameter_count,
    init_euclidean_conditional_patchgan,
)
from hyperjax.image.unet import (
    EuclideanUNetReferenceSpec,
    PoincareUNetReferenceSpec,
    apply_euclidean_unet_reference,
    apply_euclidean_unet_reference_with_intermediates,
    apply_poincare_unet_reference,
    apply_poincare_unet_reference_with_intermediates,
    euclidean_unet_reference_parameter_count,
    init_euclidean_unet_reference,
    init_poincare_unet_reference,
    poincare_unet_reference_parameter_count,
)
from hyperjax.manifolds import PoincareBall
from jax import Array

from hypergan_exp.config import ExperimentConfig


@dataclass(frozen=True)
class ToyModelBundle:
    generator_params: Any
    discriminator_params: Any
    generator_apply: Callable[[Any, Array], Array]
    discriminator_apply: Callable[[Any, Array, Array], Array]
    generator_capture: Callable[[Any, Array], tuple[Array, Any]]
    generator_parameter_count: int
    discriminator_parameter_count: int
    signed_curvature: float | None


def build_toy_models(
    config: ExperimentConfig, generator_key: Array, discriminator_key: Array
) -> ToyModelBundle:
    dtype = jnp.float32 if config.experiment.precision == "float32" else jnp.float64
    features = tuple(config.model.features)
    generator_params: Any
    raw_apply: Callable[[Any, Array], Array]
    capture: Callable[[Any, Array], tuple[Array, Any]]
    if config.model.generator_geometry == "euclidean":
        euclidean_spec = EuclideanUNetReferenceSpec(
            input_channels=1,
            output_channels=1,
            features=features,
            kernel_size=1,
            activation="tanh",
        )
        generator_params = init_euclidean_unet_reference(
            generator_key, euclidean_spec, dtype=dtype
        )

        def euclidean_raw_apply(params: Any, image: Array) -> Array:
            return apply_euclidean_unet_reference(params, image, spec=euclidean_spec)

        def euclidean_capture(params: Any, image: Array) -> tuple[Array, Any]:
            raw, intermediates = apply_euclidean_unet_reference_with_intermediates(
                params, image, spec=euclidean_spec
            )
            return jax.nn.sigmoid(raw), intermediates

        raw_apply = euclidean_raw_apply
        capture = euclidean_capture
        generator_count = euclidean_unet_reference_parameter_count(euclidean_spec)
        signed_curvature = None
    else:
        signed_curvature = -float(config.model.curvature)
        poincare_spec = PoincareUNetReferenceSpec.uniform(
            input_channels=1,
            output_channels=1,
            features=features,
            curvature=signed_curvature,
            kernel_size=1,
            activation="tanh",
            max_radial_argument=0.5,
            input_tangent_scale=0.05,
            weight_scale=0.15,
            offset_scale=0.0,
        )
        generator_params = init_poincare_unet_reference(
            generator_key, poincare_spec, dtype=dtype
        )

        def poincare_raw_apply(params: Any, image: Array) -> Array:
            return apply_poincare_unet_reference(params, image, spec=poincare_spec)

        def poincare_capture(params: Any, image: Array) -> tuple[Array, Any]:
            raw, intermediates = apply_poincare_unet_reference_with_intermediates(
                params, image, spec=poincare_spec
            )
            return jax.nn.sigmoid(raw), intermediates

        raw_apply = poincare_raw_apply
        capture = poincare_capture
        generator_count = poincare_unet_reference_parameter_count(poincare_spec)

    discriminator_spec = EuclideanConditionalPatchGANSpec(
        condition_channels=1,
        candidate_channels=1,
        features=(4, 8),
        strides=(2, 2),
        kernel_size=3,
        score_kernel_size=3,
    )
    discriminator_params = init_euclidean_conditional_patchgan(
        discriminator_key, discriminator_spec, dtype=dtype
    )

    def generator_apply(params: Any, image: Array) -> Array:
        return jax.nn.sigmoid(raw_apply(params, image))

    def discriminator_apply(params: Any, condition: Array, candidate: Array) -> Array:
        return apply_euclidean_conditional_patchgan(
            params, condition, candidate, spec=discriminator_spec
        )

    return ToyModelBundle(
        generator_params=generator_params,
        discriminator_params=discriminator_params,
        generator_apply=generator_apply,
        discriminator_apply=discriminator_apply,
        generator_capture=capture,
        generator_parameter_count=generator_count,
        discriminator_parameter_count=euclidean_conditional_patchgan_parameter_count(
            discriminator_spec
        ),
        signed_curvature=signed_curvature,
    )


def poincare_capture_diagnostics(
    capture: Any, signed_curvature: float
) -> dict[str, float | bool]:
    manifold = PoincareBall(signed_curvature)
    features = (
        capture.encoder
        + (capture.bottleneck,)
        + capture.decoder
        + capture.skip_transfer
    )
    norms = [jnp.linalg.norm(feature, axis=-1) for feature in features]
    normalized_radii = [jnp.sqrt(-signed_curvature) * value for value in norms]
    return {
        "all_features_finite": all(
            bool(jnp.all(jnp.isfinite(feature))) for feature in features
        ),
        "all_features_in_ball": all(
            bool(jnp.all(manifold.belongs(feature))) for feature in features
        ),
        "max_normalized_radius": max(
            float(jnp.max(value)) for value in normalized_radii
        ),
        "mean_normalized_radius": float(
            jnp.mean(jnp.concatenate([value.reshape(-1) for value in normalized_radii]))
        ),
    }
