"""Capacity-matched HyperJAX generators with one shared Euclidean critic."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from hyperjax.image.conditional_patchgan import (
    EuclideanConditionalPatchGANSpec,
    PoincareConditionalPatchGANSpec,
    apply_euclidean_conditional_patchgan,
    apply_euclidean_conditional_patchgan_with_intermediates,
    apply_poincare_conditional_patchgan,
    apply_poincare_conditional_patchgan_with_intermediates,
    euclidean_conditional_patchgan_parameter_count,
    init_euclidean_conditional_patchgan,
    init_poincare_conditional_patchgan,
    poincare_conditional_patchgan_parameter_count,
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
from jax import Array

from hypergan_exp.models.reduced_form import ReducedPoincareUNet, free_bias_parameters
from hypergan_exp.models.euclidean_affine import (
    affine_parameter_count,
    apply_affine,
    apply_affine_with_intermediates,
    init_affine_params,
)
from hypergan_exp.models.euclidean_controls import (
    apply_control_with_intermediates,
    residual_output,
    zero_head,
)
from hypergan_exp.phase1_config import Phase1Config


@dataclass(frozen=True)
class Phase1ModelBundle:
    generator_params: Any
    discriminator_params: Any
    generator_apply: Callable[[Any, Array], Array]
    discriminator_apply: Callable[[Any, Array, Array], Array]
    generator_capture: Callable[[Any, Array], tuple[Array, Any]]
    discriminator_capture: Callable[[Any, Array, Array], tuple[Array, Any]]
    generator_parameter_count: int
    discriminator_parameter_count: int
    signed_curvature: float | None
    discriminator_signed_curvatures: tuple[float, ...] | None
    discriminator_head: str
    generator_spec: Any
    discriminator_spec: Any
    # Follow-up R1-C (post hoc); defaults describe the original HyperJAX generator.
    generator_implementation: str = "hyperjax"
    generator_effective_curvature: float | None = None
    # R1-C Amendment 2 (A1): applied once to the calibrated initial parameters.
    generator_initial_transform: Callable[[Any], Any] | None = None


def _kaiming_normal_euclidean_params(params: Any, key: Array) -> Any:
    """Replace Euclidean U-Net kernels with deterministic ReLU Kaiming normal."""

    leaves, structure = jax.tree_util.tree_flatten(params)
    initialized = []
    kernel_index = 0
    for leaf in leaves:
        if leaf.ndim == 4:
            fan_in = leaf.shape[0] * leaf.shape[1] * leaf.shape[2]
            kernel_key = jax.random.fold_in(key, kernel_index)
            scale = jnp.sqrt(jnp.asarray(2.0 / fan_in, dtype=leaf.dtype))
            initialized.append(
                scale * jax.random.normal(kernel_key, leaf.shape, dtype=leaf.dtype)
            )
            kernel_index += 1
        elif leaf.ndim == 1:
            initialized.append(jnp.zeros_like(leaf))
        else:
            raise ValueError(
                "unexpected Euclidean U-Net parameter rank during Kaiming init: "
                f"{leaf.shape}"
            )
    return jax.tree_util.tree_unflatten(structure, initialized)


def build_phase1_models(
    config: Phase1Config, generator_key: Array, discriminator_key: Array
) -> Phase1ModelBundle:
    channels = config.data.channels
    generator = config.model.generator
    generator_params: Any
    generator_spec: Any
    raw_apply: Callable[[Any, Array], Array]
    capture: Callable[[Any, Array], tuple[Array, Any]]
    if generator.geometry == "euclidean":
        euclidean_generator_spec = EuclideanUNetReferenceSpec(
            input_channels=channels,
            output_channels=channels,
            features=tuple(generator.features),
            kernel_size=generator.kernel_size,
            activation=generator.activation,
        )
        generator_params = init_euclidean_unet_reference(
            generator_key, euclidean_generator_spec, dtype=jnp.float32
        )
        generator_params = _kaiming_normal_euclidean_params(
            generator_params, generator_key
        )

        def euclidean_raw_apply(params: Any, image: Array) -> Array:
            return apply_euclidean_unet_reference(
                params, image, spec=euclidean_generator_spec
            )

        def euclidean_capture(params: Any, image: Array) -> tuple[Array, Any]:
            raw, intermediates = apply_euclidean_unet_reference_with_intermediates(
                params, image, spec=euclidean_generator_spec
            )
            return jax.nn.sigmoid(raw), intermediates

        generator_count = euclidean_unet_reference_parameter_count(
            euclidean_generator_spec
        )
        if generator.layer_norm_affine:
            # R1-C Amendment 9 (9c): gamma = 1, beta = 0 after every layer normalization.
            generator_params = init_affine_params(generator_params, euclidean_generator_spec)

            def euclidean_raw_apply(params: Any, image: Array) -> Array:  # noqa: F811
                return apply_affine(params, image, spec=euclidean_generator_spec)

            def euclidean_capture(params: Any, image: Array) -> tuple[Array, Any]:  # noqa: F811
                raw, intermediates = apply_affine_with_intermediates(
                    params, image, spec=euclidean_generator_spec
                )
                return jax.nn.sigmoid(raw), intermediates

            generator_count = affine_parameter_count(euclidean_generator_spec)
        if generator.feature_down_scaling:
            # R1-C Amendment 10 (10c): the flat network's input and normalized-feature scaling.
            control = dict(
                input_scale=float(generator.input_tangent_scale),
                down_scaling=True,
                curvature=float(generator.curvature),
                max_radial_argument=float(generator.max_radial_argument),
            )

            def euclidean_raw_apply(params: Any, image: Array) -> Array:  # noqa: F811
                return apply_control_with_intermediates(
                    params, image, spec=euclidean_generator_spec, **control
                )[0]

            def euclidean_capture(params: Any, image: Array) -> tuple[Array, Any]:  # noqa: F811
                raw, intermediates = apply_control_with_intermediates(
                    params, image, spec=euclidean_generator_spec, **control
                )
                return jax.nn.sigmoid(raw), intermediates

        if generator.residual_output:
            # R1-C Amendment 10 (10b): clip(input + head, 0, 1), head initialized to zero.
            generator_params = zero_head(generator_params)
            plain_capture = euclidean_capture

            def euclidean_capture(params: Any, image: Array) -> tuple[Array, Any]:  # noqa: F811
                _, intermediates = plain_capture(params, image)
                return residual_output(image, intermediates.output, channels), intermediates

        signed_curvature = None
        generator_spec = euclidean_generator_spec
        raw_apply = euclidean_raw_apply
        capture = euclidean_capture
    else:
        signed_curvature = -float(generator.curvature)
        poincare_generator_spec = PoincareUNetReferenceSpec.uniform(
            input_channels=channels,
            output_channels=channels,
            features=tuple(generator.features),
            curvature=signed_curvature,
            kernel_size=generator.kernel_size,
            activation=generator.activation,
            max_radial_argument=generator.max_radial_argument,
            input_tangent_scale=generator.input_tangent_scale,
            weight_scale=generator.weight_scale,
            offset_scale=generator.offset_scale,
        )
        generator_params = init_poincare_unet_reference(
            generator_key, poincare_generator_spec, dtype=jnp.float32
        )

        def poincare_raw_apply(params: Any, image: Array) -> Array:
            return apply_poincare_unet_reference(
                params, image, spec=poincare_generator_spec
            )

        def poincare_capture(params: Any, image: Array) -> tuple[Array, Any]:
            raw, intermediates = apply_poincare_unet_reference_with_intermediates(
                params, image, spec=poincare_generator_spec
            )
            return jax.nn.sigmoid(raw), intermediates

        generator_count = poincare_unet_reference_parameter_count(
            poincare_generator_spec
        )
        generator_spec = poincare_generator_spec
        raw_apply = poincare_raw_apply
        capture = poincare_capture
        if generator.implementation == "reduced":
            # Follow-up R1-C: identical parameters, initialization and calibration (the
            # HyperJAX spec above, R = 1); the forward is the reduced form at radius R.
            reduced = ReducedPoincareUNet(
                curvature=generator.curvature,
                max_radial_argument=generator.max_radial_argument,
                input_tangent_scale=generator.input_tangent_scale,
                layer_norm_epsilon=poincare_generator_spec.layer_norm_epsilon,
                radial_scale=generator.radial_scale_R,
                flat_ablation=generator.flat_ablation,
            )

            def reduced_capture(params: Any, image: Array) -> tuple[Array, Any]:
                raw, intermediates = reduced.apply_with_intermediates(params, image)
                return jax.nn.sigmoid(raw), intermediates

            raw_apply = reduced.apply
            capture = reduced_capture

    discriminator = config.model.discriminator
    discriminator_params: Any
    discriminator_spec: Any
    discriminator_apply: Callable[[Any, Array, Array], Array]
    discriminator_capture: Callable[[Any, Array, Array], tuple[Array, Any]]
    if discriminator.geometry == "euclidean":
        euclidean_discriminator_spec = EuclideanConditionalPatchGANSpec(
            condition_channels=channels,
            candidate_channels=channels,
            features=tuple(discriminator.features),
            strides=tuple(discriminator.strides),
            kernel_size=discriminator.kernel_size,
            score_kernel_size=discriminator.score_kernel_size,
        )
        discriminator_params = init_euclidean_conditional_patchgan(
            discriminator_key, euclidean_discriminator_spec, dtype=jnp.float32
        )

        def euclidean_discriminator_apply(
            params: Any, condition: Array, candidate: Array
        ) -> Array:
            return apply_euclidean_conditional_patchgan(
                params, condition, candidate, spec=euclidean_discriminator_spec
            )

        def euclidean_discriminator_capture(
            params: Any, condition: Array, candidate: Array
        ) -> tuple[Array, Any]:
            return apply_euclidean_conditional_patchgan_with_intermediates(
                params, condition, candidate, spec=euclidean_discriminator_spec
            )

        discriminator_count = euclidean_conditional_patchgan_parameter_count(
            euclidean_discriminator_spec
        )
        discriminator_curvatures = None
        discriminator_spec = euclidean_discriminator_spec
        discriminator_apply = euclidean_discriminator_apply
        discriminator_capture = euclidean_discriminator_capture
    else:
        discriminator_curvatures = tuple(
            -float(discriminator.curvature) for _ in discriminator.features
        )
        poincare_discriminator_spec = PoincareConditionalPatchGANSpec(
            condition_channels=channels,
            candidate_channels=channels,
            features=tuple(discriminator.features),
            strides=tuple(discriminator.strides),
            curvatures=discriminator_curvatures,
            kernel_size=discriminator.kernel_size,
            score_kernel_size=discriminator.score_kernel_size,
            max_radial_argument=discriminator.max_radial_argument,
            input_tangent_scale=discriminator.input_tangent_scale,
            weight_scale=discriminator.weight_scale,
            offset_scale=discriminator.offset_scale,
            transfer_policy=discriminator.transfer_policy,
            head=discriminator.head,
        )
        discriminator_params = init_poincare_conditional_patchgan(
            discriminator_key, poincare_discriminator_spec, dtype=jnp.float32
        )

        def poincare_discriminator_apply(
            params: Any, condition: Array, candidate: Array
        ) -> Array:
            return apply_poincare_conditional_patchgan(
                params, condition, candidate, spec=poincare_discriminator_spec
            )

        def poincare_discriminator_capture(
            params: Any, condition: Array, candidate: Array
        ) -> tuple[Array, Any]:
            return apply_poincare_conditional_patchgan_with_intermediates(
                params, condition, candidate, spec=poincare_discriminator_spec
            )

        discriminator_count = poincare_conditional_patchgan_parameter_count(
            poincare_discriminator_spec
        )
        discriminator_spec = poincare_discriminator_spec
        discriminator_apply = poincare_discriminator_apply
        discriminator_capture = poincare_discriminator_capture

    residual = generator.geometry == "euclidean" and generator.residual_output

    def generator_apply(params: Any, image: Array) -> Array:
        if residual:  # R1-C Amendment 10 (10b)
            return residual_output(image, raw_apply(params, image), channels)
        return jax.nn.sigmoid(raw_apply(params, image))

    return Phase1ModelBundle(
        generator_params=generator_params,
        discriminator_params=discriminator_params,
        generator_apply=generator_apply,
        discriminator_apply=discriminator_apply,
        generator_capture=capture,
        discriminator_capture=discriminator_capture,
        generator_parameter_count=generator_count,
        discriminator_parameter_count=discriminator_count,
        signed_curvature=signed_curvature,
        discriminator_signed_curvatures=discriminator_curvatures,
        discriminator_head=discriminator.head,
        generator_spec=generator_spec,
        discriminator_spec=discriminator_spec,
        generator_implementation=(
            generator.implementation if generator.geometry == "poincare" else "hyperjax"
        ),
        generator_effective_curvature=(
            float(generator.curvature) * float(generator.radial_scale_R) ** 2
            if generator.geometry == "poincare"
            else None
        ),
        generator_initial_transform=(
            free_bias_parameters if generator.flat_ablation in ("free_bias", "free_bias_standard_scaling") else None
        ),
    )
