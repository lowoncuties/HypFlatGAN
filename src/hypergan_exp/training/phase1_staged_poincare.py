"""Stagewise CUDA reverse mode for the full-resolution Poincare U-Net.

The composed XLA transpose of the branched 256-pixel reference U-Net produces
non-finite encoder cotangents even though every stage-local VJP is finite.
This module preserves the exact forward and objective, but dispatches one
separately jitted VJP per geometry stage so the proven-finite stage boundaries
remain materialized on CUDA.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from hyperjax.image import (
    poincare_beta_skip_fusion,
    poincare_geodesic_bilinear_resize2d,
    poincare_origin_tangent_average_pool2d,
)
from hyperjax.image.unet import (
    PoincareUNetReferenceParams,
    PoincareUNetReferenceSpec,
    UNetConvBlockParams,
)
from hyperjax.losses import (
    hinge_discriminator_loss,
    hinge_generator_loss,
    l1_image_loss,
)
from hyperjax.manifolds import PoincareBall
from hyperjax.nn.poincare_conv import poincare_conv2d_hnnpp_tangent_output
from hyperjax.nn.poincare_tangent import poincare_tangent_layer_norm_coordinates
from jax import Array

from hypergan_exp.models.phase1 import Phase1ModelBundle
from hypergan_exp.phase1_config import Phase1Config
from hypergan_exp.training.phase1_step import (
    Phase1StepMetrics,
    Phase1TrainState,
    _lazy_r1_penalty,
    _optimizers,
    _prepare_images,
    _spectral_normalize_discriminator,
    _tree_add,
    _tree_divide,
    _tree_l2_norm,
)


class _BlockTrace(NamedTuple):
    inputs: Array
    first_tangent: Array
    first_activated: Array
    second_tangent: Array


class _ForwardTrace(NamedTuple):
    encoder_blocks: tuple[_BlockTrace, ...]
    encoder_outputs: tuple[Array, ...]
    bottleneck_block: _BlockTrace
    decoder_resize_inputs: tuple[Array, ...]
    decoder_resized: tuple[Array, ...]
    decoder_blocks: tuple[_BlockTrace, ...]
    head_input: Array


def _print_reverse_status(label: str, value: Any) -> None:
    leaves = [
        np.asarray(jax.device_get(leaf)) for leaf in jax.tree_util.tree_leaves(value)
    ]
    finite = all(bool(np.all(np.isfinite(leaf))) for leaf in leaves)
    maxima = [
        float(np.max(np.abs(leaf[np.isfinite(leaf)])))
        for leaf in leaves
        if np.any(np.isfinite(leaf))
    ]
    maximum = max(maxima) if maxima else None
    print(
        f"stagewise_reverse label={label} finite={finite} finite_abs_max={maximum}",
        flush=True,
    )


class _StagedPoincareVJP:
    """Reusable shape-cached CUDA executables for one uniform-curvature U-Net."""

    def __init__(self, spec: PoincareUNetReferenceSpec):
        curvatures = (
            spec.encoder_curvatures
            + (spec.bottleneck_curvature,)
            + spec.decoder_curvatures
        )
        if any(value != spec.bottleneck_curvature for value in curvatures):
            raise ValueError(
                "stagewise Phase 1 reverse mode requires uniform curvature"
            )
        if spec.activation != "relu":
            raise ValueError("stagewise Phase 1 reverse mode requires ReLU")
        self.spec = spec
        self.manifold = PoincareBall(spec.bottleneck_curvature)

        def first_conv_apply(params: Any, inputs: Array) -> Array:
            return poincare_conv2d_hnnpp_tangent_output(
                params,
                inputs,
                manifold=self.manifold,
                padding="SAME",
            )

        def first_conv_vjp(
            params: Any, inputs: Array, output_cotangent: Array
        ) -> tuple[Any, Array]:
            _, pullback = jax.vjp(first_conv_apply, params, inputs)
            return pullback(output_cotangent)

        def activation_apply(tangent: Array) -> Array:
            normalized = poincare_tangent_layer_norm_coordinates(
                tangent,
                manifold=self.manifold,
                axes=-1,
                epsilon=spec.layer_norm_epsilon,
                max_radial_argument=spec.max_radial_argument,
            )
            return jax.nn.relu(normalized)

        def activation_vjp(tangent: Array, output_cotangent: Array) -> Array:
            _, pullback = jax.vjp(activation_apply, tangent)
            return pullback(output_cotangent)[0]

        def second_conv_apply(params: Any, tangent: Array) -> Array:
            return poincare_conv2d_hnnpp_tangent_output(
                params,
                tangent,
                manifold=self.manifold,
                inputs_are_tangent=True,
                padding="SAME",
            )

        def second_conv_vjp(
            params: Any, tangent: Array, output_cotangent: Array
        ) -> tuple[Any, Array]:
            _, pullback = jax.vjp(second_conv_apply, params, tangent)
            return pullback(output_cotangent)

        def output_apply(tangent: Array) -> Array:
            return self.manifold.expmap0(activation_apply(tangent))

        def output_vjp(tangent: Array, output_cotangent: Array) -> Array:
            _, pullback = jax.vjp(output_apply, tangent)
            return pullback(output_cotangent)[0]

        def pool_apply(inputs: Array) -> Array:
            return poincare_origin_tangent_average_pool2d(
                inputs,
                manifold=self.manifold,
                window_size=spec.pool_size,
                stride=spec.pool_size,
                padding="VALID",
            )

        def pool_vjp(inputs: Array, output_cotangent: Array) -> Array:
            _, pullback = jax.vjp(pool_apply, inputs)
            return pullback(output_cotangent)[0]

        def resize_apply(inputs: Array) -> Array:
            return poincare_geodesic_bilinear_resize2d(
                inputs,
                manifold=self.manifold,
                scale=2,
            )

        def resize_vjp(inputs: Array, output_cotangent: Array) -> Array:
            _, pullback = jax.vjp(resize_apply, inputs)
            return pullback(output_cotangent)[0]

        def fusion_apply(decoder: Array, skip: Array) -> Array:
            return poincare_beta_skip_fusion(
                decoder,
                skip,
                manifold=self.manifold,
            )

        def fusion_vjp(
            decoder: Array, skip: Array, output_cotangent: Array
        ) -> tuple[Array, Array]:
            _, pullback = jax.vjp(fusion_apply, decoder, skip)
            return pullback(output_cotangent)

        def head_apply(params: Any, inputs: Array) -> Array:
            return poincare_conv2d_hnnpp_tangent_output(
                params,
                inputs,
                manifold=self.manifold,
                padding="SAME",
            )

        def head_vjp(
            params: Any, inputs: Array, output_cotangent: Array
        ) -> tuple[Any, Array]:
            _, pullback = jax.vjp(head_apply, params, inputs)
            return pullback(output_cotangent)

        self._input_map = jax.jit(
            lambda inputs: self.manifold.expmap0(spec.input_tangent_scale * inputs)
        )
        self._first_conv_apply = jax.jit(first_conv_apply)
        self._first_conv_vjp = jax.jit(first_conv_vjp)
        self._activation_apply = jax.jit(activation_apply)
        self._activation_vjp = jax.jit(activation_vjp)
        self._second_conv_apply = jax.jit(second_conv_apply)
        self._second_conv_vjp = jax.jit(second_conv_vjp)
        self._output_apply = jax.jit(output_apply)
        self._output_vjp = jax.jit(output_vjp)
        self._pool_apply = jax.jit(pool_apply)
        self._pool_vjp = jax.jit(pool_vjp)
        self._resize_apply = jax.jit(resize_apply)
        self._resize_vjp = jax.jit(resize_vjp)
        self._fusion_apply = jax.jit(fusion_apply)
        self._fusion_vjp = jax.jit(fusion_vjp)
        self._head_apply = jax.jit(head_apply)
        self._head_vjp = jax.jit(head_vjp)

    def _block_forward(
        self, params: UNetConvBlockParams, inputs: Array
    ) -> tuple[Array, _BlockTrace]:
        first_tangent = self._first_conv_apply(params.first, inputs)
        first_activated = self._activation_apply(first_tangent)
        second_tangent = self._second_conv_apply(params.second, first_activated)
        output = self._output_apply(second_tangent)
        return output, _BlockTrace(
            inputs=inputs,
            first_tangent=first_tangent,
            first_activated=first_activated,
            second_tangent=second_tangent,
        )

    def _block_reverse(
        self,
        params: UNetConvBlockParams,
        trace: _BlockTrace,
        output_cotangent: Array,
        *,
        diagnostic_label: str | None = None,
    ) -> tuple[UNetConvBlockParams, Array]:
        second_tangent_cotangent = self._output_vjp(
            trace.second_tangent, output_cotangent
        )
        if diagnostic_label is not None:
            _print_reverse_status(
                f"{diagnostic_label}.output", second_tangent_cotangent
            )
        second_gradient, first_activated_cotangent = self._second_conv_vjp(
            params.second,
            trace.first_activated,
            second_tangent_cotangent,
        )
        if diagnostic_label is not None:
            _print_reverse_status(
                f"{diagnostic_label}.second_conv",
                (second_gradient, first_activated_cotangent),
            )
        first_tangent_cotangent = self._activation_vjp(
            trace.first_tangent, first_activated_cotangent
        )
        if diagnostic_label is not None:
            _print_reverse_status(
                f"{diagnostic_label}.first_activation",
                first_tangent_cotangent,
            )
        first_gradient, input_cotangent = self._first_conv_vjp(
            params.first, trace.inputs, first_tangent_cotangent
        )
        if diagnostic_label is not None:
            _print_reverse_status(
                f"{diagnostic_label}.first_conv",
                (first_gradient, input_cotangent),
            )
        return UNetConvBlockParams(first_gradient, second_gradient), input_cotangent

    def forward(
        self, params: PoincareUNetReferenceParams, inputs: Array
    ) -> tuple[Array, _ForwardTrace]:
        features = self._input_map(inputs)
        encoder_blocks = []
        encoder_outputs = []
        for block in params.encoder:
            features, block_trace = self._block_forward(block, features)
            encoder_blocks.append(block_trace)
            encoder_outputs.append(features)
            features = self._pool_apply(features)

        features, bottleneck_block = self._block_forward(params.bottleneck, features)
        decoder_resize_inputs = []
        decoder_resized = []
        decoder_blocks = []
        for block, skip in zip(params.decoder, reversed(encoder_outputs), strict=True):
            decoder_resize_inputs.append(features)
            resized = self._resize_apply(features)
            if resized.shape[:3] != skip.shape[:3]:
                raise ValueError("decoder resize and skip shapes must agree")
            decoder_resized.append(resized)
            features = self._fusion_apply(resized, skip)
            features, block_trace = self._block_forward(block, features)
            decoder_blocks.append(block_trace)

        head_input = features
        raw = self._head_apply(params.output_head, head_input)
        return raw, _ForwardTrace(
            encoder_blocks=tuple(encoder_blocks),
            encoder_outputs=tuple(encoder_outputs),
            bottleneck_block=bottleneck_block,
            decoder_resize_inputs=tuple(decoder_resize_inputs),
            decoder_resized=tuple(decoder_resized),
            decoder_blocks=tuple(decoder_blocks),
            head_input=head_input,
        )

    def reverse(
        self,
        params: PoincareUNetReferenceParams,
        trace: _ForwardTrace,
        output_cotangent: Array,
        *,
        diagnose: bool = False,
    ) -> PoincareUNetReferenceParams:
        head_gradient, downstream = self._head_vjp(
            params.output_head, trace.head_input, output_cotangent
        )
        if diagnose:
            _print_reverse_status("output_head", (head_gradient, downstream))
        decoder_gradients: list[Any] = [None] * len(params.decoder)
        skip_cotangents: list[Array | None] = [None] * len(params.encoder)

        for block_index in range(len(params.decoder) - 1, -1, -1):
            block_gradient, fusion_cotangent = self._block_reverse(
                params.decoder[block_index],
                trace.decoder_blocks[block_index],
                downstream,
                diagnostic_label=(f"decoder.{block_index}" if diagnose else None),
            )
            if diagnose:
                _print_reverse_status(
                    f"decoder.{block_index}.block",
                    (block_gradient, fusion_cotangent),
                )
            decoder_gradients[block_index] = block_gradient
            level = len(params.encoder) - 1 - block_index
            resized_cotangent, skip_cotangent = self._fusion_vjp(
                trace.decoder_resized[block_index],
                trace.encoder_outputs[level],
                fusion_cotangent,
            )
            if diagnose:
                _print_reverse_status(
                    f"decoder.{block_index}.fusion",
                    (resized_cotangent, skip_cotangent),
                )
            skip_cotangents[level] = skip_cotangent
            downstream = self._resize_vjp(
                trace.decoder_resize_inputs[block_index], resized_cotangent
            )
            if diagnose:
                _print_reverse_status(f"decoder.{block_index}.resize", downstream)

        bottleneck_gradient, downstream = self._block_reverse(
            params.bottleneck,
            trace.bottleneck_block,
            downstream,
            diagnostic_label="bottleneck" if diagnose else None,
        )
        if diagnose:
            _print_reverse_status("bottleneck.block", (bottleneck_gradient, downstream))
        encoder_gradients: list[Any] = [None] * len(params.encoder)
        for level in range(len(params.encoder) - 1, -1, -1):
            pooled_cotangent = self._pool_vjp(trace.encoder_outputs[level], downstream)
            skip_cotangent = skip_cotangents[level]
            if skip_cotangent is None:
                raise AssertionError("every encoder skip must receive a cotangent")
            combined = pooled_cotangent + skip_cotangent
            if diagnose:
                _print_reverse_status(
                    f"encoder.{level}.incoming",
                    (pooled_cotangent, skip_cotangent, combined),
                )
            encoder_gradient, downstream = self._block_reverse(
                params.encoder[level],
                trace.encoder_blocks[level],
                combined,
                diagnostic_label=f"encoder.{level}" if diagnose else None,
            )
            if diagnose:
                _print_reverse_status(
                    f"encoder.{level}.block", (encoder_gradient, downstream)
                )
            encoder_gradients[level] = encoder_gradient

        return PoincareUNetReferenceParams(
            encoder=tuple(encoder_gradients),
            bottleneck=bottleneck_gradient,
            decoder=tuple(decoder_gradients),
            output_head=head_gradient,
        )


def _require_poincare_bundle(models: Phase1ModelBundle) -> PoincareUNetReferenceSpec:
    if not isinstance(models.generator_spec, PoincareUNetReferenceSpec):
        raise TypeError("stagewise reverse mode requires a Poincare generator")
    if not isinstance(models.generator_params, PoincareUNetReferenceParams):
        raise TypeError("stagewise reverse mode requires Poincare U-Net parameters")
    return models.generator_spec


def _common_executables(
    config: Phase1Config, models: Phase1ModelBundle
) -> tuple[Any, ...]:
    generator_optimizer, discriminator_optimizer = _optimizers(config)
    ema_decay = config.training.ema_decay
    sigma_max = config.data.gaussian_sigma_max_8bit

    @jax.jit
    def prepare(
        source_uint8: Array,
        target_uint8: Array,
        noise_key: Array,
        step: Array,
    ) -> tuple[Array, Array, Array]:
        return _prepare_images(
            source_uint8,
            target_uint8,
            jax.random.fold_in(noise_key, step),
            sigma_max,
        )

    @jax.jit
    def add(left: Any, right: Any) -> Any:
        return _tree_add(left, right)

    @jax.jit
    def generator_update(
        params: Any, optimizer_state: Any, ema_params: Any, gradient: Any
    ) -> tuple[Any, Any, Any, Array]:
        updates, next_optimizer_state = generator_optimizer.update(
            gradient, optimizer_state, params
        )
        next_params = optax.apply_updates(params, updates)
        next_ema = optax.incremental_update(next_params, ema_params, 1.0 - ema_decay)
        return next_params, next_optimizer_state, next_ema, _tree_l2_norm(gradient)

    @jax.jit
    def discriminator_update(
        params: Any, optimizer_state: Any, gradient: Any
    ) -> tuple[Any, Any, Array]:
        updates, next_optimizer_state = discriminator_optimizer.update(
            gradient, optimizer_state, params
        )
        next_params = optax.apply_updates(params, updates)
        next_params = _spectral_normalize_discriminator(next_params, config)
        return next_params, next_optimizer_state, _tree_l2_norm(gradient)

    return prepare, add, generator_update, discriminator_update


def make_staged_poincare_reconstruction_step(
    config: Phase1Config,
    models: Phase1ModelBundle,
) -> Callable[
    [Phase1TrainState, Array, Array, Array],
    tuple[Phase1TrainState, Phase1StepMetrics],
]:
    spec = _require_poincare_bundle(models)
    staged = _StagedPoincareVJP(spec)
    prepare, add, generator_update, _ = _common_executables(config, models)
    reconstruction_weight = config.loss.lambda_reconstruction
    microbatch_size = config.training.microbatch_size
    microbatch_count = config.training.batch_size // microbatch_size

    def tail(raw: Array, target: Array) -> tuple[Array, Array]:
        generated = jax.nn.sigmoid(raw)
        reconstruction = l1_image_loss(generated, target)
        return reconstruction_weight * reconstruction, reconstruction

    tail_value_and_grad = jax.jit(jax.value_and_grad(tail, has_aux=True))
    stage_diagnostics_pending = True

    def step(
        state: Phase1TrainState,
        source_uint8: Array,
        target_uint8: Array,
        noise_key: Array,
    ) -> tuple[Phase1TrainState, Phase1StepMetrics]:
        nonlocal stage_diagnostics_pending
        condition, target, mean_sigma = prepare(
            source_uint8, target_uint8, noise_key, state.step
        )
        shape = (microbatch_count, microbatch_size, *condition.shape[1:])
        condition = jnp.reshape(condition, shape)
        target = jnp.reshape(target, shape)
        gradient_sum = jax.tree_util.tree_map(jnp.zeros_like, state.generator_params)
        loss_sum = jnp.asarray(0.0, dtype=jnp.float32)
        reconstruction_sum = jnp.asarray(0.0, dtype=jnp.float32)
        for index in range(microbatch_count):
            raw, trace = staged.forward(state.generator_params, condition[index])
            (loss, reconstruction), raw_cotangent = tail_value_and_grad(
                raw, target[index]
            )
            diagnose = stage_diagnostics_pending and index == 0
            gradient = staged.reverse(
                state.generator_params,
                trace,
                raw_cotangent,
                diagnose=diagnose,
            )
            if diagnose:
                stage_diagnostics_pending = False
            gradient_sum = add(gradient_sum, gradient)
            loss_sum = loss_sum + loss
            reconstruction_sum = reconstruction_sum + reconstruction

        gradient = _tree_divide(gradient_sum, microbatch_count)
        generator_loss = loss_sum / microbatch_count
        reconstruction = reconstruction_sum / microbatch_count
        (
            generator_params,
            generator_optimizer_state,
            ema_params,
            generator_norm,
        ) = generator_update(
            state.generator_params,
            state.generator_optimizer_state,
            state.generator_ema_params,
            gradient,
        )
        values = jnp.stack((generator_loss, reconstruction, generator_norm, mean_sigma))
        return (
            Phase1TrainState(
                generator_params,
                state.discriminator_params,
                ema_params,
                generator_optimizer_state,
                state.discriminator_optimizer_state,
                state.step + jnp.asarray(1, dtype=state.step.dtype),
            ),
            Phase1StepMetrics(
                discriminator_loss=jnp.asarray(0.0, dtype=jnp.float32),
                generator_loss=generator_loss,
                adversarial_loss=jnp.asarray(0.0, dtype=jnp.float32),
                reconstruction_loss=reconstruction,
                r1_penalty=jnp.asarray(0.0, dtype=jnp.float32),
                generator_gradient_norm=generator_norm,
                discriminator_gradient_norm=jnp.asarray(0.0, dtype=jnp.float32),
                real_score_mean=jnp.asarray(0.0, dtype=jnp.float32),
                real_score_std=jnp.asarray(0.0, dtype=jnp.float32),
                fake_score_mean=jnp.asarray(0.0, dtype=jnp.float32),
                fake_score_std=jnp.asarray(0.0, dtype=jnp.float32),
                score_margin_mean=jnp.asarray(0.0, dtype=jnp.float32),
                mean_sigma_8bit=mean_sigma,
                all_finite=jnp.all(jnp.isfinite(values)),
            ),
        )

    return step


def make_staged_poincare_joint_step(
    config: Phase1Config,
    models: Phase1ModelBundle,
) -> Callable[
    [Phase1TrainState, Array, Array, Array],
    tuple[Phase1TrainState, Phase1StepMetrics],
]:
    spec = _require_poincare_bundle(models)
    staged = _StagedPoincareVJP(spec)
    prepare, add, generator_update, discriminator_update = _common_executables(
        config, models
    )
    full_generator_apply = jax.jit(models.generator_apply)
    adversarial_weight = config.loss.lambda_adversarial
    reconstruction_weight = config.loss.lambda_reconstruction
    microbatch_size = config.training.microbatch_size
    microbatch_count = config.training.batch_size // microbatch_size
    r1_gamma = config.model.discriminator.r1_gamma
    r1_interval = config.model.discriminator.r1_interval

    def discriminator_objective(
        params: Any,
        condition: Array,
        target: Array,
        generated: Array,
        step: Array,
    ) -> tuple[Array, tuple[Array, Array, Array, Array, Array]]:
        real_scores = models.discriminator_apply(params, condition, target)
        fake_scores = models.discriminator_apply(params, condition, generated)
        r1_penalty = _lazy_r1_penalty(
            models,
            params,
            condition,
            target,
            step,
            gamma=r1_gamma,
            interval=r1_interval,
        )
        return hinge_discriminator_loss(real_scores, fake_scores) + r1_penalty, (
            jnp.mean(real_scores),
            jnp.mean(jnp.square(real_scores)),
            jnp.mean(fake_scores),
            jnp.mean(jnp.square(fake_scores)),
            r1_penalty,
        )

    discriminator_value_and_grad = jax.jit(
        jax.value_and_grad(discriminator_objective, has_aux=True)
    )

    def generator_tail(
        raw: Array,
        discriminator_params: Any,
        condition: Array,
        target: Array,
    ) -> tuple[Array, tuple[Array, Array]]:
        generated = jax.nn.sigmoid(raw)
        scores = models.discriminator_apply(discriminator_params, condition, generated)
        adversarial = hinge_generator_loss(scores)
        reconstruction = l1_image_loss(generated, target)
        return (
            adversarial_weight * adversarial + reconstruction_weight * reconstruction,
            (adversarial, reconstruction),
        )

    generator_tail_value_and_grad = jax.jit(
        jax.value_and_grad(generator_tail, has_aux=True)
    )
    stage_diagnostics_pending = True

    def step(
        state: Phase1TrainState,
        source_uint8: Array,
        target_uint8: Array,
        noise_key: Array,
    ) -> tuple[Phase1TrainState, Phase1StepMetrics]:
        nonlocal stage_diagnostics_pending
        condition, target, mean_sigma = prepare(
            source_uint8, target_uint8, noise_key, state.step
        )
        shape = (microbatch_count, microbatch_size, *condition.shape[1:])
        condition = jnp.reshape(condition, shape)
        target = jnp.reshape(target, shape)

        discriminator_gradient_sum = jax.tree_util.tree_map(
            jnp.zeros_like, state.discriminator_params
        )
        discriminator_loss_sum = jnp.asarray(0.0, dtype=jnp.float32)
        real_score_sum = jnp.asarray(0.0, dtype=jnp.float32)
        real_score_square_sum = jnp.asarray(0.0, dtype=jnp.float32)
        fake_score_sum = jnp.asarray(0.0, dtype=jnp.float32)
        fake_score_square_sum = jnp.asarray(0.0, dtype=jnp.float32)
        r1_penalty_sum = jnp.asarray(0.0, dtype=jnp.float32)
        for index in range(microbatch_count):
            generated = full_generator_apply(state.generator_params, condition[index])
            (loss, score_moments), gradient = discriminator_value_and_grad(
                state.discriminator_params,
                condition[index],
                target[index],
                generated,
                state.step,
            )
            (
                real_mean,
                real_square_mean,
                fake_mean,
                fake_square_mean,
                r1_penalty,
            ) = score_moments
            discriminator_gradient_sum = add(discriminator_gradient_sum, gradient)
            discriminator_loss_sum = discriminator_loss_sum + loss
            real_score_sum = real_score_sum + real_mean
            real_score_square_sum = real_score_square_sum + real_square_mean
            fake_score_sum = fake_score_sum + fake_mean
            fake_score_square_sum = fake_score_square_sum + fake_square_mean
            r1_penalty_sum = r1_penalty_sum + r1_penalty

        discriminator_gradient = _tree_divide(
            discriminator_gradient_sum, microbatch_count
        )
        discriminator_loss = discriminator_loss_sum / microbatch_count
        real_score_mean = real_score_sum / microbatch_count
        real_score_square_mean = real_score_square_sum / microbatch_count
        fake_score_mean = fake_score_sum / microbatch_count
        fake_score_square_mean = fake_score_square_sum / microbatch_count
        r1_penalty = r1_penalty_sum / microbatch_count
        real_score_std = jnp.sqrt(
            jnp.maximum(real_score_square_mean - jnp.square(real_score_mean), 0.0)
        )
        fake_score_std = jnp.sqrt(
            jnp.maximum(fake_score_square_mean - jnp.square(fake_score_mean), 0.0)
        )
        score_margin_mean = real_score_mean - fake_score_mean
        (
            discriminator_params,
            discriminator_optimizer_state,
            discriminator_norm,
        ) = discriminator_update(
            state.discriminator_params,
            state.discriminator_optimizer_state,
            discriminator_gradient,
        )

        generator_gradient_sum = jax.tree_util.tree_map(
            jnp.zeros_like, state.generator_params
        )
        generator_loss_sum = jnp.asarray(0.0, dtype=jnp.float32)
        adversarial_sum = jnp.asarray(0.0, dtype=jnp.float32)
        reconstruction_sum = jnp.asarray(0.0, dtype=jnp.float32)
        for index in range(microbatch_count):
            raw, trace = staged.forward(state.generator_params, condition[index])
            ((loss, auxiliary), raw_cotangent) = generator_tail_value_and_grad(
                raw,
                discriminator_params,
                condition[index],
                target[index],
            )
            adversarial, reconstruction = auxiliary
            diagnose = stage_diagnostics_pending and index == 0
            gradient = staged.reverse(
                state.generator_params,
                trace,
                raw_cotangent,
                diagnose=diagnose,
            )
            if diagnose:
                stage_diagnostics_pending = False
            generator_gradient_sum = add(generator_gradient_sum, gradient)
            generator_loss_sum = generator_loss_sum + loss
            adversarial_sum = adversarial_sum + adversarial
            reconstruction_sum = reconstruction_sum + reconstruction

        generator_gradient = _tree_divide(generator_gradient_sum, microbatch_count)
        generator_loss = generator_loss_sum / microbatch_count
        adversarial_loss = adversarial_sum / microbatch_count
        reconstruction_loss = reconstruction_sum / microbatch_count
        (
            generator_params,
            generator_optimizer_state,
            ema_params,
            generator_norm,
        ) = generator_update(
            state.generator_params,
            state.generator_optimizer_state,
            state.generator_ema_params,
            generator_gradient,
        )
        values = jnp.stack(
            (
                discriminator_loss,
                generator_loss,
                adversarial_loss,
                reconstruction_loss,
                r1_penalty,
                generator_norm,
                discriminator_norm,
                real_score_mean,
                real_score_std,
                fake_score_mean,
                fake_score_std,
                score_margin_mean,
                mean_sigma,
            )
        )
        return (
            Phase1TrainState(
                generator_params,
                discriminator_params,
                ema_params,
                generator_optimizer_state,
                discriminator_optimizer_state,
                state.step + jnp.asarray(1, dtype=state.step.dtype),
            ),
            Phase1StepMetrics(
                discriminator_loss=discriminator_loss,
                generator_loss=generator_loss,
                adversarial_loss=adversarial_loss,
                reconstruction_loss=reconstruction_loss,
                r1_penalty=r1_penalty,
                generator_gradient_norm=generator_norm,
                discriminator_gradient_norm=discriminator_norm,
                real_score_mean=real_score_mean,
                real_score_std=real_score_std,
                fake_score_mean=fake_score_mean,
                fake_score_std=fake_score_std,
                score_margin_mean=score_margin_mean,
                mean_sigma_8bit=mean_sigma,
                all_finite=jnp.all(jnp.isfinite(values)),
            ),
        )

    return step


__all__ = [
    "make_staged_poincare_joint_step",
    "make_staged_poincare_reconstruction_step",
]
