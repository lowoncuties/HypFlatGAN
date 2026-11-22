"""CUDA-jittable Phase 1 reconstruction and conditional-GAN updates."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from hyperjax.losses import (
    hinge_discriminator_loss,
    hinge_generator_loss,
    l1_image_loss,
)
from jax import Array

from hypergan_exp.models.phase1 import Phase1ModelBundle
from hypergan_exp.phase1_config import Phase1Config


class Phase1TrainState(NamedTuple):
    generator_params: Any
    discriminator_params: Any
    generator_ema_params: Any
    generator_optimizer_state: Any
    discriminator_optimizer_state: Any
    step: Array


class Phase1StepMetrics(NamedTuple):
    discriminator_loss: Array
    generator_loss: Array
    adversarial_loss: Array
    reconstruction_loss: Array
    r1_penalty: Array
    generator_gradient_norm: Array
    discriminator_gradient_norm: Array
    real_score_mean: Array
    real_score_std: Array
    fake_score_mean: Array
    fake_score_std: Array
    score_margin_mean: Array
    mean_sigma_8bit: Array
    all_finite: Array


def _tree_l2_norm(tree: Any) -> Array:
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.sqrt(sum(jnp.sum(jnp.square(leaf)) for leaf in leaves))


def _tree_add(left: Any, right: Any) -> Any:
    return jax.tree_util.tree_map(jnp.add, left, right)


def _tree_divide(tree: Any, divisor: int) -> Any:
    scale = jnp.asarray(divisor, dtype=jnp.float32)
    return jax.tree_util.tree_map(lambda value: value / scale, tree)


def _spectral_normalize_kernel(
    kernel: Array, target: float, power_iterations: int
) -> Array:
    """Apply deterministic stateless power-iteration spectral normalization."""

    matrix = jnp.reshape(kernel, (-1, kernel.shape[-1]))
    vector = jnp.ones((matrix.shape[1],), dtype=matrix.dtype)
    vector = vector / jnp.sqrt(jnp.asarray(matrix.shape[1], dtype=matrix.dtype))
    for _ in range(power_iterations):
        left = matrix @ vector
        left_norm = jnp.linalg.norm(left)
        left = left / jnp.where(left_norm > 0.0, left_norm, 1.0)
        vector = matrix.T @ left
        vector_norm = jnp.linalg.norm(vector)
        vector = vector / jnp.where(vector_norm > 0.0, vector_norm, 1.0)
    sigma = jnp.abs(jnp.vdot(left, matrix @ vector))
    scale = jnp.where(
        sigma > 0.0,
        sigma / jnp.asarray(target, dtype=matrix.dtype),
        jnp.asarray(1.0, dtype=matrix.dtype),
    )
    return kernel / scale


def _spectral_normalize_discriminator(params: Any, config: Phase1Config) -> Any:
    target = config.model.discriminator.spectral_norm_target
    if target is None:
        return params
    iterations = config.model.discriminator.spectral_norm_power_iterations

    def normalize(layer: Any) -> Any:
        return layer._replace(
            kernel=_spectral_normalize_kernel(layer.kernel, target, iterations)
        )

    return params._replace(
        blocks=tuple(normalize(block) for block in params.blocks),
        score_head=normalize(params.score_head),
    )


def _lazy_r1_penalty(
    models: Phase1ModelBundle,
    discriminator_params: Any,
    condition: Array,
    target: Array,
    step: Array,
    *,
    gamma: float,
    interval: int,
) -> Array:
    """Return lazy R1 with the interval multiplier preserving mean strength."""

    if gamma == 0.0:
        return jnp.asarray(0.0, dtype=target.dtype)

    def calculate(_: None) -> Array:
        input_gradient = jax.grad(
            lambda value: jnp.sum(
                models.discriminator_apply(
                    discriminator_params,
                    condition,
                    value,
                )
            )
        )(target)
        squared_norm = jnp.sum(jnp.square(input_gradient), axis=(1, 2, 3))
        return (
            0.5
            * jnp.asarray(gamma * interval, dtype=target.dtype)
            * jnp.mean(squared_norm)
        )

    return jax.lax.cond(
        jnp.mod(step, interval) == 0,
        calculate,
        lambda _: jnp.asarray(0.0, dtype=target.dtype),
        operand=None,
    )


def _optimizers(
    config: Phase1Config,
) -> tuple[optax.GradientTransformation, optax.GradientTransformation]:
    return (
        optax.adam(
            config.optimizer.learning_rate_generator,
            b1=config.optimizer.beta1,
            b2=config.optimizer.beta2,
        ),
        optax.adam(
            config.optimizer.learning_rate_discriminator,
            b1=config.optimizer.beta1,
            b2=config.optimizer.beta2,
        ),
    )


def initial_phase1_state(
    config: Phase1Config, models: Phase1ModelBundle
) -> Phase1TrainState:
    generator_optimizer, discriminator_optimizer = _optimizers(config)
    discriminator_params = _spectral_normalize_discriminator(
        models.discriminator_params, config
    )
    return Phase1TrainState(
        generator_params=models.generator_params,
        discriminator_params=discriminator_params,
        generator_ema_params=models.generator_params,
        generator_optimizer_state=generator_optimizer.init(models.generator_params),
        discriminator_optimizer_state=discriminator_optimizer.init(
            discriminator_params
        ),
        step=jnp.asarray(0, dtype=jnp.int32),
    )


def _prepare_images(
    source_uint8: Array,
    target_uint8: Array,
    noise_key: Array,
    sigma_max_8bit: float,
) -> tuple[Array, Array, Array]:
    source = source_uint8.astype(jnp.float32) / jnp.asarray(255.0, jnp.float32)
    target = target_uint8.astype(jnp.float32) / jnp.asarray(255.0, jnp.float32)
    if sigma_max_8bit == 0.0:
        return source, target, jnp.asarray(0.0, dtype=jnp.float32)
    sigma_key, sample_key = jax.random.split(noise_key)
    sigma = jax.random.uniform(
        sigma_key,
        (source.shape[0], 1, 1, 1),
        minval=0.0,
        maxval=sigma_max_8bit / 255.0,
        dtype=jnp.float32,
    )
    noise = jax.random.normal(sample_key, source.shape, dtype=jnp.float32)
    condition = jnp.clip(source + sigma * noise, 0.0, 1.0)
    return condition, target, jnp.mean(sigma) * 255.0


def make_reconstruction_step(
    config: Phase1Config,
    models: Phase1ModelBundle,
) -> Callable[
    [Phase1TrainState, Array, Array, Array],
    tuple[Phase1TrainState, Phase1StepMetrics],
]:
    generator_optimizer, _ = _optimizers(config)
    reconstruction_weight = config.loss.lambda_reconstruction
    ema_decay = config.training.ema_decay
    sigma_max = config.data.gaussian_sigma_max_8bit
    microbatch_size = config.training.microbatch_size
    microbatch_count = config.training.batch_size // microbatch_size

    def step(
        state: Phase1TrainState,
        source_uint8: Array,
        target_uint8: Array,
        noise_key: Array,
    ) -> tuple[Phase1TrainState, Phase1StepMetrics]:
        step_noise_key = jax.random.fold_in(noise_key, state.step)
        condition, target, mean_sigma = _prepare_images(
            source_uint8, target_uint8, step_noise_key, sigma_max
        )

        microbatch_shape = (microbatch_count, microbatch_size, *condition.shape[1:])
        condition_microbatches = jnp.reshape(condition, microbatch_shape)
        target_microbatches = jnp.reshape(target, microbatch_shape)

        def accumulate_reconstruction(
            carry: Any, images: tuple[Array, Array]
        ) -> tuple[Any, None]:
            gradient_sum, loss_sum, reconstruction_sum = carry
            microbatch_condition, microbatch_target = images

            def objective(params: Any) -> tuple[Array, Array]:
                generated = models.generator_apply(params, microbatch_condition)
                reconstruction = l1_image_loss(generated, microbatch_target)
                return reconstruction_weight * reconstruction, reconstruction

            (loss, reconstruction), gradient = jax.value_and_grad(
                objective, has_aux=True
            )(state.generator_params)
            return (
                _tree_add(gradient_sum, gradient),
                loss_sum + loss,
                reconstruction_sum + reconstruction,
            ), None

        zero = jnp.asarray(0.0, dtype=jnp.float32)
        (gradient_sum, generator_loss, reconstruction), _ = jax.lax.scan(
            accumulate_reconstruction,
            (
                jax.tree_util.tree_map(jnp.zeros_like, state.generator_params),
                zero,
                zero,
            ),
            (condition_microbatches, target_microbatches),
        )
        gradient = _tree_divide(gradient_sum, microbatch_count)
        generator_loss = generator_loss / microbatch_count
        reconstruction = reconstruction / microbatch_count
        updates, generator_optimizer_state = generator_optimizer.update(
            gradient, state.generator_optimizer_state, state.generator_params
        )
        generator_params = optax.apply_updates(state.generator_params, updates)
        ema_params = optax.incremental_update(
            generator_params, state.generator_ema_params, 1.0 - ema_decay
        )
        generator_norm = _tree_l2_norm(gradient)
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


def make_joint_step(
    config: Phase1Config,
    models: Phase1ModelBundle,
) -> Callable[
    [Phase1TrainState, Array, Array, Array],
    tuple[Phase1TrainState, Phase1StepMetrics],
]:
    generator_optimizer, discriminator_optimizer = _optimizers(config)
    adversarial_weight = config.loss.lambda_adversarial
    reconstruction_weight = config.loss.lambda_reconstruction
    ema_decay = config.training.ema_decay
    sigma_max = config.data.gaussian_sigma_max_8bit
    microbatch_size = config.training.microbatch_size
    microbatch_count = config.training.batch_size // microbatch_size
    r1_gamma = config.model.discriminator.r1_gamma
    r1_interval = config.model.discriminator.r1_interval

    def step(
        state: Phase1TrainState,
        source_uint8: Array,
        target_uint8: Array,
        noise_key: Array,
    ) -> tuple[Phase1TrainState, Phase1StepMetrics]:
        step_noise_key = jax.random.fold_in(noise_key, state.step)
        condition, target, mean_sigma = _prepare_images(
            source_uint8, target_uint8, step_noise_key, sigma_max
        )

        microbatch_shape = (microbatch_count, microbatch_size, *condition.shape[1:])
        condition_microbatches = jnp.reshape(condition, microbatch_shape)
        target_microbatches = jnp.reshape(target, microbatch_shape)

        def accumulate_discriminator(
            carry: Any, images: tuple[Array, Array]
        ) -> tuple[Any, None]:
            (
                gradient_sum,
                loss_sum,
                real_sum,
                real_square_sum,
                fake_sum,
                fake_square_sum,
                r1_sum,
            ) = carry
            microbatch_condition, microbatch_target = images

            def discriminator_objective(
                params: Any,
            ) -> tuple[Array, tuple[Array, Array, Array, Array, Array]]:
                generated = models.generator_apply(
                    state.generator_params, microbatch_condition
                )
                real_scores = models.discriminator_apply(
                    params, microbatch_condition, microbatch_target
                )
                fake_scores = models.discriminator_apply(
                    params,
                    microbatch_condition,
                    jax.lax.stop_gradient(generated),
                )
                r1_penalty = _lazy_r1_penalty(
                    models,
                    params,
                    microbatch_condition,
                    microbatch_target,
                    state.step,
                    gamma=r1_gamma,
                    interval=r1_interval,
                )
                return hinge_discriminator_loss(
                    real_scores, fake_scores
                ) + r1_penalty, (
                    jnp.mean(real_scores),
                    jnp.mean(jnp.square(real_scores)),
                    jnp.mean(fake_scores),
                    jnp.mean(jnp.square(fake_scores)),
                    r1_penalty,
                )

            (loss, score_moments), gradient = jax.value_and_grad(
                discriminator_objective, has_aux=True
            )(state.discriminator_params)
            (
                real_mean,
                real_square_mean,
                fake_mean,
                fake_square_mean,
                r1_value,
            ) = score_moments
            return (
                _tree_add(gradient_sum, gradient),
                loss_sum + loss,
                real_sum + real_mean,
                real_square_sum + real_square_mean,
                fake_sum + fake_mean,
                fake_square_sum + fake_square_mean,
                r1_sum + r1_value,
            ), None

        zero = jnp.asarray(0.0, dtype=jnp.float32)
        (
            (
                discriminator_gradient_sum,
                discriminator_loss,
                real_score_mean,
                real_score_square_mean,
                fake_score_mean,
                fake_score_square_mean,
                r1_penalty,
            ),
            _,
        ) = jax.lax.scan(
            accumulate_discriminator,
            (
                jax.tree_util.tree_map(jnp.zeros_like, state.discriminator_params),
                zero,
                zero,
                zero,
                zero,
                zero,
                zero,
            ),
            (condition_microbatches, target_microbatches),
        )
        discriminator_gradient = _tree_divide(
            discriminator_gradient_sum, microbatch_count
        )
        discriminator_loss = discriminator_loss / microbatch_count
        real_score_mean = real_score_mean / microbatch_count
        real_score_square_mean = real_score_square_mean / microbatch_count
        fake_score_mean = fake_score_mean / microbatch_count
        fake_score_square_mean = fake_score_square_mean / microbatch_count
        r1_penalty = r1_penalty / microbatch_count
        real_score_std = jnp.sqrt(
            jnp.maximum(real_score_square_mean - jnp.square(real_score_mean), 0.0)
        )
        fake_score_std = jnp.sqrt(
            jnp.maximum(fake_score_square_mean - jnp.square(fake_score_mean), 0.0)
        )
        score_margin_mean = real_score_mean - fake_score_mean
        discriminator_updates, discriminator_optimizer_state = (
            discriminator_optimizer.update(
                discriminator_gradient,
                state.discriminator_optimizer_state,
                state.discriminator_params,
            )
        )
        discriminator_params = optax.apply_updates(
            state.discriminator_params, discriminator_updates
        )
        discriminator_params = _spectral_normalize_discriminator(
            discriminator_params, config
        )

        def accumulate_generator(
            carry: Any, images: tuple[Array, Array]
        ) -> tuple[Any, None]:
            gradient_sum, loss_sum, adversarial_sum, reconstruction_sum = carry
            microbatch_condition, microbatch_target = images

            def generator_objective(
                params: Any,
            ) -> tuple[Array, tuple[Array, Array]]:
                generated = models.generator_apply(params, microbatch_condition)
                scores = models.discriminator_apply(
                    discriminator_params, microbatch_condition, generated
                )
                adversarial = hinge_generator_loss(scores)
                reconstruction = l1_image_loss(generated, microbatch_target)
                return (
                    adversarial_weight * adversarial
                    + reconstruction_weight * reconstruction,
                    (adversarial, reconstruction),
                )

            ((loss, auxiliary), gradient) = jax.value_and_grad(
                generator_objective, has_aux=True
            )(state.generator_params)
            adversarial, reconstruction = auxiliary
            return (
                _tree_add(gradient_sum, gradient),
                loss_sum + loss,
                adversarial_sum + adversarial,
                reconstruction_sum + reconstruction,
            ), None

        (
            (
                generator_gradient_sum,
                generator_loss,
                adversarial_loss,
                reconstruction_loss,
            ),
            _,
        ) = jax.lax.scan(
            accumulate_generator,
            (
                jax.tree_util.tree_map(jnp.zeros_like, state.generator_params),
                zero,
                zero,
                zero,
            ),
            (condition_microbatches, target_microbatches),
        )
        generator_gradient = _tree_divide(generator_gradient_sum, microbatch_count)
        generator_loss = generator_loss / microbatch_count
        adversarial_loss = adversarial_loss / microbatch_count
        reconstruction_loss = reconstruction_loss / microbatch_count
        generator_updates, generator_optimizer_state = generator_optimizer.update(
            generator_gradient,
            state.generator_optimizer_state,
            state.generator_params,
        )
        generator_params = optax.apply_updates(
            state.generator_params, generator_updates
        )
        ema_params = optax.incremental_update(
            generator_params, state.generator_ema_params, 1.0 - ema_decay
        )
        generator_norm = _tree_l2_norm(generator_gradient)
        discriminator_norm = _tree_l2_norm(discriminator_gradient)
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
