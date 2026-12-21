"""Updates of the first study: reconstruction warm-up and joint conditional-GAN training.

One update uses a batch of ``batch_size`` crops in microbatches of ``microbatch_size``; the gradients of the
microbatches are summed and divided by their number.

Reconstruction update (warm-up)
    generator loss ``lambda_reconstruction * L1``; Adam step; EMA update.
Joint update
    1. discriminator: hinge loss ``mean(relu(1 - D(x, y)) + relu(1 + D(x, G(x))))`` with the current generator,
       no gradient through the generator; Adam step.
    2. generator against the updated discriminator:
       ``lambda_adversarial * (-mean D(x, G(x))) + lambda_reconstruction * L1``; Adam step; EMA update.

The EMA starts at the initial generator and is updated after every update, the warm-up included:
``ema <- ema + (1 - decay) * (generator - ema)``.  Adam is ``torch.optim.Adam`` with explicit arguments; with
``eps = 1e-8`` and no weight decay it is the update of ``optax.adam``.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass(frozen=True)
class Recipe:
    learning_rate_generator: float = 2e-4
    learning_rate_discriminator: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    adam_eps: float = 1e-8
    batch_size: int = 8
    microbatch_size: int = 2
    crop_size: int = 256
    reconstruction_warmup_updates: int = 5000
    adversarial_updates: int = 95000
    ema_decay: float = 0.999
    lambda_adversarial: float = 1.0
    lambda_reconstruction: float = 100.0
    gaussian_sigma_max_8bit: float = 0.0
    log_interval: int = 200
    state_interval: int = 5000

    @property
    def total_updates(self) -> int:
        return self.reconstruction_warmup_updates + self.adversarial_updates

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def l1_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(prediction - target))


def hinge_discriminator_loss(real_scores: torch.Tensor, fake_scores: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.relu(1.0 - real_scores) + torch.relu(1.0 + fake_scores))


def hinge_generator_loss(fake_scores: torch.Tensor) -> torch.Tensor:
    return torch.mean(-fake_scores)


def make_adam(parameters, learning_rate: float, recipe: Recipe) -> torch.optim.Adam:
    return torch.optim.Adam(
        parameters, lr=learning_rate, betas=(recipe.beta1, recipe.beta2), eps=recipe.adam_eps, weight_decay=0.0,
        amsgrad=False, maximize=False, foreach=False, fused=False,
    )


def _l2_norm(gradients: list[torch.Tensor]) -> torch.Tensor:
    return torch.sqrt(sum(torch.sum(torch.square(gradient)) for gradient in gradients))


class Trainer:
    """Generator, discriminator, EMA generator, the two optimizers and the update counter."""

    def __init__(self, generator: nn.Module, discriminator: nn.Module, recipe: Recipe, device: torch.device | str,
                 compile_mode: str | None = None) -> None:
        if recipe.batch_size % recipe.microbatch_size:
            raise ValueError("the batch size must be a multiple of the microbatch size")
        self.recipe = recipe
        self.device = torch.device(device)
        self.generator = generator.to(self.device)
        self.discriminator = discriminator.to(self.device)
        # The updates call the two networks through these names.  ``compile_mode`` (a mode of ``torch.compile``)
        # replaces them by compiled callables that share the parameters; no run configuration sets it
        # (``validation/compile_experiment.py`` measures what it changes).
        self._generate = self.generator
        self._discriminate = self.discriminator
        if compile_mode is not None:
            self._generate = torch.compile(self.generator, mode=compile_mode)
            self._discriminate = torch.compile(self.discriminator, mode=compile_mode)
        self.ema = copy.deepcopy(self.generator).requires_grad_(False)
        self.dtype = next(self.generator.parameters()).dtype
        # The 256 pixel values on [0, 1], computed as the first study's training step computed them.
        table = np.arange(256, dtype=np.float32) * (np.float32(1.0) / np.float32(255.0))
        self._unit_interval = torch.from_numpy(table).to(self.device)
        self.generator_parameters = [p for p in self.generator.parameters() if p.requires_grad]
        self.discriminator_parameters = [p for p in self.discriminator.parameters() if p.requires_grad]
        self.generator_optimizer = make_adam(self.generator_parameters, recipe.learning_rate_generator, recipe)
        self.discriminator_optimizer = make_adam(self.discriminator_parameters, recipe.learning_rate_discriminator, recipe)
        self.step = 0

    # ----------------------------------------------------------------------------------------------------
    def prepare(self, source_uint8: np.ndarray, target_uint8: np.ndarray, noise_generator: torch.Generator | None = None):
        """uint8 ``(N, H, W, C)`` arrays to ``(N, C, H, W)`` tensors in ``[0, 1]`` on the device.

        A pixel value ``u`` becomes ``float32(u) * float32(1 / 255)``.  This is what the compiled training
        step of the first study computed: its compiler turns the division by the constant 255 into a
        multiplication by the reciprocal, which differs from the correctly rounded quotient in the last bit
        for 126 of the 256 values.  The values come from a table, so they do not depend on the device.  (The
        calibration batch and the test images use the correctly rounded quotient, as in the first study.)
        The result takes the dtype of the models.

        With ``gaussian_sigma_max_8bit > 0`` every image gets Gaussian noise of standard deviation
        ``U(0, sigma_max) / 255`` and is clipped to ``[0, 1]``; the target is unchanged.  The draws come from
        ``noise_generator`` on the CPU, first the standard deviations of the batch, then the noise (float32).
        The training loop passes a generator that depends on the run seed and the update index only
        (``train.run.noise_generator``), so a continued run sees the noise of an uninterrupted one.
        """

        source = torch.from_numpy(np.ascontiguousarray(np.moveaxis(source_uint8, -1, 1))).to(self.device)
        target = torch.from_numpy(np.ascontiguousarray(np.moveaxis(target_uint8, -1, 1))).to(self.device)
        source = self._unit_interval[source.long()]
        target = self._unit_interval[target.long()]
        sigma_max = self.recipe.gaussian_sigma_max_8bit
        if sigma_max == 0.0:
            return source.to(self.dtype), target.to(self.dtype), 0.0
        if noise_generator is None:
            raise ValueError("noise augmentation needs a generator")
        sigma = torch.rand((source.shape[0], 1, 1, 1), generator=noise_generator, dtype=torch.float32) * (sigma_max / 255.0)
        noise = torch.randn(source.shape, generator=noise_generator, dtype=torch.float32)
        condition = torch.clamp(source + (sigma * noise).to(self.device), 0.0, 1.0)
        return condition.to(self.dtype), target.to(self.dtype), float(sigma.mean()) * 255.0

    def parameters_finite(self) -> bool:
        """True if every parameter of generator, discriminator and averaged generator is finite."""

        modules = (self.generator, self.discriminator, self.ema)
        return all(bool(torch.isfinite(parameter).all()) for module in modules for parameter in module.parameters())

    def _microbatches(self, condition: torch.Tensor, target: torch.Tensor):
        size = self.recipe.microbatch_size
        for start in range(0, condition.shape[0], size):
            yield condition[start : start + size], target[start : start + size]

    def _apply(self, optimizer: torch.optim.Optimizer, parameters: list[torch.Tensor], gradient_sums: list[torch.Tensor], count: int) -> list[torch.Tensor]:
        gradients = [gradient / count for gradient in gradient_sums]
        for parameter, gradient in zip(parameters, gradients, strict=True):
            parameter.grad = gradient
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return gradients

    @torch.no_grad()
    def _update_ema(self) -> None:
        weight = 1.0 - self.recipe.ema_decay
        for average, current in zip(self.ema.parameters(), self.generator.parameters(), strict=True):
            average.add_(weight * (current - average))

    # ----------------------------------------------------------------------------------------------------
    def reconstruction_update(self, condition: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
        count = condition.shape[0] // self.recipe.microbatch_size
        sums = [torch.zeros_like(p) for p in self.generator_parameters]
        reconstruction_sum = torch.zeros((), device=self.device, dtype=self.dtype)
        for micro_condition, micro_target in self._microbatches(condition, target):
            reconstruction = l1_loss(self._generate(micro_condition), micro_target)
            gradients = torch.autograd.grad(self.recipe.lambda_reconstruction * reconstruction, self.generator_parameters)
            for total, gradient in zip(sums, gradients, strict=True):
                total.add_(gradient)
            reconstruction_sum += reconstruction.detach()
        gradients = self._apply(self.generator_optimizer, self.generator_parameters, sums, count)
        self._update_ema()
        self.step += 1
        reconstruction = float(reconstruction_sum / count)
        return {
            "phase": "reconstruction",
            "discriminator_loss": 0.0,
            "generator_loss": self.recipe.lambda_reconstruction * reconstruction,
            "adversarial_loss": 0.0,
            "reconstruction_loss": reconstruction,
            "generator_gradient_norm": float(_l2_norm(gradients)),
            "discriminator_gradient_norm": 0.0,
            "real_score_mean": 0.0,
            "real_score_std": 0.0,
            "fake_score_mean": 0.0,
            "fake_score_std": 0.0,
        }

    def joint_update(self, condition: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
        recipe = self.recipe
        count = condition.shape[0] // recipe.microbatch_size
        zero = lambda: torch.zeros((), device=self.device, dtype=self.dtype)  # noqa: E731
        # 1. discriminator, with the generator before its update
        sums = [torch.zeros_like(p) for p in self.discriminator_parameters]
        loss_sum, real_sum, real_square_sum, fake_sum, fake_square_sum = zero(), zero(), zero(), zero(), zero()
        for micro_condition, micro_target in self._microbatches(condition, target):
            with torch.no_grad():
                generated = self._generate(micro_condition)
            real_scores = self._discriminate(micro_condition, micro_target)
            fake_scores = self._discriminate(micro_condition, generated)
            loss = hinge_discriminator_loss(real_scores, fake_scores)
            gradients = torch.autograd.grad(loss, self.discriminator_parameters)
            for total, gradient in zip(sums, gradients, strict=True):
                total.add_(gradient)
            with torch.no_grad():
                loss_sum += loss
                real_sum += real_scores.mean()
                real_square_sum += real_scores.square().mean()
                fake_sum += fake_scores.mean()
                fake_square_sum += fake_scores.square().mean()
        discriminator_gradients = self._apply(self.discriminator_optimizer, self.discriminator_parameters, sums, count)
        # 2. generator, against the updated discriminator
        sums = [torch.zeros_like(p) for p in self.generator_parameters]
        generator_loss_sum, adversarial_sum, reconstruction_sum = zero(), zero(), zero()
        for parameter in self.discriminator_parameters:
            parameter.requires_grad_(False)
        try:
            for micro_condition, micro_target in self._microbatches(condition, target):
                generated = self._generate(micro_condition)
                adversarial = hinge_generator_loss(self._discriminate(micro_condition, generated))
                reconstruction = l1_loss(generated, micro_target)
                loss = recipe.lambda_adversarial * adversarial + recipe.lambda_reconstruction * reconstruction
                gradients = torch.autograd.grad(loss, self.generator_parameters)
                for total, gradient in zip(sums, gradients, strict=True):
                    total.add_(gradient)
                with torch.no_grad():
                    generator_loss_sum += loss
                    adversarial_sum += adversarial
                    reconstruction_sum += reconstruction
        finally:
            for parameter in self.discriminator_parameters:
                parameter.requires_grad_(True)
        generator_gradients = self._apply(self.generator_optimizer, self.generator_parameters, sums, count)
        self._update_ema()
        self.step += 1
        real_mean, fake_mean = float(real_sum / count), float(fake_sum / count)
        return {
            "phase": "joint",
            "discriminator_loss": float(loss_sum / count),
            "generator_loss": float(generator_loss_sum / count),
            "adversarial_loss": float(adversarial_sum / count),
            "reconstruction_loss": float(reconstruction_sum / count),
            "generator_gradient_norm": float(_l2_norm(generator_gradients)),
            "discriminator_gradient_norm": float(_l2_norm(discriminator_gradients)),
            "real_score_mean": real_mean,
            "real_score_std": max(float(real_square_sum / count) - real_mean**2, 0.0) ** 0.5,
            "fake_score_mean": fake_mean,
            "fake_score_std": max(float(fake_square_sum / count) - fake_mean**2, 0.0) ** 0.5,
        }

    def update(self, condition: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
        """The update the schedule prescribes for the current counter."""

        if self.step < self.recipe.reconstruction_warmup_updates:
            return self.reconstruction_update(condition, target)
        return self.joint_update(condition, target)

    # ----------------------------------------------------------------------------------------------------
    def state(self) -> dict[str, object]:
        return {
            "step": self.step,
            "generator": self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "ema": self.ema.state_dict(),
            "generator_optimizer": self.generator_optimizer.state_dict(),
            "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
        }

    def load_state(self, state: dict[str, object]) -> None:
        self.generator.load_state_dict(state["generator"])
        self.discriminator.load_state_dict(state["discriminator"])
        self.ema.load_state_dict(state["ema"])
        self.generator_optimizer.load_state_dict(state["generator_optimizer"])
        self.discriminator_optimizer.load_state_dict(state["discriminator_optimizer"])
        self.step = int(state["step"])
