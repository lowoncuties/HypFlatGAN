"""Gaussian input noise of the augmentation arms (pilot arms 3 and 4), validated twice.

V1, first principles in float64: the noisy input is ``clip(x + (u sigma_max / 255) z, 0, 1)`` for the draws
``u`` (one per image) and ``z`` (one per pixel) of the generator, and the target is untouched.

V2, independent: the distribution of what the trainer returns, measured with NumPy and SciPy without access to
the draws: standard deviations uniform on ``[0, sigma_max]``, white Gaussian noise of zero mean, clipping at
the ends of the range.
"""


import numpy as np
import torch
import torch.nn as nn
from scipy import stats

from models import PILOT_ARMS
from train.config import load_config
from train.run import noise_generator
from train.seeding import SeedRegistry
from train.step import Recipe, Trainer
from validation import numpy_reference as ref

SIGMA_MAX = 25.0


def _trainer(sigma_max: float = SIGMA_MAX) -> Trainer:
    return Trainer(nn.Conv2d(1, 1, 1), nn.Conv2d(2, 1, 1), Recipe(gaussian_sigma_max_8bit=sigma_max), "cpu")


def _images(count: int, size: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(count, size, size, 1), dtype=np.uint8)


def test_noisy_input_equals_the_formula_in_float64():
    trainer = _trainer()
    source, target = _images(8, 32, 1), _images(8, 32, 2)
    condition, clean, mean_sigma = trainer.prepare(source, target, torch.Generator().manual_seed(77))
    # the same draws, taken from an identical generator in the documented order
    generator = torch.Generator().manual_seed(77)
    uniform = torch.rand((8, 1, 1, 1), generator=generator, dtype=torch.float32).numpy().astype(np.float64)
    normal = torch.randn((8, 1, 32, 32), generator=generator, dtype=torch.float32).numpy().astype(np.float64)
    table = (np.arange(256, dtype=np.float32) * (np.float32(1.0) / np.float32(255.0))).astype(np.float64)
    expected = ref.gaussian_augmentation(table[np.moveaxis(source, -1, 1)], uniform, normal, SIGMA_MAX)
    difference = float(np.max(np.abs(condition.numpy().astype(np.float64) - expected)))
    print(f"\nV1 augmentation, float32 trainer against the float64 formula: {difference:.3e}")
    assert difference <= 2e-7  # float32 rounding of values in [0, 1]
    assert np.array_equal(clean.numpy().astype(np.float64), table[np.moveaxis(target, -1, 1)])  # the target is not touched
    assert abs(mean_sigma - float(uniform.mean()) * SIGMA_MAX) <= 1e-4
    assert float(condition.min()) >= 0.0 and float(condition.max()) <= 1.0


def test_noise_distribution_measured_without_the_draws():
    trainer = _trainer()
    count, size = 512, 48
    grey = np.full((count, size, size, 1), 128, dtype=np.uint8)  # 128 +/- 5 x 25 stays inside the range: no clipping
    condition, _, _ = trainer.prepare(grey, grey, torch.Generator().manual_seed(5))
    noise = (condition.numpy().astype(np.float64)[:, 0] - 128.0 / 255.0) * 255.0
    per_image = noise.reshape(count, -1).std(axis=1)
    # (a) the standard deviations are uniform on [0, sigma_max]
    uniform_p = stats.kstest(per_image / SIGMA_MAX, "uniform").pvalue
    # (b) pooled second moment E[sigma^2] = sigma_max^2 / 3; its standard error over images is sigma_max^2 sqrt(4/45) / sqrt(n)
    second = float(np.mean(noise**2))
    second_error = abs(second - SIGMA_MAX**2 / 3.0) / (SIGMA_MAX**2 * np.sqrt(4.0 / 45.0) / np.sqrt(count))
    # (c) zero mean, in standard errors of the pooled mean
    mean_error = abs(float(noise.mean())) / (np.sqrt(SIGMA_MAX**2 / 3.0) / np.sqrt(noise.size))
    # (d) white: no correlation between horizontal or vertical neighbors of the standardized noise
    standardized = noise / per_image[:, None, None]
    lag = max(abs(float(np.mean(standardized[:, :, 1:] * standardized[:, :, :-1]))), abs(float(np.mean(standardized[:, 1:] * standardized[:, :-1]))))
    lag_error = lag * np.sqrt(standardized[:, :, 1:].size)
    # (e) Gaussian: fourth moment of the standardized noise is 3 (standard error sqrt(96 / n))
    kurtosis_error = abs(float(np.mean(standardized**4)) - 3.0) / np.sqrt(96.0 / standardized.size)
    print(f"\nV2 augmentation: KS p for uniform sigma {uniform_p:.3f}; E[noise^2] {second:.2f} (expected {SIGMA_MAX**2 / 3:.2f}, {second_error:.2f} s.e.); "
          f"mean {mean_error:.2f} s.e.; neighbor correlation {lag_error:.2f} s.e.; fourth moment {kurtosis_error:.2f} s.e.")
    assert uniform_p > 1e-3 and float(per_image.max()) <= SIGMA_MAX * 1.05
    assert second_error <= 5.0 and mean_error <= 5.0 and lag_error <= 5.0 and kurtosis_error <= 5.0


def test_noise_is_clipped_to_the_unit_interval():
    trainer = _trainer()
    black = np.zeros((64, 32, 32, 1), dtype=np.uint8)
    white = np.full_like(black, 255)
    low, _, _ = trainer.prepare(black, black, torch.Generator().manual_seed(9))
    high, _, _ = trainer.prepare(white, white, torch.Generator().manual_seed(9))
    assert float(low.min()) == 0.0 and float(high.max()) == 1.0
    # half of a zero-mean noise falls outside the range at either end
    assert abs(float((low == 0.0).double().mean()) - 0.5) <= 0.02 and abs(float((high == 1.0).double().mean()) - 0.5) <= 0.02


def test_noise_is_a_function_of_seed_and_update():
    recipe = Recipe(gaussian_sigma_max_8bit=SIGMA_MAX)
    seeds = SeedRegistry.for_run(4001)
    trainer = _trainer()
    source = _images(8, 32, 3)

    def noisy(seed_registry: SeedRegistry, step: int) -> torch.Tensor:
        return trainer.prepare(source, source, noise_generator(seed_registry, recipe, step))[0]

    in_order = [noisy(seeds, step) for step in range(4)]
    assert torch.equal(noisy(seeds, 3), in_order[3])  # update 3 alone, as after a restart
    assert not torch.equal(in_order[0], in_order[1])
    assert not torch.equal(noisy(SeedRegistry.for_run(4002), 3), in_order[3])
    assert noise_generator(seeds, Recipe(), 0) is None
    plain = _trainer(0.0)
    condition, _, sigma = plain.prepare(source, source, None)
    assert sigma == 0.0 and torch.equal(condition, plain._unit_interval[torch.from_numpy(np.moveaxis(source, -1, 1)).long()])


def test_only_the_two_augmentation_arms_train_with_noise(pilot_configs):
    for arm, (_, sigma) in PILOT_ARMS.items():
        config = load_config(pilot_configs / "runs" / f"m4raw_denoise__{arm}__seed4001.yaml")
        assert config.recipe.gaussian_sigma_max_8bit == sigma == (SIGMA_MAX if arm in ("nafnetaug", "nafnetscalaug") else 0.0)
        tuning = load_config(pilot_configs / "tuning" / f"m4raw_denoise__{arm}__lr0.3.yaml")
        assert tuning.recipe.gaussian_sigma_max_8bit == sigma
