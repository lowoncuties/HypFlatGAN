"""Strict configuration for real-data Milestone 3 development runs."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    model_serializer,
)

from hypergan_exp.config import ProtocolConfig, SoftwareConfig


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Phase1IdentityConfig(_StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    dataset: Literal[
        "div2k", "jsrt_bone", "lodopab_ct_exploratory", "fastmri"
    ]
    model_id: Literal["ee", "he", "eh_tan", "eh_hyp", "hh_tan", "hh_hyp"]
    seed: int = Field(ge=0, le=2**32 - 1)
    precision: Literal["float32"]
    devices: Literal[1]


class Phase1DataConfig(_StrictModel):
    root: str = Field(min_length=1)
    manifest: str = Field(min_length=1)
    crop_size: Literal[256]
    channels: Literal[1, 3]
    fold: int | None = Field(default=None, ge=0, le=4)
    gaussian_sigma_max_8bit: float = Field(ge=0.0, le=255.0)


class Phase1GeneratorConfig(_StrictModel):
    geometry: Literal["euclidean", "poincare"]
    initialization: Literal["kaiming", "poincare_kaiming", "newton_scaled_kaiming"]
    calibration_batch_size: int = Field(ge=0)
    calibration_max_steps: int = Field(ge=0, le=8)
    features: tuple[PositiveInt, ...] = Field(min_length=5, max_length=5)
    kernel_size: Literal[3]
    activation: Literal["relu"]
    curvature: PositiveFloat
    max_radial_argument: PositiveFloat
    input_tangent_scale: PositiveFloat
    weight_scale: PositiveFloat
    offset_scale: float = Field(ge=0.0)
    # Follow-up R1-C (post hoc): "reduced" evaluates the Poincare generator in its
    # origin-tangent reduced form on the radial-scale family c = curvature * R^2,
    # m = max_radial_argument * R (R = 0: exact flat network).  The defaults keep the
    # original HyperJAX path and are omitted from serialization, so original configs keep
    # their resolved YAML and config hash.
    implementation: Literal["hyperjax", "reduced"] = "hyperjax"
    radial_scale_R: float = Field(default=1.0, ge=0.0, le=2.0)  # R1-C Amendment 9: R = 2 allowed
    # R1-C Amendment 2 (post hoc ingredient ablation of the R = 0 network): A1 free biases,
    # A2 standard scaling.  The default is omitted from serialization like the keys above.
    flat_ablation: Literal["none", "free_bias", "standard_scaling", "free_bias_standard_scaling"] = "none"
    # R1-C Amendment 9 (post hoc, block 9c): Euclidean generator with affine layer normalization
    # (learnable per-channel scale and shift, identity initialization).  Omitted when False.
    layer_norm_affine: bool = False
    # R1-C Amendment 10 (post hoc Euclidean-generator controls; blocks 10b and 10c): residual output
    # clip(input + head, 0, 1) with a zero-initialized head; the flat network's fixed input and
    # normalized-feature scaling; the Euclidean counterpart of the Equation 9 calibration.  Omitted
    # from serialization when False, so every existing config keeps its resolved YAML and hash.
    residual_output: bool = False
    feature_down_scaling: bool = False
    euclidean_calibration: bool = False

    @model_serializer(mode="wrap")
    def _omit_default_followup_keys(self, handler):  # type: ignore[no-untyped-def]
        data = handler(self)
        if self.implementation == "hyperjax" and self.radial_scale_R == 1.0:
            data.pop("implementation", None)
            data.pop("radial_scale_R", None)
        if self.flat_ablation == "none":
            data.pop("flat_ablation", None)
        if not self.layer_norm_affine:
            data.pop("layer_norm_affine", None)
        for key in ("residual_output", "feature_down_scaling", "euclidean_calibration"):
            if not getattr(self, key):
                data.pop(key, None)
        return data


class Phase1DiscriminatorConfig(_StrictModel):
    geometry: Literal["euclidean", "poincare"] = "euclidean"
    head: Literal["euclidean_linear", "tangent", "hyperplane"] = "euclidean_linear"
    features: tuple[PositiveInt, ...] = Field(min_length=4, max_length=4)
    strides: tuple[Literal[1, 2], ...] = Field(min_length=4, max_length=4)
    kernel_size: Literal[4]
    score_kernel_size: Literal[4]
    curvature: PositiveFloat = 0.1
    max_radial_argument: PositiveFloat = 1.0
    input_tangent_scale: PositiveFloat = 0.1
    weight_scale: PositiveFloat = 0.25
    offset_scale: float = Field(default=0.0, ge=0.0)
    transfer_policy: Literal[
        "preserve_origin_distance", "preserve_normalized_radius"
    ] = "preserve_origin_distance"
    r1_gamma: float = Field(default=0.0, ge=0.0)
    r1_interval: PositiveInt = 16
    spectral_norm_target: PositiveFloat | None = None
    spectral_norm_power_iterations: int = Field(default=16, ge=1, le=32)


class Phase1ModelConfig(_StrictModel):
    generator: Phase1GeneratorConfig
    discriminator: Phase1DiscriminatorConfig


class Phase1LossConfig(_StrictModel):
    adversarial: Literal["hinge"]
    lambda_adversarial: PositiveFloat
    lambda_reconstruction: PositiveFloat
    lambda_gradient: float = Field(ge=0.0, le=0.0)


class Phase1OptimizerConfig(_StrictModel):
    learning_rate_generator: PositiveFloat
    learning_rate_discriminator: PositiveFloat
    beta1: float = Field(ge=0.0, lt=1.0)
    beta2: float = Field(ge=0.0, lt=1.0)


class Phase1TrainingConfig(_StrictModel):
    batch_size: PositiveInt
    microbatch_size: PositiveInt
    reconstruction_warmup_updates: int = Field(ge=0)
    adversarial_updates: int = Field(ge=0)
    log_interval: PositiveInt
    checkpoint_interval: PositiveInt
    ema_decay: float = Field(gt=0.0, lt=1.0)


class Phase1LoaderConfig(_StrictModel):
    decode_workers: PositiveInt
    host_prefetch_batches: PositiveInt
    device_prefetch_batches: PositiveInt
    cache_decoded_images: Literal[True]


class Phase1RuntimeConfig(_StrictModel):
    required_backend: Literal["gpu"]
    required_device_substring: str = Field(min_length=1, max_length=80)


class Phase1Config(_StrictModel):
    protocol: ProtocolConfig
    software: SoftwareConfig
    experiment: Phase1IdentityConfig
    data: Phase1DataConfig
    model: Phase1ModelConfig
    loss: Phase1LossConfig
    optimizer: Phase1OptimizerConfig
    training: Phase1TrainingConfig
    loader: Phase1LoaderConfig
    runtime: Phase1RuntimeConfig


def discriminator_receptive_field_pixels(config: Phase1Config) -> int:
    """Calculate one square PatchGAN logit's receptive field from the config."""

    jump = 1
    receptive_field = 1
    kernel = int(config.model.discriminator.kernel_size)
    for stride in config.model.discriminator.strides:
        receptive_field += (kernel - 1) * jump
        jump *= int(stride)
    receptive_field += (int(config.model.discriminator.score_kernel_size) - 1) * jump
    return receptive_field


def load_phase1_config(path: str | Path) -> Phase1Config:
    with Path(path).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")
    config = Phase1Config.model_validate(raw)
    model_id = config.experiment.model_id
    expected_geometry = "euclidean" if model_id.startswith("e") else "poincare"
    if config.model.generator.geometry != expected_geometry:
        raise ValueError("model_id and generator geometry disagree")
    expected_discriminator = "euclidean" if model_id in {"ee", "he"} else "poincare"
    if config.model.discriminator.geometry != expected_discriminator:
        raise ValueError("model_id and discriminator geometry disagree")
    expected_head = {
        "ee": "euclidean_linear",
        "he": "euclidean_linear",
        "eh_tan": "tangent",
        "eh_hyp": "hyperplane",
        "hh_tan": "tangent",
        "hh_hyp": "hyperplane",
    }[model_id]
    if config.model.discriminator.head != expected_head:
        raise ValueError("model_id and discriminator head disagree")
    initialization = config.model.generator.initialization
    if config.model.generator.geometry == "euclidean":
        if initialization != "kaiming":
            raise ValueError("a Euclidean generator requires Kaiming initialization")
        if config.model.generator.euclidean_calibration:
            # R1-C Amendment 10 (10c): the Euclidean calibration needs a real batch.
            if config.model.generator.calibration_batch_size <= 0:
                raise ValueError("euclidean_calibration requires a real calibration batch")
        elif config.model.generator.calibration_batch_size != 0:
            raise ValueError(
                "a Euclidean generator must not use a hyperbolic calibration batch"
            )
        if config.model.generator.calibration_max_steps != 0:
            raise ValueError(
                "a Euclidean generator must not request hyperbolic calibration steps"
            )
    else:
        if initialization == "newton_scaled_kaiming":
            if config.model.generator.calibration_batch_size <= 0:
                raise ValueError("Newton H/E requires a real calibration batch")
            if config.model.generator.calibration_max_steps <= 0:
                raise ValueError("Newton H/E requires positive calibration steps")
        elif initialization == "poincare_kaiming":
            if config.model.generator.calibration_batch_size != 0:
                raise ValueError("Poincare Kaiming must not use a calibration batch")
            if config.model.generator.calibration_max_steps != 0:
                raise ValueError("Poincare Kaiming must not run Newton steps")
        else:
            raise ValueError("a Poincare generator requires a Poincare initialization")
    generator = config.model.generator
    if generator.implementation == "reduced":
        # Follow-up R1-C: post hoc only; calibrated once at R = 1 like the original H/E.
        if config.protocol.mode != "posthoc":
            raise ValueError("the reduced-form generator is a post hoc follow-up only")
        # R1-C Amendment 6 (A3): at R = 0 the uncalibrated Poincare Kaiming draw is allowed.
        allowed = ("newton_scaled_kaiming",) + (
            ("poincare_kaiming",) if generator.radial_scale_R == 0.0 else ()
        )
        if generator.geometry != "poincare" or initialization not in allowed:
            raise ValueError("the reduced-form generator requires the Newton H/E generator")
    elif generator.radial_scale_R != 1.0:
        raise ValueError("radial_scale_R requires implementation: reduced")
    if generator.layer_norm_affine and (
        generator.geometry != "euclidean" or config.protocol.mode != "posthoc"
    ):
        raise ValueError("layer_norm_affine is a post hoc Euclidean-generator control only")
    if (
        generator.residual_output or generator.feature_down_scaling or generator.euclidean_calibration
    ) and (generator.geometry != "euclidean" or config.protocol.mode != "posthoc"):
        raise ValueError("the Amendment 10 controls are post hoc Euclidean-generator controls only")
    if generator.flat_ablation != "none" and (
        generator.implementation != "reduced" or generator.radial_scale_R != 0.0
    ):
        raise ValueError("flat_ablation requires the reduced-form generator at R = 0")
    if config.experiment.dataset == "div2k":
        if config.data.channels != 3 or config.data.fold is not None:
            raise ValueError("DIV2K requires three channels and no fold")
    elif config.experiment.dataset == "jsrt_bone":
        if config.data.channels != 1 or config.data.fold is None:
            raise ValueError("JSRT requires one channel and an outer fold")
        if config.data.gaussian_sigma_max_8bit != 0.0 and config.protocol.mode != "posthoc":
            # Follow-up R1-A: post hoc JSRT noise-augmentation control only.
            raise ValueError("nominal JSRT training does not add Gaussian noise")
    else:
        if config.data.channels != 1 or config.data.fold is not None:
            raise ValueError("LoDoPaB requires one channel and no fold")
        if config.data.gaussian_sigma_max_8bit != 0.0:
            raise ValueError("nominal LoDoPaB training uses its derived FBP input")
    if (
        config.training.reconstruction_warmup_updates
        + config.training.adversarial_updates
        <= 0
    ):
        raise ValueError("a Phase 1 run must contain at least one update")
    if config.training.batch_size % config.training.microbatch_size != 0:
        raise ValueError("batch_size must be divisible by microbatch_size")
    if config.training.microbatch_size > config.training.batch_size:
        raise ValueError("microbatch_size cannot exceed batch_size")
    return config
