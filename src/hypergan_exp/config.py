"""Strict configuration loading and content-addressed resolution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProtocolConfig(_StrictModel):
    name: str = Field(min_length=1)
    version: str = Field(pattern=r"^\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?$")
    mode: Literal["development", "ablation-development", "confirmatory", "posthoc"]


class SoftwareConfig(_StrictModel):
    hyperjax_version: str = Field(min_length=1)
    hyperjax_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    hyperjax_source_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    dirty_worktree_allowed: bool


class RunIdentityConfig(_StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    dataset: Literal["synthetic", "div2k", "jsrt_bone", "aapm_ldct", "fastmri"]
    model_id: Literal[
        "e_reg",
        "h_reg",
        "ee",
        "he",
        "eh_tan",
        "eh_hyp",
        "hh_tan",
        "hh_hyp",
        "mixb_e",
        "mixd_e",
    ]
    seed: int = Field(ge=0, le=2**32 - 1)
    precision: Literal["float32", "float64"]
    devices: PositiveInt
    split_manifest: str = Field(min_length=1)


class ModelConfig(_StrictModel):
    generator_geometry: Literal["euclidean", "poincare"]
    features: tuple[PositiveInt, ...] = Field(min_length=2)
    curvature: PositiveFloat
    image_size: Literal[32, 64, 128, 256]


class LossConfig(_StrictModel):
    adversarial: Literal["hinge"]
    lambda_adversarial: PositiveFloat
    lambda_reconstruction: PositiveFloat


class OptimizerConfig(_StrictModel):
    learning_rate_generator: PositiveFloat
    learning_rate_discriminator: PositiveFloat
    beta1: float = Field(ge=0.0, lt=1.0)
    beta2: float = Field(ge=0.0, lt=1.0)


class TrainingConfig(_StrictModel):
    batch_size: PositiveInt
    updates: PositiveInt
    jit: bool


class ExperimentConfig(_StrictModel):
    protocol: ProtocolConfig
    software: SoftwareConfig
    experiment: RunIdentityConfig
    model: ModelConfig
    loss: LossConfig
    optimizer: OptimizerConfig
    training: TrainingConfig


class Milestone2IdentityConfig(_StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_.-]*$")
    seed: int = Field(ge=0, le=2**32 - 1)
    precision: Literal["float32"]
    task: Literal["synthetic_affine_reconstruction"]


class Milestone2ModelConfig(_StrictModel):
    input_channels: PositiveInt
    output_channels: PositiveInt
    features: tuple[PositiveInt, ...] = Field(min_length=2)
    curvature: PositiveFloat
    spatial_size: PositiveInt
    kernel_size: Literal[1]
    activation: Literal["tanh"]
    max_radial_argument: PositiveFloat
    input_tangent_scale: PositiveFloat
    weight_scale: PositiveFloat


class Milestone2OptimizerConfig(_StrictModel):
    name: Literal["sgd"]
    learning_rate: PositiveFloat


class Milestone2TrainingConfig(_StrictModel):
    batch_size: PositiveInt
    updates: PositiveInt
    jit: Literal[True]
    required_backend: Literal["gpu"]
    required_device_substring: str = Field(min_length=1, max_length=80)


class Milestone2Config(_StrictModel):
    protocol: ProtocolConfig
    software: SoftwareConfig
    experiment: Milestone2IdentityConfig
    model: Milestone2ModelConfig
    optimizer: Milestone2OptimizerConfig
    training: Milestone2TrainingConfig


def load_config(path: str | Path) -> ExperimentConfig:
    """Load YAML and reject missing, unknown, or ill-typed configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")
    return ExperimentConfig.model_validate(raw)


def load_milestone2_config(path: str | Path) -> Milestone2Config:
    """Load the CUDA-only supervised Poincare U-Net sanity configuration."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict):
        raise ValueError("configuration root must be a mapping")
    return Milestone2Config.model_validate(raw)


def canonical_config_json(config: BaseModel) -> str:
    """Return the only canonical representation used for config addressing."""

    return json.dumps(
        config.model_dump(mode="json"),
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def config_hash(config: BaseModel) -> str:
    return hashlib.sha256(canonical_config_json(config).encode("utf-8")).hexdigest()


def resolved_config_yaml(config: BaseModel) -> str:
    """Serialize every validated value in stable field order for run records."""

    return yaml.safe_dump(
        config.model_dump(mode="json"),
        allow_unicode=False,
        sort_keys=False,
    )
