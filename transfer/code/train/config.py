"""Run configuration: one YAML file per run, resolved to a dictionary and a hash.

The resolved configuration contains the arm's generator specification and the full recipe, so two runs with
the same hash were asked to do the same thing.  Paths are part of the configuration; the SHA-256 of every
manifest is recorded separately in the run record.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

from models import ARMS, PILOT_ARMS, GeneratorSpec, NAFNetSpec

from .step import Recipe

PROTOCOL_VERSION = "1.0.0"  # field of the test-corruption random key, as in the first study


@dataclass(frozen=True)
class DataConfig:
    dataset: str
    train_root: str
    train_manifest: str
    test_root: str
    test_manifest: str
    train_partition: str = "train"
    test_partition: str = "test"
    decode_workers: int = 8


@dataclass(frozen=True)
class EvaluationConfig:
    # "gaussian_axis": Gaussian noise of the first study (sigma 0, 5, ..., 75); "paper": its full grid;
    # "manifest": every row of the test manifest is one stored test input (degraded test sets).
    corruption_profile: str = "gaussian_axis"
    stochastic_replicates: int = 5
    tile_size: int = 256
    overlap: int = 128
    tile_batch_size: int = 8
    metric_workers: int = 8
    saved_prediction_units: int = 4
    saved_prediction_severity_orders: tuple[int, ...] = (0, 4, 7)
    probe_units: int = 8
    max_units: int = 0  # 0 = all test units; a positive number is for smoke tests only


@dataclass(frozen=True)
class TestSet:
    """One test set of a pilot run: stored degraded inputs, one manifest row per image, level and realization."""

    name: str  # name in the protocol's tables (``metrics__<name>.csv``)
    dataset: str  # value of the manifest's ``dataset`` column
    root: str
    manifest: str
    partition: str = "test"


@dataclass(frozen=True)
class PilotConfig:
    """Settings of a run of the pilot protocol (``pilot/protocol_pilot_v1.md``); absent in the gate runs.

    ``kind`` is ``"run"`` (one of the 200 runs) or ``"tuning"`` (a learning-rate tuning run, scored on the
    validation partition).  ``learning_rate_multiplier`` multiplies both learning rates of the first study and
    must agree with the rates of the recipe.  ``test_sets`` lists the internal test set first, then the external
    ones.  ``quarter_turns=False`` restricts the training augmentation to the crop and the two flips of the
    protocol (the first study and the gate also drew a number of quarter turns).
    """

    kind: str
    learning_rate_multiplier: float = 1.0
    quarter_turns: bool = False
    validation_partition: str = "validation"
    test_sets: tuple[TestSet, ...] = ()
    probe_images: int = 16
    checkpoint_optimizer: bool = True


BASE_LEARNING_RATE = 2e-4  # generator and discriminator, first study


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    arm: str
    seed: int
    data: DataConfig
    recipe: Recipe = field(default_factory=Recipe)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    protocol_version: str = PROTOCOL_VERSION
    checkpoint_fractions: tuple[float, ...] = (0.0, 0.01, 0.1, 0.5, 1.0)
    learning_rate_selection: str = "learning rates of the first study; none searched for this arm"
    pilot: PilotConfig | None = None

    @property
    def spec(self) -> GeneratorSpec | NAFNetSpec:
        return ARMS[self.arm]

    def checkpoint_steps(self) -> tuple[int, ...]:
        total = self.recipe.total_updates
        return tuple(sorted({int(round(fraction * total)) for fraction in self.checkpoint_fractions} | {total}))

    def resolved(self) -> dict[str, object]:
        resolved = asdict(self)
        if self.pilot is None:  # configurations written before the pilot block existed keep their hash
            del resolved["pilot"]
        resolved["generator"] = self.spec.to_dict()
        return json.loads(json.dumps(resolved))

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.resolved(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _build(cls, values: dict):
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    converted = {}
    for f in fields(cls):
        if f.name in values:
            value = values[f.name]
            converted[f.name] = tuple(value) if isinstance(value, list) else value
    return cls(**converted)


def load_config(path: str | Path) -> RunConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if raw["arm"] not in ARMS:
        raise ValueError(f"unknown arm {raw['arm']!r}")
    raw = dict(raw)
    raw["data"] = _build(DataConfig, raw["data"])
    raw["recipe"] = _build(Recipe, raw.get("recipe", {}))
    raw["evaluation"] = _build(EvaluationConfig, raw.get("evaluation", {}))
    if raw.get("pilot") is not None:
        pilot = dict(raw["pilot"])
        pilot["test_sets"] = [_build(TestSet, entry) for entry in pilot.get("test_sets", [])]
        raw["pilot"] = _build(PilotConfig, pilot)
    config = _build(RunConfig, raw)
    if config.pilot is not None:
        _check_pilot(config)
    return config


def _check_pilot(config: RunConfig) -> None:
    """A pilot configuration must describe an arm of the protocol at rates that follow from its multiplier."""

    pilot, recipe = config.pilot, config.recipe
    if pilot.kind not in ("run", "tuning"):
        raise ValueError(f"pilot.kind must be 'run' or 'tuning', not {pilot.kind!r}")
    if config.arm not in PILOT_ARMS:
        raise ValueError(f"{config.arm!r} is not an arm tag of the pilot protocol")
    if recipe.gaussian_sigma_max_8bit != PILOT_ARMS[config.arm][1]:
        raise ValueError(f"arm {config.arm!r} trains with Gaussian noise up to sigma = {PILOT_ARMS[config.arm][1]}")
    expected = BASE_LEARNING_RATE * pilot.learning_rate_multiplier
    for rate in (recipe.learning_rate_generator, recipe.learning_rate_discriminator):
        if abs(rate - expected) > 1e-12 * expected:
            raise ValueError(f"learning rate {rate} is not {pilot.learning_rate_multiplier} x {BASE_LEARNING_RATE}")
    if not pilot.test_sets and pilot.kind == "run":
        raise ValueError("a pilot run needs its test sets")
