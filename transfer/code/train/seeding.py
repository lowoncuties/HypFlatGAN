"""Named random streams, derived as in the first study.

Every stream is a pure function of the run seed and a name, through SHA-256, so no stream depends on the
order in which others are used.  The integer seeds of the data order, the augmentation, the calibration batch
and the test corruptions are identical to the first study's; they feed NumPy generators and therefore give
the same batches and the same corrupted test inputs.  Model initialization uses PyTorch generators, whose
draws differ from the first study's JAX draws (same distributions, different numbers).
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import torch

SPLIT_SEED = 20260904
BOOTSTRAP_SEED = 314159


def stable_digest(*parts: object) -> bytes:
    return hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).digest()


def _derived(model_seed: int, namespace: str) -> int:
    return int.from_bytes(stable_digest("hypergan-seed-registry-v1", model_seed, namespace)[:4], "big", signed=False)


@dataclass(frozen=True)
class SeedRegistry:
    split_seed: int
    model_initialization_seed: int
    data_order_seed: int
    augmentation_seed: int
    training_corruption_seed: int
    test_corruption_seed: int
    dropout_seed: int
    initialization_calibration_seed: int
    bootstrap_seed: int = BOOTSTRAP_SEED

    @classmethod
    def for_run(cls, model_seed: int) -> "SeedRegistry":
        if not 0 <= model_seed <= 2**32 - 1:
            raise ValueError("the run seed must fit an unsigned 32-bit integer")
        return cls(
            split_seed=SPLIT_SEED,
            model_initialization_seed=model_seed,
            data_order_seed=_derived(model_seed, "data-order"),
            augmentation_seed=_derived(model_seed, "augmentation"),
            training_corruption_seed=_derived(model_seed, "training-corruption"),
            test_corruption_seed=_derived(model_seed, "test-corruption"),
            dropout_seed=_derived(model_seed, "dropout"),
            initialization_calibration_seed=_derived(model_seed, "initialization-calibration"),
        )

    def torch_generator(self, namespace: str, *parts: object) -> torch.Generator:
        """A CPU generator for one named stream, e.g. ``("model_initialization_seed", "generator")``."""

        seed = getattr(self, namespace)
        digest = stable_digest("wch-torch-stream-v1", namespace, seed, *parts)
        return torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big") % (2**63))

    def to_dict(self) -> dict[str, int]:
        return asdict(self)
