"""Named, stable, cryptographic derivation of independent JAX key streams."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import jax
from jax import Array


def stable_digest(*parts: object) -> bytes:
    material = "|".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(material).digest()


def stable_hash_hex(*parts: object) -> str:
    return stable_digest(*parts).hex()


def stable_hash_to_key(*parts: object) -> Array:
    """Map stable material to a typed JAX key without Python's random hash."""

    digest = stable_digest(*parts)
    first = int.from_bytes(digest[:4], "big", signed=False)
    second = int.from_bytes(digest[4:8], "big", signed=False)
    return jax.random.fold_in(jax.random.key(first), second)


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
    bootstrap_seed: int = 314159

    @classmethod
    def for_development_run(cls, model_seed: int) -> "SeedRegistry":
        """Create separated streams from the protocol's named namespaces."""

        if not 0 <= model_seed <= 2**32 - 1:
            raise ValueError("model_seed must fit an unsigned 32-bit integer")

        def derived(namespace: str) -> int:
            return int.from_bytes(
                stable_digest("hypergan-seed-registry-v1", model_seed, namespace)[:4],
                "big",
                signed=False,
            )

        return cls(
            split_seed=20260904,
            model_initialization_seed=model_seed,
            data_order_seed=derived("data-order"),
            augmentation_seed=derived("augmentation"),
            training_corruption_seed=derived("training-corruption"),
            test_corruption_seed=derived("test-corruption"),
            dropout_seed=derived("dropout"),
            initialization_calibration_seed=derived("initialization-calibration"),
        )

    def key(self, namespace: str, *parts: object) -> Array:
        if not hasattr(self, namespace):
            raise KeyError(f"unknown seed namespace: {namespace}")
        seed = getattr(self, namespace)
        return stable_hash_to_key("hypergan-key-v1", namespace, seed, *parts)

    def to_dict(self) -> dict[str, int]:
        return asdict(self)
