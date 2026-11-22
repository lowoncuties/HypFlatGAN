"""Safe array-only PyTree checkpoints reconstructed from a config-built template."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import numpy as np


def save_pytree(path: str | Path, tree: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.with_suffix(target.suffix + ".json").exists():
        raise FileExistsError(f"checkpoint already exists: {target}")
    leaves, structure = jax.tree_util.tree_flatten(tree)
    arrays = {
        f"leaf_{index:05d}": np.asarray(leaf) for index, leaf in enumerate(leaves)
    }
    np.savez_compressed(target, **arrays)
    metadata = {
        "format": "hypergan-array-pytree-v1",
        "leaf_count": len(leaves),
        "structure": str(structure),
        "leaves": [
            {"name": name, "shape": list(value.shape), "dtype": str(value.dtype)}
            for name, value in arrays.items()
        ],
    }
    target.with_suffix(target.suffix + ".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return target


def load_pytree(path: str | Path, template: Any) -> Any:
    target = Path(path)
    leaves, structure = jax.tree_util.tree_flatten(template)
    with np.load(target, allow_pickle=False) as archive:
        names = sorted(archive.files)
        if len(names) != len(leaves):
            raise ValueError("checkpoint leaf count does not match template")
        restored = []
        for name, original in zip(names, leaves, strict=True):
            value = archive[name]
            if value.shape != original.shape or value.dtype != original.dtype:
                raise ValueError(f"checkpoint leaf {name} does not match template")
            restored.append(value)
    return jax.tree_util.tree_unflatten(structure, restored)
