"""Load parameters stored by the first study's JAX trainer into the PyTorch models.

A JAX checkpoint is an ``.npz`` file with the leaves of the parameter tree in flattening order
(``leaf_00000``, ``leaf_00001``, ...).  The trees are

* generators: ``encoder`` blocks (shallow to deep), ``bottleneck``, ``decoder`` blocks (in execution order,
  deep to shallow) and ``output_head``; every block holds ``first`` and ``second``; every convolution holds
  ``kernel`` and then ``bias`` (Euclidean) or ``offset`` (hyperbolic).  The affine Euclidean control appends
  all scales (``gamma``) and then all shifts (``beta``) of the layer normalizations.
* discriminator: ``blocks`` and then ``score_head``, each ``kernel`` and ``bias``.

Kernels are stored ``(height, width, in, out)`` and images ``(batch, height, width, channels)``; PyTorch uses
``(out, in, height, width)`` and ``(batch, channels, height, width)``.  An HNN++ kernel is the same array:
its columns act on the patch through an inner product, which the two layouts compute alike.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

__all__ = [
    "discriminator_state_from_leaves",
    "generator_state_from_leaves",
    "leaves_from_generator_state",
    "load_jax_leaves",
    "to_nchw",
    "to_nhwc",
]


def load_jax_leaves(path: str | Path) -> list[np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        return [archive[name] for name in sorted(archive.files)]


def to_nchw(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.moveaxis(array, -1, 1))


def to_nhwc(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.moveaxis(array, 1, -1))


def _kernel(leaf: np.ndarray) -> np.ndarray:
    if leaf.ndim != 4:
        raise ValueError(f"expected a rank-4 kernel, got shape {leaf.shape}")
    return np.ascontiguousarray(np.transpose(leaf, (3, 2, 0, 1)))


def _conv_names(model: nn.Module) -> list[str]:
    """Module names of the convolutions in the flattening order of the JAX tree."""

    names: list[str] = []
    for index in range(len(model.encoder)):
        names += [f"encoder.{index}.first", f"encoder.{index}.second"]
    names += ["bottleneck.first", "bottleneck.second"]
    for index in range(len(model.decoder)):
        names += [f"decoder.{index}.first", f"decoder.{index}.second"]
    names.append("head")
    return names


def generator_state_from_leaves(model: nn.Module, leaves: list[np.ndarray], *, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
    """State dictionary of ``model`` from JAX leaves; raises if a shape does not match."""

    reference = model.state_dict()
    second = "offset" if any(name.endswith(".offset") for name in reference) else "bias"
    names = _conv_names(model)
    state: dict[str, torch.Tensor] = {}
    position = 0
    for name in names:
        kernel, vector = leaves[position], leaves[position + 1]
        position += 2
        state[f"{name}.weight"] = torch.from_numpy(_kernel(kernel))
        state[f"{name}.{second}"] = torch.from_numpy(np.ascontiguousarray(vector))
    affine = [name for name in reference if name.startswith("gamma.")]
    if affine:
        count = len(affine)
        for index in range(count):
            state[f"gamma.{index}"] = torch.from_numpy(np.ascontiguousarray(leaves[position + index]))
        for index in range(count):
            state[f"beta.{index}"] = torch.from_numpy(np.ascontiguousarray(leaves[position + count + index]))
        position += 2 * count
    if position != len(leaves):
        raise ValueError(f"checkpoint has {len(leaves)} leaves, the model consumes {position}")
    for name, value in state.items():
        if tuple(value.shape) != tuple(reference[name].shape):
            raise ValueError(f"{name}: checkpoint shape {tuple(value.shape)}, model shape {tuple(reference[name].shape)}")
        if dtype is not None:
            state[name] = value.to(dtype)
    # Buffers of HypTorch modules (fixed curvatures) keep their constructed values.
    for name, value in reference.items():
        state.setdefault(name, value)
    return state


def leaves_from_generator_state(model: nn.Module) -> list[np.ndarray]:
    """Inverse of :func:`generator_state_from_leaves` (JAX layout and order), for comparisons."""

    state = model.state_dict()
    second = "offset" if any(name.endswith(".offset") for name in state) else "bias"
    leaves: list[np.ndarray] = []
    for name in _conv_names(model):
        weight = state[f"{name}.weight"].detach().cpu().numpy()
        leaves.append(np.ascontiguousarray(np.transpose(weight, (2, 3, 1, 0))))
        leaves.append(state[f"{name}.{second}"].detach().cpu().numpy())
    count = len([name for name in state if name.startswith("gamma.")])
    leaves += [state[f"gamma.{index}"].detach().cpu().numpy() for index in range(count)]
    leaves += [state[f"beta.{index}"].detach().cpu().numpy() for index in range(count)]
    return leaves


def discriminator_state_from_leaves(model: nn.Module, leaves: list[np.ndarray], *, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
    reference = model.state_dict()
    names = [f"blocks.{index}" for index in range(len(model.blocks))] + ["score_head"]
    if len(leaves) != 2 * len(names):
        raise ValueError(f"checkpoint has {len(leaves)} leaves, the discriminator consumes {2 * len(names)}")
    state: dict[str, torch.Tensor] = {}
    for index, name in enumerate(names):
        state[f"{name}.weight"] = torch.from_numpy(_kernel(leaves[2 * index]))
        state[f"{name}.bias"] = torch.from_numpy(np.ascontiguousarray(leaves[2 * index + 1]))
    for name, value in state.items():
        if tuple(value.shape) != tuple(reference[name].shape):
            raise ValueError(f"{name}: checkpoint shape {tuple(value.shape)}, model shape {tuple(reference[name].shape)}")
        if dtype is not None:
            state[name] = value.to(dtype)
    for name, value in reference.items():
        state.setdefault(name, value)
    return state


def leaves_from_discriminator_state(model: nn.Module) -> list[np.ndarray]:
    state = model.state_dict()
    leaves: list[np.ndarray] = []
    for name in [f"blocks.{index}" for index in range(len(model.blocks))] + ["score_head"]:
        leaves.append(np.ascontiguousarray(np.transpose(state[f"{name}.weight"].detach().cpu().numpy(), (2, 3, 1, 0))))
        leaves.append(state[f"{name}.bias"].detach().cpu().numpy())
    return leaves
