r"""Euclidean U-Net generators: the matched Euclidean generator and its controls.

One network body, a 5-level U-Net of two-convolution blocks, with the normalization as an option:

* ``normalization="layer"``: the matched Euclidean generator of the first study (E/E).  After every block
  convolution the channels of each pixel are normalized, :math:`(x - \bar x)/\sqrt{\mathrm{var} + \epsilon}`
  with the biased variance and no learnable parameters.
* ``normalization="instance"``: the conventional choice of image-to-image generators.  Per sample and channel,
  over the spatial positions, biased variance, no learnable parameters; identical in training and inference.
* ``normalization="none"``: the convolution is followed directly by the activation.

Further options, each off by default:

* ``layer_norm_affine``: a learnable scale and shift per channel after every normalization (1 and 0 at
  initialization).
* ``feature_down_scaling``: the constants by which the flat network scales its input and its normalized
  features.  The input is multiplied by ``input_scale`` and the output of every normalization (for
  ``"none"``: of every block convolution) by :math:`\min(1, m/(\sqrt{c}\sqrt{C}))` with :math:`C` channels.
* ``residual_output`` (in :class:`ImageGenerator`): the generator returns ``clip(input + head, 0, 1)``
  instead of ``sigmoid(head)``.

Everything else is fixed: convolutions with biases and zero ("same") padding, ReLU, ``2 x 2`` average pooling,
origin-aligned bilinear resize to the size of the skip, skip concatenation ``(decoder, skip)`` and a
``1 x 1`` head.  With every option off the body equals :class:`hyptorch.models.EuclideanUNet` (same parameter
names and the same function).  Tensors are NCHW.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["ControlEuclideanUNet", "feature_scale_factor", "origin_aligned_resize2d"]

NORMALIZATIONS = ("layer", "instance", "none")


def feature_scale_factor(channels: int, curvature: float, max_radial_argument: float) -> float:
    r""":math:`\min(1, m/(\sqrt{c}\sqrt{C}))`, the flat network's factor after a ``C``-channel normalization."""

    return min(1.0, float(max_radial_argument) / (math.sqrt(float(curvature)) * math.sqrt(int(channels))))


def _origin_aligned_axis(input_extent: int, output_extent: int, dtype: torch.dtype, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output_index = torch.arange(output_extent, device=device)
    numerator = output_index * input_extent
    lower = torch.div(numerator, output_extent, rounding_mode="floor")
    remainder = numerator - lower * output_extent
    upper = torch.clamp(lower + 1, max=input_extent - 1)
    weight = remainder.to(dtype) / output_extent
    return lower, upper, weight


def _double(values: torch.Tensor, axis: int) -> torch.Tensor:
    """Twice the size along ``axis``: entry ``2k`` is entry ``k``, entry ``2k + 1`` the mean of ``k`` and ``k + 1``.

    The last entry is its own neighbor.  For an exact doubling this is the general formula below, bit for bit
    (the weights are 0 and 1/2), without index operations, whose gradients are slow in deterministic mode.
    """

    size = values.shape[axis]
    following = torch.cat([values.narrow(axis, 1, size - 1), values.narrow(axis, size - 1, 1)], dim=axis)
    stacked = torch.stack([values, 0.5 * values + 0.5 * following], dim=axis + 1)
    shape = list(values.shape)
    shape[axis] = 2 * size
    return stacked.reshape(shape)


def origin_aligned_resize2d(inputs: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
    """Bilinear resize in which output row ``i`` of ``H_out`` reads ``u = i H / H_out`` (last row replicated).

    This is the flat limit of the geodesic resize of the hyperbolic generator.  It differs from
    :func:`torch.nn.functional.interpolate` in both of its alignment conventions.
    """

    if tuple(output_size) == (2 * inputs.shape[2], 2 * inputs.shape[3]):
        return _double(_double(inputs, 2), 3)
    height0, height1, alpha = _origin_aligned_axis(inputs.shape[2], output_size[0], inputs.dtype, inputs.device)
    width0, width1, beta = _origin_aligned_axis(inputs.shape[3], output_size[1], inputs.dtype, inputs.device)
    rows0 = torch.index_select(inputs, 2, height0)
    rows1 = torch.index_select(inputs, 2, height1)
    x00 = torch.index_select(rows0, 3, width0)
    x01 = torch.index_select(rows0, 3, width1)
    x10 = torch.index_select(rows1, 3, width0)
    x11 = torch.index_select(rows1, 3, width1)
    height_weight = alpha.view(1, 1, -1, 1)
    left = (1.0 - height_weight) * x00 + height_weight * x10
    right = (1.0 - height_weight) * x01 + height_weight * x11
    width_weight = beta.view(1, 1, 1, -1)
    return (1.0 - width_weight) * left + width_weight * right


class _Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, device=None, dtype=None) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.first = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, device=device, dtype=dtype)
        self.second = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding, device=device, dtype=dtype)


class ControlEuclideanUNet(nn.Module):
    """Euclidean U-Net body with a selectable normalization.  Returns the raw head output."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        features: Sequence[int],
        *,
        normalization: str = "layer",
        layer_norm_affine: bool = False,
        feature_down_scaling: bool = False,
        input_scale: float = 0.1,
        curvature: float = 0.1,
        max_radial_argument: float = 1.0,
        layer_norm_eps: float = 1e-5,
        kernel_size: int = 3,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
        if layer_norm_affine and normalization == "none":
            raise ValueError("an affine map needs a normalization")
        features = tuple(int(f) for f in features)
        if len(features) < 2:
            raise ValueError("features needs at least two entries")
        self.features = features
        self.normalization = normalization
        self.affine = bool(layer_norm_affine)
        self.feature_down_scaling = bool(feature_down_scaling)
        self.input_scale = float(input_scale) if self.feature_down_scaling else 1.0
        self.curvature = float(curvature)
        self.max_radial_argument = float(max_radial_argument)
        self.eps = float(layer_norm_eps)

        self.encoder = nn.ModuleList()
        previous = in_channels
        for width in features[:-1]:
            self.encoder.append(_Block(previous, width, kernel_size, device, dtype))
            previous = width
        self.bottleneck = _Block(previous, features[-1], kernel_size, device, dtype)
        self.decoder = nn.ModuleList()  # execution order, deep to shallow
        previous = features[-1]
        for level in range(len(features) - 2, -1, -1):
            self.decoder.append(_Block(previous + features[level], features[level], kernel_size, device, dtype))
            previous = features[level]
        self.head = nn.Conv2d(previous, out_channels, 1, device=device, dtype=dtype)
        if self.affine:
            channels = self.norm_channels()
            self.gamma = nn.ParameterList([nn.Parameter(torch.ones(c, device=device, dtype=dtype)) for c in channels])
            self.beta = nn.ParameterList([nn.Parameter(torch.zeros(c, device=device, dtype=dtype)) for c in channels])

    def norm_channels(self) -> tuple[int, ...]:
        """Channel count of every normalization, in forward order (two per block)."""

        channels: list[int] = []
        for width in self.features[:-1]:
            channels += [width, width]
        channels += [self.features[-1], self.features[-1]]
        for level in range(len(self.features) - 2, -1, -1):
            channels += [self.features[level], self.features[level]]
        return tuple(channels)

    def _normalize(self, features: torch.Tensor, index: int) -> torch.Tensor:
        return F.relu(self._normalized(features, index))

    def _normalized(self, features: torch.Tensor, index: int) -> torch.Tensor:
        """Normalization ``index`` with its fixed factor and affine map, before the activation."""

        if self.normalization == "layer":
            moved = features.movedim(1, -1)
            normalized = F.layer_norm(moved, moved.shape[-1:], eps=self.eps).movedim(-1, 1)
        elif self.normalization == "instance":
            mean = features.mean(dim=(2, 3), keepdim=True)
            variance = torch.mean(torch.square(features - mean), dim=(2, 3), keepdim=True)
            normalized = (features - mean) / torch.sqrt(variance + self.eps)
        else:
            normalized = features
        if self.feature_down_scaling:
            normalized = normalized * feature_scale_factor(features.shape[1], self.curvature, self.max_radial_argument)
        if self.affine:
            normalized = self.gamma[index].view(1, -1, 1, 1) * normalized + self.beta[index].view(1, -1, 1, 1)
        return normalized

    def forward_with_intermediates(self, image: torch.Tensor) -> tuple[torch.Tensor, dict[str, object]]:
        index = 0

        def block(module: _Block, inputs: torch.Tensor) -> torch.Tensor:
            nonlocal index
            features = self._normalize(module.first(inputs), index)
            features = self._normalize(module.second(features), index + 1)
            index += 2
            return features

        features = image if self.input_scale == 1.0 else self.input_scale * image
        encoder = []
        for module in self.encoder:
            features = block(module, features)
            encoder.append(features)
            features = F.avg_pool2d(features, 2)
        bottleneck = block(self.bottleneck, features)
        features = bottleneck
        decoder = []
        for module, skip in zip(self.decoder, reversed(encoder), strict=True):
            features = origin_aligned_resize2d(features, tuple(skip.shape[2:4]))
            features = block(module, torch.cat((features, skip), dim=1))
            decoder.append(features)
        raw = self.head(features)
        return raw, {"encoder": tuple(encoder), "bottleneck": bottleneck, "decoder": tuple(decoder), "output": raw}

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.forward_with_intermediates(image)[0]

    def convolutions(self) -> list[tuple[str, nn.Conv2d]]:
        """Every convolution with its label, in forward order."""

        items: list[tuple[str, nn.Conv2d]] = []
        for i, module in enumerate(self.encoder):
            items += [(f"encoder.{i}.first", module.first), (f"encoder.{i}.second", module.second)]
        items += [("bottleneck.first", self.bottleneck.first), ("bottleneck.second", self.bottleneck.second)]
        for i, module in enumerate(self.decoder):
            items += [(f"decoder.{i}.first", module.first), (f"decoder.{i}.second", module.second)]
        items.append(("output_head", self.head))
        return items
