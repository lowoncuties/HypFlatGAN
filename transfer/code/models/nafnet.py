r"""NAFNet at the SIDD width-32 configuration, with the fixed feature down-scaling as an option.

The network is written from the definition of the public reference implementation
(``megvii-research/NAFNet``, MIT licence, commit ``REFERENCE_COMMIT``; file
``basicsr/models/archs/NAFNet_arch.py`` and ``LayerNorm2d`` in ``arch_util.py``), with the same parameter names,
so a state of the reference network loads into :class:`NAFNetBody` and the two compute the same function
(``tests_torch/test_pilot_nafnet.py`` compares them when the reference source is present).

Definition (Chen et al., "Simple Baselines for Image Restoration", ECCV 2022):

* ``intro``: ``3 x 3`` convolution to ``width`` channels; ``ending``: ``3 x 3`` convolution back to the image;
  the output is ``ending(features) + input`` (global residual, no output nonlinearity).
* Four encoder stages of ``(2, 2, 4, 8)`` blocks, each followed by a ``2 x 2`` convolution of stride 2 that
  doubles the channels; ``12`` middle blocks; four decoder stages of ``(2, 2, 2, 2)`` blocks, each preceded by
  a bias-free ``1 x 1`` convolution to twice the channels, a pixel shuffle of factor 2, and the addition of the
  encoder output of the same resolution.
* Block with ``c`` channels, input ``x``:

  .. math::
      y = x + \beta \odot \mathrm{conv3}\big(g \cdot \mathrm{sca}(g)\big), \quad
      g = \mathrm{gate}(\mathrm{conv2}(\mathrm{conv1}(\mathrm{norm1}(x)))), \qquad
      \mathrm{out} = y + \gamma \odot \mathrm{conv5}(\mathrm{gate}(\mathrm{conv4}(\mathrm{norm2}(y))))

  with ``conv1``: ``1 x 1`` to ``2c``; ``conv2``: depthwise ``3 x 3``; ``gate``: the product of the two halves
  of the channels; ``sca``: a ``1 x 1`` convolution of the spatial mean (a per-channel factor); ``conv3``,
  ``conv5``: ``1 x 1`` to ``c``; ``conv4``: ``1 x 1`` to ``2c``; ``beta`` and ``gamma`` per channel, zero at
  initialization.  Every convolution except those of the upsampling has a bias.
* Normalization (72 sites): over the channels at each pixel,
  :math:`n = (x - \bar x) / \sqrt{\mathrm{var} + \epsilon}` with the biased variance and
  :math:`\epsilon = 10^{-6}`, then a learnable gain and shift per channel, :math:`w \odot n + b`.
* Inputs whose sides are not multiples of 16 are zero-padded at the bottom and right and the output is cropped.

**Feature down-scaling** (``feature_down_scaling=True``): the input of ``intro`` is multiplied by
``input_scale`` (the residual addition keeps the unscaled input), and every normalization applies the fixed
factor :math:`f(C) = \min(1, m / (\sqrt{c}\sqrt{C}))` *before* its gain and shift,
:math:`w \odot (f \cdot n) + b`.  No parameter is added.  In training the factor enters with the division by
the deviation, :math:`f n = (x - \bar x) \cdot (f / \sqrt{\mathrm{var} + \epsilon})`, so the scaled layer runs the
same number of operations on feature maps as the unscaled one.  In evaluation mode the factor is folded into
the gain, :math:`(f w) \odot n + b`.  The two forms are the same function up to rounding.

The gradient of the normalization is written out (one autograd function per site, as in the reference), which
keeps one normalized map per site instead of every intermediate.  With :math:`g = w f \cdot \partial L/\partial y`
and means over the channels,

.. math::
    \frac{\partial L}{\partial x} = \frac{g - \overline{g} - n\,\overline{g\,n}}{\sqrt{\mathrm{var} + \epsilon}},
    \qquad \frac{\partial L}{\partial w} = f \sum \frac{\partial L}{\partial y}\, n,
    \qquad \frac{\partial L}{\partial b} = \sum \frac{\partial L}{\partial y}.

The stored map is :math:`n`, or :math:`f n` in the training form, where :math:`n\,\overline{g\,n}` is computed as
:math:`(f n)\,\overline{g\,(f n)} / f^2`.

Tensors are NCHW.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .euclidean import feature_scale_factor

__all__ = ["REFERENCE_COMMIT", "REFERENCE_LICENCE", "ChannelLayerNorm2d", "NAFBlock", "NAFNetBody", "NAFNetSpec"]

REFERENCE_REPOSITORY = "https://github.com/megvii-research/NAFNet"
REFERENCE_COMMIT = "2b4af71ebe098a92a75910c233a3965a3e93ede4"
REFERENCE_LICENCE = "MIT"


@dataclass(frozen=True)
class NAFNetSpec:
    """NAFNet arm.  The defaults are the reference configuration ``NAFNet-SIDD-width32`` with one image channel."""

    family: str = "nafnet"
    in_channels: int = 1
    out_channels: int = 1
    width: int = 32
    enc_blk_nums: tuple[int, ...] = (2, 2, 4, 8)
    middle_blk_num: int = 12
    dec_blk_nums: tuple[int, ...] = (2, 2, 2, 2)
    layer_norm_eps: float = 1e-6
    # constants of the feature down-scaling, those of the first study
    feature_down_scaling: bool = False
    input_scale: float = 0.1
    curvature: float = 0.1
    max_radial_argument: float = 1.0
    # initialization of the reference implementation, drawn explicitly (``models.init.init_nafnet_``)
    initialization: str = "reference_uniform"
    residual_output: bool = False  # the body already adds its input; the generator applies no further map
    reference_commit: str = REFERENCE_COMMIT

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class _ChannelLayerNormFunction(torch.autograd.Function):
    """``weight * (factor * n) + bias`` (``fold``: ``(factor * weight) * n + bias``) with the gradient written out."""

    @staticmethod
    def forward(ctx, inputs, weight, bias, eps, factor, fold):
        mean = inputs.mean(dim=1, keepdim=True)
        centered = inputs - mean
        deviation = (centered.pow(2).mean(dim=1, keepdim=True) + eps).sqrt()
        shape = (1, -1, 1, 1)
        ctx.factor = factor
        if factor == 1.0 or fold:
            normalized = centered / deviation
            ctx.stored_scale = 1.0  # the stored map is n
            ctx.save_for_backward(normalized, deviation, weight)
            gain = weight if factor == 1.0 else factor * weight
            return gain.view(shape) * normalized + bias.view(shape)
        scaled = centered * (factor / deviation)
        ctx.stored_scale = factor  # the stored map is f n
        ctx.save_for_backward(scaled, deviation, weight)
        return weight.view(shape) * scaled + bias.view(shape)

    @staticmethod
    def backward(ctx, grad_output):
        stored, deviation, weight = ctx.saved_tensors
        flowing = grad_output * (ctx.factor * weight).view(1, -1, 1, 1)
        projection = (flowing * stored).mean(dim=1, keepdim=True) * (1.0 / ctx.stored_scale**2)
        grad_inputs = (flowing - flowing.mean(dim=1, keepdim=True) - stored * projection) / deviation
        grad_weight = (ctx.factor / ctx.stored_scale) * (grad_output * stored).sum(dim=(0, 2, 3))
        grad_bias = grad_output.sum(dim=(0, 2, 3))
        return grad_inputs, grad_weight, grad_bias, None, None, None


class ChannelLayerNorm2d(nn.Module):
    """Normalization over the channels at each pixel with gain and shift; ``factor`` acts before them."""

    def __init__(self, channels: int, eps: float = 1e-6, factor: float = 1.0, device=None, dtype=None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels, device=device, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(channels, device=device, dtype=dtype))
        self.eps = float(eps)
        self.factor = float(factor)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return _ChannelLayerNormFunction.apply(inputs, self.weight, self.bias, self.eps, self.factor, not self.training)

    def extra_repr(self) -> str:
        return f"{self.weight.numel()}, eps={self.eps}, factor={self.factor:.6g}"


class NAFBlock(nn.Module):
    def __init__(self, channels: int, eps: float, factor: float, device=None, dtype=None) -> None:
        super().__init__()
        options = {"device": device, "dtype": dtype}
        wide = 2 * channels
        self.conv1 = nn.Conv2d(channels, wide, 1, **options)
        self.conv2 = nn.Conv2d(wide, wide, 3, padding=1, groups=wide, **options)
        self.conv3 = nn.Conv2d(wide // 2, channels, 1, **options)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(wide // 2, wide // 2, 1, **options))
        self.conv4 = nn.Conv2d(channels, wide, 1, **options)
        self.conv5 = nn.Conv2d(wide // 2, channels, 1, **options)
        self.norm1 = ChannelLayerNorm2d(channels, eps, factor, **options)
        self.norm2 = ChannelLayerNorm2d(channels, eps, factor, **options)
        self.beta = nn.Parameter(torch.zeros((1, channels, 1, 1), **options))
        self.gamma = nn.Parameter(torch.zeros((1, channels, 1, 1), **options))

    @staticmethod
    def _gate(features: torch.Tensor) -> torch.Tensor:
        first, second = features.chunk(2, dim=1)
        return first * second

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self._gate(self.conv2(self.conv1(self.norm1(inputs))))
        features = self.conv3(features * self.sca(features))
        middle = inputs + features * self.beta
        features = self.conv5(self._gate(self.conv4(self.norm2(middle))))
        return middle + features * self.gamma


class NAFNetBody(nn.Module):
    """NAFNet; ``forward`` returns the restored image ``ending(features) + input`` (not clipped)."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        width: int = 32,
        enc_blk_nums: Sequence[int] = (2, 2, 4, 8),
        middle_blk_num: int = 12,
        dec_blk_nums: Sequence[int] = (2, 2, 2, 2),
        *,
        layer_norm_eps: float = 1e-6,
        feature_down_scaling: bool = False,
        input_scale: float = 0.1,
        curvature: float = 0.1,
        max_radial_argument: float = 1.0,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        if in_channels != out_channels:
            raise ValueError("the global residual needs equal input and output channels")
        if len(enc_blk_nums) != len(dec_blk_nums):
            raise ValueError("encoder and decoder need the same number of stages")
        options = {"device": device, "dtype": dtype}
        self.feature_down_scaling = bool(feature_down_scaling)
        self.input_scale = float(input_scale) if self.feature_down_scaling else 1.0
        self.curvature = float(curvature)
        self.max_radial_argument = float(max_radial_argument)
        self.eps = float(layer_norm_eps)

        def blocks(channels: int, count: int) -> nn.Sequential:
            factor = self.norm_factor(channels)
            return nn.Sequential(*[NAFBlock(channels, self.eps, factor, **options) for _ in range(count)])

        self.intro = nn.Conv2d(in_channels, width, 3, padding=1, **options)
        self.ending = nn.Conv2d(width, out_channels, 3, padding=1, **options)
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        channels = width
        for count in enc_blk_nums:
            self.encoders.append(blocks(channels, count))
            self.downs.append(nn.Conv2d(channels, 2 * channels, 2, 2, **options))
            channels *= 2
        self.middle_blks = blocks(channels, middle_blk_num)
        for count in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(channels, 2 * channels, 1, bias=False, **options), nn.PixelShuffle(2)))
            channels //= 2
            self.decoders.append(blocks(channels, count))
        self.padder_size = 2 ** len(self.encoders)

    def norm_factor(self, channels: int) -> float:
        """The fixed factor of a ``channels``-channel normalization (one without the down-scaling)."""

        if not self.feature_down_scaling:
            return 1.0
        return feature_scale_factor(channels, self.curvature, self.max_radial_argument)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        height, width = image.shape[2:]
        pad_height = (self.padder_size - height % self.padder_size) % self.padder_size
        pad_width = (self.padder_size - width % self.padder_size) % self.padder_size
        padded = F.pad(image, (0, pad_width, 0, pad_height)) if (pad_height or pad_width) else image
        features = self.intro(padded if self.input_scale == 1.0 else self.input_scale * padded)
        skips = []
        for encoder, down in zip(self.encoders, self.downs, strict=True):
            features = encoder(features)
            skips.append(features)
            features = down(features)
        features = self.middle_blks(features)
        for decoder, up, skip in zip(self.decoders, self.ups, reversed(skips), strict=True):
            features = decoder(up(features) + skip)
        restored = self.ending(features) + padded
        return restored[:, :, :height, :width]

    def normalizations(self) -> list[tuple[str, ChannelLayerNorm2d]]:
        """Every normalization with its label (the module path), in forward order."""

        return [(name, module) for name, module in self._forward_ordered() if isinstance(module, ChannelLayerNorm2d)]

    def convolutions(self) -> list[tuple[str, nn.Conv2d]]:
        """Every convolution with its label (the module path), in forward order."""

        return [(name, module) for name, module in self._forward_ordered() if isinstance(module, nn.Conv2d)]

    def _forward_ordered(self) -> list[tuple[str, nn.Module]]:
        def block(prefix: str, module: NAFBlock) -> list[tuple[str, nn.Module]]:
            names = ("norm1", "conv1", "conv2", "sca.1", "conv3", "norm2", "conv4", "conv5")
            return [(f"{prefix}.{name}", module.get_submodule(name)) for name in names]

        items: list[tuple[str, nn.Module]] = [("intro", self.intro)]
        for stage, (encoder, down) in enumerate(zip(self.encoders, self.downs, strict=True)):
            for index, module in enumerate(encoder):
                items += block(f"encoders.{stage}.{index}", module)
            items.append((f"downs.{stage}", down))
        for index, module in enumerate(self.middle_blks):
            items += block(f"middle_blks.{index}", module)
        for stage, (decoder, up) in enumerate(zip(self.decoders, self.ups, strict=True)):
            items.append((f"ups.{stage}.0", up[0]))
            for index, module in enumerate(decoder):
                items += block(f"decoders.{stage}.{index}", module)
        items.append(("ending", self.ending))
        return items
