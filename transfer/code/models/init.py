r"""Initializations of the first study, written out explicitly.

Nothing here relies on a PyTorch default.

* **Euclidean generators**: every kernel :math:`\sim\mathcal N(0, 2/\text{fan\_in})` with
  :math:`\text{fan\_in} = k_h k_w C_\text{in}` (ReLU Kaiming normal), biases zero; affine scales one and shifts
  zero; with a residual output the head kernel and bias are zero.
* **Hyperbolic generators** (original and reduced form): every kernel
  :math:`\sim\mathcal N(0, w^2/\text{fan\_in})` with the configured weight scale :math:`w = \sqrt 2`; offsets
  :math:`\sim\mathcal N(0, o^2)` with the configured offset scale :math:`o = 0`, that is zero.
* **Calibrated initialization** of the hyperbolic generators: one pass of the *uncalibrated* hyperbolic
  network on a batch of real training crops records the input of every HNN++ convolution; each kernel is then
  multiplied by the scale :math:`s` that makes the layer keep the mean squared distance to the origin of that
  recorded input, :math:`g(s) = \overline{d(0, f_{sZ}(x))^2} - \overline{d(0, x)^2} = 0`, found by Newton's
  method from :math:`s = 1`.  The inputs are recorded once, before any rescaling, as in the first study.  The
  network is evaluated in its reduced form at :math:`R = 1`, where the distance to the origin of a point is
  twice the norm of its origin-tangent coordinate.  The reduced form at any :math:`R` and HypTorch's
  hyperbolic U-Net start from the calibrated parameters.
* **Euclidean calibration** (the calibrated Euclidean control): the same idea in closed form.  With zero
  biases a convolution is linear in its kernel scale :math:`s`, so
  :math:`s = \sqrt{\overline{\lVert x\rVert^2} / \overline{\lVert W x\rVert^2}}` per layer, again with the
  layer inputs of the uncalibrated network.
* **Discriminator**: Glorot-uniform kernels (limit :math:`\sqrt{6/(\text{fan\_in}+\text{fan\_out})}` with the
  receptive field in both fans), biases zero.
* **NAFNet**: the initialization of its reference implementation, which is PyTorch's convolution default:
  every kernel and every bias :math:`\sim U(-1/\sqrt{\text{fan\_in}}, 1/\sqrt{\text{fan\_in}})` with
  :math:`\text{fan\_in} = k_h k_w C_\text{in} / \text{groups}`; normalization gains one and shifts zero; the
  two branch scales of every block zero, so every block starts as the identity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from hyptorch.models.reduced import ReducedPoincareUNet

from .euclidean import ControlEuclideanUNet, feature_scale_factor, origin_aligned_resize2d
from .nafnet import NAFBlock, NAFNetBody

__all__ = [
    "LayerCalibration",
    "calibrate_euclidean_",
    "calibrate_hyperbolic_",
    "init_discriminator_",
    "init_euclidean_",
    "init_hyperbolic_",
    "init_nafnet_",
]


@dataclass(frozen=True)
class LayerCalibration:
    label: str
    scale: float
    residual: float
    target: float
    converged: bool


def _convolutions(model: nn.Module) -> list[tuple[str, nn.Module]]:
    items: list[tuple[str, nn.Module]] = []
    for index, block in enumerate(model.encoder):
        items += [(f"encoder.{index}.first", block.first), (f"encoder.{index}.second", block.second)]
    items += [("bottleneck.first", model.bottleneck.first), ("bottleneck.second", model.bottleneck.second)]
    for index, block in enumerate(model.decoder):
        items += [(f"decoder.{index}.first", block.first), (f"decoder.{index}.second", block.second)]
    items.append(("output_head", model.head))
    return items


@torch.no_grad()
def init_euclidean_(model: ControlEuclideanUNet, generator: torch.Generator, *, zero_head: bool = False) -> None:
    """ReLU Kaiming-normal kernels and zero biases, drawn on the CPU from ``generator`` in forward order."""

    for _, conv in _convolutions(model):
        out_channels, in_channels, kernel_height, kernel_width = conv.weight.shape
        fan_in = kernel_height * kernel_width * in_channels
        sample = torch.randn(conv.weight.shape, generator=generator, dtype=torch.float64)
        conv.weight.copy_((math.sqrt(2.0 / fan_in) * sample).to(conv.weight))
        conv.bias.zero_()
    if getattr(model, "affine", False):
        for scale in model.gamma:
            scale.fill_(1.0)
        for shift in model.beta:
            shift.zero_()
    if zero_head:
        model.head.weight.zero_()
        model.head.bias.zero_()


@torch.no_grad()
def init_hyperbolic_(model: nn.Module, generator: torch.Generator, *, weight_scale: float = math.sqrt(2.0), offset_scale: float = 0.0) -> None:
    """Normal kernels with standard deviation ``weight_scale / sqrt(fan_in)``; normal offsets times ``offset_scale``.

    Works for :class:`hyptorch.models.PoincareUNet` and for the reduced form (same parameter names).
    """

    for _, conv in _convolutions(model):
        out_channels, in_channels, kernel_height, kernel_width = conv.weight.shape
        fan_in = kernel_height * kernel_width * in_channels
        sample = torch.randn(conv.weight.shape, generator=generator, dtype=torch.float64)
        conv.weight.copy_(((weight_scale / math.sqrt(fan_in)) * sample).to(conv.weight))
        offset = torch.randn(conv.offset.shape, generator=generator, dtype=torch.float64)
        conv.offset.copy_((offset_scale * offset).to(conv.offset))


@torch.no_grad()
def init_discriminator_(model: nn.Module, generator: torch.Generator) -> None:
    """Glorot-uniform kernels and zero biases for the Euclidean conditional PatchGAN."""

    for module in list(model.blocks) + [model.score_head]:
        out_channels, in_channels, kernel_height, kernel_width = module.weight.shape
        field = kernel_height * kernel_width
        limit = math.sqrt(6.0 / (field * in_channels + field * out_channels))
        sample = torch.rand(module.weight.shape, generator=generator, dtype=torch.float64)
        module.weight.copy_(((2.0 * sample - 1.0) * limit).to(module.weight))
        module.bias.zero_()


@torch.no_grad()
def init_nafnet_(model: NAFNetBody, generator: torch.Generator) -> None:
    """Uniform kernels and biases with limit ``1 / sqrt(fan_in)``, drawn on the CPU in forward order."""

    for _, conv in model.convolutions():
        _, in_channels_per_group, kernel_height, kernel_width = conv.weight.shape
        limit = 1.0 / math.sqrt(kernel_height * kernel_width * in_channels_per_group)
        sample = torch.rand(conv.weight.shape, generator=generator, dtype=torch.float64)
        conv.weight.copy_(((2.0 * sample - 1.0) * limit).to(conv.weight))
        if conv.bias is not None:
            sample = torch.rand(conv.bias.shape, generator=generator, dtype=torch.float64)
            conv.bias.copy_(((2.0 * sample - 1.0) * limit).to(conv.bias))
    for _, norm in model.normalizations():
        norm.weight.fill_(1.0)
        norm.bias.zero_()
    for module in model.modules():
        if isinstance(module, NAFBlock):
            module.beta.zero_()
            module.gamma.zero_()


MIN_SCALE = 2.0**-8
MAX_SCALE = 2.0**8


def calibrate_hyperbolic_(
    model: ReducedPoincareUNet, images: torch.Tensor, *, max_steps: int = 8, rtol: float | None = None, max_backtracks: int = 4
) -> list[LayerCalibration]:
    """Calibrated initialization with the layer inputs of the uncalibrated network (first study's policy).

    ``model`` is the hyperbolic generator in its reduced form at ``radial_scale=1`` and ``images`` a batch of
    real training crops, NCHW in ``[0, 1]``.  Kernels are rescaled in place; offsets are unchanged.  Newton's
    method runs for at most ``max_steps`` accepted updates inside ``[2**-8, 2**8]``; an update that is not
    finite, leaves the interval or does not reduce ``|g|`` is halved up to ``max_backtracks`` times.  A layer
    has converged when ``|g| <= rtol * target`` with ``rtol = 64 eps`` by default.
    """

    if not isinstance(model, ReducedPoincareUNet) or model.radial_scale != 1.0:
        raise TypeError("the calibration runs on the reduced form of the hyperbolic generator at radial_scale = 1")
    with torch.no_grad():
        inputs = {label: value.detach().clone() for label, value in model.layer_inputs(images).items()}
    reports: list[LayerCalibration] = []
    for label, conv in model.convolutions():
        tangent = inputs[label]
        weight, offset = conv.weight.detach(), conv.offset.detach()
        relative = 64.0 * torch.finfo(weight.dtype).eps if rtol is None else float(rtol)
        target = float(4.0 * torch.mean(torch.sum(torch.square(tangent), dim=1)))

        def residual(scale: torch.Tensor) -> torch.Tensor:
            output = model.conv_tangent(tangent, scale * weight, offset)
            return 4.0 * torch.mean(torch.sum(torch.square(output), dim=1)) - target

        def evaluate(value: float) -> tuple[float, float]:
            scale = torch.tensor(value, dtype=weight.dtype, device=weight.device, requires_grad=True)
            with torch.enable_grad():
                g = residual(scale)
                (derivative,) = torch.autograd.grad(g, scale)
            return float(g), float(derivative)

        scale = 1.0
        g, derivative = evaluate(scale)
        for _ in range(max_steps):
            if abs(g) <= relative * target or not math.isfinite(g) or derivative == 0.0 or not math.isfinite(derivative):
                break
            step = -g / derivative
            accepted = False
            for _ in range(max_backtracks + 1):
                candidate = scale + step
                if math.isfinite(candidate) and MIN_SCALE <= candidate <= MAX_SCALE:
                    candidate_g, candidate_derivative = evaluate(candidate)
                    if math.isfinite(candidate_g) and abs(candidate_g) < abs(g):
                        scale, g, derivative, accepted = candidate, candidate_g, candidate_derivative, True
                        break
                step *= 0.5
            if not accepted:
                break
        with torch.no_grad():
            conv.weight.mul_(scale)
        reports.append(LayerCalibration(label, scale, g, target, abs(g) <= relative * target))
    return reports


@torch.no_grad()
def calibrate_euclidean_(model: ControlEuclideanUNet, images: torch.Tensor) -> list[LayerCalibration]:
    """Closed-form Euclidean calibration with the layer inputs of the uncalibrated network."""

    if model.normalization != "layer" or model.affine:
        raise ValueError("the Euclidean calibration is defined for the non-affine layer-normalized generator")
    records: list[tuple[str, nn.Conv2d, torch.Tensor]] = []

    def normalize(features: torch.Tensor) -> torch.Tensor:
        moved = features.movedim(1, -1)
        normalized = F.layer_norm(moved, moved.shape[-1:], eps=model.eps).movedim(-1, 1)
        if model.feature_down_scaling:
            normalized = normalized * feature_scale_factor(features.shape[1], model.curvature, model.max_radial_argument)
        return F.relu(normalized)

    def block(label: str, module: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        records.append((f"{label}.first", module.first, inputs))
        features = normalize(module.first(inputs))
        records.append((f"{label}.second", module.second, features))
        return normalize(module.second(features))

    features = images if model.input_scale == 1.0 else model.input_scale * images
    encoder = []
    for index, module in enumerate(model.encoder):
        features = block(f"encoder.{index}", module, features)
        encoder.append(features)
        features = F.avg_pool2d(features, 2)
    features = block("bottleneck", model.bottleneck, features)
    for index, (module, skip) in enumerate(zip(model.decoder, reversed(encoder), strict=True)):
        features = origin_aligned_resize2d(features, tuple(skip.shape[2:4]))
        features = block(f"decoder.{index}", module, torch.cat((features, skip), dim=1))
    records.append(("output_head", model.head, features))

    def mean_squared_norm(array: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sum(torch.square(array), dim=1))

    reports: list[LayerCalibration] = []
    for label, conv, layer_inputs in records:
        if bool(torch.any(conv.bias != 0.0)):
            raise ValueError(f"{label}: the Euclidean calibration requires zero biases")
        target = mean_squared_norm(layer_inputs)
        output = mean_squared_norm(conv(layer_inputs))
        scale = torch.sqrt(target / output)
        conv.weight.mul_(scale.to(conv.weight.dtype))
        residual = mean_squared_norm(conv(layer_inputs)) - target
        reports.append(LayerCalibration(label, float(scale), float(residual), float(target), bool(torch.isfinite(scale))))
    return reports
