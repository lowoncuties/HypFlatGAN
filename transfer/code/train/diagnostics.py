r"""Stored quantities of the pilot protocol (``pilot/protocol_pilot_v1.md``, section 9).

All quantities are measured on the averaged generator, in evaluation mode, on a fixed probe batch (the central
crops of the first validation images of the dataset in manifest order, inputs at the trained level).  A row of
``diagnostics.csv`` is ``checkpoint, quantity, site, band, value``.

Per layer (``site`` = name of the layer; ``band`` empty)
    ``activation_rms``   root mean square of the map that leaves a normalization, after the fixed factor where
                         there is one and before the activation (NAFNet: after gain and shift, which belong to
                         its normalization layer)
    ``gain``, ``shift``  NAFNet: root mean square over the channels of :math:`f \cdot w` and of :math:`b`
    ``bias_to_kernel``   per convolution, :math:`\lVert b\rVert_2 / \lVert W\rVert_F` (hyperbolic family: the
                         offset in place of the bias)
    ``bias_share``       root mean square of the additive term divided by that of the term it is added to.
                         Convolution: the bias against the convolution output without bias.  NAFNet
                         normalization: the shift against :math:`f w \odot n`.  Flat and hyperbolic network: the
                         layer output with its offsets minus the output with zero offsets, against the latter
                         (at R = 0 this is the tied bias against the linear term)
    ``feature_radius``   flat and hyperbolic network: norm over the channels of the origin-tangent vector that
                         enters a convolution, the argument of its curvature nonlinearity; sites
                         ``<layer>:mean`` and ``<layer>:p95`` are the mean and the 95th percentile over pixels

End to end (``site`` = ``end_to_end``, or ``end_to_end:<level>`` for the ladder; ``band`` = a band or ``total``)
    ``noise_gain``       power of :math:`G(x + n) - G(x)` divided by the power of :math:`n`, with :math:`n`
                         white Gaussian noise of sigma = 2 grey levels from a fixed generator; the perturbed
                         input is not clipped
    ``ladder_gain``      power of :math:`G(x_\ell) - G(x_1)` divided by the power of :math:`x_\ell - x_1`,
                         with :math:`x_1` the trained-level input of a test image and :math:`x_\ell` its input
                         at a harder level (first realization); no reference image is used

Bands are rings of radial frequency :math:`\sqrt{f_y^2 + f_x^2}` in cycles per pixel: 1/32-1/16, 1/16-1/8,
1/8-1/4 (lower edge included, upper excluded) and 1/4-1/2 (both included); ``total`` takes all frequencies, the
constant term and the corners beyond 1/2 included.  Powers are summed over the images of the probe batch
before the ratio is taken.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BANDS = (("1/32-1/16", 1 / 32, 1 / 16), ("1/16-1/8", 1 / 16, 1 / 8), ("1/8-1/4", 1 / 8, 1 / 4), ("1/4-1/2", 1 / 4, 1 / 2))
NOISE_SIGMA_8BIT = 2.0
NOISE_SEED = 20261125
RADIUS_PERCENTILE = 0.95


def rms(values: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(torch.square(values.double()))))


def band_power_ratios(change_out: np.ndarray, change_in: np.ndarray) -> dict[str, float]:
    """Power of ``change_out`` over the power of ``change_in`` per band and in total; arrays ``(N, H, W)``."""

    if change_out.shape != change_in.shape or change_out.ndim != 3:
        raise ValueError("two stacks of images of equal shape are required")
    power_out = np.abs(np.fft.fft2(change_out.astype(np.float64))) ** 2
    power_in = np.abs(np.fft.fft2(change_in.astype(np.float64))) ** 2
    radius = np.hypot(np.fft.fftfreq(change_out.shape[-2])[:, None], np.fft.fftfreq(change_out.shape[-1])[None, :])
    ratios: dict[str, float] = {}
    with np.errstate(invalid="ignore", divide="ignore"):  # a band without a frequency of the grid gives nan
        for index, (name, low, high) in enumerate(BANDS):
            inside = (radius >= low) & ((radius <= high) if index == len(BANDS) - 1 else (radius < high))
            ratios[name] = float(power_out[:, inside].sum() / power_in[:, inside].sum())
        ratios["total"] = float(power_out.sum() / power_in.sum())
    return ratios


def probe_noise(shape: tuple[int, ...]) -> np.ndarray:
    """The fixed white Gaussian perturbation of ``noise_gain``: sigma = 2 grey levels on the [0, 1] scale."""

    rng = np.random.Generator(np.random.PCG64(NOISE_SEED))
    return rng.normal(0.0, NOISE_SIGMA_8BIT / 255.0, size=shape).astype(np.float32)


@torch.no_grad()
def noise_gain(generator: nn.Module, images: torch.Tensor) -> dict[str, float]:
    noise = probe_noise(tuple(images.shape))
    perturbation = torch.from_numpy(noise).to(images)
    change = (generator(images + perturbation) - generator(images)).double().cpu().numpy()
    return band_power_ratios(change[:, 0], perturbation.double().cpu().numpy()[:, 0])


@torch.no_grad()
def ladder_gain(generator: nn.Module, trained: torch.Tensor, harder: torch.Tensor) -> dict[str, float]:
    change = (generator(harder) - generator(trained)).double().cpu().numpy()
    return band_power_ratios(change[:, 0], (harder - trained).double().cpu().numpy()[:, 0])


def _row(quantity: str, site: str, value: float, band: str = "") -> dict[str, object]:
    return {"quantity": quantity, "site": site, "band": band, "value": float(value)}


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0.0 else float("nan")


def _bias_to_kernel(weight: torch.Tensor, bias: torch.Tensor) -> float:
    return _ratio(float(torch.linalg.vector_norm(bias.double())), float(torch.linalg.vector_norm(weight.double())))


def _euclidean_sites(body: nn.Module, images: torch.Tensor) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    hooks = []
    for index, (label, conv) in enumerate(body.convolutions()):

        def hook(module: nn.Conv2d, inputs: tuple[torch.Tensor, ...], output: torch.Tensor, label: str = label, index: int = index) -> None:
            linear = F.conv2d(inputs[0], module.weight, None, module.stride, module.padding, module.dilation, module.groups)
            rows.append(_row("bias_to_kernel", label, _bias_to_kernel(module.weight, module.bias)))
            rows.append(_row("bias_share", label, _ratio(rms(module.bias), rms(linear))))
            if label != "output_head":
                rows.append(_row("activation_rms", label, rms(body._normalized(output, index))))

        hooks.append(conv.register_forward_hook(hook))
    try:
        body(images)
    finally:
        for handle in hooks:
            handle.remove()
    return rows


def _reduced_sites(body: nn.Module, images: torch.Tensor) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    inputs = body.layer_inputs(images)
    for label, conv in body.convolutions():
        tangent = inputs[label]
        output = body.conv_tangent(tangent, conv.weight, conv.offset)
        without = body.conv_tangent(tangent, conv.weight, torch.zeros_like(conv.offset))
        rows.append(_row("bias_to_kernel", label, _bias_to_kernel(conv.weight, conv.offset)))
        rows.append(_row("bias_share", label, _ratio(rms(output - without), rms(without))))
        if label != "output_head":
            rows.append(_row("activation_rms", label, rms(body._norm(output))))
        radius = torch.linalg.vector_norm(tangent.double(), dim=1).flatten()
        rows.append(_row("feature_radius", f"{label}:mean", float(radius.mean())))
        rows.append(_row("feature_radius", f"{label}:p95", float(torch.quantile(radius, RADIUS_PERCENTILE))))
    return rows


def _nafnet_sites(body: nn.Module, images: torch.Tensor) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    hooks = []
    for label, norm in body.normalizations():

        def norm_hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor, label: str = label) -> None:
            shift = module.bias.view(1, -1, 1, 1)
            rows.append(_row("activation_rms", label, rms(output)))
            rows.append(_row("gain", label, rms(module.factor * module.weight)))
            rows.append(_row("shift", label, rms(module.bias)))
            rows.append(_row("bias_share", label, _ratio(rms(module.bias), rms(output - shift))))

        hooks.append(norm.register_forward_hook(norm_hook))
    for label, conv in body.convolutions():
        if conv.bias is None:
            continue

        def conv_hook(module: nn.Conv2d, inputs: tuple[torch.Tensor, ...], output: torch.Tensor, label: str = label) -> None:
            linear = F.conv2d(inputs[0], module.weight, None, module.stride, module.padding, module.dilation, module.groups)
            rows.append(_row("bias_to_kernel", label, _bias_to_kernel(module.weight, module.bias)))
            rows.append(_row("bias_share", label, _ratio(rms(module.bias), rms(linear))))

        hooks.append(conv.register_forward_hook(conv_hook))
    try:
        body(images)
    finally:
        for handle in hooks:
            handle.remove()
    return rows


@torch.no_grad()
def site_quantities(generator: nn.Module, images: torch.Tensor) -> list[dict[str, object]]:
    """The per-layer rows of one generator on the probe batch (``images``: NCHW in ``[0, 1]``)."""

    family = generator.spec.family
    if family == "euclidean":
        return _euclidean_sites(generator.body, images)
    if family == "reduced":
        return _reduced_sites(generator.body, images)
    if family == "nafnet":
        return _nafnet_sites(generator.body, images)
    raise ValueError(f"no stored quantities are defined for the generator family {family!r}")


@torch.no_grad()
def checkpoint_rows(generator: nn.Module, images: torch.Tensor, checkpoint: int) -> list[dict[str, object]]:
    """All rows of one stored checkpoint: the per-layer quantities and the noise gain."""

    rows = site_quantities(generator, images)
    rows += [_row("noise_gain", "end_to_end", value, band) for band, value in noise_gain(generator, images).items()]
    return [{"checkpoint": int(checkpoint), **row} for row in rows]


@torch.no_grad()
def ladder_rows(generator: nn.Module, trained: torch.Tensor, harder: dict[str, torch.Tensor], checkpoint: int) -> list[dict[str, object]]:
    rows = []
    for level, images in harder.items():
        rows += [{"checkpoint": int(checkpoint), **_row("ladder_gain", f"end_to_end:{level}", value, band)}
                 for band, value in ladder_gain(generator, trained, images).items()]
    return rows
