"""Measurements that explain a trained generator, taken on a fixed batch of test crops.

* **Layer statistics.**  For the output of every encoder block, the bottleneck, every decoder block and the
  head: the root mean square of the activations and the per-pixel feature norm (mean, 99th percentile,
  maximum).  For the hyperbolic family the features are origin-tangent coordinates ``v``; the distance of the
  point to the origin is ``2 |v|`` and the radial argument is ``sqrt(c) |v|`` (``c`` = curvature magnitude),
  which the layer normalization bounds.
* **Bias-to-kernel scale.**  For every convolution: norm of the bias (or HNN++ offset) over the Frobenius
  norm of the kernel; for the hyperbolic family also the norm of the effective flat bias ``2 |z_k| r_k``.
* **Noise transfer per frequency band.**  A white Gaussian perturbation ``d`` of standard deviation 1/255 is
  added to the input; the gain of a band is ``sqrt(P_out / P_in)`` with ``P`` the mean power of the output
  change and of ``d`` at the radial frequencies of the band (cycles per pixel).  It is measured at the clean
  input and at the input with the strongest test noise.
"""

from __future__ import annotations

import numpy as np
import torch

BANDS = ((0.0, 1 / 16), (1 / 16, 1 / 8), (1 / 8, 1 / 4), (1 / 4, 1 / 2 + 1e-9))
PERTURBATION_SIGMA = 1.0 / 255.0
PERTURBATION_SEED = 20261124


def _stage_outputs(generator: torch.nn.Module, image: torch.Tensor) -> dict[str, torch.Tensor]:
    """Stage outputs as ``(N, C, H, W)`` tensors: Euclidean features, or origin-tangent coordinates."""

    body, family = generator.body, generator.spec.family
    result = body.forward_with_intermediates(image)
    if family == "euclidean":
        result = result[1]
        encoder, bottleneck, decoder, output = result["encoder"], result["bottleneck"], result["decoder"], result["output"]
    else:
        encoder, bottleneck, decoder, output = result.encoder, result.bottleneck, result.decoder, result.output
        if family == "hyperbolic":  # the library U-Net returns points on the ball
            manifold = body.encoder[0].manifold
            encoder = [manifold.logmap0(value, dim=1) for value in encoder]
            bottleneck = manifold.logmap0(bottleneck, dim=1)
            decoder = [manifold.logmap0(value, dim=1) for value in decoder]
    named = {f"encoder.{index}": value for index, value in enumerate(encoder)}
    named["bottleneck"] = bottleneck
    named.update({f"decoder.{index}": value for index, value in enumerate(decoder)})
    named["output"] = output
    return named


@torch.no_grad()
def layer_statistics(generator: torch.nn.Module, image: torch.Tensor) -> dict[str, dict[str, float]]:
    spec = generator.spec
    stages = _stage_outputs(generator, image)
    tangent = spec.family != "euclidean"
    curvature = 0.0
    if tangent:
        curvature = spec.curvature * (spec.radial_scale**2 if spec.family == "reduced" else 1.0)
    statistics: dict[str, dict[str, float]] = {}
    for name, value in stages.items():
        norm = torch.linalg.vector_norm(value, dim=1).flatten().double()
        entry = {
            "channels": int(value.shape[1]),
            "rms": float(torch.sqrt(torch.mean(torch.square(value.double())))),
            "norm_mean": float(norm.mean()),
            "norm_p99": float(torch.quantile(norm[:: max(1, norm.numel() // 1_000_000)], 0.99)),
            "norm_max": float(norm.max()),
        }
        if tangent and name != "output":
            entry["origin_distance_mean"] = 2.0 * entry["norm_mean"]
            entry["radial_argument_max"] = curvature**0.5 * entry["norm_max"]
        statistics[name] = entry
    statistics["_coordinates"] = {"kind": "origin-tangent" if tangent else "euclidean", "curvature_magnitude": curvature}
    return statistics


@torch.no_grad()
def bias_to_kernel(generator: torch.nn.Module) -> dict[str, dict[str, float]]:
    state = generator.body.state_dict()
    result: dict[str, dict[str, float]] = {}
    for name, weight in state.items():
        if not name.endswith(".weight") or weight.ndim != 4:
            continue
        stem = name[: -len(".weight")]
        second = state.get(f"{stem}.bias", state.get(f"{stem}.offset"))
        if second is None:
            continue
        kernel_norm = float(torch.linalg.vector_norm(weight.double()))
        entry = {"kernel_norm": kernel_norm, "bias_norm": float(torch.linalg.vector_norm(second.double())),
                 "ratio": float(torch.linalg.vector_norm(second.double())) / kernel_norm if kernel_norm > 0 else float("nan"),
                 "kind": "offset" if f"{stem}.offset" in state else "bias"}
        if entry["kind"] == "offset":
            row_norm = torch.linalg.vector_norm(weight.double().flatten(1), dim=1)
            entry["effective_flat_bias_norm"] = float(torch.linalg.vector_norm(2.0 * row_norm * second.double()))
        result[stem] = entry
    return result


def band_power(field: np.ndarray) -> list[float]:
    """Mean spectral power of ``field`` ``(N, H, W)`` in each band of radial frequency."""

    spectrum = np.abs(np.fft.fft2(field.astype(np.float64), norm="ortho")) ** 2
    fy = np.fft.fftfreq(field.shape[-2])[:, None]
    fx = np.fft.fftfreq(field.shape[-1])[None, :]
    radius = np.sqrt(fy**2 + fx**2)
    return [float(spectrum[..., (radius >= low) & (radius < high)].mean()) for low, high in BANDS]


@torch.no_grad()
def noise_transfer(generator: torch.nn.Module, image: torch.Tensor) -> dict[str, object]:
    rng = np.random.Generator(np.random.PCG64(PERTURBATION_SEED))
    perturbation = rng.normal(0.0, PERTURBATION_SIGMA, size=tuple(image.shape)).astype(np.float32)
    delta = torch.from_numpy(perturbation).to(image.device)
    change = (generator(image + delta) - generator(image)).cpu().numpy()[:, 0]
    power_out, power_in = band_power(change), band_power(perturbation[:, 0])
    return {
        "bands_cycles_per_pixel": [list(band) for band in BANDS],
        "gain_per_band": [float(np.sqrt(out / inp)) for out, inp in zip(power_out, power_in, strict=True)],
        "gain_total": float(np.linalg.norm(change.astype(np.float64)) / np.linalg.norm(perturbation.astype(np.float64))),
        "perturbation_sigma": PERTURBATION_SIGMA,
    }


def probe(generator: torch.nn.Module, clean: torch.Tensor, noisy: torch.Tensor) -> dict[str, object]:
    return {
        "layer_statistics": {"clean": layer_statistics(generator, clean), "noisy": layer_statistics(generator, noisy)},
        "bias_to_kernel": bias_to_kernel(generator),
        "noise_transfer": {"clean": noise_transfer(generator, clean), "noisy": noise_transfer(generator, noisy)},
    }
