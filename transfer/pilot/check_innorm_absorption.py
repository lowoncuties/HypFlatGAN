"""Structural check behind the mechanism test: where the feature down-scaling is absorbed, and where it acts.

The pilot's U-Net pair differs in the normalization only (`code/models/euclidean.py`, loaded from its file).

Claim 1 (predicted null, arms 7 and 8). With instance normalization and normalization epsilon 0, the scaled
U-Net equals the unscaled U-Net whose kernels are re-scaled at two kinds of places only:
  - the first convolution of every decoder block: the channels that come from the deeper level are multiplied
    by f(C_deep) and the channels of the skip by f(C_skip);
  - the 1 x 1 head: multiplied by f(C_first).
Inside the blocks nothing changes: the next normalization removes the constant factor and the convolution bias.

Claim 2 (where the scaling acts, arms 5 and 6). With normalization over the channels at each pixel the same
re-scaling does not reproduce the scaled network, because the convolution biases survive the normalization.
With all biases set to zero it does: the additive terms are what the scaling acts on.

Double precision, random parameters, CPU. The script also reports the deviation of claim 1 with the default
epsilon, and negative controls (unscaled network without the re-scaled kernels).

    python pilot/check_innorm_absorption.py            # run from when-curvature-helps/
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import torch

FEATURES = (32, 64, 128, 256, 256)


def load_module():
    path = Path(__file__).resolve().parents[1] / "code" / "models" / "euclidean.py"
    spec = importlib.util.spec_from_file_location("pilot_euclidean", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["pilot_euclidean"] = module
    spec.loader.exec_module(module)
    return module


def build(module, normalization: str, scaled: bool, eps: float):
    return module.ControlEuclideanUNet(1, 1, FEATURES, normalization=normalization, feature_down_scaling=scaled,
                                       layer_norm_eps=eps, dtype=torch.float64)


def rescaled_copy(module, normalization: str, scaled_net, eps: float):
    """The unscaled network with the re-scaled kernels of claim 1, and the list of those kernels."""
    plain = build(module, normalization, False, eps)
    plain.load_state_dict(scaled_net.state_dict())
    factor = lambda channels: module.feature_scale_factor(channels, 0.1, 1.0)
    changed = []
    deep = FEATURES[-1]
    with torch.no_grad():
        for i, level in enumerate(range(len(FEATURES) - 2, -1, -1)):
            kernel = plain.decoder[i].first.weight
            kernel[:, :deep] *= factor(deep)
            kernel[:, deep:] *= factor(FEATURES[level])
            changed.append({"kernel": f"decoder.{i}.first", "deep_channels": deep, "deep_factor": factor(deep),
                            "skip_channels": FEATURES[level], "skip_factor": factor(FEATURES[level])})
            deep = FEATURES[level]
        plain.head.weight *= factor(FEATURES[0])
        changed.append({"kernel": "head", "factor": factor(FEATURES[0])})
    return plain, changed


def compare(module, normalization: str, eps: float, image: torch.Tensor, zero_biases: bool) -> tuple[dict, list]:
    scaled = build(module, normalization, True, eps)
    with torch.no_grad():
        for name, parameter in scaled.named_parameters():      # random kernels and non-zero biases
            parameter.copy_(torch.randn_like(parameter) * 0.2)
            if zero_biases and name.endswith("bias"):
                parameter.zero_()
    plain, changed = rescaled_copy(module, normalization, scaled, eps)
    untouched = build(module, normalization, False, eps)
    untouched.load_state_dict(scaled.state_dict())
    with torch.no_grad():
        a, b, c = scaled(image), plain(image), untouched(image)
    size = float(a.abs().max())
    return {"output_max_abs": size,
            "scaled_vs_rescaled_unscaled_relative": float((a - b).abs().max() / size),
            "negative_control_same_kernels_relative": float((a - c).abs().max() / size),
            "finite": bool(torch.isfinite(a).all() and torch.isfinite(b).all())}, changed


def main() -> None:
    torch.manual_seed(20261124)
    module = load_module()
    image = torch.rand(2, 1, 96, 80, dtype=torch.float64)
    report = {"features": FEATURES, "input_shape": list(image.shape), "dtype": "float64"}
    report["instance_eps_0"], report["rescaled_kernels"] = compare(module, "instance", 0.0, image, False)
    report["instance_eps_default_1e-5"], _ = compare(module, "instance", 1e-5, image, False)
    report["layer_eps_0_with_biases"], _ = compare(module, "layer", 0.0, image, False)
    report["layer_eps_0_biases_zero"], _ = compare(module, "layer", 0.0, image, True)
    absorbed = lambda key: bool(report[key]["finite"] and report[key]["scaled_vs_rescaled_unscaled_relative"] < 1e-9)
    report["claim_1_instance_normalization_absorbs"] = absorbed("instance_eps_0")
    report["claim_2_layer_normalization_does_not_absorb"] = bool(
        report["layer_eps_0_with_biases"]["finite"]
        and report["layer_eps_0_with_biases"]["scaled_vs_rescaled_unscaled_relative"] > 1e-3)
    report["claim_2_absorbed_once_biases_are_zero"] = absorbed("layer_eps_0_biases_zero")
    print(json.dumps(report, indent=2))
    if not (report["claim_1_instance_normalization_absorbs"] and report["claim_2_layer_normalization_does_not_absorb"]
            and report["claim_2_absorbed_once_biases_are_zero"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
