"""Arms of the study: one specification per generator, and the builders.

A generator maps an image in ``[0, 1]`` (NCHW) to an image in ``[0, 1]``: ``sigmoid(body(x))``, or
``clip(x + body(x), 0, 1)`` with a residual output.  The discriminator is the Euclidean conditional PatchGAN
of the first study for every arm.

Arm names
---------
``ee``        matched Euclidean generator (per-pixel layer normalization)
``he``        hyperbolic generator, HypTorch's implementation of the HNN++ U-Net
``c1``        hyperbolic generator in the reduced form (knob R = 1)
``c0``        flat network (knob R = 0): bias tie, feature down-scaling, calibrated initialization
``c0p5``, ``c2``   knob R = 0.5 and R = 2
``ee_scal``   ``ee`` with the feature down-scaling only
``ee_calib``  ``ee`` with the Euclidean calibrated initialization only
``ee_std``    ``ee`` with affine layer normalization and a residual output
``conv``      conventional Euclidean U-Net: instance normalization
``conv_scal`` ``conv`` with the feature down-scaling
``flat_*``    flat network with properties removed; the name lists the properties it keeps
              (``tie``, ``scal``, ``calib``), ``flat_none`` keeps none
``nafnet``    NAFNet at width 32 (reference configuration, one channel); its body returns the image
``nafnetscal``  ``nafnet`` with the feature down-scaling inside its normalization layers

Arm tags of the pilot protocol (``PILOT_ARMS``): ``nafnet``, ``nafnetscal``, ``nafnetaug``, ``nafnetscalaug``
(the two NAFNet arms trained with Gaussian input noise), ``lnunet`` (= ``ee``), ``lnunetscal`` (= ``ee_scal``),
``innorm`` (= ``conv``), ``innormscal`` (= ``conv_scal``), ``r0`` (= ``c0``) and ``r1reduced`` (= ``c1``).  Every
tag is also a key of ``ARMS`` with the specification of its model.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import torch
import torch.nn as nn

from hyptorch import PoincareBall
from hyptorch.models import EuclideanConditionalPatchGAN, PoincareUNet
from hyptorch.models.reduced import ReducedPoincareUNet, free_bias_

from .euclidean import ControlEuclideanUNet
from .init import (
    calibrate_euclidean_,
    calibrate_hyperbolic_,
    init_discriminator_,
    init_euclidean_,
    init_hyperbolic_,
    init_nafnet_,
)
from .nafnet import NAFNetBody, NAFNetSpec

__all__ = ["ARMS", "PILOT_ARMS", "GeneratorSpec", "ImageGenerator", "NAFNetSpec", "build_discriminator", "build_generator",
           "parameter_count"]

FEATURES = (32, 64, 128, 256, 256)


@dataclass(frozen=True)
class GeneratorSpec:
    family: str  # "euclidean", "hyperbolic" (HypTorch layers) or "reduced" (knob family)
    in_channels: int = 1
    out_channels: int = 1
    features: tuple[int, ...] = FEATURES
    kernel_size: int = 3
    layer_norm_eps: float = 1e-5
    # constants shared by the hyperbolic family and the feature down-scaling
    curvature: float = 0.1
    max_radial_argument: float = 1.0
    input_tangent_scale: float = 0.1
    weight_scale: float = math.sqrt(2.0)
    offset_scale: float = 0.0
    # knob family
    radial_scale: float = 1.0
    bias_tie: bool = True
    feature_down_scaling: bool = True  # for "euclidean": False unless stated
    # initialization: "calibrated" or "kaiming"
    initialization: str = "calibrated"
    calibration_batch_size: int = 8
    calibration_max_steps: int = 8
    # Euclidean options
    normalization: str = "layer"
    layer_norm_affine: bool = False
    residual_output: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_E = GeneratorSpec(family="euclidean", feature_down_scaling=False, initialization="kaiming")
_R = GeneratorSpec(family="reduced")

ARMS: dict[str, GeneratorSpec | NAFNetSpec] = {
    "ee": _E,
    "he": GeneratorSpec(family="hyperbolic"),
    "c1": replace(_R, radial_scale=1.0),
    "c0": replace(_R, radial_scale=0.0),
    "c0p5": replace(_R, radial_scale=0.5),
    "c2": replace(_R, radial_scale=2.0),
    "ee_scal": replace(_E, feature_down_scaling=True),
    "ee_calib": replace(_E, initialization="calibrated"),
    "ee_std": replace(_E, layer_norm_affine=True, residual_output=True),
    "conv": replace(_E, normalization="instance"),
    "conv_scal": replace(_E, normalization="instance", feature_down_scaling=True),
    # flat network with properties removed (first study: A1-A4, A12, A13, A23)
    "flat_scal_calib": replace(_R, radial_scale=0.0, bias_tie=False),
    "flat_tie_calib": replace(_R, radial_scale=0.0, feature_down_scaling=False),
    "flat_tie_scal": replace(_R, radial_scale=0.0, initialization="kaiming"),
    "flat_calib": replace(_R, radial_scale=0.0, bias_tie=False, feature_down_scaling=False),
    "flat_scal": replace(_R, radial_scale=0.0, bias_tie=False, initialization="kaiming"),
    "flat_tie": replace(_R, radial_scale=0.0, feature_down_scaling=False, initialization="kaiming"),
    "flat_none": replace(_R, radial_scale=0.0, bias_tie=False, feature_down_scaling=False, initialization="kaiming"),
    "nafnet": NAFNetSpec(),
    "nafnetscal": NAFNetSpec(feature_down_scaling=True),
}

# Pilot protocol, section 3: arm tag -> model in ``ARMS`` and the largest sigma (8-bit scale) of the Gaussian
# input noise used in training (0 = none).
PILOT_ARMS: dict[str, tuple[str, float]] = {
    "nafnet": ("nafnet", 0.0),
    "nafnetscal": ("nafnetscal", 0.0),
    "nafnetaug": ("nafnet", 25.0),
    "nafnetscalaug": ("nafnetscal", 25.0),
    "lnunet": ("ee", 0.0),
    "lnunetscal": ("ee_scal", 0.0),
    "innorm": ("conv", 0.0),
    "innormscal": ("conv_scal", 0.0),
    "r0": ("c0", 0.0),
    "r1reduced": ("c1", 0.0),
}
ARMS.update({tag: ARMS[model] for tag, (model, _) in PILOT_ARMS.items() if tag not in ARMS})


class ImageGenerator(nn.Module):
    """Body plus the output map; ``forward`` returns the generated image."""

    def __init__(self, body: nn.Module, spec: GeneratorSpec | NAFNetSpec) -> None:
        super().__init__()
        self.body = body
        self.spec = spec
        self.residual_output = bool(spec.residual_output)
        # NAFNet's body returns the image itself (input plus residual, as its reference trains it).
        self.body_returns_image = spec.family == "nafnet"

    def raw(self, image: torch.Tensor) -> torch.Tensor:
        return self.body(image)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        raw = self.body(image)
        if self.body_returns_image:
            return raw
        if self.residual_output:
            return torch.clamp(image + raw, 0.0, 1.0)
        return torch.sigmoid(raw)


def _body(spec: GeneratorSpec | NAFNetSpec, device=None, dtype=None) -> nn.Module:
    if spec.family == "nafnet":
        return NAFNetBody(
            spec.in_channels,
            spec.out_channels,
            spec.width,
            spec.enc_blk_nums,
            spec.middle_blk_num,
            spec.dec_blk_nums,
            layer_norm_eps=spec.layer_norm_eps,
            feature_down_scaling=spec.feature_down_scaling,
            input_scale=spec.input_scale,
            curvature=spec.curvature,
            max_radial_argument=spec.max_radial_argument,
            device=device,
            dtype=dtype,
        )
    if spec.family == "euclidean":
        return ControlEuclideanUNet(
            spec.in_channels,
            spec.out_channels,
            spec.features,
            normalization=spec.normalization,
            layer_norm_affine=spec.layer_norm_affine,
            feature_down_scaling=spec.feature_down_scaling,
            input_scale=spec.input_tangent_scale,
            curvature=spec.curvature,
            max_radial_argument=spec.max_radial_argument,
            layer_norm_eps=spec.layer_norm_eps,
            kernel_size=spec.kernel_size,
            device=device,
            dtype=dtype,
        )
    if spec.family == "hyperbolic":
        return _hyperbolic(spec, device, dtype)
    if spec.family == "reduced":
        return ReducedPoincareUNet(
            spec.in_channels,
            spec.out_channels,
            spec.features,
            curvature=spec.curvature,
            max_radial_argument=spec.max_radial_argument,
            input_tangent_scale=spec.input_tangent_scale,
            layer_norm_eps=spec.layer_norm_eps,
            radial_scale=spec.radial_scale,
            bias_tie=spec.bias_tie,
            feature_down_scaling=spec.feature_down_scaling,
            kernel_size=spec.kernel_size,
            device=device,
            dtype=dtype,
        )
    raise ValueError(f"unknown generator family {spec.family!r}")


def _hyperbolic(spec: GeneratorSpec, device=None, dtype=None) -> PoincareUNet:
    return PoincareUNet(
        spec.in_channels,
        spec.out_channels,
        spec.features,
        manifold=PoincareBall(curvature=-spec.curvature),
        kernel_size=spec.kernel_size,
        layer_norm_eps=spec.layer_norm_eps,
        max_radial_argument=spec.max_radial_argument,
        input_tangent_scale=spec.input_tangent_scale,
        weight_scale=spec.weight_scale,
        offset_scale=spec.offset_scale,
        device=device,
        dtype=dtype,
    )


def build_generator(
    spec: GeneratorSpec | NAFNetSpec,
    *,
    seed_generator: torch.Generator | None = None,
    calibration_images: torch.Tensor | None = None,
    initialize: bool = True,
    dtype: torch.dtype = torch.float32,
    calibration_device: torch.device | str = "cpu",
) -> tuple[ImageGenerator, dict[str, object]]:
    """Build an arm on the CPU and initialize it as the first study did.

    ``seed_generator`` (a CPU generator) supplies every random draw, so the uncalibrated parameters do not
    depend on the device.  ``calibration_images`` (NCHW in ``[0, 1]``) is required for a calibrated
    initialization; the calibration passes run on ``calibration_device``.  Returns the generator (on the CPU)
    and an initialization report.  With ``initialize=False`` the parameters are left for a checkpoint to fill.
    """

    body = _body(spec, dtype=dtype)
    report: dict[str, object] = {"policy": "none"}
    if initialize:
        if seed_generator is None:
            raise ValueError("an initialized generator needs seed_generator")
        if spec.family == "nafnet":
            init_nafnet_(body, seed_generator)
            report = {"policy": "reference_uniform"}
        elif spec.family == "euclidean":
            init_euclidean_(body, seed_generator, zero_head=spec.residual_output)
            report = {"policy": "kaiming"}
            if spec.initialization == "calibrated":
                if calibration_images is None:
                    raise ValueError("the calibrated initialization needs calibration_images")
                body.to(calibration_device)
                layers = calibrate_euclidean_(body, calibration_images.to(calibration_device, dtype))
                body.to("cpu")
                report = {"policy": "euclidean_closed_form", "layers": [asdict(layer) for layer in layers]}
        else:
            # The hyperbolic network (reduced form, R = 1) is initialized and calibrated; every arm of the
            # hyperbolic family takes its parameters.
            reference = ReducedPoincareUNet(
                spec.in_channels, spec.out_channels, spec.features, curvature=spec.curvature,
                max_radial_argument=spec.max_radial_argument, input_tangent_scale=spec.input_tangent_scale,
                layer_norm_eps=spec.layer_norm_eps, radial_scale=1.0, kernel_size=spec.kernel_size, dtype=dtype,
            )
            init_hyperbolic_(reference, seed_generator, weight_scale=spec.weight_scale, offset_scale=spec.offset_scale)
            report = {"policy": "hyperbolic_kaiming"}
            if spec.initialization == "calibrated":
                if calibration_images is None:
                    raise ValueError("the calibrated initialization needs calibration_images")
                reference.to(calibration_device)
                layers = calibrate_hyperbolic_(reference, calibration_images.to(calibration_device, dtype), max_steps=spec.calibration_max_steps)
                reference.to("cpu")
                report = {"policy": "newton_scaled_kaiming", "layers": [asdict(layer) for layer in layers]}
            state = body.state_dict()
            state.update(reference.state_dict())
            body.load_state_dict(state, strict=True)
            if spec.family == "reduced" and not spec.bias_tie:
                free_bias_(body)
                report["free_bias_transform"] = True
    return ImageGenerator(body, spec), report


def build_discriminator(*, channels: int = 1, seed_generator: torch.Generator | None = None, dtype: torch.dtype = torch.float32) -> nn.Module:
    model = EuclideanConditionalPatchGAN(
        channels, channels, features=(64, 128, 256, 512), strides=(2, 2, 2, 1), kernel_size=4, score_kernel_size=4,
        negative_slope=0.2, layer_norm_eps=1e-5, dtype=dtype,
    )
    if seed_generator is not None:
        init_discriminator_(model, seed_generator)
    return model


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)
