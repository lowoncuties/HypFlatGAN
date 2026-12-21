"""NAFNet and its scaled normalization (pilot arms 1 to 4), validated twice.

V1, first principles in float64: the normalization from its definition, its gradient by finite differences,
the place of the fixed factor (before gain and shift; the input at the first layer only), the identities the
protocol states, the initialization against its specification.

V2, independent: a NumPy transcription written from the paper (``validation.numpy_reference.nafnet``) with
negative controls, and the public reference implementation at the pinned commit (stored values, and the source
itself where its checkout is present).
"""

import math

import numpy as np
import pytest
import torch

from models import ARMS, PILOT_ARMS, build_generator, parameter_count
from models.nafnet import REFERENCE_COMMIT, ChannelLayerNorm2d, NAFBlock, NAFNetBody
from validation import nafnet_reference as reference
from validation import numpy_reference as ref

TOLERANCE = 1e-10
CONTROL = 1e3 * TOLERANCE
SMALL = {"width": 4, "enc_blk_nums": (1, 2), "middle_blk_num": 2, "dec_blk_nums": (1, 1)}
WIDE = {"width": 12, "enc_blk_nums": (1, 1), "middle_blk_num": 1, "dec_blk_nums": (1, 1)}  # more than 10 channels: every factor acts


def _close(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(actual - expected)) / (1.0 + np.max(np.abs(expected))))


def _random_body(config: dict, seed: int = 11, **options) -> NAFNetBody:
    model = NAFNetBody(1, 1, config["width"], config["enc_blk_nums"], config["middle_blk_num"], config["dec_blk_nums"], dtype=torch.float64, **options)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            sample = torch.randn(parameter.shape, generator=generator, dtype=torch.float64)
            if "norm" in name and name.endswith(".weight"):
                parameter.copy_(1.0 + 0.3 * sample)
            elif parameter.ndim == 4 and not name.endswith((".beta", ".gamma")):
                parameter.copy_(sample / math.sqrt(parameter.shape[1] * parameter.shape[2] * parameter.shape[3]))
            else:
                parameter.copy_(0.4 * sample)
    return model


def _parameters(model) -> dict[str, np.ndarray]:
    return {name: value.detach().numpy() for name, value in model.named_parameters()}


def _image(shape=(2, 1, 8, 12), seed: int = 3) -> torch.Tensor:
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


# ---- V1: the normalization layer ---------------------------------------------------------------------
@pytest.mark.parametrize("factor", [1.0, 0.559])
def test_normalization_follows_its_definition(factor):
    generator = torch.Generator().manual_seed(1)
    x = 3.0 * torch.randn((2, 7, 5, 6), generator=generator, dtype=torch.float64) + 1.5
    norm = ChannelLayerNorm2d(7, eps=1e-6, factor=factor, dtype=torch.float64)
    with torch.no_grad():
        norm.weight.copy_(1.0 + 0.3 * torch.randn(7, generator=generator, dtype=torch.float64))
        norm.bias.copy_(0.5 * torch.randn(7, generator=generator, dtype=torch.float64))
    y = norm(x)
    # undo shift, gain and factor: what remains has zero mean and variance var / (var + eps) over the channels
    n = (y - norm.bias.view(1, -1, 1, 1)) / (factor * norm.weight.view(1, -1, 1, 1))
    variance = x.var(dim=1, unbiased=False, keepdim=True)
    assert float(n.mean(dim=1).abs().max()) <= 1e-13
    assert float((n.var(dim=1, unbiased=False, keepdim=True) - variance / (variance + 1e-6)).abs().max()) <= 1e-13
    # written out per pixel in plain Python for one pixel
    pixel = x[1, :, 2, 3].tolist()
    mean = sum(pixel) / 7
    deviation = math.sqrt(sum((value - mean) ** 2 for value in pixel) / 7 + 1e-6)
    expected = [norm.weight[c].item() * (factor * (pixel[c] - mean) / deviation) + norm.bias[c].item() for c in range(7)]
    assert max(abs(a - b) for a, b in zip(y[1, :, 2, 3].tolist(), expected)) <= 1e-13


def test_factor_acts_before_gain_and_shift():
    """``w (f n) + b``: the shift is not scaled, and the scaled layer is the unscaled one with the gain ``f w``."""

    generator = torch.Generator().manual_seed(2)
    x = torch.randn((2, 16, 4, 4), generator=generator, dtype=torch.float64)
    factor = 0.37
    plain = ChannelLayerNorm2d(16, factor=1.0, dtype=torch.float64)
    scaled = ChannelLayerNorm2d(16, factor=factor, dtype=torch.float64)
    with torch.no_grad():
        plain.weight.copy_(1.0 + 0.3 * torch.randn(16, generator=generator, dtype=torch.float64))
        plain.bias.copy_(torch.randn(16, generator=generator, dtype=torch.float64))
        scaled.load_state_dict(plain.state_dict())
    shift = plain.bias.view(1, -1, 1, 1)
    difference = float(((scaled(x) - shift) - factor * (plain(x) - shift)).abs().max())
    print(f"\nV1 normalization, scaled minus f x unscaled (shift removed): {difference:.3e}")
    assert difference <= 1e-14
    after = factor * plain(x)  # the other order would scale the shift too
    assert float((scaled(x) - after).abs().max()) > CONTROL
    regained = ChannelLayerNorm2d(16, factor=1.0, dtype=torch.float64)
    with torch.no_grad():
        regained.weight.copy_(factor * plain.weight)
        regained.bias.copy_(plain.bias)
    assert float((scaled(x) - regained(x)).abs().max()) <= 1e-14


def test_training_and_evaluation_forms_agree():
    """Training applies ``w (f n) + b``, evaluation the folded ``(f w) n + b``: equal up to rounding."""

    generator = torch.Generator().manual_seed(4)
    x = torch.randn((2, 64, 6, 6), generator=generator, dtype=torch.float64)
    norm = ChannelLayerNorm2d(64, factor=ref.radial_factor(64, 0.1, 1.0), dtype=torch.float64)
    with torch.no_grad():
        norm.weight.copy_(1.0 + 0.3 * torch.randn(64, generator=generator, dtype=torch.float64))
        norm.bias.copy_(torch.randn(64, generator=generator, dtype=torch.float64))
    training = norm.train()(x)
    evaluation = norm.eval()(x)
    difference = float((training - evaluation).abs().max() / training.abs().max())
    print(f"\nV1 normalization, training form against folded form: {difference:.3e}")
    assert difference <= 1e-15


@pytest.mark.parametrize("factor,training", [(1.0, True), (0.395, True), (0.395, False)])
def test_normalization_gradient_by_finite_differences(factor, training):
    generator = torch.Generator().manual_seed(5)
    norm = ChannelLayerNorm2d(5, eps=1e-6, factor=factor, dtype=torch.float64).train(training)
    with torch.no_grad():
        norm.weight.copy_(1.0 + 0.3 * torch.randn(5, generator=generator, dtype=torch.float64))
        norm.bias.copy_(torch.randn(5, generator=generator, dtype=torch.float64))
    x = torch.randn((2, 5, 3, 4), generator=generator, dtype=torch.float64, requires_grad=True)

    def function(inputs, weight, bias):
        return torch.func.functional_call(norm, {"weight": weight, "bias": bias}, (inputs,))

    assert torch.autograd.gradcheck(function, (x, norm.weight.detach().requires_grad_(True), norm.bias.detach().requires_grad_(True)),
                                    eps=1e-6, atol=1e-7, rtol=1e-5)


def test_normalization_gradient_equals_automatic_differentiation_of_the_formula():
    """V2 of the written-out gradient: the same formula differentiated by autograd, operation by operation."""

    generator = torch.Generator().manual_seed(6)
    factor = 0.28
    norm = ChannelLayerNorm2d(9, eps=1e-6, factor=factor, dtype=torch.float64)
    with torch.no_grad():
        norm.weight.copy_(1.0 + 0.3 * torch.randn(9, generator=generator, dtype=torch.float64))
        norm.bias.copy_(torch.randn(9, generator=generator, dtype=torch.float64))
    x = torch.randn((3, 9, 4, 5), generator=generator, dtype=torch.float64, requires_grad=True)
    weights = torch.randn((3, 9, 4, 5), generator=generator, dtype=torch.float64)
    written = torch.autograd.grad((norm(x) * weights).sum(), [x, norm.weight, norm.bias])
    mean = x.mean(dim=1, keepdim=True)
    variance = ((x - mean) ** 2).mean(dim=1, keepdim=True)
    plain = norm.weight.view(1, -1, 1, 1) * (factor * (x - mean) / torch.sqrt(variance + 1e-6)) + norm.bias.view(1, -1, 1, 1)
    automatic = torch.autograd.grad((plain * weights).sum(), [x, norm.weight, norm.bias])
    largest = max(float((a - b).abs().max() / b.abs().max()) for a, b in zip(written, automatic))
    print(f"\nV2 normalization gradient, written out against autograd of the formula: {largest:.3e}")
    assert largest <= 1e-12


# ---- V1: where the scaling sits in the network ---------------------------------------------------------
def test_factor_of_every_site_and_no_added_parameter():
    plain, _ = build_generator(ARMS["nafnet"], initialize=False)
    scaled, _ = build_generator(ARMS["nafnetscal"], initialize=False)
    assert parameter_count(plain) == parameter_count(scaled) == 29_158_561
    sites = scaled.body.normalizations()
    assert len(sites) == len(plain.body.normalizations()) == 72
    for (_, norm), (_, unscaled) in zip(sites, plain.body.normalizations(), strict=True):
        channels = norm.weight.numel()
        assert norm.factor == min(1.0, 1.0 / (math.sqrt(0.1) * math.sqrt(channels)))  # f(C) of the protocol
        assert unscaled.factor == 1.0
    assert sorted({round(norm.factor, 3) for _, norm in sites}) == [0.14, 0.198, 0.28, 0.395, 0.559]
    assert sorted({norm.weight.numel() for _, norm in sites}) == [32, 64, 128, 256, 512]
    assert scaled.body.input_scale == 0.1 and plain.body.input_scale == 1.0
    assert [tag for tag in PILOT_ARMS if ARMS[tag].family == "nafnet"] == ["nafnet", "nafnetscal", "nafnetaug", "nafnetscalaug"]
    assert ARMS["nafnetaug"] == ARMS["nafnet"] and ARMS["nafnetscalaug"] == ARMS["nafnetscal"]


def test_input_is_multiplied_at_the_first_layer_only():
    """``intro`` sees ``0.1 x``; the residual addition uses ``x`` itself."""

    model = _random_body(SMALL, feature_down_scaling=True)
    x = _image((1, 1, 8, 8))
    seen = {}
    model.intro.register_forward_pre_hook(lambda module, inputs: seen.__setitem__("intro", inputs[0].detach().clone()))
    model.ending.register_forward_hook(lambda module, inputs, output: seen.__setitem__("ending", output.detach().clone()))
    y = model(x)
    assert float((seen["intro"] - 0.1 * x).abs().max()) == 0.0
    assert float((y - seen["ending"] - x).abs().max()) <= 1e-15


def test_scaled_network_is_the_unscaled_one_with_rescaled_gains_and_first_kernel():
    """Protocol, section 3: the factor at a normalization equals a gain of ``f(C)`` times the gain; the input
    factor equals the first kernel times 0.1.  Shifts and biases are not rescaled."""

    scaled = _random_body(WIDE, feature_down_scaling=True)
    plain = _random_body(WIDE, feature_down_scaling=False)
    plain.load_state_dict(scaled.state_dict())
    x = _image((2, 1, 8, 8))
    unchanged = float((scaled(x) - plain(x)).abs().max())
    with torch.no_grad():
        for _, norm in plain.normalizations():
            norm.weight.mul_(ref.radial_factor(norm.weight.numel(), 0.1, 1.0))
        plain.intro.weight.mul_(0.1)
    difference = _close(scaled(x).detach().numpy(), plain(x).detach().numpy())
    print(f"\nV1 NAFNet, scaled network against the unscaled one with rescaled gains and first kernel: {difference:.3e} "
          f"(same parameters without rescaling: {unchanged:.3e})")
    assert difference <= 1e-13
    assert unchanged > CONTROL


def test_block_is_the_identity_with_zero_branch_scales():
    generator = torch.Generator().manual_seed(8)
    block = NAFBlock(6, 1e-6, 1.0, dtype=torch.float64)
    x = torch.randn((2, 6, 5, 5), generator=generator, dtype=torch.float64)
    assert float((block(x) - x).abs().max()) == 0.0


# ---- V1: initialization ----------------------------------------------------------------------------------
def test_initialization_follows_its_specification():
    first, report = build_generator(ARMS["nafnet"], seed_generator=torch.Generator().manual_seed(4001), dtype=torch.float64)
    again, _ = build_generator(ARMS["nafnet"], seed_generator=torch.Generator().manual_seed(4001), dtype=torch.float64)
    scaled, _ = build_generator(ARMS["nafnetscal"], seed_generator=torch.Generator().manual_seed(4001), dtype=torch.float64)
    other, _ = build_generator(ARMS["nafnet"], seed_generator=torch.Generator().manual_seed(4002), dtype=torch.float64)
    assert report["policy"] == "reference_uniform"
    state = first.body.state_dict()
    assert all(torch.equal(value, again.body.state_dict()[name]) for name, value in state.items())
    assert all(torch.equal(value, scaled.body.state_dict()[name]) for name, value in state.items())  # arms 1 and 2 start equal
    assert not torch.equal(state["intro.weight"], other.body.state_dict()["intro.weight"])
    worst = 0.0
    for _, conv in first.body.convolutions():
        fan_in = conv.weight.shape[1] * conv.weight.shape[2] * conv.weight.shape[3]
        limit = 1.0 / math.sqrt(fan_in)
        for values in [conv.weight] + ([conv.bias] if conv.bias is not None else []):
            count = values.numel()
            assert float(values.abs().max()) <= limit
            if count >= 64:  # U(-a, a): standard deviation a / sqrt(3); its standard error is a sqrt(0.2 / n) / sqrt(3)
                deviation = abs(float(values.std(unbiased=False)) - limit / math.sqrt(3.0)) / (limit / math.sqrt(3.0) * math.sqrt(0.2 / count))
                mean = abs(float(values.mean())) / (limit / math.sqrt(3.0) / math.sqrt(count))
                worst = max(worst, deviation, mean)
    print(f"\nV1 NAFNet draws, largest deviation from the specification in standard errors: {worst:.2f}")
    assert worst <= 5.0
    for _, norm in first.body.normalizations():
        assert bool((norm.weight == 1.0).all()) and bool((norm.bias == 0.0).all())
    for module in first.body.modules():
        if isinstance(module, NAFBlock):
            assert bool((module.beta == 0.0).all()) and bool((module.gamma == 0.0).all())
    # every block starts as the identity, so the initial output is the input plus a linear residual
    x = _image((1, 1, 16, 16))
    features = first.body.intro(x)
    skips = []
    for down in first.body.downs:
        skips.append(features)
        features = down(features)
    for up, skip in zip(first.body.ups, reversed(skips), strict=True):
        features = up(features) + skip
    assert float((first(x) - (first.body.ending(features) + x)).abs().max()) <= 1e-13


# ---- V2: NumPy transcription from the paper ------------------------------------------------------------
@pytest.mark.parametrize("config,scaled", [(SMALL, False), (SMALL, True), (WIDE, True)])
def test_nafnet_equals_the_numpy_transcription(config, scaled):
    model = _random_body(config, feature_down_scaling=scaled)
    x = _image((2, 1, 8, 12) if config is SMALL else (2, 1, 8, 8))
    keys = {key: config[key] for key in ("enc_blk_nums", "middle_blk_num", "dec_blk_nums")}
    expected = ref.nafnet(_parameters(model), x.numpy(), feature_down_scaling=scaled, **keys)
    for mode in (True, False):
        difference = _close(model.train(mode)(x).detach().numpy(), expected)
        print(f"\nV2 NAFNet width {config['width']} scaled={scaled} training={mode} against the NumPy transcription: {difference:.3e}")
        assert difference <= TOLERANCE


@pytest.mark.parametrize("mistake", [m for m in ref.NAFNET_MISTAKES if m != "none"])
def test_negative_controls_change_the_nafnet_output(mistake):
    model = _random_body(WIDE, feature_down_scaling=True)
    x = _image((2, 1, 8, 8))
    keys = {key: WIDE[key] for key in ("enc_blk_nums", "middle_blk_num", "dec_blk_nums")}
    wrong = ref.nafnet(_parameters(model), x.numpy(), feature_down_scaling=True, mistake=mistake, **keys)
    difference = _close(model(x).detach().numpy(), wrong)
    print(f"\nV2 NAFNet negative control {mistake}: {difference:.3e}")
    assert difference > CONTROL


# ---- V2: the public reference implementation -------------------------------------------------------------
@pytest.mark.parametrize("case", list(reference.CASES))
def test_nafnet_equals_the_stored_reference_values(case):
    assert reference.FIXTURE.is_file(), "run python -m validation.nafnet_reference"
    with np.load(reference.FIXTURE, allow_pickle=False) as archive:
        stored = {name: archive[name] for name in archive.files}
    assert str(stored["commit"]) == REFERENCE_COMMIT
    model, image = reference.reference_case(case)
    image.requires_grad_(True)
    output = model(image)
    difference = _close(output.detach().numpy(), stored[f"{case}__output"])
    print(f"\nV2 NAFNet {case} against the reference implementation (stored): output {difference:.3e}")
    assert difference <= 1e-12
    if f"{case}__grad_input" not in stored:
        return
    gradients = torch.autograd.grad(output.square().mean(), [image, *model.parameters()])
    largest = _close(gradients[0].numpy(), stored[f"{case}__grad_input"])
    for (name, _), gradient in zip(model.named_parameters(), gradients[1:], strict=True):
        largest = max(largest, _close(gradient.numpy(), stored[f"{case}__grad__{name}"]))
    print(f"V2 NAFNet {case} against the reference implementation (stored): gradients {largest:.3e}")
    assert largest <= 1e-11


@pytest.mark.skipif(not reference.DEFAULT_ROOT.is_dir(), reason="checkout of the reference implementation not on this machine")
def test_nafnet_equals_the_reference_source():
    assert reference.reference_commit(reference.DEFAULT_ROOT) == REFERENCE_COMMIT
    classes = reference.load_reference()
    for case in ("small", "small_padded", "width32"):
        live = reference.reference_values(case, classes)
        model, image = reference.reference_case(case)
        with torch.no_grad():
            difference = _close(model(image).numpy(), live[f"{case}__output"])
        print(f"\nV2 NAFNet {case} against the reference source: output {difference:.3e}")
        assert difference <= 1e-12
    # same parameter names, shapes and count as the reference network at the pilot's configuration
    mine = NAFNetBody(1, 1, 32)
    theirs = classes["NAFNet"](img_channel=1, width=32, middle_blk_num=12, enc_blk_nums=[2, 2, 4, 8], dec_blk_nums=[2, 2, 2, 2])
    assert {name: tuple(value.shape) for name, value in mine.state_dict().items()} == {name: tuple(value.shape) for name, value in theirs.state_dict().items()}
    assert sum(p.numel() for p in theirs.parameters()) == 29_158_561
