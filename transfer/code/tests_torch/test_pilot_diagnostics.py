"""Stored quantities of the pilot protocol, section 9 (``train.diagnostics``), validated twice.

V1, first principles in float64: gains of operators whose frequency response is known in closed form; the
per-layer quantities where their value follows from the definition of the layer.

V2, independent: the band powers from the definition of the discrete Fourier transform
(``validation.numpy_reference``, no FFT routine), and the per-layer quantities from the NumPy transcriptions of
the networks, which record the same maps.
"""

import math

import numpy as np
import pytest
import torch

from models import ARMS, build_generator
from models.generators import GeneratorSpec
from models.nafnet import NAFNetBody, NAFNetSpec
from train import diagnostics
from train.pilot_evaluate import harder_levels
from validation import numpy_reference as ref

WIDE = (12, 14, 12)
NAF = {"width": 12, "enc_blk_nums": (1, 1), "middle_blk_num": 1, "dec_blk_nums": (1, 1)}


def _table(rows: list[dict]) -> dict[tuple[str, str, str], float]:
    table = {(row["quantity"], row["site"], row["band"]): row["value"] for row in rows}
    assert len(table) == len(rows), "a quantity is stored twice for one site and band"
    return table


def _rms(array: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(array))))


class _Filter(torch.nn.Module):
    """Periodic convolution with a fixed kernel times a constant: a generator with a known frequency response."""

    def __init__(self, kernel: np.ndarray, scale: float = 1.0) -> None:
        super().__init__()
        self.kernel, self.scale = kernel, scale

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        response = np.fft.fft2(self.kernel, s=image.shape[-2:])
        return torch.from_numpy(self.scale * np.real(np.fft.ifft2(np.fft.fft2(image.numpy()) * response))).to(image)


# ---- band powers and end-to-end gains ---------------------------------------------------------------------
def test_gain_of_a_constant_factor_is_its_square_in_every_band():
    images = torch.rand((3, 1, 32, 32), generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    for scale in (1.0, 0.25, 3.0):
        gains = diagnostics.noise_gain(_Filter(np.ones((1, 1)), scale), images)
        assert set(gains) == {"1/32-1/16", "1/16-1/8", "1/8-1/4", "1/4-1/2", "total"}
        assert max(abs(value - scale**2) for value in gains.values()) <= 1e-12 * scale**2


def test_gain_of_a_single_frequency_is_the_squared_response():
    """A plane wave of frequency f through a filter H leaves with power |H(f)|^2; f chosen inside each band."""

    size = 64
    kernel = np.array([[0.0, 0.2, 0.0], [0.1, 0.4, 0.1], [0.0, 0.2, 0.0]])
    response = np.abs(np.fft.fft2(kernel, s=(size, size))) ** 2
    y, x = np.mgrid[0:size, 0:size]
    for band, (u, v) in {"1/32-1/16": (3, 0), "1/16-1/8": (4, 4), "1/8-1/4": (0, 12), "1/4-1/2": (20, 16)}.items():
        wave = np.cos(2 * np.pi * (u * y + v * x) / size)[None]
        change = np.real(np.fft.ifft2(np.fft.fft2(wave) * response**0.5 * np.exp(1j * np.angle(np.fft.fft2(kernel, s=(size, size))))))
        ratios = diagnostics.band_power_ratios(change, wave)
        assert abs(ratios[band] - response[u, v]) <= 1e-12
        assert abs(ratios["total"] - response[u, v]) <= 1e-12


def test_band_powers_equal_the_definition_of_the_fourier_transform():
    rng = np.random.default_rng(4)
    change_in = rng.normal(size=(2, 16, 24))
    change_out = rng.normal(size=(2, 16, 24)) * np.linspace(0.2, 2.0, 24)[None, None, :]
    ratios = diagnostics.band_power_ratios(change_out, change_in)
    largest = 0.0
    for index, (name, low, high) in enumerate(diagnostics.BANDS):
        expected = ref.band_power_ratio(change_out, change_in, low, high, closed=index == len(diagnostics.BANDS) - 1)
        largest = max(largest, abs(ratios[name] - expected) / expected)
    total = float(np.sum(change_out**2) / np.sum(change_in**2))  # Parseval: all frequencies together
    largest = max(largest, abs(ratios["total"] - total) / total)
    print(f"\nV2 band power ratios against the summed Fourier definition: {largest:.3e}")
    assert largest <= 1e-12
    assert [name for name, _, _ in diagnostics.BANDS] == ["1/32-1/16", "1/16-1/8", "1/8-1/4", "1/4-1/2"]


def test_bands_are_disjoint_rings_with_the_stated_edges():
    """Plane waves on the band edges, each amplified by its own factor, show which band takes which frequency."""

    size = 64
    y, x = np.mgrid[0:size, 0:size]
    # (u, v) -> amplitude factor; radial frequencies 1/32, 1/16, 1/8, 1/4, 1/2, then sqrt(2)/2 and sqrt(2)/64
    factors = {(2, 0): 2.0, (4, 0): 3.0, (8, 0): 5.0, (16, 0): 7.0, (32, 0): 11.0, (32, 32): 13.0, (1, 1): 17.0}
    waves = {key: np.cos(2 * np.pi * (key[0] * y + key[1] * x) / size) for key in factors}
    change_in = sum(waves.values())[None]
    change_out = sum(factor * waves[key] for key, factor in factors.items())[None]
    ratios = diagnostics.band_power_ratios(change_out, change_in)
    # a wave at the Nyquist frequency of an axis has one Fourier coefficient and twice the power of the others
    expected = {"1/32-1/16": 4.0, "1/16-1/8": 9.0, "1/8-1/4": 25.0, "1/4-1/2": (49.0 + 2 * 121.0) / 3.0,
                "total": (4.0 + 9.0 + 25.0 + 49.0 + 2 * 121.0 + 2 * 169.0 + 289.0) / 9.0}
    assert max(abs(ratios[name] - value) / value for name, value in expected.items()) <= 1e-12


def test_noise_gain_uses_the_fixed_perturbation_of_two_grey_levels():
    noise = diagnostics.probe_noise((16, 1, 256, 256))
    assert noise.dtype == np.float32 and np.array_equal(noise, diagnostics.probe_noise((16, 1, 256, 256)))
    sigma = float(noise.astype(np.float64).std()) * 255.0
    assert abs(sigma - 2.0) <= 5 * 2.0 / math.sqrt(2 * noise.size) and abs(float(noise.mean())) * 255.0 <= 5 * 2.0 / math.sqrt(noise.size)
    # a generator that averages horizontal neighbors passes |cos(pi fx)|^2: less in the highest band than in the lowest
    kernel = np.array([[0.5, 0.5]])
    images = torch.rand((4, 1, 64, 64), generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    gains = diagnostics.noise_gain(_Filter(kernel), images)
    perturbation = diagnostics.probe_noise((4, 1, 64, 64)).astype(np.float64)[:, 0]
    response = np.abs(np.fft.fft2(kernel, s=(64, 64))) ** 2
    expected_total = float(np.sum(np.abs(np.fft.fft2(perturbation)) ** 2 * response) / np.sum(np.abs(np.fft.fft2(perturbation)) ** 2))
    assert abs(gains["total"] - expected_total) <= 1e-10
    assert gains["1/4-1/2"] < gains["1/8-1/4"] < gains["1/16-1/8"] < gains["1/32-1/16"] < 1.0


def test_ladder_gain_is_the_ratio_of_output_change_to_input_change():
    generator = torch.Generator().manual_seed(3)
    trained = torch.rand((3, 1, 32, 32), generator=generator, dtype=torch.float64)
    harder = trained + 0.1 * torch.randn((3, 1, 32, 32), generator=generator, dtype=torch.float64)
    gains = diagnostics.ladder_gain(_Filter(np.ones((1, 1)), 0.5), trained, harder)
    assert max(abs(value - 0.25) for value in gains.values()) <= 1e-12
    rows = diagnostics.ladder_rows(_Filter(np.ones((1, 1)), 0.5), trained, {"alpha_2": harder}, 100000)
    assert {(row["checkpoint"], row["quantity"], row["site"]) for row in rows} == {(100000, "ladder_gain", "end_to_end:alpha_2")}
    assert sorted(row["band"] for row in rows) == sorted(["1/32-1/16", "1/16-1/8", "1/8-1/4", "1/4-1/2", "total"])


def test_harder_levels_follow_the_ladders_of_the_protocol():
    assert harder_levels(["alpha_0", "alpha_0.5", "alpha_1.5", "alpha_2", "alpha_3"], "alpha_1") == ["alpha_1.5", "alpha_2", "alpha_3"]
    assert harder_levels(["noise_x0.71", "noise_x1.25", "noise_x1.5", "noise_x2", "noise_x3"], "noise_x1") == ["noise_x1.25", "noise_x1.5", "noise_x2", "noise_x3"]
    assert harder_levels(["dose_0.003", "dose_0.01", "dose_0.03", "dose_0.1", "dose_0.3"], "dose_1") == ["dose_0.3", "dose_0.1", "dose_0.03", "dose_0.01", "dose_0.003"]
    with pytest.raises(ValueError):
        harder_levels(["noise_x2"], "alpha_1")


# ---- per-layer quantities: U-Net arms ----------------------------------------------------------------------
def _unet(arm: str, seed: int = 5, **changes):
    spec = GeneratorSpec(**{**ARMS[arm].to_dict(), "features": WIDE, "in_channels": 1, "out_channels": 1, **changes})
    model, _ = build_generator(spec, initialize=False, dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.body.named_parameters():
            std = 0.3 if name.endswith(("offset", "bias")) else 0.4
            parameter.copy_(std * torch.randn(parameter.shape, generator=generator, dtype=torch.float64))
    return model.eval()


def _image(shape=(2, 1, 8, 8), seed: int = 3) -> torch.Tensor:
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


@pytest.mark.parametrize("arm", ["lnunet", "lnunetscal", "innorm", "innormscal"])
def test_unet_quantities_equal_the_numpy_transcription(arm):
    model, x = _unet(arm), _image()
    parameters = {name: value.detach().numpy() for name, value in model.body.named_parameters()}
    record: dict = {}
    spec = ARMS[arm]
    ref.euclidean_unet(parameters, x.numpy(), normalization=spec.normalization, feature_down_scaling=spec.feature_down_scaling, record=record)
    table = _table(diagnostics.site_quantities(model, x))
    largest = 0.0
    for label, (linear, normalized) in record.items():
        bias, kernel = parameters[f"{label}.bias"], parameters[f"{label}.weight"]
        expected = {"activation_rms": _rms(normalized), "bias_share": _rms(bias) / _rms(linear),
                    "bias_to_kernel": float(np.linalg.norm(bias) / np.linalg.norm(kernel))}
        for quantity, value in expected.items():
            largest = max(largest, abs(table[(quantity, label, "")] - value) / value)
    print(f"\nV2 stored quantities of {arm} against the NumPy transcription: {largest:.3e} ({len(record)} block convolutions)")
    assert len(record) == 2 * (2 * len(WIDE) - 1) and largest <= 1e-10
    assert ("bias_share", "output_head", "") in table and ("activation_rms", "output_head", "") not in table
    assert not any(quantity in ("gain", "shift", "feature_radius") for quantity, _, _ in table)


def test_unet_quantities_from_the_definition_of_the_layers():
    """With eps = 0 a normalized map has mean square one; the scaling multiplies it by f(C) and nothing else."""

    x = _image((2, 1, 16, 16))
    for normalization in ("lnunet", "innorm"):
        plain, scaled = _unet(normalization, layer_norm_eps=0.0), _unet(normalization + "scal", layer_norm_eps=0.0)
        plain_table, scaled_table = _table(diagnostics.site_quantities(plain, x)), _table(diagnostics.site_quantities(scaled, x))
        for label, conv in plain.body.convolutions()[:-1]:
            factor = min(1.0, 1.0 / math.sqrt(0.1 * conv.weight.shape[0]))  # f(C) of the protocol: 12 and 14 channels
            assert abs(plain_table[("activation_rms", label, "")] - 1.0) <= 1e-12
            assert abs(scaled_table[("activation_rms", label, "")] - factor) <= 1e-12
        # the input factor makes the first bias ten times larger relative to what it is added to
        first = "encoder.0.first"
        assert abs(scaled_table[("bias_share", first, "")] / plain_table[("bias_share", first, "")] - 10.0) <= 1e-9
        assert scaled_table[("bias_to_kernel", first, "")] == plain_table[("bias_to_kernel", first, "")]
    with torch.no_grad():
        for _, conv in plain.body.convolutions():
            conv.bias.zero_()
    zero = _table(diagnostics.site_quantities(plain, x))
    assert all(value == 0.0 for (quantity, _, _), value in zero.items() if quantity in ("bias_share", "bias_to_kernel"))


# ---- per-layer quantities: flat and hyperbolic network -----------------------------------------------------
@pytest.mark.parametrize("arm", ["r0", "r1reduced"])
def test_reduced_form_quantities(arm):
    model, x = _unet(arm), _image((2, 1, 8, 8))
    body = model.body
    table = _table(diagnostics.site_quantities(model, x))
    labels = [label for label, _ in body.convolutions()]
    assert len(labels) == 4 * len(WIDE) - 1 and all(("feature_radius", f"{label}:mean", "") in table and ("feature_radius", f"{label}:p95", "") in table for label in labels)
    # V1: the first convolution receives 0.1 x (one channel), so its radius is 0.1 |x|
    values = 0.1 * x.numpy().ravel()
    assert abs(table[("feature_radius", "encoder.0.first:mean", "")] - values.mean()) <= 1e-14
    assert abs(table[("feature_radius", "encoder.0.first:p95", "")] - np.quantile(values, 0.95)) <= 1e-14
    # V2: a later radius from the stage outputs, pooled by the NumPy reference
    stages = body.forward_with_intermediates(x)
    pooled = ref.mean_pool(stages.encoder[0].detach().numpy())
    radius = np.linalg.norm(pooled, axis=1).ravel()
    assert abs(table[("feature_radius", "encoder.1.first:mean", "")] - radius.mean()) <= 1e-13
    assert abs(table[("feature_radius", "encoder.1.first:p95", "")] - np.quantile(radius, 0.95)) <= 1e-13
    assert abs(table[("activation_rms", "encoder.0.second", "")] - _rms(body._norm(body.conv_tangent(
        body.layer_inputs(x)["encoder.0.second"], body.encoder[0].second.weight, body.encoder[0].second.offset)).detach().numpy())) <= 1e-14
    if arm == "r0":
        # V2 at the flat endpoint: the layer is a convolution with kernel 2 (beta ratio) Z and bias -2 |z_k| r_k
        conv = body.encoder[0].first
        weight, offset = conv.weight.detach().numpy(), conv.offset.detach().numpy()
        ratio = ref.beta(9 * 1) / ref.beta(1)
        linear = ref.conv(0.1 * x.numpy(), 2.0 * ratio * weight, np.zeros_like(offset))
        bias = -2.0 * np.linalg.norm(weight.reshape(weight.shape[0], -1), axis=1) * offset
        expected = _rms(bias) / _rms(linear)
        assert abs(table[("bias_share", "encoder.0.first", "")] - expected) <= 1e-12 * expected
    with torch.no_grad():
        for _, conv in body.convolutions():
            conv.offset.zero_()
    zero = _table(diagnostics.site_quantities(model, x))
    assert all(value == 0.0 for (quantity, _, _), value in zero.items() if quantity in ("bias_share", "bias_to_kernel"))


# ---- per-layer quantities: NAFNet --------------------------------------------------------------------------
def _nafnet(scaled: bool, seed: int = 11):
    spec = NAFNetSpec(width=NAF["width"], enc_blk_nums=NAF["enc_blk_nums"], middle_blk_num=NAF["middle_blk_num"],
                      dec_blk_nums=NAF["dec_blk_nums"], feature_down_scaling=scaled)
    model, _ = build_generator(spec, initialize=False, dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.body.named_parameters():
            sample = torch.randn(parameter.shape, generator=generator, dtype=torch.float64)
            if "norm" in name and name.endswith(".weight"):
                parameter.copy_(1.0 + 0.3 * sample)
            elif parameter.ndim == 4 and not name.endswith((".beta", ".gamma")):
                parameter.copy_(sample / math.sqrt(parameter.shape[1] * parameter.shape[2] * parameter.shape[3]))
            else:
                parameter.copy_(0.4 * sample)
    return model.eval()


@pytest.mark.parametrize("scaled", [False, True])
def test_nafnet_quantities_equal_the_numpy_transcription(scaled):
    model, x = _nafnet(scaled), _image((2, 1, 8, 8))
    assert isinstance(model.body, NAFNetBody)
    parameters = {name: value.detach().numpy() for name, value in model.body.named_parameters()}
    record: dict = {}
    keys = {key: NAF[key] for key in ("enc_blk_nums", "middle_blk_num", "dec_blk_nums")}
    ref.nafnet(parameters, x.numpy(), feature_down_scaling=scaled, record=record, **keys)
    table = _table(diagnostics.site_quantities(model, x))
    largest, norms, convs = 0.0, 0, 0
    for label, value in record.items():
        if "norm" in label:
            gain, shift = parameters[f"{label}.weight"], parameters[f"{label}.bias"]
            factor = ref.radial_factor(gain.size, 0.1, 1.0) if scaled else 1.0
            expected = {"activation_rms": _rms(value), "gain": factor * _rms(gain), "shift": _rms(shift),
                        "bias_share": _rms(shift) / _rms(value - shift[None, :, None, None])}
            norms += 1
        elif f"{label}.bias" in parameters:
            bias = parameters[f"{label}.bias"]
            expected = {"bias_share": _rms(bias) / _rms(value), "bias_to_kernel": float(np.linalg.norm(bias) / np.linalg.norm(parameters[f"{label}.weight"]))}
            convs += 1
        else:
            assert label.startswith("ups.") and not any(site == label for _, site, _ in table)  # no bias, no row
            continue
        for quantity, number in expected.items():
            largest = max(largest, abs(table[(quantity, label, "")] - number) / number)
    print(f"\nV2 stored quantities of NAFNet (scaled={scaled}) against the NumPy transcription: {largest:.3e} ({norms} normalizations, {convs} convolutions)")
    blocks = sum(NAF["enc_blk_nums"]) + NAF["middle_blk_num"] + sum(NAF["dec_blk_nums"])
    assert norms == 2 * blocks and convs == 6 * blocks + 2 + len(NAF["enc_blk_nums"]) and largest <= 1e-10
    assert len(table) == 4 * norms + 2 * convs


def test_nafnet_gain_is_the_factor_at_initialization():
    """V1: with unit gains and zero shifts the stored gain is f(C) and the normalized map has mean square f(C)^2 var / (var + eps)."""

    spec = NAFNetSpec(width=NAF["width"], enc_blk_nums=NAF["enc_blk_nums"], middle_blk_num=NAF["middle_blk_num"],
                      dec_blk_nums=NAF["dec_blk_nums"], feature_down_scaling=True)
    model, _ = build_generator(spec, seed_generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    table = _table(diagnostics.site_quantities(model.eval(), _image((2, 1, 16, 16))))
    for label, norm in model.body.normalizations():
        factor = min(1.0, 1.0 / math.sqrt(0.1 * norm.weight.numel()))
        assert abs(table[("gain", label, "")] - factor) <= 1e-15
        assert table[("shift", label, "")] == 0.0 and table[("bias_share", label, "")] == 0.0
        assert 0.9 * factor <= table[("activation_rms", label, "")] <= factor * (1.0 + 1e-12)
    rows = diagnostics.checkpoint_rows(model, _image((2, 1, 16, 16)), 5000)
    assert all(row["checkpoint"] == 5000 for row in rows)
    assert sorted(row["band"] for row in rows if row["quantity"] == "noise_gain") == sorted(["1/32-1/16", "1/16-1/8", "1/8-1/4", "1/4-1/2", "total"])
    assert all(row["site"] == "end_to_end" for row in rows if row["quantity"] == "noise_gain")
