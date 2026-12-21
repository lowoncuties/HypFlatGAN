r"""NumPy float64 transcription of the generators, written from the equations (second validation).

Nothing here calls the PyTorch code or reuses its formulas.  The hyperbolic network is evaluated *on the
ball*, pixel by pixel, from the HNN++ definitions (Shimizu et al., 2021, Sec. 3.3-3.4, Eqs. (6)-(7)), the
exponential and logarithmic maps at the origin, and Moebius addition; it never uses the tangent-coordinate
shortcut of the reduced form.  The flat network and the Euclidean generators are evaluated as ordinary
convolutional networks.

Arrays are ``(N, C, H, W)``; kernels ``(out, in, k, k)``; ``c > 0`` is the curvature magnitude.  A parameter
dictionary uses the names of the PyTorch state (``encoder.0.first.weight`` ...).

Negative controls: every forward takes ``mistake=`` naming one deliberate error; the tests require each of
them to change the output.
"""

from __future__ import annotations

import math

import numpy as np

MISTAKES = ("none", "no_beta", "no_radial_factor", "untied_bias", "unbiased_variance", "eps_outside_root")


def beta(n: int) -> float:
    """B(n/2, 1/2)."""

    return math.exp(math.lgamma(n / 2) + math.lgamma(0.5) - math.lgamma(n / 2 + 0.5))


# ---- geometry of the Poincare ball of curvature -c, vectors along the last axis ---------------------------
def exp0(v: np.ndarray, c: float) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    safe = np.where(norm > 0, norm, 1.0)
    return np.where(norm > 0, np.tanh(math.sqrt(c) * safe) * v / (math.sqrt(c) * safe), v)


def log0(x: np.ndarray, c: float) -> np.ndarray:
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    safe = np.where(norm > 0, norm, 1.0)
    return np.where(norm > 0, np.arctanh(math.sqrt(c) * safe) * x / (math.sqrt(c) * safe), x)


def mobius_add(x: np.ndarray, y: np.ndarray, c: float) -> np.ndarray:
    xy = np.sum(x * y, axis=-1, keepdims=True)
    x2 = np.sum(x * x, axis=-1, keepdims=True)
    y2 = np.sum(y * y, axis=-1, keepdims=True)
    return ((1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y) / (1 + 2 * c * xy + c * c * x2 * y2)


def geodesic_midpoint(x: np.ndarray, y: np.ndarray, c: float) -> np.ndarray:
    """gamma(1/2) of the geodesic from x to y: x (+) (1/2 (x) (-x (+) y))."""

    step = mobius_add(-x, y, c)
    half = exp0(0.5 * log0(step, c), c)
    return mobius_add(x, half, c)


# ---- pieces shared by all networks, on (N, C, H, W) arrays ---------------------------------------------
def patches(features: np.ndarray, k: int) -> np.ndarray:
    """Zero-padded k x k receptive fields, ``(N, H, W, C * k * k)`` in channel-major order."""

    n, channels, height, width = features.shape
    pad = k // 2
    padded = np.pad(features, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    out = np.empty((n, height, width, channels * k * k))
    for i in range(height):
        for j in range(width):
            out[:, i, j, :] = padded[:, :, i : i + k, j : j + k].reshape(n, -1)
    return out


def layer_norm(features: np.ndarray, eps: float, mistake: str = "none") -> np.ndarray:
    """Per pixel over the channels: (x - mean) / sqrt(var + eps), biased variance."""

    mean = features.mean(axis=1, keepdims=True)
    variance = np.mean((features - mean) ** 2, axis=1, keepdims=True)
    if mistake == "unbiased_variance":
        variance = variance * features.shape[1] / (features.shape[1] - 1)
    if mistake == "eps_outside_root":
        return (features - mean) / (np.sqrt(variance) + eps)
    return (features - mean) / np.sqrt(variance + eps)


def instance_norm(features: np.ndarray, eps: float) -> np.ndarray:
    mean = features.mean(axis=(2, 3), keepdims=True)
    variance = np.mean((features - mean) ** 2, axis=(2, 3), keepdims=True)
    return (features - mean) / np.sqrt(variance + eps)


def radial_factor(channels: int, c1: float, m1: float) -> float:
    return min(1.0, m1 / (math.sqrt(c1) * math.sqrt(channels)))


def mean_pool(features: np.ndarray) -> np.ndarray:
    n, channels, height, width = features.shape
    return features.reshape(n, channels, height // 2, 2, width // 2, 2).mean(axis=(3, 5))


def double_euclidean(features: np.ndarray) -> np.ndarray:
    """Twice the size: output row i reads i / 2, the last row replicated; rows first, then columns."""

    def along(values: np.ndarray, axis: int) -> np.ndarray:
        following = np.concatenate([np.take(values, range(1, values.shape[axis]), axis=axis),
                                    np.take(values, [values.shape[axis] - 1], axis=axis)], axis=axis)
        stacked = np.stack([values, 0.5 * (values + following)], axis=axis + 1)
        shape = list(values.shape)
        shape[axis] *= 2
        return stacked.reshape(shape)

    return along(along(features, 2), 3)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _blocks(parameters: dict[str, np.ndarray]) -> tuple[int, int]:
    encoder = len({name.split(".")[1] for name in parameters if name.startswith("encoder.")})
    decoder = len({name.split(".")[1] for name in parameters if name.startswith("decoder.")})
    return encoder, decoder


# ---- hyperbolic U-Net on the ball -------------------------------------------------------------------
def hnnpp_conv(points_tangent: np.ndarray, weight: np.ndarray, offset: np.ndarray, c: float, mistake: str = "none") -> np.ndarray:
    """HNN++ convolution of the ball points exp0(points_tangent); returns the ball points ``(N, O, H, W)``."""

    out_channels, channels, k, _ = weight.shape
    ratio = 1.0 if mistake == "no_beta" else beta(k * k * channels) / beta(channels)
    sqrt_c = math.sqrt(c)
    q = ratio * patches(points_tangent, k)  # beta-concatenation of the receptive field in the tangent space
    x = exp0(q, c)
    lam = 2.0 / (1.0 - c * np.sum(x * x, axis=-1, keepdims=True))
    z = weight.reshape(out_channels, -1)
    z_norm = np.linalg.norm(z, axis=1)
    # Eq. (6): signed distance to hyperplane k, v_k = 2 |z_k| / sqrt(c) asinh(...)
    argument = lam * sqrt_c * (x @ z.T) / z_norm * np.cosh(2 * sqrt_c * offset) - (lam - 1.0) * np.sinh(2 * sqrt_c * offset)
    v = 2.0 * z_norm / sqrt_c * np.arcsinh(argument)
    # Eq. (7): the point whose signed distances to the coordinate hyperplanes are v
    w = np.sinh(sqrt_c * v) / sqrt_c
    y = w / (1.0 + np.sqrt(1.0 + c * np.sum(w * w, axis=-1, keepdims=True)))
    return np.moveaxis(y, -1, 1)


def hyperbolic_unet(parameters: dict[str, np.ndarray], image: np.ndarray, *, c1: float = 0.1, m1: float = 1.0,
                    input_scale: float = 0.1, eps: float = 1e-5, radial_scale: float = 1.0, mistake: str = "none") -> np.ndarray:
    """Raw head output of the hyperbolic U-Net with curvature ``-c1 R^2`` and radial bound ``m1 R``."""

    c = c1 * radial_scale**2
    m = m1 * radial_scale
    to_last = lambda a: np.moveaxis(a, 1, -1)  # noqa: E731
    to_first = lambda a: np.moveaxis(a, -1, 1)  # noqa: E731

    def block(tangent: np.ndarray, name: str) -> np.ndarray:
        """Tangent coordinates in, tangent coordinates out (the ball point is exp0 of either)."""

        for part in ("first", "second"):
            y = hnnpp_conv(tangent, parameters[f"{name}.{part}.weight"], parameters[f"{name}.{part}.offset"], c, mistake)
            u = to_first(log0(to_last(y), c))
            factor = 1.0 if mistake == "no_radial_factor" else min(1.0, m / (math.sqrt(c) * math.sqrt(u.shape[1])))
            tangent = relu(layer_norm(u, eps, mistake) * factor)
        return tangent

    encoders, decoders = _blocks(parameters)
    tangent = input_scale * image
    skips = []
    for index in range(encoders):
        tangent = block(tangent, f"encoder.{index}")
        skips.append(tangent)
        tangent = mean_pool(tangent)  # pooling in the origin tangent space
    tangent = block(tangent, "bottleneck")
    for index in range(decoders):
        skip = skips[-1 - index]
        # geodesic bilinear upsampling by two: even positions copy, odd positions are geodesic midpoints
        points = exp0(to_last(tangent), c)  # (N, H, W, C)
        for axis in (1, 2):
            following = np.concatenate([np.take(points, range(1, points.shape[axis]), axis=axis),
                                        np.take(points, [points.shape[axis] - 1], axis=axis)], axis=axis)
            stacked = np.stack([points, geodesic_midpoint(points, following, c)], axis=axis + 1)
            shape = list(points.shape)
            shape[axis] *= 2
            points = stacked.reshape(shape)
        up = to_first(log0(points, c))
        total = up.shape[1] + skip.shape[1]
        if mistake == "no_beta":
            tangent = np.concatenate([up, skip], axis=1)
        else:  # beta-concatenation of the two points
            tangent = np.concatenate([beta(total) / beta(up.shape[1]) * up, beta(total) / beta(skip.shape[1]) * skip], axis=1)
        tangent = block(tangent, f"decoder.{index}")
    y = hnnpp_conv(tangent, parameters["head.weight"], parameters["head.offset"], c, mistake)
    return to_first(log0(to_last(y), c))


# ---- Euclidean networks ----------------------------------------------------------------------------
def conv(features: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    out_channels, _, k, _ = weight.shape
    return np.moveaxis(patches(features, k) @ weight.reshape(out_channels, -1).T + bias, -1, 1)


def flat_unet(parameters: dict[str, np.ndarray], image: np.ndarray, *, c1: float = 0.1, m1: float = 1.0, input_scale: float = 0.1,
              eps: float = 1e-5, bias_tie: bool = True, feature_down_scaling: bool = True, mistake: str = "none") -> np.ndarray:
    """The flat network: a Euclidean U-Net with kernel 2 (beta_kC / beta_C) Z and bias -2 |z_k| r_k."""

    def layer(features: np.ndarray, name: str) -> np.ndarray:
        weight, offset = parameters[f"{name}.weight"], parameters[f"{name}.offset"]
        out_channels, channels, k, _ = weight.shape
        ratio = 1.0 if mistake == "no_beta" else beta(k * k * channels) / beta(channels)
        if not bias_tie:
            bias = offset
        elif mistake == "untied_bias":
            bias = -2.0 * offset
        else:
            bias = -2.0 * np.linalg.norm(weight.reshape(out_channels, -1), axis=1) * offset
        return conv(features, 2.0 * ratio * weight, bias)

    def block(features: np.ndarray, name: str) -> np.ndarray:
        for part in ("first", "second"):
            features = layer_norm(layer(features, f"{name}.{part}"), eps, mistake)
            if feature_down_scaling and mistake != "no_radial_factor":
                features = features * radial_factor(features.shape[1], c1, m1)
            features = relu(features)
        return features

    encoders, decoders = _blocks(parameters)
    features = (input_scale if feature_down_scaling else 1.0) * image
    skips = []
    for index in range(encoders):
        features = block(features, f"encoder.{index}")
        skips.append(features)
        features = mean_pool(features)
    features = block(features, "bottleneck")
    for index in range(decoders):
        skip = skips[-1 - index]
        up = double_euclidean(features)
        total = up.shape[1] + skip.shape[1]
        scales = (1.0, 1.0) if mistake == "no_beta" else (beta(total) / beta(up.shape[1]), beta(total) / beta(skip.shape[1]))
        features = block(np.concatenate([scales[0] * up, scales[1] * skip], axis=1), f"decoder.{index}")
    return layer(features, "head")


def euclidean_unet(parameters: dict[str, np.ndarray], image: np.ndarray, *, normalization: str = "layer", eps: float = 1e-5,
                   feature_down_scaling: bool = False, c1: float = 0.1, m1: float = 1.0, input_scale: float = 0.1,
                   record: dict[str, tuple[np.ndarray, np.ndarray]] | None = None) -> np.ndarray:
    """Matched Euclidean generator (``layer``) and the conventional U-Net (``instance``); raw head output.

    ``record`` receives, per block convolution, its output before the bias is added and the normalized map
    (after the fixed factor, before the activation).
    """

    def block(features: np.ndarray, name: str) -> np.ndarray:
        for part in ("first", "second"):
            linear = conv(features, parameters[f"{name}.{part}.weight"], np.zeros_like(parameters[f"{name}.{part}.bias"]))
            features = linear + parameters[f"{name}.{part}.bias"][None, :, None, None]
            features = layer_norm(features, eps) if normalization == "layer" else instance_norm(features, eps)
            if feature_down_scaling:
                features = features * radial_factor(features.shape[1], c1, m1)
            if record is not None:
                record[f"{name}.{part}"] = (linear, features)
            features = relu(features)
        return features

    encoders, decoders = _blocks(parameters)
    features = input_scale * image if feature_down_scaling else image
    skips = []
    for index in range(encoders):
        features = block(features, f"encoder.{index}")
        skips.append(features)
        features = mean_pool(features)
    features = block(features, "bottleneck")
    for index in range(decoders):
        features = block(np.concatenate([double_euclidean(features), skips[-1 - index]], axis=1), f"decoder.{index}")
    return conv(features, parameters["head.weight"], parameters["head.bias"])


# ---- optimizer -------------------------------------------------------------------------------------
def adam_updates(gradients: list[np.ndarray], learning_rate: float, b1: float, b2: float, eps: float) -> list[np.ndarray]:
    """Parameter changes of Adam (Kingma and Ba, 2015, Algorithm 1) for a sequence of gradients."""

    m = np.zeros_like(gradients[0])
    v = np.zeros_like(gradients[0])
    changes = []
    for t, g in enumerate(gradients, start=1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        changes.append(-learning_rate * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps))
    return changes


# ---- NAFNet (pilot arms 1 to 4) --------------------------------------------------------------------
# Written from the definition in Chen et al., "Simple Baselines for Image Restoration" (ECCV 2022), Sec. 3 and
# Fig. 3c, and the pilot protocol, section 3.  Convolutions are evaluated position by position.
NAFNET_MISTAKES = ("none", "factor_after_shift", "input_scaled_in_residual", "factor_on_first_norm_only", "unbiased_variance",
                   "eps_outside_root", "gate_sum", "no_channel_attention")


def cross_correlation(features: np.ndarray, kernel: np.ndarray, bias: np.ndarray | None = None, *, stride: int = 1, padding: int = 0,
                      groups: int = 1) -> np.ndarray:
    """``out[n, o, i, j] = sum_{c, a, b} kernel[o, c, a, b] * padded[n, c, i s + a, j s + b] + bias[o]`` per group."""

    n, _, height, width = features.shape
    out_channels, group_in, k, _ = kernel.shape
    group_out = out_channels // groups
    padded = np.pad(features, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    out_height = (height + 2 * padding - k) // stride + 1
    out_width = (width + 2 * padding - k) // stride + 1
    out = np.zeros((n, out_channels, out_height, out_width))
    for group in range(groups):
        part = padded[:, group * group_in : (group + 1) * group_in]
        weights = kernel[group * group_out : (group + 1) * group_out]
        for i in range(out_height):
            for j in range(out_width):
                field = part[:, :, i * stride : i * stride + k, j * stride : j * stride + k]
                out[:, group * group_out : (group + 1) * group_out, i, j] = np.einsum("ncab,ocab->no", field, weights)
    return out if bias is None else out + bias[None, :, None, None]


def pixel_shuffle(features: np.ndarray, factor: int = 2) -> np.ndarray:
    """``out[n, c, h r + a, w r + b] = in[n, c r^2 + a r + b, h, w]``."""

    n, channels, height, width = features.shape
    out = np.zeros((n, channels // factor**2, height * factor, width * factor))
    for c in range(channels // factor**2):
        for a in range(factor):
            for b in range(factor):
                out[:, c, a::factor, b::factor] = features[:, c * factor**2 + a * factor + b]
    return out


def nafnet(parameters: dict[str, np.ndarray], image: np.ndarray, *, enc_blk_nums: tuple[int, ...], middle_blk_num: int,
           dec_blk_nums: tuple[int, ...], feature_down_scaling: bool = False, input_scale: float = 0.1, c1: float = 0.1, m1: float = 1.0,
           eps: float = 1e-6, mistake: str = "none", record: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """NAFNet output (image plus residual) for sizes that are multiples of ``2 ** len(enc_blk_nums)``.

    ``record`` receives, by layer name, the output of every normalization and the output of every convolution
    before its bias is added.
    """

    def norm(features: np.ndarray, name: str, first: bool) -> np.ndarray:
        gain = parameters[f"{name}.weight"][None, :, None, None]
        shift = parameters[f"{name}.bias"][None, :, None, None]
        normalized = layer_norm(features, eps, mistake)
        factor = radial_factor(features.shape[1], c1, m1) if feature_down_scaling else 1.0
        if mistake == "factor_on_first_norm_only" and not first:
            factor = 1.0
        if mistake == "factor_after_shift":
            return factor * (gain * normalized + shift)
        if record is not None:
            record[name] = gain * (factor * normalized) + shift
        return gain * (factor * normalized) + shift

    def convolution(features: np.ndarray, name: str, **options) -> np.ndarray:
        linear = cross_correlation(features, parameters[f"{name}.weight"], None, **options)
        if record is not None:
            record[name] = linear
        bias = parameters.get(f"{name}.bias")
        return linear if bias is None else linear + bias[None, :, None, None]

    def gate(features: np.ndarray) -> np.ndarray:
        half = features.shape[1] // 2
        if mistake == "gate_sum":
            return features[:, :half] + features[:, half:]
        return features[:, :half] * features[:, half:]

    def block(features: np.ndarray, name: str) -> np.ndarray:
        wide = parameters[f"{name}.conv1.weight"].shape[0]
        branch = convolution(norm(features, f"{name}.norm1", True), f"{name}.conv1")
        branch = gate(convolution(branch, f"{name}.conv2", padding=1, groups=wide))
        if mistake != "no_channel_attention":
            branch = branch * convolution(branch.mean(axis=(2, 3), keepdims=True), f"{name}.sca.1")
        middle = features + parameters[f"{name}.beta"] * convolution(branch, f"{name}.conv3")
        branch = gate(convolution(norm(middle, f"{name}.norm2", False), f"{name}.conv4"))
        return middle + parameters[f"{name}.gamma"] * convolution(branch, f"{name}.conv5")

    scale = input_scale if feature_down_scaling else 1.0
    features = convolution(scale * image, "intro", padding=1)
    skips = []
    for stage, count in enumerate(enc_blk_nums):
        for index in range(count):
            features = block(features, f"encoders.{stage}.{index}")
        skips.append(features)
        features = convolution(features, f"downs.{stage}", stride=2)
    for index in range(middle_blk_num):
        features = block(features, f"middle_blks.{index}")
    for stage, count in enumerate(dec_blk_nums):
        features = pixel_shuffle(convolution(features, f"ups.{stage}.0")) + skips[-1 - stage]
        for index in range(count):
            features = block(features, f"decoders.{stage}.{index}")
    residual = convolution(features, "ending", padding=1)
    return residual + (scale * image if mistake == "input_scaled_in_residual" else image)


# ---- Gaussian input noise of the augmentation arms -----------------------------------------------------
def gaussian_augmentation(source: np.ndarray, uniform: np.ndarray, normal: np.ndarray, sigma_max_8bit: float) -> np.ndarray:
    """``clip(x + (u * sigma_max / 255) * z, 0, 1)`` with one ``u`` in [0, 1) per image and one ``z`` per pixel."""

    sigma = uniform.reshape(-1, 1, 1, 1) * (sigma_max_8bit / 255.0)
    return np.clip(source + sigma * normal, 0.0, 1.0)


# ---- power in bands of radial frequency, by the definition of the discrete Fourier transform ---------------
def dft2_power(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``|sum_{y, x} f[y, x] exp(-2 pi i (u y / H + v x / W))|^2`` for every (u, v), and the radial frequency
    ``sqrt(fy^2 + fx^2)`` in cycles per pixel with ``fy = u / H`` folded into ``[-1/2, 1/2)``."""

    height, width = field.shape
    rows = np.exp(-2j * np.pi * np.outer(np.arange(height), np.arange(height)) / height)
    columns = np.exp(-2j * np.pi * np.outer(np.arange(width), np.arange(width)) / width)
    power = np.abs(rows @ field @ columns.T) ** 2
    fy = ((np.arange(height) + height // 2) % height - height // 2) / height
    fx = ((np.arange(width) + width // 2) % width - width // 2) / width
    return power, np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)


def band_power_ratio(change_out: np.ndarray, change_in: np.ndarray, low: float, high: float, closed: bool) -> float:
    """Power of ``change_out`` over that of ``change_in`` (stacks of images) at radial frequencies in the band."""

    numerator = denominator = 0.0
    for out_field, in_field in zip(change_out, change_in, strict=True):
        power_out, radius = dft2_power(out_field)
        power_in, _ = dft2_power(in_field)
        inside = (radius >= low) & ((radius <= high) if closed else (radius < high))
        numerator += power_out[inside].sum()
        denominator += power_in[inside].sum()
    return float(numerator / denominator)
