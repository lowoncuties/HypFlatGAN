"""Independent NumPy implementation of the reduced form of the H/E generator.

Nothing here imports HyperJAX.  Only NumPy primitives and the Python standard
library are used, so the module can be checked against HyperJAX (parity) and
against the 60-digit transcription in ``mp_validation.py``.

Network state is carried in origin-tangent coordinates t (ball point
x = exp0(t)).  Per HNN++ convolution with kernel Z (HWIO, column z_k of the
flattened (kh*kw*C, K) matrix) and offsets r_k, at curvature -c:

    q      = beta_{kh kw C}/beta_C * patch_HWC(t)          (zero padding)
    s      = sqrt(c) |q|,   rho_k = 2 sqrt(c) r_k
    a_k    = sinh(2s) cos(theta_k) cosh(rho_k) - cosh(2s) sinh(rho_k)
    g_k    = sinh(2 |z_k| asinh(a_k))
    T      = asinh(|g|) / (2 sqrt(c) |g|) * g             (= log0 of the HNN++ output)

``mode`` selects how T enters the tangent layer norm:
    "exact"  LN_eps(T): algebraically identical to HyperJAX;
    "claim"  LN_0(g):   the claimed form, scale-invariant LN without epsilon;
    "flat"   LN_eps(T_flat), T_flat = 2 (<q, z_k> - |z_k| r_k): the c -> 0 limit,
             with linear (tangent-space) instead of geodesic upsampling.
The LN output is multiplied by sigma = min(1, m / (sqrt(c_ln) sqrt(K))), where
m = max_radial_argument (``None`` gives sigma = 1) and c_ln defaults to c.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

SERIES = 1e-3  # |x| below which the analytic ratio kernels use their series


# --------------------------------------------------------------------------
# scalar helpers
# --------------------------------------------------------------------------


def log_beta(d: int) -> float:
    """log B(d/2, 1/2) via lgamma."""
    return math.lgamma(d / 2) + math.lgamma(0.5) - math.lgamma(d / 2 + 0.5)


def beta_ratio(numerator_dim: int, denominator_dim: int) -> float:
    return math.exp(log_beta(numerator_dim) - log_beta(denominator_dim))


# Optional override of the beta constants, callable(kind, numerator, denominator,
# dtype) -> float with kind "conv" or "concat".  Used only to inject the exact
# constants HyperJAX evaluates (jax.scipy.special.betaln) for parity tests.
BETA_SOURCE = None


def _beta(kind: str, numerator_dim: int, denominator_dim: int, dtype) -> float:
    if BETA_SOURCE is None:
        return beta_ratio(numerator_dim, denominator_dim)
    return BETA_SOURCE(kind, numerator_dim, denominator_dim, np.dtype(dtype).name)


def _ratio(x: np.ndarray, direct: Callable, coeffs: tuple[float, ...]) -> np.ndarray:
    """f(x)/x-type kernel: direct where |x| >= SERIES, even series otherwise."""
    small = np.abs(x) < SERIES
    safe = np.where(small, np.full_like(x, 0.5), x)  # placeholder inside every domain
    x2 = np.square(np.where(small, x, np.zeros_like(x)))
    series = np.full_like(x, coeffs[-1])
    for coeff in reversed(coeffs[:-1]):
        series = series * x2 + coeff
    return np.where(small, series, direct(safe) / safe)


def sinhc(x):
    return _ratio(x, np.sinh, (1.0, 1 / 6, 1 / 120))


def asinhc(x):
    return _ratio(x, np.arcsinh, (1.0, -1 / 6, 3 / 40))


def tanhc(x):
    return _ratio(x, np.tanh, (1.0, -1 / 3, 2 / 15))


def artanhc(x):
    return _ratio(x, np.arctanh, (1.0, 1 / 3, 1 / 5))


def exp0(t: np.ndarray, c: float) -> np.ndarray:
    sc = np.asarray(math.sqrt(c), dtype=t.dtype)
    return tanhc(sc * np.linalg.norm(t, axis=-1, keepdims=True)) * t


def log0(x: np.ndarray, c: float) -> np.ndarray:
    sc = np.asarray(math.sqrt(c), dtype=x.dtype)
    return artanhc(sc * np.linalg.norm(x, axis=-1, keepdims=True)) * x


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + np.tanh(0.5 * x))


# --------------------------------------------------------------------------
# convolution terms (shifted matmuls, no patch materialisation)
# --------------------------------------------------------------------------


def patch_terms(t: np.ndarray, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Return beta*<patch, z_k>, |q| = beta*|patch| and beta for SAME padding.

    ``kernel`` is HWIO.  Output (n, h, w) uses input t[y+dy-ph, x+dx-pw] with
    weight kernel[dy, dx] (cross-correlation), zero outside the image.
    """
    kh, kw, cin, k = kernel.shape
    n, h, w, c_t = t.shape
    assert c_t == cin
    beta = _beta("conv", kh * kw * cin, cin, t.dtype)
    ph, pw = (kh - 1) // 2, (kw - 1) // 2
    tp = np.pad(t, ((0, 0), (ph, kh - 1 - ph), (pw, kw - 1 - pw), (0, 0)))
    sq = np.pad(np.sum(np.square(t), axis=-1), ((0, 0), (ph, kh - 1 - ph), (pw, kw - 1 - pw)))
    dot = np.zeros((n * h * w, k), dtype=t.dtype)
    sq_sum = np.zeros((n, h, w), dtype=t.dtype)
    for dy in range(kh):
        for dx in range(kw):
            shifted = np.ascontiguousarray(tp[:, dy : dy + h, dx : dx + w, :]).reshape(-1, cin)
            dot += shifted @ kernel[dy, dx]
            sq_sum += sq[:, dy : dy + h, dx : dx + w]
    b = np.asarray(beta, dtype=t.dtype)
    dot = (b * dot).reshape(n, h, w, k)
    qn = b * np.sqrt(sq_sum)[..., None]
    return dot, qn, beta


def column_norms(kernel: np.ndarray) -> np.ndarray:
    return np.linalg.norm(kernel.reshape(-1, kernel.shape[-1]), axis=0)


def hnnpp_reduced(dot, qn, zn, r, c):
    """Reduced HNN++ response.  Returns g, T = kappa g, and auxiliaries."""
    dt = dot.dtype
    sc = np.asarray(math.sqrt(c), dtype=dt)
    s = sc * qn
    rho = np.asarray(2.0, dt) * sc * r
    # sinh(2s) cos(theta_k) = 2 sqrt(c) sinhc(2s) <q, z_k> / |z_k|
    direction = np.asarray(2.0, dt) * sc * sinhc(2 * s) * (dot / zn) * np.cosh(rho)
    offset = np.cosh(2 * s) * np.sinh(rho)
    a = direction - offset
    arg = 2 * zn * np.arcsinh(a)
    g = np.sinh(arg)
    gn = np.linalg.norm(g, axis=-1, keepdims=True)
    kappa = asinhc(gn) / (2 * sc)
    return g, kappa * g, {"s": s, "rho": rho, "direction": direction, "offset": offset, "a": a, "arg": arg}


def flat_response(dot, zn, r):
    return 2 * (dot - zn * r)


def layer_norm(u: np.ndarray, eps: float, sigma: float) -> np.ndarray:
    dt = u.dtype
    cen = u - np.mean(u, axis=-1, keepdims=True)
    rms = np.sqrt(np.mean(np.square(cen), axis=-1, keepdims=True))
    if eps > 0:
        den = np.hypot(rms, np.asarray(math.sqrt(eps), dt))
    else:
        den = np.where(rms > 0, rms, np.ones_like(rms))
    return cen / den * np.asarray(sigma, dt)


def radial_scale(m: float | None, c_ln: float, channels: int) -> float:
    if m is None:
        return 1.0
    return min(1.0, m / (math.sqrt(c_ln) * math.sqrt(channels)))


# --------------------------------------------------------------------------
# pooling and upsampling in tangent coordinates
# --------------------------------------------------------------------------


def avg_pool2(t: np.ndarray) -> np.ndarray:
    n, h, w, ch = t.shape
    return t.reshape(n, h // 2, 2, w // 2, 2, ch).mean(axis=(2, 4))


def tangent_midpoint(t1: np.ndarray, t2: np.ndarray, c: float) -> np.ndarray:
    """log0 of the geodesic midpoint of exp0(t1), exp0(t2) (hyperboloid model)."""
    dt = t1.dtype
    sc = np.asarray(math.sqrt(c), dt)
    u1, u2 = sc * t1, sc * t2
    n1 = np.linalg.norm(u1, axis=-1, keepdims=True)
    n2 = np.linalg.norm(u2, axis=-1, keepdims=True)
    x0, y0 = np.cosh(2 * n1), np.cosh(2 * n2)
    xs, ys = 2 * sinhc(2 * n1) * u1, 2 * sinhc(2 * n2) * u2
    lorentz = x0 * y0 - np.sum(xs * ys, axis=-1, keepdims=True)  # cosh(d) >= 1
    ms = (xs + ys) / np.sqrt(2 + 2 * lorentz)
    um = 0.5 * asinhc(np.linalg.norm(ms, axis=-1, keepdims=True)) * ms
    return um / sc


def upsample2(t: np.ndarray, c: float, geodesic: bool) -> np.ndarray:
    """Origin-aligned x2 bilinear resize (u = i/2, replicated last row/column).

    Even outputs copy the source sample (weight 0); odd outputs are the
    midpoint of samples i and min(i+1, H-1).  Height first, then width.
    """

    def mid(a, b):
        return tangent_midpoint(a, b, c) if geodesic else 0.5 * (a + b)

    def along(x, axis):
        size = x.shape[axis]
        nxt = np.take(x, np.r_[1:size, size - 1], axis=axis)
        m = mid(x, nxt)
        out = np.stack([x, m], axis=axis + 1)
        shape = list(x.shape)
        shape[axis] = 2 * size
        return out.reshape(shape)

    return along(along(t, 1), 2)


# --------------------------------------------------------------------------
# network
# --------------------------------------------------------------------------

BLOCKS = ("E1", "E2", "E3", "E4", "B", "D4", "D3", "D2", "D1")


def net_from_params(params: Any, dtype) -> dict:
    """Convert a PoincareUNetReferenceParams PyTree to plain NumPy arrays."""
    blocks = [*params.encoder, params.bottleneck, *params.decoder]
    conv = lambda p: (np.asarray(p.kernel, dtype=dtype), np.asarray(p.offset, dtype=dtype))
    return {
        "blocks": [(conv(b.first), conv(b.second)) for b in blocks],
        "head": conv(params.output_head),
    }


def conv_layer(t, kernel, offset, c, *, mode, eps, sigma, hook=None, name=""):
    """One HNN++ conv followed by the tangent layer norm (no activation)."""
    dot, qn, beta = patch_terms(t, kernel)
    zn = column_norms(kernel)
    if mode == "flat":
        T = flat_response(dot, zn, offset)
        n = layer_norm(T, eps, sigma)
        g = aux = None
    else:
        g, T, aux = hnnpp_reduced(dot, qn, zn, offset, c)
        n = layer_norm(g, 0.0, sigma) if mode == "claim" else layer_norm(T, eps, sigma)
    if hook is not None:
        hook(name, {"kernel_shape": kernel.shape, "t_in": t, "dot": dot, "qn": qn, "beta": beta, "zn": zn, "r": offset,
                    "g": g, "T": T, "n": n, "aux": aux, "c": c, "eps": eps, "sigma": sigma})
    return n


def block(t, convs, c, *, mode, eps, m, c_ln, hook=None, name=""):
    (k1, r1), (k2, r2) = convs
    a = np.maximum(conv_layer(t, k1, r1, c, mode=mode, eps=eps,
                              sigma=radial_scale(m, c_ln, k1.shape[-1]), hook=hook, name=name + ".conv1"), 0)
    return np.maximum(conv_layer(a, k2, r2, c, mode=mode, eps=eps,
                                 sigma=radial_scale(m, c_ln, k2.shape[-1]), hook=hook, name=name + ".conv2"), 0)


def fuse(t_up: np.ndarray, t_skip: np.ndarray) -> np.ndarray:
    d = t_up.shape[-1] + t_skip.shape[-1]
    dt = t_up.dtype
    return np.concatenate(
        [np.asarray(_beta("concat", d, t_up.shape[-1], dt), dt) * t_up,
         np.asarray(_beta("concat", d, t_skip.shape[-1], dt), dt) * t_skip], axis=-1)


def head(t, kernel, offset, c, *, mode, hook=None):
    dot, qn, beta = patch_terms(t, kernel)
    zn = column_norms(kernel)
    if mode == "flat":
        T, g, aux = flat_response(dot, zn, offset), None, None
    else:
        g, T, aux = hnnpp_reduced(dot, qn, zn, offset, c)
    if hook is not None:
        hook("head", {"kernel_shape": kernel.shape, "t_in": t, "dot": dot, "qn": qn, "beta": beta, "zn": zn, "r": offset,
                      "g": g, "T": T, "n": None, "aux": aux, "c": c, "eps": None, "sigma": None})
    return T


def forward(net, image, *, c, mode="exact", m=1.0, eps=1e-5, alpha=0.1, c_ln=None,
            geodesic=None, dtype=np.float64, hook=None, upsample_hook=None):
    """Reduced-form forward.  Returns (raw head tangent, sigmoid, block tangents)."""
    c_ln = c if c_ln is None else c_ln
    geodesic = (mode != "flat") if geodesic is None else geodesic
    kw = dict(mode=mode, eps=eps, m=m, c_ln=c_ln, hook=hook)
    t = np.asarray(alpha, dtype) * np.asarray(image, dtype)
    blocks = net["blocks"]
    outs, skips = [], []
    for level in range(4):
        t = block(t, blocks[level], c, name=BLOCKS[level], **kw)
        outs.append(t)
        skips.append(t)
        t = avg_pool2(t)
    t = block(t, blocks[4], c, name="B", **kw)
    outs.append(t)
    for i, level in enumerate(range(3, -1, -1)):
        up = upsample2(t, c, geodesic)
        if upsample_hook is not None:
            upsample_hook(BLOCKS[5 + i], t, up)
        t = block(fuse(up, skips[level]), blocks[5 + i], c, name=BLOCKS[5 + i], **kw)
        outs.append(t)
    raw = head(t, *net["head"], c, mode=mode, hook=hook)
    return raw, sigmoid(raw), outs
