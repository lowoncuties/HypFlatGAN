"""Validation of the M1 noise-transfer measures on maps with a known answer (runs locally, numpy only).

V1: f(x) = a x gives gain a and band power ratios a^2 in every band.
V2: an ideal low-pass map that removes all frequencies >= 1/4 cycles/pixel from the noise gives a high-band ratio
    of 0 and low/mid ratios of 1; its gain equals sqrt(fraction of noise power below 1/4), computed independently.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from m1_m3_server import transfer  # noqa: E402

rng = np.random.default_rng(0)
x0 = rng.random((256, 256))
noise = rng.normal(0, 0.1, size=x0.shape)
xs = x0 + noise
dark = x0 <= 4 / 255
out = {}
for a in (0.5, 2.0):
    r = transfer(a * x0, a * xs, x0, xs, dark)
    out[f"V1_a{a}"] = dict(gain=r["gain"], bands=[r["band_low"], r["band_mid"], r["band_high"]],
                           ok=bool(abs(r["gain"] - a) < 1e-12 and all(abs(b - a * a) < 1e-9 for b in
                                                                       (r["band_low"], r["band_mid"], r["band_high"]))))
f = np.fft.fft2(noise)
fy = np.fft.fftfreq(256)[:, None]; fx = np.fft.fftfreq(256)[None, :]
radius = np.sqrt(fx ** 2 + fy ** 2)
low_passed = np.real(np.fft.ifft2(np.where(radius < 0.25, f, 0)))
r = transfer(x0, x0 + low_passed, x0, xs, dark)
expected_gain = float(np.sqrt(np.sum(np.abs(f[radius < 0.25]) ** 2) / np.sum(np.abs(f) ** 2)))
out["V2_lowpass"] = dict(gain=r["gain"], expected_gain=expected_gain, bands=[r["band_low"], r["band_mid"], r["band_high"]],
                         ok=bool(abs(r["gain"] - expected_gain) < 1e-9 and abs(r["band_high"]) < 1e-12
                                 and abs(r["band_low"] - 1) < 1e-9 and abs(r["band_mid"] - 1) < 1e-9))
print(json.dumps(out, indent=1))
(Path(__file__).parent.parent / "results/validation_m1.json").write_text(json.dumps(out, indent=1))
