"""V1: the bone-residual ratio and region PSNR on synthetic arrays with known answers."""
from __future__ import annotations

import numpy as np

from server_bone_metric import measures, measures_loop

rng = np.random.default_rng(0)
tgt = rng.integers(60, 200, size=(64, 64)).astype(np.uint8)  # no wrap when bone is subtracted
bone = np.zeros((64, 64), dtype=np.int32)
bone[10:30, :] = 40          # region: 20 rows x 64 cols with a bone signal of 40 codes
bone[40:44, :] = 3           # weak signal, outside the region for k = 5
src = (tgt.astype(np.int32) - bone).astype(np.uint8)  # bones darker in the radiograph
k = 5
assert int(tgt.min()) - int(bone.max()) >= 0 and abs(((tgt.astype(np.int32) - src.astype(np.int32)) > k).mean() - 20 / 64) < 1e-12
region = (tgt.astype(np.int32) - src.astype(np.int32)) > k
s, t = src / 255.0, tgt / 255.0

checks = []
for name, out, want in (("identity", s, 1.0), ("perfect", t, 0.0), ("half", t + 0.5 * (s - t), 0.5),
                        ("over", t - 0.25 * (s - t), 0.25)):
    m = measures(out, src, tgt, k)
    checks.append((name, m["ratio"], want))
    assert abs(m["ratio"] - want) < 1e-12, (name, m["ratio"], want)
assert abs(measures(s, src, tgt, k)["region_frac"] - region.mean()) < 1e-15

# Region PSNR: half suppression leaves an error of 20 codes inside the region; outside, the weak
# 3-code signal and zero elsewhere.
m = measures(t + 0.5 * (s - t), src, tgt, k)
want_in = 10 * np.log10(1 / (20 / 255.0) ** 2)
err_out = (0.5 * (s - t))[~region]
want_out = 10 * np.log10(1 / np.mean(err_out ** 2))
assert abs(m["psnr_in"] - want_in) < 1e-9 and abs(m["psnr_out"] - want_out) < 1e-9

# Loop path agrees with the vectorized path on a noisy output.
out = np.clip(t + 0.3 * (s - t) + rng.normal(0, 0.02, size=t.shape), 0, 1)
a, b = measures(out, src, tgt, k), measures_loop(out, src, tgt, k)
diff = max(abs(a[x] - b[x]) for x in b)
assert diff < 1e-9, diff
print("V1 passed:", [(n, round(r, 12), w) for n, r, w in checks], f"in/out PSNR exact; loop vs vector {diff:.1e}")
