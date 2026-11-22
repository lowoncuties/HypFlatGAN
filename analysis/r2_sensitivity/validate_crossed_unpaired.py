"""Two independent checks of crossed_unpaired.unpaired_crossed (project rule: validate twice).

V1 (real data): on the JSRT and LoDoPaB-CT C0 - H/E inputs the estimate must reproduce the existing
CSVs (the estimate does not depend on seed pairing); the intervals are printed next to the paired ones,
which they need not equal. It also shows that r1_controls.compare cannot handle unshared seed IDs.
V2 (synthetic, known answers): (a) seed effects only, other arm constant: the RE interval must equal the
t-interval on the seed means, df = S - 1; (b) Monte Carlo under the two-way crossed model: the mean of the
variance estimate must match the analytic variance of the estimator, and RE coverage is reported;
(c) bootstrap coverage on a smaller simulation, reported (expected below 95% with few seeds).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from common import R1, gaussian_endpoints, unit_table
from crossed_unpaired import unpaired_crossed
import analyse_r1_controls as r1c

out = []
for task, csv, seeds in (("jsrt_bone", "r1c_flat_inference.csv", [1001, 1002, 1003]),
                         ("lodopab_ct_exploratory", "l0_lodopab_inference.csv", [1001, 1002, 1003])):
    ref = pd.read_csv(R1 / csv).set_index(["comparison", "endpoint"])
    ec0, ehe = gaussian_endpoints(unit_table(task, "c0")), gaussian_endpoints(unit_table(task, "he"))
    for ep, sign in (("clean", 1.0), ("deg_auc", -1.0)):
        a = sign * ec0.loc[seeds][ep].unstack("unit").sort_index().to_numpy()
        b = sign * ehe.loc[seeds][ep].unstack("unit").sort_index().to_numpy()
        r = unpaired_crossed(a, b, f"{task}|validation|{ep}")
        x = ref.loc[("flat_vs_he", ep)]
        out.append(f"V1 {task} C0 - H/E {ep}: estimate {r['estimate']:+.4f} vs CSV {x.estimate:+.4f} "
                   f"(diff {abs(r['estimate'] - x.estimate):.1e}); unpaired boot [{r['boot_lo']:.2f}, {r['boot_hi']:.2f}] "
                   f"RE [{r['re_lo']:.2f}, {r['re_hi']:.2f}] vs paired boot [{x.boot_lo:.2f}, {x.boot_hi:.2f}] "
                   f"RE [{x.re_lo:.2f}, {x.re_hi:.2f}]")
# compare() with unshared seed IDs (C0 1001-1005 vs C1 1004, 1006-1008 on LoDoPaB-CT).
e0 = gaussian_endpoints(unit_table("lodopab_ct_exploratory", "c0"))
e1 = gaussian_endpoints(unit_table("lodopab_ct_exploratory", "c1"))
e1 = e1[e1.index.get_level_values("seed") != 1005]
try:
    r = r1c.compare(e0, e1, "probe", "lodopab_ct_exploratory")
    out.append(f"V1 compare() with unshared seeds: estimate {r[1]['estimate']} (NaN means it cannot be used)")
except Exception as exc:  # noqa: BLE001
    out.append(f"V1 compare() with unshared seeds raised {type(exc).__name__}")

# V2a: exact known answer.
rng = np.random.default_rng(7)
alpha = rng.normal(0, 1.3, size=5)
a = 2.0 + np.repeat(alpha[:, None], 40, axis=1); b = np.full((4, 40), 0.5)
r = unpaired_crossed(a, b, "validation|v2a", replicates=2000)
m = alpha.mean(); se = alpha.std(ddof=1) / np.sqrt(5); t = stats.t.ppf(0.975, 4)
out.append(f"V2a estimate {r['estimate']:.6f} vs {2.0 + m - 0.5:.6f}; RE [{r['re_lo']:.6f}, {r['re_hi']:.6f}] vs "
           f"t-interval [{2.0 + m - 0.5 - t * se:.6f}, {2.0 + m - 0.5 + t * se:.6f}]; df {r['re_df']:.3f} vs 4")


# V2b: Monte Carlo under the model y = arm seed + shared unit + arm-specific unit + residual.
def simulate(rng, sa=5, sb=5, u=60, s_a=0.8, s_b=1.0, s_w=2.0, s_va=0.6, s_vb=0.5, s_e=0.9, delta=0.4):
    w = rng.normal(0, s_w, u)
    a = rng.normal(0, s_a, (sa, 1)) + w + rng.normal(0, s_va, u) + rng.normal(0, s_e, (sa, u)) + delta
    b = rng.normal(0, s_b, (sb, 1)) + w + rng.normal(0, s_vb, u) + rng.normal(0, s_e, (sb, u))
    true_var = s_a ** 2 / sa + s_b ** 2 / sb + (s_va ** 2 + s_vb ** 2) / u + s_e ** 2 * (1 / (sa * u) + 1 / (sb * u))
    return a, b, delta, true_var


rng = np.random.default_rng(11)
vs, cover = [], []
for i in range(4000):
    a, b, delta, true_var = simulate(rng)
    r = unpaired_crossed(a, b, "validation|v2b", replicates=1)
    vs.append(r["re_se"] ** 2); cover.append(r["re_lo"] <= delta <= r["re_hi"])
out.append(f"V2b mean variance estimate {np.mean(vs):.5f} vs analytic {true_var:.5f} "
           f"(ratio {np.mean(vs) / true_var:.3f}); RE coverage {np.mean(cover):.3f} over 4000 datasets")
rng = np.random.default_rng(13)
bc = []
for i in range(300):
    a, b, delta, _ = simulate(rng)
    r = unpaired_crossed(a, b, f"validation|v2c|{i}", replicates=1000)
    bc.append(r["boot_lo"] <= delta <= r["boot_hi"])
out.append(f"V2c bootstrap coverage {np.mean(bc):.3f} over 300 datasets (5 + 5 seeds; nominal 0.95)")
print("\n".join(out))
open("results/validation_crossed_unpaired.txt", "w").write("\n".join(out) + "\n")
