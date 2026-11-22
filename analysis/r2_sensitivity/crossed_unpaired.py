"""Two-arm crossed inference when the arms do not share seed IDs (prepared for Amendment 7a).

Amendment 7a compares C0 (LoDoPaB-CT seeds 1001-1005) with C1 (valid seeds 1004, 1006-1009). The
existing r1_controls.compare pairs seeds by ID, which these arms cannot do: pandas aligns the two
tables on (seed, unit), so a seed present in only one arm becomes NaN and the comparison fails.
This function keeps the test units paired and treats the two seed sets as independent samples.

Estimate: mean over units of (arm-a seed mean - arm-b seed mean) = grand mean a - grand mean b.
Bootstrap: 10,000 replicates; each replicate resamples the seeds of a and of b independently and
the units once, shared by both arms. The generator is seeded from the namespace as in
seed_robust_inference.derived_seed. Draw order per replicate: seeds a, seeds b, units.
Random-effects interval: with the unit-level difference d_u = mean_a[., u] - mean_b[., u],
    Var = s2(d_u)/U + max(MS_seed_a - MS_res_a, 0)/(U S_a) + max(MS_seed_b - MS_res_b, 0)/(U S_b),
which is unbiased for sigma2_seed_a/S_a + sigma2_seed_b/S_b + sigma2_diff_unit/U + residual terms
under the two-way crossed model of each arm; the degrees of freedom are Satterthwaite's for this
linear combination of mean squares. With identical seed sets the paired analysis
(r1_controls.compare) remains the one prespecified for paired arms.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

import common  # noqa: F401  (puts the shared analysis modules on the path)
from seed_robust_inference import REPLICATES, derived_seed


def _two_way_ms(m: np.ndarray) -> tuple[float, float, int, int]:
    s, u = m.shape
    grand = m.mean(); sm = m.mean(axis=1); um = m.mean(axis=0)
    ms_s = u * np.sum((sm - grand) ** 2) / (s - 1)
    resid = m - sm[:, None] - um[None, :] + grand
    ms_e = np.sum(resid ** 2) / ((s - 1) * (u - 1))
    return float(ms_s), float(ms_e), s - 1, (s - 1) * (u - 1)


def unpaired_crossed(a: np.ndarray, b: np.ndarray, namespace: str, replicates: int = REPLICATES) -> dict:
    """a: S_a x U, b: S_b x U, same unit order; positive estimate favours a when larger is better."""
    if a.shape[1] != b.shape[1]:
        raise ValueError("arms must share the test units")
    sa, u = a.shape; sb = b.shape[0]
    est = float(a.mean() - b.mean())
    rng = np.random.Generator(np.random.PCG64(derived_seed(namespace)))
    boot = np.empty(replicates)
    for i in range(replicates):
        ia = rng.integers(0, sa, size=sa); ib = rng.integers(0, sb, size=sb); iu = rng.integers(0, u, size=u)
        boot[i] = a[ia[:, None], iu[None, :]].mean() - b[ib[:, None], iu[None, :]].mean()
    lo, hi = np.quantile(boot, [0.025, 0.975])

    d = a.mean(axis=0) - b.mean(axis=0)
    ms_d, df_d = float(np.var(d, ddof=1)), u - 1
    terms = [(ms_d / u, df_d, ms_d / u)]  # (component, df, coefficient * MS) for Satterthwaite
    var = ms_d / u
    for m, s in ((a, sa), (b, sb)):
        ms_s, ms_e, df_s, df_e = _two_way_ms(m)
        if ms_s > ms_e:
            var += (ms_s - ms_e) / (u * s)
            terms += [(None, df_s, ms_s / (u * s)), (None, df_e, -ms_e / (u * s))]
    df = var ** 2 / sum(c ** 2 / k for _, k, c in terms)
    se = np.sqrt(var); t = stats.t.ppf(0.975, df)
    return dict(estimate=est, boot_lo=float(lo), boot_hi=float(hi), re_lo=est - t * se, re_hi=est + t * se,
                re_df=float(df), re_se=float(se), seeds_a=sa, seeds_b=sb, units=u)
