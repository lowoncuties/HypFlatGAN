"""Endpoints and intervals of the first study, from per-image test metrics (NumPy, pandas, SciPy).

Definitions
-----------
unit table      PSNR averaged within independent unit (radiograph) over the noise realizations of a level
clean           PSNR at level 0
degradation AUC trapezoid area of (clean PSNR - PSNR) over the normalized severity j / 7 (lower = more robust)
absolute mean   mean PSNR over the levels with noise
collapse        a run collapses if, at the strongest level, more than half of the units have a mean PSNR below
                the PSNR of their noisy input (realization 0)
valid           a run is valid if its mean clean PSNR exceeds the PSNR of the identity map (input against
                target, mean over units)
intervals       paired crossed bootstrap over seeds and units (10,000 replicates, root seed 314159, stream
                derived from a name by SHA-256) and the crossed random-effects interval with Satterthwaite
                degrees of freedom
orientation     ``compare(a, b)`` is positive when arm ``a`` is better: clean = a - b, AUC = b - a
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy import stats

BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_ROOT_SEED = 314159
COLLAPSE_RATE = 0.5


def unit_table(metrics: pd.DataFrame, value: str = "psnr_db", axis: str = "gaussian") -> pd.DataFrame:
    part = metrics[metrics["corruption_axis"] == axis]
    return (part.groupby(["seed", "independent_unit_id", "severity_order"], as_index=False)
                .agg(**{value: (value, "mean"), "normalized_severity": ("normalized_severity", "first")}))


def endpoints(table: pd.DataFrame, value: str = "psnr_db") -> pd.DataFrame:
    rows = []
    for (seed, unit), group in table.groupby(["seed", "independent_unit_id"]):
        group = group.sort_values("severity_order")
        p = group[value].to_numpy(np.float64)
        x = group["normalized_severity"].to_numpy(np.float64)
        area = float(np.sum((x[1:] - x[:-1]) * ((p[0] - p[1:]) + (p[0] - p[:-1])) / 2.0))
        rows.append({"seed": seed, "unit": unit, "clean": p[0], "deg_auc": area, "abs_mean": float(np.mean(p[1:]))})
    return pd.DataFrame(rows).set_index(["seed", "unit"]).sort_index()


def input_psnr(metrics: pd.DataFrame, severity_order: int, axis: str = "gaussian") -> pd.Series:
    """PSNR of the test input against the target per unit (realization 0), from any run of the block."""

    part = metrics[(metrics["corruption_axis"] == axis) & (metrics["severity_order"] == severity_order) & (metrics["replicate"] == 0)]
    return part.drop_duplicates("independent_unit_id").set_index("independent_unit_id")["psnr_input_db"]


def below_identity_rate(table: pd.DataFrame, noisy_input: pd.Series, severity_order: int, value: str = "psnr_db") -> pd.Series:
    top = table[table["severity_order"] == severity_order].copy()
    top["below"] = top[value].to_numpy() < noisy_input.reindex(top["independent_unit_id"]).to_numpy()
    return top.groupby("seed")["below"].mean()


def derived_seed(namespace: str) -> int:
    material = f"hypergan-post-m4-generator-bootstrap-v1|{BOOTSTRAP_ROOT_SEED}|{namespace}"
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big")


def crossed_bootstrap(matrix: np.ndarray, namespace: str) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(derived_seed(namespace)))
    out = np.empty(BOOTSTRAP_REPLICATES)
    for index in range(BOOTSTRAP_REPLICATES):
        s = rng.integers(0, matrix.shape[0], size=matrix.shape[0])
        u = rng.integers(0, matrix.shape[1], size=matrix.shape[1])
        out[index] = np.mean(matrix[s[:, None], u[None, :]], dtype=np.float64)
    return out


def crossed_random_effects_interval(matrix: np.ndarray) -> tuple[float, float, float]:
    seeds, units = matrix.shape
    grand = matrix.mean()
    seed_means, unit_means = matrix.mean(axis=1), matrix.mean(axis=0)
    ms_seed = units * np.sum((seed_means - grand) ** 2) / (seeds - 1)
    ms_unit = seeds * np.sum((unit_means - grand) ** 2) / (units - 1)
    residual = matrix - seed_means[:, None] - unit_means[None, :] + grand
    ms_residual = np.sum(residual**2) / ((seeds - 1) * (units - 1))
    combined = max(ms_seed + ms_unit - ms_residual, ms_seed / units)
    standard_error = np.sqrt(combined / (seeds * units))
    df = combined**2 / (ms_seed**2 / (seeds - 1) + ms_unit**2 / (units - 1) + ms_residual**2 / ((seeds - 1) * (units - 1)))
    t = stats.t.ppf(0.975, df)
    return float(grand - t * standard_error), float(grand + t * standard_error), float(df)


def compare(a: pd.DataFrame, b: pd.DataFrame, name: str, dataset: str) -> pd.DataFrame:
    """Paired contrasts of two arms' endpoint tables (same seeds and units)."""

    rows = []
    for endpoint, sign in (("clean", 1.0), ("deg_auc", -1.0)):
        difference = sign * (a[endpoint] - b[endpoint])
        matrix = difference.unstack("unit").sort_index().to_numpy(np.float64)
        if np.isnan(matrix).any():
            raise ValueError(f"{name}: the two arms are not paired on the same seeds and units")
        boot = crossed_bootstrap(matrix, f"{dataset}|mean_within_independent_unit|{endpoint}|psnr_db|{name}")
        low, high = np.quantile(boot, [0.025, 0.975])
        re_low, re_high, df = crossed_random_effects_interval(matrix)
        rows.append({"comparison": name, "endpoint": endpoint, "estimate": float(matrix.mean()), "boot_lo": float(low),
                     "boot_hi": float(high), "re_lo": re_low, "re_hi": re_high, "re_df": df,
                     "seed_means": " ".join(f"{value:.2f}" for value in matrix.mean(axis=1)),
                     "seeds": matrix.shape[0], "units": matrix.shape[1]})
    return pd.DataFrame(rows)
