"""Test-time corruptions of the first study (NumPy), unchanged.

The random stream of a corrupted input is a pure function of the dataset name, the protocol version, the image
identifier, the corruption, its severity and the replicate number, so every arm and every framework receives
identical corrupted inputs.  ``gaussian_axis_cases`` is the Gaussian axis of the first study's grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .seeding import stable_digest


@dataclass(frozen=True)
class CorruptionCase:
    """One ordered corruption severity in the paper evaluation grid."""

    corruption: str
    axis: str
    severity: float
    severity_label: str
    severity_order: int
    normalized_severity: float
    stochastic: bool


@dataclass(frozen=True)
class CorruptionResult:
    """One corrupted float32 image and its exact deterministic provenance."""

    image: np.ndarray
    key_material: str
    key_sha256: str
    clipping_fraction: float


def paper_corruption_cases() -> tuple[CorruptionCase, ...]:
    """Return the prospectively ordered five-family robustness grid.

    Brightness and contrast have separate lower/upper branches because values
    below and above one are different directions, not one monotone severity
    axis. Nominal performance is evaluated once as Gaussian severity zero and
    is joined to every axis by the analysis code.
    """

    cases: list[CorruptionCase] = [
        CorruptionCase("gaussian", "gaussian", 0.0, "sigma_0", 0, 0.0, False)
    ]

    def extend(
        corruption: str,
        axis: str,
        values: tuple[float, ...],
        labels: tuple[str, ...],
        *,
        stochastic: bool,
    ) -> None:
        count = len(values)
        cases.extend(
            CorruptionCase(
                corruption=corruption,
                axis=axis,
                severity=value,
                severity_label=label,
                severity_order=index,
                normalized_severity=index / count,
                stochastic=stochastic,
            )
            for index, (value, label) in enumerate(
                zip(values, labels, strict=True), start=1
            )
        )

    extend(
        "gaussian",
        "gaussian",
        (5.0, 10.0, 15.0, 25.0, 35.0, 50.0, 75.0),
        (
            "sigma_5",
            "sigma_10",
            "sigma_15",
            "sigma_25",
            "sigma_35",
            "sigma_50",
            "sigma_75",
        ),
        stochastic=True,
    )
    extend(
        "poisson",
        "poisson",
        (256.0, 128.0, 64.0, 32.0, 16.0, 8.0),
        ("peak_256", "peak_128", "peak_64", "peak_32", "peak_16", "peak_8"),
        stochastic=True,
    )
    extend(
        "speckle",
        "speckle",
        (0.02, 0.05, 0.10, 0.20, 0.30),
        ("sigma_0p02", "sigma_0p05", "sigma_0p10", "sigma_0p20", "sigma_0p30"),
        stochastic=True,
    )
    extend(
        "brightness",
        "brightness_darkening",
        (0.80, 0.65, 0.50),
        ("factor_0p80", "factor_0p65", "factor_0p50"),
        stochastic=False,
    )
    extend(
        "brightness",
        "brightness_brightening",
        (1.20, 1.35, 1.50),
        ("factor_1p20", "factor_1p35", "factor_1p50"),
        stochastic=False,
    )
    extend(
        "contrast",
        "contrast_decrease",
        (0.80, 0.65, 0.50),
        ("factor_0p80", "factor_0p65", "factor_0p50"),
        stochastic=False,
    )
    extend(
        "contrast",
        "contrast_increase",
        (1.20, 1.35, 1.50),
        ("factor_1p20", "factor_1p35", "factor_1p50"),
        stochastic=False,
    )
    return tuple(cases)


def gaussian_cases(severities_8bit: tuple[float, ...]) -> tuple[CorruptionCase, ...]:
    """Build the backward-compatible Phase 1 Gaussian-only grid."""

    if not severities_8bit or any(value < 0.0 for value in severities_8bit):
        raise ValueError("Gaussian severities must be a nonempty nonnegative tuple")
    maximum = max(severities_8bit)
    denominator = maximum if maximum > 0.0 else 1.0
    return tuple(
        CorruptionCase(
            corruption="gaussian",
            axis="gaussian",
            severity=value,
            severity_label=f"sigma_{value:g}",
            severity_order=index,
            normalized_severity=value / denominator,
            stochastic=value != 0.0,
        )
        for index, value in enumerate(severities_8bit)
    )


def fastmri_rician_cases() -> tuple[CorruptionCase, ...]:
    """Return the prospectively fixed fastMRI magnitude-noise stress grid."""

    severities = (0.0, 5.0, 10.0, 15.0, 25.0, 35.0, 50.0)
    maximum = severities[-1]
    return tuple(
        CorruptionCase(
            corruption="rician",
            axis="rician",
            severity=value,
            severity_label=f"sigma_{value:g}",
            severity_order=index,
            normalized_severity=value / maximum,
            stochastic=value != 0.0,
        )
        for index, value in enumerate(severities)
    )


def apply_corruption(
    image: np.ndarray,
    case: CorruptionCase,
    *,
    dataset: str,
    protocol_version: str,
    source_unit_id: str,
    replicate: int,
) -> CorruptionResult:
    """Apply one exact registry case to an HWC float32 image in ``[0,1]``."""

    array = np.asarray(image)
    if array.dtype != np.float32 or array.ndim != 3 or array.size == 0:
        raise ValueError("corruption input must be one nonempty HWC float32 image")
    if (
        not bool(np.all(np.isfinite(array)))
        or float(array.min()) < 0.0
        or float(array.max()) > 1.0
    ):
        raise ValueError("corruption input values must be finite and lie in [0,1]")
    if replicate < 0 or (not case.stochastic and replicate != 0):
        raise ValueError("invalid replicate for corruption case")

    key_material = (
        f"{dataset}|{protocol_version}|{source_unit_id}|{case.corruption}|"
        f"{case.severity:g}|{replicate}"
    )
    digest = stable_digest(key_material)
    rng = np.random.Generator(
        np.random.PCG64(int.from_bytes(digest[:8], "big", signed=False))
    )
    severity = np.float32(case.severity)
    if case.corruption == "gaussian":
        if case.severity == 0.0:
            unbounded = array.copy()
        else:
            noise = rng.normal(0.0, case.severity / 255.0, size=array.shape).astype(
                np.float32
            )
            unbounded = array + noise
    elif case.corruption == "poisson":
        unbounded = (
            rng.poisson(array.astype(np.float64) * case.severity).astype(np.float32)
            / severity
        )
    elif case.corruption == "speckle":
        noise = rng.normal(0.0, case.severity, size=array.shape).astype(np.float32)
        unbounded = array + array * noise
    elif case.corruption == "rician":
        if case.severity == 0.0:
            unbounded = array.copy()
        else:
            sigma = case.severity / 255.0
            real_noise = rng.normal(0.0, sigma, size=array.shape).astype(np.float32)
            imaginary_noise = rng.normal(0.0, sigma, size=array.shape).astype(
                np.float32
            )
            unbounded = np.sqrt(
                np.square(array + real_noise) + np.square(imaginary_noise)
            )
    elif case.corruption == "brightness":
        unbounded = severity * array
    elif case.corruption == "contrast":
        mean = np.mean(array, axis=(0, 1), keepdims=True, dtype=np.float32)
        unbounded = mean + severity * (array - mean)
    else:
        raise ValueError(f"unknown corruption: {case.corruption}")

    clipping_fraction = float(np.mean((unbounded < 0.0) | (unbounded > 1.0)))
    corrupted = np.clip(unbounded, 0.0, 1.0).astype(np.float32, copy=False)
    if not bool(np.all(np.isfinite(corrupted))):
        raise FloatingPointError("corruption produced non-finite pixels")
    return CorruptionResult(
        image=np.ascontiguousarray(corrupted),
        key_material=key_material,
        key_sha256=digest.hex(),
        clipping_fraction=clipping_fraction,
    )


def gaussian_axis_cases() -> tuple[CorruptionCase, ...]:
    """The Gaussian axis of the first study's grid: sigma 0 and seven levels, severity j/7."""

    return tuple(case for case in paper_corruption_cases() if case.axis == "gaussian")


__all__ = [
    "CorruptionCase",
    "CorruptionResult",
    "apply_corruption",
    "fastmri_rician_cases",
    "gaussian_axis_cases",
    "gaussian_cases",
    "paper_corruption_cases",
]
