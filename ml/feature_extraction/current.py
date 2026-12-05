"""Current feature extraction matching the multisensor motor contract."""

from __future__ import annotations

from typing import Sequence

import numpy as np

CURRENT_WINDOW_SIZE = 500
CURRENT_DEADBAND_A = 0.05


def _prepare_rectified_current(
    samples: Sequence[float] | np.ndarray,
    expected_samples: int | None = CURRENT_WINDOW_SIZE,
    deadband_a: float = CURRENT_DEADBAND_A,
) -> np.ndarray:
    """Validate current samples, apply 0.05 A deadband, and take absolute magnitude."""
    if samples is None:
        raise ValueError("current samples must not be None")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"current samples must be 1-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("current samples must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError("current samples contain NaN or non-finite values")
    if expected_samples is not None and arr.size != expected_samples:
        raise ValueError(f"Expected {expected_samples} current samples, got {arr.size}")
    if deadband_a < 0:
        raise ValueError(f"deadband_a must be non-negative, got {deadband_a}")

    magnitude = np.abs(arr)
    return np.where(magnitude < deadband_a, 0.0, magnitude)


def extract_current_core_features(
    samples: Sequence[float] | np.ndarray,
    expected_samples: int | None = CURRENT_WINDOW_SIZE,
    deadband_a: float = CURRENT_DEADBAND_A,
) -> dict[str, float]:
    """Extract the exact 3 current features required by the 8-feature Random Forest.

    Reproduces ``multisensor_reference/Firmware/sensors.h::readCurrent``:
    500 samples, ``|I| < 0.05 A`` deadband zeroed, absolute magnitude,
    population std (ddof=0), and ``current_rms = sqrt(variance + mean^2)``.
    """
    magnitude = _prepare_rectified_current(
        samples,
        expected_samples=expected_samples,
        deadband_a=deadband_a,
    )
    mean = float(np.mean(magnitude))
    variance = float(np.var(magnitude, ddof=0))
    std = float(np.sqrt(max(variance, 0.0)))
    rms = float(np.sqrt(max(variance, 0.0) + mean * mean))

    return {
        "current_rms": rms,
        "current_mean": mean,
        "current_std": std,
    }


def extract_current_diagnostic_features(
    samples: Sequence[float] | np.ndarray,
    expected_samples: int | None = CURRENT_WINDOW_SIZE,
    deadband_a: float = CURRENT_DEADBAND_A,
) -> dict[str, float]:
    """Extract core current features plus diagnostic variation metrics (not for RF)."""
    magnitude = _prepare_rectified_current(
        samples,
        expected_samples=expected_samples,
        deadband_a=deadband_a,
    )
    core = extract_current_core_features(
        samples,
        expected_samples=expected_samples,
        deadband_a=deadband_a,
    )
    mean = core["current_mean"]
    std = core["current_std"]
    core["current_variation"] = float(np.ptp(magnitude))
    core["current_cv"] = float(std / mean) if mean > 0.0 else 0.0
    return core
