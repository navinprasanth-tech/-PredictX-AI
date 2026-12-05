"""Combined 8-feature motor vector extraction and validation for Random Forest inference."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ml.feature_extraction.current import (
    CURRENT_DEADBAND_A,
    CURRENT_WINDOW_SIZE,
    extract_current_core_features,
)
from ml.feature_extraction.vibration import (
    VIBRATION_MIN_MAGNITUDE_MS2,
    VIBRATION_WINDOW_SIZE,
    extract_vibration_core_features,
)

RF_FEATURE_NAMES: tuple[str, ...] = (
    "vib_rms",
    "vib_mean",
    "vib_std",
    "current_rms",
    "current_mean",
    "current_std",
    "rpm",
    "temp_C",
)

RPM_EMA_ALPHA = 0.3
RPM_EMA_DECAY = 0.7
RPM_MAX_VALID = 3000.0

TEMP_MIN_VALID_C = -55.0
TEMP_MAX_VALID_C = 125.0
TEMP_DISCONNECT_SENTINEL_C = -127.0


def _validate_finite_scalar(value: float, name: str) -> float:
    """Validate that a scalar value is not None/bool and is finite."""
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite numeric scalar, got {value!r}")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return scalar


def compute_rpm_ema(raw_rpm: float, previous_rpm: float = 0.0) -> float:
    """Apply original firmware EMA filter: 0.7 * previous + 0.3 * current."""
    current = _validate_finite_scalar(raw_rpm, "raw_rpm")
    previous = _validate_finite_scalar(previous_rpm, "previous_rpm")
    if current < 0.0 or current > RPM_MAX_VALID:
        raise ValueError(
            f"raw_rpm must be within [0, {RPM_MAX_VALID}], got {current}"
        )
    if previous < 0.0 or previous > RPM_MAX_VALID:
        raise ValueError(
            f"previous_rpm must be within [0, {RPM_MAX_VALID}], got {previous}"
        )
    return float(RPM_EMA_DECAY * previous + RPM_EMA_ALPHA * current)


def validate_temperature(temp_c: float) -> float:
    """Validate DS18B20 temperature in Celsius within [-55, 125] and reject -127."""
    temp = _validate_finite_scalar(temp_c, "temp_C")
    if temp == TEMP_DISCONNECT_SENTINEL_C:
        raise ValueError("Temperature matches DS18B20 disconnect sentinel (-127 C)")
    if temp < TEMP_MIN_VALID_C or temp > TEMP_MAX_VALID_C:
        raise ValueError(
            f"temp_C must be within [{TEMP_MIN_VALID_C}, {TEMP_MAX_VALID_C}], got {temp}"
        )
    return temp


def validate_eight_features(
    features: Mapping[str, float] | Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Validate and normalize the exact 8-feature vector in canonical order."""
    if features is None:
        raise ValueError("features must not be None")

    if isinstance(features, Mapping):
        missing = [name for name in RF_FEATURE_NAMES if name not in features]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        ordered = {
            name: _validate_finite_scalar(features[name], name)
            for name in RF_FEATURE_NAMES
        }
    else:
        arr = np.asarray(features, dtype=np.float64)
        if arr.ndim != 1 or arr.size != len(RF_FEATURE_NAMES):
            raise ValueError(
                f"Expected {len(RF_FEATURE_NAMES)} ordered features, got shape {arr.shape}"
            )
        ordered = {
            name: _validate_finite_scalar(float(arr[idx]), name)
            for idx, name in enumerate(RF_FEATURE_NAMES)
        }

    for name in RF_FEATURE_NAMES[:-1]:
        if ordered[name] < 0.0:
            raise ValueError(f"{name} must be non-negative, got {ordered[name]}")

    if ordered["rpm"] > RPM_MAX_VALID:
        raise ValueError(
            f"rpm exceeds maximum valid limit ({RPM_MAX_VALID}), got {ordered['rpm']}"
        )
    validate_temperature(ordered["temp_C"])
    return ordered


def features_to_dataframe(
    features: Mapping[str, float] | Sequence[float] | np.ndarray,
) -> pd.DataFrame:
    """Validate 8 features and return a 1-row DataFrame in exact Random Forest column order."""
    ordered = validate_eight_features(features)
    return pd.DataFrame([[ordered[name] for name in RF_FEATURE_NAMES]], columns=list(RF_FEATURE_NAMES))


def extract_motor_features(
    vibration_samples: Sequence[float] | np.ndarray,
    current_samples: Sequence[float] | np.ndarray,
    rpm: float,
    temp_c: float,
    previous_rpm: float = 0.0,
    apply_rpm_ema: bool = True,
    expected_vib_samples: int | None = VIBRATION_WINDOW_SIZE,
    expected_current_samples: int | None = CURRENT_WINDOW_SIZE,
    current_deadband_a: float = CURRENT_DEADBAND_A,
    min_vib_magnitude: float = VIBRATION_MIN_MAGNITUDE_MS2,
) -> dict[str, float]:
    """Extract and validate the exact 8-feature dictionary from raw motor sensor windows."""
    vib = extract_vibration_core_features(
        vibration_samples,
        expected_samples=expected_vib_samples,
        min_magnitude=min_vib_magnitude,
    )
    curr = extract_current_core_features(
        current_samples,
        expected_samples=expected_current_samples,
        deadband_a=current_deadband_a,
    )
    rpm_val = (
        compute_rpm_ema(rpm, previous_rpm=previous_rpm)
        if apply_rpm_ema
        else _validate_finite_scalar(rpm, "rpm")
    )
    temp_val = validate_temperature(temp_c)

    combined = {
        "vib_rms": vib["vib_rms"],
        "vib_mean": vib["vib_mean"],
        "vib_std": vib["vib_std"],
        "current_rms": curr["current_rms"],
        "current_mean": curr["current_mean"],
        "current_std": curr["current_std"],
        "rpm": rpm_val,
        "temp_C": temp_val,
    }
    return validate_eight_features(combined)
