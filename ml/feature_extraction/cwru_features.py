"""Exact 23-feature extraction for 12 kHz CWRU bearing vibration windows.

Matches the feature definitions, Welch PSD settings, and exact feature column order
of ``references/bearing_reference/ml/fault_classification/cwru_xgboost.py`` and
``models/cwru_xgboost.pkl``.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from ml.datasets.cwru_loader import CWRU_TARGET_SAMPLE_RATE_HZ, CWRU_WINDOW_SIZE, CWRUWindow

CWRU_TIME_FEATURES: tuple[str, ...] = (
    "mean",
    "std",
    "variance",
    "rms",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "impulse_factor",
    "shape_factor",
    "clearance_factor",
)

CWRU_SPECTRAL_FEATURES: tuple[str, ...] = (
    "dominant_frequency_hz",
    "spectral_rms",
    "spectral_energy",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_kurtosis",
    "spectral_entropy",
    "band_energy_0_1000_hz",
    "band_energy_1000_2000_hz",
    "band_energy_2000_4000_hz",
    "band_energy_4000_6000_hz",
)

CWRU_FEATURE_NAMES: tuple[str, ...] = CWRU_TIME_FEATURES + CWRU_SPECTRAL_FEATURES
CWRU_WELCH_NPERSEG = 1024
CWRU_BAND_EDGES_HZ: tuple[int, ...] = (0, 1000, 2000, 4000, 6000)


def _validate_cwru_window(
    window: Sequence[float] | np.ndarray,
    expected_size: int | None = CWRU_WINDOW_SIZE,
) -> np.ndarray:
    if window is None:
        raise ValueError("CWRU vibration window must not be None")
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"CWRU window must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("CWRU window must not be empty")
    if expected_size is not None and arr.size != expected_size:
        raise ValueError(f"Expected {expected_size} samples, got {arr.size}")
    if not np.isfinite(arr).all():
        raise ValueError("CWRU window contains NaN or non-finite values")
    return arr


def extract_cwru_spectral_features(
    window: Sequence[float] | np.ndarray,
    sample_rate_hz: int = CWRU_TARGET_SAMPLE_RATE_HZ,
    expected_size: int | None = CWRU_WINDOW_SIZE,
) -> dict[str, float]:
    """Extract the 11 Welch PSD spectral features matching ``cwru_xgboost.py``."""
    arr = _validate_cwru_window(window, expected_size=expected_size)
    if sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    frequencies, power = welch(
        arr,
        fs=sample_rate_hz,
        nperseg=min(CWRU_WELCH_NPERSEG, len(arr)),
    )
    power = np.maximum(power, np.finfo(float).eps)
    total_power = float(np.sum(power))
    probability = power / total_power
    centroid = float(np.sum(frequencies * probability))
    bandwidth = float(np.sqrt(np.sum(((frequencies - centroid) ** 2) * probability)))
    dominant = float(frequencies[int(np.argmax(power))])
    normalized = probability / probability.sum()
    entropy = float(-np.sum(normalized * np.log2(normalized)))
    spectral_kurtosis = float(kurtosis(power, fisher=False, bias=False))

    result: dict[str, float] = {
        "dominant_frequency_hz": dominant,
        "spectral_rms": float(np.sqrt(np.mean(power))),
        "spectral_energy": total_power,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_kurtosis": spectral_kurtosis,
        "spectral_entropy": entropy,
    }
    for low, high in zip(CWRU_BAND_EDGES_HZ[:-1], CWRU_BAND_EDGES_HZ[1:]):
        result[f"band_energy_{low}_{high}_hz"] = float(
            np.sum(power[(frequencies >= low) & (frequencies < high)])
        )
    return result


def extract_cwru_features(
    window: Sequence[float] | np.ndarray,
    sample_rate_hz: int = CWRU_TARGET_SAMPLE_RATE_HZ,
    expected_size: int | None = CWRU_WINDOW_SIZE,
) -> dict[str, float]:
    """Extract all 23 CWRU features in exact ``cwru_xgboost.pkl`` column order."""
    arr = _validate_cwru_window(window, expected_size=expected_size)
    absolute = np.abs(arr)
    mean = float(np.mean(arr))
    rms = float(np.sqrt(np.mean(arr**2)))
    std = float(np.std(arr, ddof=0))
    variance = float(np.var(arr, ddof=0))
    peak = float(np.max(absolute))
    mean_absolute = float(np.mean(absolute))
    root_amplitude = float(np.mean(np.sqrt(absolute)) ** 2)

    if std <= 1e-12:
        kurt_val = 0.0
        skew_val = 0.0
    else:
        kurt_val = float(kurtosis(arr, fisher=False, bias=False))
        skew_val = float(skew(arr, bias=False))

    result: dict[str, float] = {
        "mean": mean,
        "std": std,
        "variance": variance,
        "rms": rms,
        "peak": peak,
        "peak_to_peak": float(np.ptp(arr)),
        "crest_factor": peak / rms if rms else 0.0,
        "kurtosis": kurt_val,
        "skewness": skew_val,
        "impulse_factor": peak / mean_absolute if mean_absolute else 0.0,
        "shape_factor": rms / mean_absolute if mean_absolute else 0.0,
        "clearance_factor": peak / root_amplitude if root_amplitude else 0.0,
    }
    result.update(
        extract_cwru_spectral_features(
            arr,
            sample_rate_hz=sample_rate_hz,
            expected_size=expected_size,
        )
    )
    if tuple(result.keys()) != CWRU_FEATURE_NAMES:
        raise RuntimeError("Extracted CWRU feature order drifted from CWRU_FEATURE_NAMES")
    return result


def extract_cwru_feature_table(windows: Iterable[CWRUWindow]) -> pd.DataFrame:
    """Extract 23 features for a sequence of ``CWRUWindow`` objects with provenance metadata."""
    rows: list[dict[str, object]] = []
    for win in windows:
        feats = extract_cwru_features(
            win.samples,
            sample_rate_hz=win.sample_rate_hz,
            expected_size=CWRU_WINDOW_SIZE,
        )
        row: dict[str, object] = {
            "bearing_id": win.bearing_id,
            "source_filename": win.source_filename,
            "source_variable": win.source_variable,
            "condition": win.condition,
            "motor_load_hp": win.motor_load_hp,
            "rpm": win.rpm,
            "original_sample_rate_hz": win.original_sample_rate_hz,
            "sample_rate_hz": win.sample_rate_hz,
            "window_index": win.window_index,
        }
        row.update(feats)
        rows.append(row)

    metadata_cols = [
        "bearing_id",
        "source_filename",
        "source_variable",
        "condition",
        "motor_load_hp",
        "rpm",
        "original_sample_rate_hz",
        "sample_rate_hz",
        "window_index",
    ]
    return pd.DataFrame(rows, columns=metadata_cols + list(CWRU_FEATURE_NAMES))
