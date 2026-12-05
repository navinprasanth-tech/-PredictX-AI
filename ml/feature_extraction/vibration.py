"""Vibration feature extraction matching the 100 Hz multisensor motor contract."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import kurtosis as scipy_kurtosis
from scipy.stats import skew as scipy_skew

VIBRATION_WINDOW_SIZE = 150
VIBRATION_SAMPLE_RATE_HZ = 100.0
VIBRATION_MIN_MAGNITUDE_MS2 = 0.1


def _to_1d_float_array(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    """Convert input sequence to a finite 1D float64 NumPy array."""
    if values is None:
        raise ValueError(f"{name} must not be None")
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-dimensional, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or non-finite values")
    return arr


def compute_vibration_magnitude(
    ax: Sequence[float] | np.ndarray,
    ay: Sequence[float] | np.ndarray,
    az: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute tri-axial acceleration magnitude sqrt(ax^2 + ay^2 + az^2), retaining gravity."""
    x = _to_1d_float_array(ax, "ax")
    y = _to_1d_float_array(ay, "ay")
    z = _to_1d_float_array(az, "az")
    if not (x.size == y.size == z.size):
        raise ValueError(
            f"Tri-axial vibration arrays must have identical length, got {x.size}, {y.size}, {z.size}"
        )
    return np.sqrt(x * x + y * y + z * z)


def _resolve_vibration_signal(
    samples: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Accept 1D magnitude samples or 2D (N, 3) tri-axial samples and return 1D magnitude."""
    if samples is None:
        raise ValueError("vibration samples must not be None")
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 3:
        if arr.shape[0] == 0:
            raise ValueError("vibration samples must not be empty")
        if not np.isfinite(arr).all():
            raise ValueError("vibration samples contain NaN or non-finite values")
        return compute_vibration_magnitude(arr[:, 0], arr[:, 1], arr[:, 2])
    if arr.ndim == 1:
        return _to_1d_float_array(arr, "vibration_magnitude")
    raise ValueError(
        f"vibration samples must be 1D magnitudes or 2D (N, 3) axes, got shape {arr.shape}"
    )


def compute_rms(signal: Sequence[float] | np.ndarray) -> float:
    """Compute Root Mean Square sqrt(mean(x^2)) matching variance + mean^2."""
    arr = _to_1d_float_array(signal, "signal")
    mean = float(np.mean(arr))
    variance = float(np.var(arr, ddof=0))
    return float(np.sqrt(max(variance, 0.0) + mean * mean))


def compute_peak(signal: Sequence[float] | np.ndarray) -> float:
    """Compute maximum absolute amplitude max(|x|)."""
    arr = _to_1d_float_array(signal, "signal")
    return float(np.max(np.abs(arr)))


def compute_peak_to_peak(signal: Sequence[float] | np.ndarray) -> float:
    """Compute peak-to-peak amplitude max(x) - min(x)."""
    arr = _to_1d_float_array(signal, "signal")
    return float(np.ptp(arr))


def compute_crest_factor(signal: Sequence[float] | np.ndarray) -> float:
    """Compute crest factor (peak / RMS); returns 0.0 when RMS is zero."""
    arr = _to_1d_float_array(signal, "signal")
    rms_val = compute_rms(arr)
    if rms_val == 0.0:
        return 0.0
    return float(compute_peak(arr) / rms_val)


def compute_kurtosis(signal: Sequence[float] | np.ndarray) -> float:
    """Compute Pearson kurtosis (fisher=False, bias=False) with zero-variance guard."""
    arr = _to_1d_float_array(signal, "signal")
    if arr.size < 4 or float(np.std(arr, ddof=0)) <= 1e-12:
        return 0.0
    val = float(scipy_kurtosis(arr, fisher=False, bias=False))
    return val if np.isfinite(val) else 0.0


def compute_skewness(signal: Sequence[float] | np.ndarray) -> float:
    """Compute sample skewness (bias=False) with zero-variance guard."""
    arr = _to_1d_float_array(signal, "signal")
    if arr.size < 3 or float(np.std(arr, ddof=0)) <= 1e-12:
        return 0.0
    val = float(scipy_skew(arr, bias=False))
    return val if np.isfinite(val) else 0.0


def compute_fft_features(
    signal: Sequence[float] | np.ndarray,
    sample_rate_hz: float = VIBRATION_SAMPLE_RATE_HZ,
) -> dict[str, float]:
    """Compute 100 Hz diagnostic FFT features on DC-removed vibration signal (not for RF)."""
    arr = _to_1d_float_array(signal, "signal")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    centered = arr - float(np.mean(arr))
    n = centered.size
    spectrum = np.fft.rfft(centered)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate_hz))

    amplitudes = np.abs(spectrum) / n
    if n > 2:
        amplitudes[1:-1] *= 2.0
    elif n == 2:
        amplitudes[1] *= 1.0

    power = amplitudes * amplitudes
    total_energy = float(np.sum(power))
    spectral_rms = float(np.sqrt(np.mean(power))) if power.size else 0.0

    if total_energy <= 1e-18 or freqs.size <= 1:
        dominant_freq = 0.0
        peak_mag = 0.0
        centroid = 0.0
    else:
        ac_freqs = freqs[1:]
        ac_amps = amplitudes[1:]
        ac_power = power[1:]
        ac_energy = float(np.sum(ac_power))
        dominant_idx = int(np.argmax(ac_amps))
        dominant_freq = float(ac_freqs[dominant_idx])
        peak_mag = float(ac_amps[dominant_idx])
        centroid = float(np.sum(ac_freqs * ac_power) / ac_energy) if ac_energy > 0 else 0.0

    return {
        "fft_dominant_freq_hz": dominant_freq,
        "fft_peak_magnitude": peak_mag,
        "fft_spectral_rms": spectral_rms,
        "fft_spectral_energy": total_energy,
        "fft_spectral_centroid_hz": centroid,
        "fft_band_energy_0_15_hz": float(np.sum(power[(freqs >= 0.0) & (freqs < 15.0)])),
        "fft_band_energy_15_35_hz": float(np.sum(power[(freqs >= 15.0) & (freqs < 35.0)])),
        "fft_band_energy_35_50_hz": float(np.sum(power[(freqs >= 35.0) & (freqs <= 50.0)])),
    }


def extract_vibration_core_features(
    samples: Sequence[float] | np.ndarray,
    expected_samples: int | None = VIBRATION_WINDOW_SIZE,
    min_magnitude: float = VIBRATION_MIN_MAGNITUDE_MS2,
) -> dict[str, float]:
    """Extract the exact 3 vibration features required by the 8-feature Random Forest.

    Reproduces ``multisensor_reference/Firmware/sensors.h::readVibration``:
    150 magnitude samples at 100 Hz, gravity retained, population std (ddof=0),
    and ``vib_rms = sqrt(variance + mean^2)``.
    """
    magnitude = _resolve_vibration_signal(samples)
    if expected_samples is not None and magnitude.size != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} vibration samples, got {magnitude.size}"
        )
    if np.any(magnitude < min_magnitude):
        raise ValueError(
            f"Vibration magnitude below {min_magnitude} m/s^2 sensor validity floor"
        )

    mean = float(np.mean(magnitude))
    variance = float(np.var(magnitude, ddof=0))
    std = float(np.sqrt(max(variance, 0.0)))
    rms = float(np.sqrt(max(variance, 0.0) + mean * mean))

    return {
        "vib_rms": rms,
        "vib_mean": mean,
        "vib_std": std,
    }


def extract_vibration_diagnostic_features(
    samples: Sequence[float] | np.ndarray,
    sample_rate_hz: float = VIBRATION_SAMPLE_RATE_HZ,
) -> dict[str, float]:
    """Extract extended vibration diagnostics (NOT for the 8-feature Random Forest)."""
    magnitude = _resolve_vibration_signal(samples)
    features = {
        "rms": compute_rms(magnitude),
        "mean": float(np.mean(magnitude)),
        "std": float(np.std(magnitude, ddof=0)),
        "peak": compute_peak(magnitude),
        "peak_to_peak": compute_peak_to_peak(magnitude),
        "kurtosis": compute_kurtosis(magnitude),
        "skewness": compute_skewness(magnitude),
        "crest_factor": compute_crest_factor(magnitude),
    }
    features.update(compute_fft_features(magnitude, sample_rate_hz=sample_rate_hz))
    return features
