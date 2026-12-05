"""Multi-sensor Paderborn feature extraction (64 kHz vibration/current, 4 kHz mech, 1 Hz temp)."""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from ml.datasets.paderborn_loader import PaderbornWindow

PADERBORN_HIGH_RATE_HZ = 64_000
PADERBORN_WELCH_NPERSEG = 4096
PADERBORN_BAND_EDGES_HZ: tuple[int, ...] = (0, 2000, 10_000, 32_000)

_WAVEFORM_STATS: tuple[str, ...] = (
    "rms",
    "mean",
    "std",
    "variance",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "dominant_frequency_hz",
    "spectral_rms",
    "spectral_energy",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_kurtosis",
    "spectral_entropy",
    "band_energy_0_2000_hz",
    "band_energy_2000_10000_hz",
    "band_energy_10000_32000_hz",
)

PADERBORN_VIB_FEATURES: tuple[str, ...] = tuple(f"vib_{s}" for s in _WAVEFORM_STATS)
PADERBORN_CURR1_FEATURES: tuple[str, ...] = tuple(f"curr1_{s}" for s in _WAVEFORM_STATS)
PADERBORN_CURR2_FEATURES: tuple[str, ...] = tuple(f"curr2_{s}" for s in _WAVEFORM_STATS)
PADERBORN_MECH_TEMP_FEATURES: tuple[str, ...] = (
    "speed_mean",
    "speed_std",
    "speed_min",
    "speed_max",
    "speed_slope_rpm_per_s",
    "torque_mean",
    "torque_std",
    "torque_min",
    "torque_max",
    "torque_slope_nm_per_s",
    "force_mean",
    "force_std",
    "force_min",
    "force_max",
    "temp_mean",
    "temp_std",
    "temp_min",
    "temp_max",
    "temp_delta_c",
    "recording_temp_slope_c_per_s",
)

PADERBORN_FEATURE_NAMES: tuple[str, ...] = (
    PADERBORN_VIB_FEATURES
    + PADERBORN_CURR1_FEATURES
    + PADERBORN_CURR2_FEATURES
    + PADERBORN_MECH_TEMP_FEATURES
)

PADERBORN_METADATA_COLUMNS: tuple[str, ...] = (
    "bearing_id",
    "recording_id",
    "source_filename",
    "condition",
    "operating_condition",
    "measurement_id",
    "window_index",
    "t_start_s",
    "t_end_s",
    "host_sample_count",
    "mech_sample_count",
    "temp_sample_count",
)


def _validate_signal(values: Sequence[float] | np.ndarray, name: str, min_len: int = 1) -> np.ndarray:
    if values is None:
        raise ValueError(f"{name} must not be None")
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size < min_len:
        raise ValueError(f"{name} must contain at least {min_len} sample(s), got {arr.size}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or non-finite values")
    return arr


def _linear_slope(times: np.ndarray, values: np.ndarray) -> float:
    if values.size < 2 or times.size != values.size or float(np.ptp(times)) <= 1e-12:
        return 0.0
    return float(np.polyfit(times, values, 1)[0])


def extract_waveform_channel_features(
    signal: Sequence[float] | np.ndarray,
    prefix: str,
    sample_rate_hz: float = PADERBORN_HIGH_RATE_HZ,
) -> dict[str, float]:
    """Extract 19 time-domain + Welch PSD spectral features for one 64 kHz waveform channel."""
    arr = _validate_signal(signal, name=prefix, min_len=16)
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0.0:
        raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=0))
    variance = float(np.var(arr, ddof=0))
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    p2p = float(np.ptp(arr))
    crest = peak / rms if rms > 0.0 else 0.0

    if std <= 1e-12:
        kurt_val = 0.0
        skew_val = 0.0
    else:
        kurt_val = float(kurtosis(arr, fisher=False, bias=False))
        skew_val = float(skew(arr, bias=False))

    freqs, power = welch(
        arr,
        fs=sample_rate_hz,
        nperseg=min(PADERBORN_WELCH_NPERSEG, len(arr)),
    )
    power = np.maximum(power, np.finfo(float).eps)
    total_energy = float(np.sum(power))
    prob = power / total_energy
    centroid = float(np.sum(freqs * prob))
    bandwidth = float(np.sqrt(np.sum(((freqs - centroid) ** 2) * prob)))
    dominant = float(freqs[int(np.argmax(power))])
    norm_prob = prob / prob.sum()
    entropy = float(-np.sum(norm_prob * np.log2(norm_prob)))
    spec_kurt = float(kurtosis(power, fisher=False, bias=False)) if np.std(power) > 1e-18 else 0.0

    out: dict[str, float] = {
        f"{prefix}_rms": rms,
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_variance": variance,
        f"{prefix}_peak": peak,
        f"{prefix}_peak_to_peak": p2p,
        f"{prefix}_crest_factor": crest,
        f"{prefix}_kurtosis": kurt_val,
        f"{prefix}_skewness": skew_val,
        f"{prefix}_dominant_frequency_hz": dominant,
        f"{prefix}_spectral_rms": float(np.sqrt(np.mean(power))),
        f"{prefix}_spectral_energy": total_energy,
        f"{prefix}_spectral_centroid_hz": centroid,
        f"{prefix}_spectral_bandwidth_hz": bandwidth,
        f"{prefix}_spectral_kurtosis": spec_kurt,
        f"{prefix}_spectral_entropy": entropy,
    }
    for low, high in zip(PADERBORN_BAND_EDGES_HZ[:-1], PADERBORN_BAND_EDGES_HZ[1:]):
        out[f"{prefix}_band_energy_{low}_{high}_hz"] = float(
            np.sum(power[(freqs >= low) & (freqs < high)])
        )
    return out


def extract_paderborn_window_features(
    window: PaderbornWindow,
    high_rate_hz: float = PADERBORN_HIGH_RATE_HZ,
) -> dict[str, float]:
    """Extract all 77 multi-sensor Paderborn features in canonical order."""
    feats: dict[str, float] = {}
    feats.update(extract_waveform_channel_features(window.vibration_1, "vib", sample_rate_hz=high_rate_hz))
    feats.update(extract_waveform_channel_features(window.phase_current_1, "curr1", sample_rate_hz=high_rate_hz))
    feats.update(extract_waveform_channel_features(window.phase_current_2, "curr2", sample_rate_hz=high_rate_hz))

    t_mech = _validate_signal(window.t_mech, "t_mech", min_len=1)
    speed = _validate_signal(window.speed, "speed", min_len=1)
    torque = _validate_signal(window.torque, "torque", min_len=1)
    force = _validate_signal(window.force, "force", min_len=1)
    temp = _validate_signal(window.temp_2_bearing_module, "temp_2_bearing_module", min_len=1)

    feats.update(
        {
            "speed_mean": float(np.mean(speed)),
            "speed_std": float(np.std(speed, ddof=0)),
            "speed_min": float(np.min(speed)),
            "speed_max": float(np.max(speed)),
            "speed_slope_rpm_per_s": _linear_slope(t_mech, speed),
            "torque_mean": float(np.mean(torque)),
            "torque_std": float(np.std(torque, ddof=0)),
            "torque_min": float(np.min(torque)),
            "torque_max": float(np.max(torque)),
            "torque_slope_nm_per_s": _linear_slope(t_mech, torque),
            "force_mean": float(np.mean(force)),
            "force_std": float(np.std(force, ddof=0)),
            "force_min": float(np.min(force)),
            "force_max": float(np.max(force)),
            "temp_mean": float(np.mean(temp)),
            "temp_std": float(np.std(temp, ddof=0)),
            "temp_min": float(np.min(temp)),
            "temp_max": float(np.max(temp)),
            "temp_delta_c": float(temp[-1] - temp[0]) if temp.size >= 2 else 0.0,
            "recording_temp_slope_c_per_s": float(window.recording_temp_slope_c_per_s),
        }
    )

    if tuple(feats.keys()) != PADERBORN_FEATURE_NAMES:
        raise RuntimeError("Paderborn feature dictionary order drifted from PADERBORN_FEATURE_NAMES")
    return feats


def build_paderborn_feature_table(
    windows: Iterable[PaderbornWindow],
    high_rate_hz: float = PADERBORN_HIGH_RATE_HZ,
) -> pd.DataFrame:
    """Build processed Paderborn feature table keeping metadata strictly separate from features."""
    rows: list[dict[str, object]] = []
    for win in windows:
        feats = extract_paderborn_window_features(win, high_rate_hz=high_rate_hz)
        row: dict[str, object] = {
            "bearing_id": win.bearing_id,
            "recording_id": win.recording_id,
            "source_filename": win.source_filename,
            "condition": win.condition,
            "operating_condition": win.operating_condition,
            "measurement_id": win.measurement_id,
            "window_index": win.window_index,
            "t_start_s": win.t_start_s,
            "t_end_s": win.t_end_s,
            "host_sample_count": int(win.vibration_1.size),
            "mech_sample_count": int(win.speed.size),
            "temp_sample_count": int(win.temp_2_bearing_module.size),
        }
        row.update(feats)
        rows.append(row)

    return pd.DataFrame(rows, columns=list(PADERBORN_METADATA_COLUMNS) + list(PADERBORN_FEATURE_NAMES))
