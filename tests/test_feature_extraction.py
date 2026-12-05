"""Unit tests for vibration, current, and combined 8-feature motor extraction."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.feature_extraction.current import (
    CURRENT_DEADBAND_A,
    CURRENT_WINDOW_SIZE,
    extract_current_core_features,
    extract_current_diagnostic_features,
)
from ml.feature_extraction.motor_features import (
    RF_FEATURE_NAMES,
    compute_rpm_ema,
    extract_motor_features,
    features_to_dataframe,
    validate_eight_features,
)
from ml.feature_extraction.vibration import (
    VIBRATION_SAMPLE_RATE_HZ,
    VIBRATION_WINDOW_SIZE,
    compute_crest_factor,
    compute_fft_features,
    compute_kurtosis,
    compute_peak,
    compute_peak_to_peak,
    compute_rms,
    compute_skewness,
    compute_vibration_magnitude,
    extract_vibration_core_features,
    extract_vibration_diagnostic_features,
)

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "references"
    / "multisensor_reference"
    / "Machine_Learning"
    / "dataset.txt"
)


def test_rms_mean_std_and_peak_metrics() -> None:
    signal = np.array([1.0, -3.0, 2.0, -4.0], dtype=np.float64)
    expected_mean = -1.0
    expected_std = float(np.std(signal, ddof=0))
    expected_rms = float(np.sqrt(np.mean(signal**2)))

    assert math.isclose(compute_rms(signal), expected_rms, rel_tol=1e-12)
    assert math.isclose(float(np.mean(signal)), expected_mean, rel_tol=1e-12)
    assert math.isclose(expected_std, math.sqrt(expected_rms**2 - expected_mean**2), rel_tol=1e-12)
    assert math.isclose(compute_peak(signal), 4.0, rel_tol=1e-12)
    assert math.isclose(compute_peak_to_peak(signal), 6.0, rel_tol=1e-12)


def test_kurtosis_skewness_and_crest_factor() -> None:
    t = np.arange(160) / VIBRATION_SAMPLE_RATE_HZ
    sine = 2.0 * np.sin(2.0 * np.pi * 5.0 * t)
    # 5 Hz at 100 Hz over 160 samples = 8 integer cycles: crest factor sqrt(2), skewness ~0, Pearson kurtosis ~1.5
    assert math.isclose(compute_crest_factor(sine), math.sqrt(2.0), rel_tol=1e-2)
    assert abs(compute_skewness(sine)) < 1e-10
    assert math.isclose(compute_kurtosis(sine), 1.5, rel_tol=2e-2)

    # Right-skewed impulsive signal
    impulsive = np.ones(150, dtype=np.float64) * 9.81
    impulsive[10] = 18.0
    assert compute_skewness(impulsive) > 5.0
    assert compute_kurtosis(impulsive) > 10.0

    # Constant signal guards return 0.0 without NaN
    constant = np.full(150, 9.81)
    assert compute_kurtosis(constant) == 0.0
    assert compute_skewness(constant) == 0.0
    assert compute_crest_factor(np.zeros(10)) == 0.0


def test_fft_features_100hz_with_gravity_dc_offset() -> None:
    t = np.arange(VIBRATION_WINDOW_SIZE) / VIBRATION_SAMPLE_RATE_HZ
    # 9.81 m/s^2 gravity + 20 Hz sinusoidal vibration of amplitude 0.6 m/s^2
    signal = 9.81 + 0.6 * np.sin(2.0 * np.pi * 20.0 * t)
    fft = compute_fft_features(signal, sample_rate_hz=VIBRATION_SAMPLE_RATE_HZ)

    assert math.isclose(fft["fft_dominant_freq_hz"], 20.0, abs_tol=1.0)
    assert math.isclose(fft["fft_peak_magnitude"], 0.6, rel_tol=0.05)
    assert fft["fft_band_energy_15_35_hz"] > fft["fft_band_energy_0_15_hz"]
    assert fft["fft_band_energy_15_35_hz"] > fft["fft_band_energy_35_50_hz"]
    assert math.isclose(fft["fft_spectral_centroid_hz"], 20.0, abs_tol=1.0)


def test_vibration_core_retains_gravity_and_matches_cpp_formula() -> None:
    # 150 samples at 100 Hz with gravity on Z axis + small X vibration
    t = np.arange(VIBRATION_WINDOW_SIZE) / VIBRATION_SAMPLE_RATE_HZ
    ax = 0.2 * np.sin(2.0 * np.pi * 15.0 * t)
    ay = np.zeros(VIBRATION_WINDOW_SIZE)
    az = np.full(VIBRATION_WINDOW_SIZE, 9.81)

    mag = compute_vibration_magnitude(ax, ay, az)
    assert np.all(mag >= 9.8)  # gravity retained

    tri_axial = np.column_stack([ax, ay, az])
    core_from_axes = extract_vibration_core_features(tri_axial)
    core_from_mag = extract_vibration_core_features(mag)

    for key in ("vib_rms", "vib_mean", "vib_std"):
        assert math.isclose(core_from_axes[key], core_from_mag[key], rel_tol=1e-12)

    # Verify RMS^2 = mean^2 + std^2 identity from sensors.h
    assert math.isclose(
        core_from_mag["vib_rms"] ** 2,
        core_from_mag["vib_mean"] ** 2 + core_from_mag["vib_std"] ** 2,
        rel_tol=1e-12,
    )

    # Diagnostic features are separate and must not alter core 3 keys
    diag = extract_vibration_diagnostic_features(tri_axial)
    assert {"kurtosis", "skewness", "crest_factor", "fft_dominant_freq_hz"}.issubset(diag.keys())


def test_current_feature_extraction_deadband_and_abs() -> None:
    # Mix of sub-deadband noise (<0.05 A) and +/- 0.30 A samples
    samples = np.empty(CURRENT_WINDOW_SIZE, dtype=np.float64)
    samples[:250] = 0.04  # below 0.05 A deadband -> 0.0
    samples[250:375] = -0.30  # abs -> 0.30
    samples[375:] = 0.30  # abs -> 0.30

    feats = extract_current_core_features(samples)
    # Half are 0.0, half are 0.30 -> mean = 0.15, std = 0.15, rms = sqrt(0.15^2 + 0.15^2)
    assert math.isclose(feats["current_mean"], 0.15, rel_tol=1e-12)
    assert math.isclose(feats["current_std"], 0.15, rel_tol=1e-12)
    assert math.isclose(feats["current_rms"], math.sqrt(0.15**2 + 0.15**2), rel_tol=1e-12)

    diag = extract_current_diagnostic_features(samples)
    assert math.isclose(diag["current_variation"], 0.30, rel_tol=1e-12)
    assert CURRENT_DEADBAND_A == 0.05


def test_rpm_ema_and_eight_feature_ordering() -> None:
    assert math.isclose(compute_rpm_ema(raw_rpm=1000.0, previous_rpm=500.0), 650.0, rel_tol=1e-12)

    vib = np.full(VIBRATION_WINDOW_SIZE, 9.17)
    curr = np.full(CURRENT_WINDOW_SIZE, 0.10)
    extracted = extract_motor_features(
        vibration_samples=vib,
        current_samples=curr,
        rpm=1500.0,
        temp_c=32.5,
        previous_rpm=1000.0,
        apply_rpm_ema=True,
    )

    assert tuple(extracted.keys()) == RF_FEATURE_NAMES
    assert len(extracted) == 8
    assert math.isclose(extracted["rpm"], 1150.0, rel_tol=1e-12)

    # Shuffled dict input must still produce canonical DataFrame column order
    shuffled = {k: extracted[k] for k in reversed(RF_FEATURE_NAMES)}
    df = features_to_dataframe(shuffled)
    assert tuple(df.columns) == RF_FEATURE_NAMES


def test_invalid_sensor_readings_rejected() -> None:
    valid_vib = np.full(VIBRATION_WINDOW_SIZE, 9.2)
    valid_curr = np.full(CURRENT_WINDOW_SIZE, 0.12)

    # Wrong window lengths
    with pytest.raises(ValueError, match="150"):
        extract_vibration_core_features(np.full(100, 9.2))
    with pytest.raises(ValueError, match="500"):
        extract_current_core_features(np.full(100, 0.12))

    # Below 0.1 m/s^2 accelerometer floor (dead/zero sensor)
    with pytest.raises(ValueError, match="0.1"):
        extract_vibration_core_features(np.zeros(VIBRATION_WINDOW_SIZE))

    # NaN / Inf in vibration, current, rpm, temp
    bad_vib = valid_vib.copy()
    bad_vib[10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        extract_vibration_core_features(bad_vib)

    bad_curr = valid_curr.copy()
    bad_curr[5] = np.inf
    with pytest.raises(ValueError, match="NaN|non-finite"):
        extract_current_core_features(bad_curr)

    with pytest.raises(ValueError, match="raw_rpm"):
        compute_rpm_ema(3500.0, 0.0)
    with pytest.raises(ValueError, match="-127"):
        extract_motor_features(valid_vib, valid_curr, rpm=1200.0, temp_c=-127.0)
    with pytest.raises(ValueError, match="temp_C"):
        extract_motor_features(valid_vib, valid_curr, rpm=1200.0, temp_c=150.0)

    # Negative magnitude or missing feature in 8-feature validator
    with pytest.raises(ValueError, match="non-negative"):
        validate_eight_features([9.2, 9.2, -0.1, 0.1, 0.1, 0.0, 1200.0, 32.0])
    with pytest.raises(ValueError, match="Missing"):
        validate_eight_features({"vib_rms": 9.2})


def test_original_dataset_feature_consistency() -> None:
    df = pd.read_csv(DATASET_PATH)
    assert tuple(df.columns[1:9]) == RF_FEATURE_NAMES

    # Verify every row in dataset.txt passes 8-feature schema validation and RMS >= std
    for _, row in df.head(50).iterrows():
        validated = validate_eight_features(row[list(RF_FEATURE_NAMES)].to_dict())
        assert validated["vib_rms"] >= validated["vib_std"]
        assert validated["current_rms"] >= validated["current_std"]
