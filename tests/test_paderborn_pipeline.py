"""Unit tests for Step 4C Paderborn loader, multi-rate alignment, 77-feature extraction, and benchmarks."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ml.benchmarks import run_recording_grouped_benchmark
from ml.datasets.paderborn_loader import (
    PADERBORN_BEARING_CONDITIONS,
    PADERBORN_CHANNEL_NAMES,
    PADERBORN_NOMINAL_RATES_HZ,
    PaderbornWindow,
    assert_no_paderborn_leakage,
    load_paderborn_dataset,
    load_paderborn_recording,
    parse_paderborn_filename,
    segment_paderborn_windows,
)
from ml.feature_extraction.paderborn_features import (
    PADERBORN_FEATURE_NAMES,
    PADERBORN_METADATA_COLUMNS,
    build_paderborn_feature_table,
    extract_paderborn_window_features,
    extract_waveform_channel_features,
)

ROOT = Path(__file__).resolve().parents[1]
PB_EXTRACTED = ROOT / "data" / "raw" / "paderborn" / "extracted"


def test_paderborn_all_240_recordings_and_metadata_load() -> None:
    recordings = load_paderborn_dataset(PB_EXTRACTED)
    assert len(recordings) == 240

    counts_by_bearing = {b: 0 for b in PADERBORN_BEARING_CONDITIONS}
    for rec in recordings:
        counts_by_bearing[rec.bearing_id] += 1
        assert rec.condition == PADERBORN_BEARING_CONDITIONS[rec.bearing_id]
        assert rec.nominal_sample_rates_hz == PADERBORN_NOMINAL_RATES_HZ
        assert rec.measurement_id is not None
        # Native multi-rate arrays must NOT be concatenated or interpolated to equal lengths
        assert rec.vibration_1.size == rec.phase_current_1.size == rec.phase_current_2.size == rec.t_host.size
        assert rec.speed.size == rec.torque.size == rec.force.size == rec.t_mech.size
        assert rec.temp_2_bearing_module.size == rec.t_temp.size
        assert rec.t_host.size > 200_000
        assert 15_000 < rec.t_mech.size < 20_000
        assert 4 <= rec.t_temp.size <= 5

    assert counts_by_bearing == {"K001": 80, "KA01": 80, "KI01": 80}


def test_paderborn_multi_rate_window_alignment_without_interpolation() -> None:
    sample_file = PB_EXTRACTED / "K001" / "N09_M07_F10_K001_1.mat"
    rec = load_paderborn_recording(sample_file)
    windows = segment_paderborn_windows(rec, window_duration_s=1.0, n_windows=4)

    assert len(windows) == 4
    total_host = sum(w.vibration_1.size for w in windows)
    total_mech = sum(w.speed.size for w in windows)
    total_temp = sum(w.temp_2_bearing_module.size for w in windows)

    # Every native sample across all 3 rasters is accounted for exactly once (no interpolation/duplication)
    assert total_host == rec.vibration_1.size
    assert total_mech == rec.speed.size
    assert total_temp == rec.temp_2_bearing_module.size

    for idx, win in enumerate(windows):
        assert win.window_index == idx
        assert win.t_start_s == float(idx)
        assert win.t_end_s == float(idx + 1)
        assert win.vibration_1.size > 60_000
        assert win.speed.size > 3_900
        assert win.temp_2_bearing_module.size >= 1


def test_paderborn_77_feature_order_and_channel_separation() -> None:
    assert len(PADERBORN_FEATURE_NAMES) == 77
    assert set(PADERBORN_METADATA_COLUMNS).isdisjoint(set(PADERBORN_FEATURE_NAMES))
    assert "condition" not in PADERBORN_FEATURE_NAMES
    assert "bearing_id" not in PADERBORN_FEATURE_NAMES

    # Verify analytic waveform & mechanical/thermal calculations on controlled window
    t_host = np.arange(64_000, dtype=np.float64) / 64_000.0
    t_mech = np.arange(4_000, dtype=np.float64) / 4_000.0
    t_temp = np.array([0.0, 1.0], dtype=np.float64)

    vib = 2.0 * np.sin(2.0 * np.pi * 1_000.0 * t_host)
    curr1 = 1.5 * np.sin(2.0 * np.pi * 5_000.0 * t_host)
    curr2 = 0.5 * np.sin(2.0 * np.pi * 15_000.0 * t_host)
    speed = 1500.0 + 10.0 * t_mech
    torque = 0.7 + 0.1 * t_mech
    force = np.full(4_000, 1000.0)
    temp = np.array([45.0, 45.5], dtype=np.float64)

    win = PaderbornWindow(
        bearing_id="K001",
        recording_id="N15_M07_F10_K001_1",
        source_filename="N15_M07_F10_K001_1.mat",
        condition="NORMAL",
        operating_condition="N15_M07_F10",
        measurement_id=1,
        window_index=0,
        t_start_s=0.0,
        t_end_s=1.0,
        t_host=t_host,
        t_mech=t_mech,
        t_temp=t_temp,
        vibration_1=vib,
        phase_current_1=curr1,
        phase_current_2=curr2,
        speed=speed,
        torque=torque,
        force=force,
        temp_2_bearing_module=temp,
        recording_temp_slope_c_per_s=0.5,
    )

    feats = extract_paderborn_window_features(win)
    assert tuple(feats.keys()) == PADERBORN_FEATURE_NAMES
    assert all(np.isfinite(v) for v in feats.values())

    # Separate frequency bands verified across vibration (1 kHz), curr1 (5 kHz), curr2 (15 kHz)
    assert feats["vib_band_energy_0_2000_hz"] > feats["vib_band_energy_2000_10000_hz"]
    assert feats["curr1_band_energy_2000_10000_hz"] > feats["curr1_band_energy_0_2000_hz"]
    assert feats["curr2_band_energy_10000_32000_hz"] > feats["curr2_band_energy_2000_10000_hz"]
    assert math.isclose(feats["speed_slope_rpm_per_s"], 10.0, rel_tol=1e-4)
    assert math.isclose(feats["torque_slope_nm_per_s"], 0.1, rel_tol=1e-4)
    assert math.isclose(feats["temp_delta_c"], 0.5, rel_tol=1e-12)
    assert math.isclose(feats["recording_temp_slope_c_per_s"], 0.5, rel_tol=1e-12)


def test_paderborn_recording_level_splits_and_benchmark_leakage_guard() -> None:
    # Load 4 recordings per bearing (12 recordings -> 48 windows) for fast unit test
    subset = []
    for bearing in ("K001", "KA01", "KI01"):
        files = sorted((PB_EXTRACTED / bearing).glob("*.mat"))[:4]
        for f in files:
            subset.append(load_paderborn_recording(f))

    windows = segment_paderborn_windows(subset, window_duration_s=1.0, n_windows=4)
    table = build_paderborn_feature_table(windows)
    assert len(table) == 48
    assert not table[list(PADERBORN_FEATURE_NAMES)].isna().any().any()

    # Recording-level split check
    train_w = [w for w in windows if not w.recording_id.endswith("_1")]
    test_w = [w for w in windows if w.recording_id.endswith("_1")]
    assert_no_paderborn_leakage(train_w, test_w)
    with pytest.raises(ValueError, match="leakage"):
        assert_no_paderborn_leakage(train_w + [test_w[0]], test_w)

    # Benchmark pipeline rejects label leakage in feature_columns
    with pytest.raises(ValueError, match="NEVER"):
        run_recording_grouped_benchmark(
            table,
            feature_columns=list(PADERBORN_FEATURE_NAMES) + ["condition"],
            label_column="condition",
            group_column="recording_id",
            dataset_name="Paderborn_test",
            class_order=("NORMAL", "OUTER_RACE", "INNER_RACE"),
            disclosure="test",
            n_splits=3,
        )

    results = run_recording_grouped_benchmark(
        table,
        feature_columns=PADERBORN_FEATURE_NAMES,
        label_column="condition",
        group_column="recording_id",
        dataset_name="Paderborn_test",
        class_order=("NORMAL", "OUTER_RACE", "INNER_RACE"),
        disclosure="test",
        n_splits=3,
    )
    evaluated = [r for r in results if r.status == "EVALUATED"]
    assert len(evaluated) >= 2
    for res in evaluated:
        assert 0.0 <= res.balanced_accuracy <= 1.0
        assert 0.0 <= res.macro_f1 <= 1.0
        assert len(res.confusion_matrix) == 3


def test_paderborn_invalid_inputs_rejected() -> None:
    with pytest.raises(FileNotFoundError):
        load_paderborn_recording(PB_EXTRACTED / "K001" / "missing.mat")
    with pytest.raises(ValueError):
        parse_paderborn_filename("bad_name")
    with pytest.raises(ValueError):
        extract_waveform_channel_features(np.array([1.0, np.nan, 2.0] * 10), "vib")
    with pytest.raises(ValueError):
        extract_waveform_channel_features(np.ones(5), "vib")
    with pytest.raises(ValueError):
        segment_paderborn_windows([], window_duration_s=0.0)
