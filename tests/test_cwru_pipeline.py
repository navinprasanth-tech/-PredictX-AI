"""Unit tests for Step 4A CWRU MATLAB loader, resampling, windowing, and 23-feature extraction."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.datasets.cwru_loader import (
    CWRU_EXPECTED_FILES,
    CWRU_TARGET_SAMPLE_RATE_HZ,
    CWRU_WINDOW_SIZE,
    DuplicateSignalError,
    assert_no_recording_leakage,
    load_cwru_dataset,
    load_cwru_recording,
    resample_vibration_signal,
    segment_cwru_windows,
)
from ml.feature_extraction.cwru_features import (
    CWRU_FEATURE_NAMES,
    extract_cwru_feature_table,
    extract_cwru_features,
)

ROOT = Path(__file__).resolve().parents[1]
CWRU_DIR = ROOT / "data" / "raw" / "cwru"
REF_XGB_PKL = (
    ROOT / "references" / "bearing_reference" / "models" / "cwru_xgboost.pkl"
)
REF_IMPORTANCE_CSV = (
    ROOT / "references" / "bearing_reference" / "data" / "processed" / "cwru_feature_importance.csv"
)


def test_cwru_all_16_files_load_with_correct_variables_and_metadata() -> None:
    recordings = load_cwru_dataset(CWRU_DIR)
    assert len(recordings) == 16
    assert tuple(r.source_filename for r in recordings) == CWRU_EXPECTED_FILES

    by_name = {r.source_filename: r for r in recordings}

    # Normal files: 48 kHz -> resampled to 12 kHz, no BA channel
    for fn in ("97.mat", "98.mat", "99.mat", "100.mat"):
        rec = by_name[fn]
        assert rec.condition == "NORMAL"
        assert rec.original_sample_rate_hz == 48_000
        assert rec.target_sample_rate_hz == 12_000
        assert rec.resampled is True
        assert rec.selected_ba_variable is None
        assert rec.ba_signal_raw is None
        assert rec.de_signal_12khz.size == math.ceil(rec.de_signal_raw.size / 4)

    # Missing RPM preserved as None in 98.mat and 99.mat; present in 97.mat and 100.mat
    assert by_name["97.mat"].rpm == 1796
    assert by_name["98.mat"].rpm is None
    assert by_name["99.mat"].rpm is None
    assert by_name["100.mat"].rpm == 1725

    # 99.mat must select X099_DE_time and ignore duplicate X098_* and ans
    rec_98 = by_name["98.mat"]
    rec_99 = by_name["99.mat"]
    assert rec_99.selected_de_variable == "X099_DE_time"
    assert rec_99.selected_fe_variable == "X099_FE_time"
    assert "X098_DE_time" in rec_99.ignored_variables
    assert "X098_FE_time" in rec_99.ignored_variables
    assert rec_99.de_signal_sha256 != rec_98.de_signal_sha256

    # Fault files: 12 kHz retained untouched, BA channel present, RPM present
    for fn in CWRU_EXPECTED_FILES[4:]:
        rec = by_name[fn]
        assert rec.original_sample_rate_hz == 12_000
        assert rec.resampled is False
        assert rec.resampling_method == "none"
        assert rec.selected_ba_variable is not None
        assert rec.ba_signal_12khz is not None
        assert rec.rpm is not None and rec.rpm > 1700
        assert np.array_equal(rec.de_signal_12khz, rec.de_signal_raw)


def test_anti_alias_resampling_and_duplicate_signal_guard() -> None:
    # A 15 kHz tone sampled at 48 kHz is above 12 kHz Nyquist (6 kHz) and must be attenuated
    t = np.arange(48_000, dtype=np.float64) / 48_000.0
    in_band = 1.0 * np.sin(2.0 * np.pi * 1_500.0 * t)
    out_of_band = 1.0 * np.sin(2.0 * np.pi * 15_000.0 * t)

    res_in, flag_in, _ = resample_vibration_signal(in_band, 48_000, 12_000)
    res_out, flag_out, _ = resample_vibration_signal(out_of_band, 48_000, 12_000)

    assert flag_in is True and flag_out is True
    assert res_in.size == 12_000
    assert np.sqrt(np.mean(res_in[500:-500] ** 2)) > 0.65
    # Out-of-band 15 kHz signal strongly attenuated (>40 dB) instead of aliasing
    assert np.sqrt(np.mean(res_out[500:-500] ** 2)) < 0.01

    # Duplicate signal detection across filenames
    with pytest.raises(DuplicateSignalError):
        load_cwru_dataset(CWRU_DIR, filenames=("98.mat", "98.mat"))


def test_cwru_23_feature_order_matches_reference_model() -> None:
    assert len(CWRU_FEATURE_NAMES) == 23

    if REF_IMPORTANCE_CSV.exists():
        imp_df = pd.read_csv(REF_IMPORTANCE_CSV)
        assert set(CWRU_FEATURE_NAMES) == set(imp_df["feature"].tolist())

    if REF_XGB_PKL.exists():
        raw = REF_XGB_PKL.read_bytes()
        idx = raw.find(b"feature_columns")
        assert idx != -1
        tokens = [t.decode("ascii") for t in re.findall(rb"[a-z0-9_]{3,40}", raw[idx : idx + 700])]
        # Slice tokens between 'feature_columns' and 'class_names'
        end_idx = tokens.index("class_names")
        ref_order = tuple(tokens[1:end_idx])
        assert ref_order == CWRU_FEATURE_NAMES


def test_cwru_feature_calculations_and_invalid_windows() -> None:
    t = np.arange(CWRU_WINDOW_SIZE, dtype=np.float64) / CWRU_TARGET_SAMPLE_RATE_HZ
    signal = 2.0 * np.sin(2.0 * np.pi * 1_500.0 * t) + 1.0 * np.sin(2.0 * np.pi * 3_000.0 * t)

    feats = extract_cwru_features(signal, sample_rate_hz=12_000)
    assert tuple(feats.keys()) == CWRU_FEATURE_NAMES
    assert all(np.isfinite(v) for v in feats.values())
    assert math.isclose(feats["rms"] ** 2, feats["mean"] ** 2 + feats["variance"], rel_tol=1e-10)
    assert feats["band_energy_1000_2000_hz"] > feats["band_energy_0_1000_hz"]
    assert feats["band_energy_2000_4000_hz"] > feats["band_energy_4000_6000_hz"]
    assert math.isclose(feats["dominant_frequency_hz"], 1_500.0, abs_tol=25.0)

    with pytest.raises(ValueError):
        extract_cwru_features(np.ones(100))
    with pytest.raises(ValueError):
        bad = signal.copy()
        bad[0] = np.nan
        extract_cwru_features(bad)


def test_windowing_feature_table_and_recording_level_leakage_guard() -> None:
    recordings = load_cwru_dataset(CWRU_DIR)
    windows = segment_cwru_windows(recordings, window_size=4096, step_size=4096, channel="DE")

    # Expect ~29 windows per ~121k-sample 12 kHz recording (~14 for 97.mat at 60,985 samples)
    assert len(windows) > 400
    assert all(w.samples.shape == (4096,) for w in windows)
    assert all(w.sample_rate_hz == 12_000 for w in windows)

    # Extract 23-feature table on subset from every condition + verify full 16-file table
    table = extract_cwru_feature_table(windows)
    assert len(table) == len(windows)
    assert not table[list(CWRU_FEATURE_NAMES)].isna().any().any()
    assert np.isfinite(table[list(CWRU_FEATURE_NAMES)].to_numpy(dtype=float)).all()
    assert set(table["source_filename"]) == set(CWRU_EXPECTED_FILES)

    # Recording-level split separation
    train_files = {"97.mat", "98.mat", "105.mat", "106.mat", "118.mat", "119.mat", "130.mat", "131.mat"}
    val_files = {"99.mat", "107.mat", "120.mat", "132.mat"}
    test_files = {"100.mat", "108.mat", "121.mat", "133.mat"}

    train_w = [w for w in windows if w.source_filename in train_files]
    val_w = [w for w in windows if w.source_filename in val_files]
    test_w = [w for w in windows if w.source_filename in test_files]

    assert_no_recording_leakage(train_w, val_w, test_w)

    # Leaking one window from test into train must raise ValueError
    with pytest.raises(ValueError, match="leakage"):
        assert_no_recording_leakage(train_w + [test_w[0]], val_w, test_w)
