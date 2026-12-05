"""Unit tests for per-motor robust healthy baseline learning."""

from __future__ import annotations

import numpy as np
import pytest

from ml.baseline import (
    BASELINE_STATUS_CALIBRATING,
    BASELINE_STATUS_READY,
    MIN_FEATURE_SCALE,
    BaselineContaminationError,
    BaselineNotReadyError,
    MotorBaselineManager,
)
from ml.feature_extraction.motor_features import RF_FEATURE_NAMES
from simulator import MultiMotorSimulator, generate_window_record


def test_healthy_only_calibration_and_state_transitions() -> None:
    sim = MultiMotorSimulator(motor_ids=["m_alpha"], seed=10)
    cal_records = sim.simulate_baseline_calibration(n_windows=10)["m_alpha"]

    mgr = MotorBaselineManager(motor_ids=["m_alpha"], min_samples=10)
    assert mgr.get_status("m_alpha") == BASELINE_STATUS_CALIBRATING
    assert not mgr.is_ready("m_alpha")

    # Normalizing before READY must fail explicitly
    with pytest.raises(BaselineNotReadyError):
        mgr.normalize("m_alpha", cal_records[0])

    for rec in cal_records[:-1]:
        status = mgr.add_healthy_sample("m_alpha", rec, is_healthy=True, detected_abnormal=False)
        assert status == BASELINE_STATUS_CALIBRATING

    final_status = mgr.add_healthy_sample("m_alpha", cal_records[-1], is_healthy=True, detected_abnormal=False)
    assert final_status == BASELINE_STATUS_READY
    assert mgr.is_ready("m_alpha")

    stats = mgr.get_stats("m_alpha")
    assert stats is not None
    assert stats.feature_names == RF_FEATURE_NAMES
    assert stats.sample_count == 10
    assert np.all(np.isfinite(stats.median))
    assert np.all(stats.scale > 0.0)


def test_rejects_abnormal_samples_and_preserves_clean_baseline() -> None:
    sim = MultiMotorSimulator(motor_ids=["m1"], seed=21)
    healthy = sim.simulate_baseline_calibration(n_windows=10)["m1"]
    faulty = generate_window_record("m1", scenario="UNBALANCE", seed=55)

    mgr = MotorBaselineManager(motor_ids=["m1"], min_samples=10)
    mgr.fit_healthy_baseline("m1", healthy)
    before_stats = mgr.get_stats("m1")
    assert before_stats is not None

    # Reject detected abnormality, unhealthy flag, non-NORMAL prediction, and labeled fault record
    with pytest.raises(BaselineContaminationError):
        mgr.add_healthy_sample("m1", healthy[0], is_healthy=False)
    with pytest.raises(BaselineContaminationError):
        mgr.add_healthy_sample("m1", healthy[0], detected_abnormal=True)
    with pytest.raises(BaselineContaminationError):
        mgr.add_healthy_sample("m1", healthy[0], predicted_class="UNBALANCE")
    with pytest.raises(BaselineContaminationError):
        mgr.add_healthy_sample("m1", faulty)
    with pytest.raises(BaselineContaminationError):
        mgr.fit_healthy_baseline("m1", healthy[:-1] + [faulty])

    # Baseline must remain completely unmodified
    after_stats = mgr.get_stats("m1")
    assert after_stats is not None
    assert np.array_equal(before_stats.median, after_stats.median)
    assert np.array_equal(before_stats.scale, after_stats.scale)


def test_zero_variance_fallback_and_motor_isolation_and_recalibration() -> None:
    mgr = MotorBaselineManager(min_samples=5)
    mgr.register_motor("const_motor")
    mgr.register_motor("late_motor")

    constant_sample = {
        "vib_rms": 9.10,
        "vib_mean": 9.10,
        "vib_std": 0.10,
        "current_rms": 0.22,
        "current_mean": 0.19,
        "current_std": 0.11,
        "rpm": 1330.0,
        "temp_C": 38.0,
    }
    mgr.fit_healthy_baseline("const_motor", [constant_sample] * 5)
    stats = mgr.get_stats("const_motor")
    assert stats is not None
    assert all(src == "floor_fallback" for src in stats.scale_sources)
    for idx, name in enumerate(RF_FEATURE_NAMES):
        assert stats.scale[idx] == MIN_FEATURE_SCALE[name]

    norm_vec = mgr.normalize("const_motor", constant_sample)
    assert np.allclose(norm_vec, 0.0)

    # late_motor must still be CALIBRATING independently
    assert mgr.get_status("late_motor") == BASELINE_STATUS_CALIBRATING

    # Recalibration resets and updates only const_motor
    shifted_sample = {**constant_sample, "rpm": 1480.0, "temp_C": 42.0}
    mgr.recalibrate("const_motor", [shifted_sample] * 5)
    assert mgr.get_stats("const_motor").median[RF_FEATURE_NAMES.index("rpm")] == 1480.0
    assert mgr.get_status("late_motor") == BASELINE_STATUS_CALIBRATING

    # Invalid input rejected
    with pytest.raises(ValueError):
        mgr.add_healthy_sample("late_motor", {**constant_sample, "rpm": float("nan")})
