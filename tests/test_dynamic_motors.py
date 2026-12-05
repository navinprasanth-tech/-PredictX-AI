"""Tests for dynamic motor registry, per-motor baselines/histories, and 1/4/10/20 motor scaling."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ml.feature_extraction.current import CURRENT_WINDOW_SIZE
from ml.feature_extraction.vibration import VIBRATION_WINDOW_SIZE
from ml.health import MotorBaseline, MotorHealthMonitor, MotorRegistry
from ml.inference import MotorFaultPredictor, SharedMotorInferenceEngine


def test_motor_registry_register_remove_and_validation() -> None:
    registry = MotorRegistry()
    assert len(registry) == 0
    assert registry.motor_ids == ()

    # Register arbitrary custom motor IDs
    registry.register_motor("spindle_north")
    registry.register_motor("pump_alpha")
    assert len(registry) == 2
    assert "spindle_north" in registry
    assert registry.has_motor("pump_alpha")
    assert registry.motor_ids == ("spindle_north", "pump_alpha")

    # Duplicate and invalid IDs rejected
    with pytest.raises(ValueError, match="already registered"):
        registry.register_motor("spindle_north")
    for bad_id in ("", "   ", " motor_x", "motor_x "):
        with pytest.raises(ValueError, match="motor_id"):
            registry.register_motor(bad_id)

    # Remove motor
    removed = registry.remove_motor("spindle_north")
    assert removed.motor_id == "spindle_north"
    assert not registry.has_motor("spindle_north")
    assert registry.motor_ids == ("pump_alpha",)

    with pytest.raises(KeyError):
        registry.get_state("spindle_north")
    with pytest.raises(KeyError):
        registry.remove_motor("spindle_north")


def test_per_motor_healthy_baseline_isolation() -> None:
    monitor = MotorHealthMonitor(motor_ids=["blower_1", "blower_2"])

    # Customize blower_1 with stricter thermal & vibration thresholds + baseline reference metadata
    custom_baseline = MotorBaseline(
        vib_std_threshold=0.20,
        current_rms_threshold=0.25,
        temperature_threshold_c=50.0,
        vib_baseline_mean=9.81,
        vib_baseline_std=0.08,
        current_baseline_rms=0.10,
        rpm_nominal=1450.0,
        temp_baseline_c=32.0,
    )
    monitor.set_baseline("blower_1", custom_baseline)

    # Same 52 C reading triggers OVERHEAT override on blower_1 (>= 50 C) but stays NORMAL on blower_2 (< 60 C)
    a1 = monitor.evaluate("blower_1", "NORMAL", vib_std=0.10, current_rms=0.10, rpm=1450.0, temperature=52.0)
    a2 = monitor.evaluate("blower_2", "NORMAL", vib_std=0.10, current_rms=0.10, rpm=1450.0, temperature=52.0)

    assert a1.final_status == "OVERHEAT"
    assert a1.safety_override_triggered is True
    assert a2.final_status == "NORMAL"
    assert a2.safety_override_triggered is False
    assert monitor.get_baseline("blower_2").temperature_threshold_c == 60.0

    # Invalid baseline arguments rejected
    with pytest.raises(ValueError):
        MotorBaseline(vib_std_threshold=0.0)
    with pytest.raises(ValueError):
        MotorBaseline(temperature_threshold_c=150.0)


@pytest.mark.parametrize("motor_count", [1, 4, 10, 20])
def test_dynamic_motor_counts_with_shared_classifier_and_isolated_state(motor_count: int) -> None:
    """Verify 1, 4, 10, and 20 motors share ONE classifier while keeping all state isolated."""
    motor_ids = [f"custom_motor_{idx:02d}" for idx in range(1, motor_count + 1)]
    shared_predictor = MotorFaultPredictor()
    engine = SharedMotorInferenceEngine(predictor=shared_predictor, motor_ids=motor_ids)

    assert len(engine.registry) == motor_count
    assert engine.motor_ids == tuple(motor_ids)

    # Confirm a single shared RandomForestClassifier instance backs the entire fleet
    estimator_id = id(engine.predictor.artifact.estimator)

    healthy_vib = np.full(VIBRATION_WINDOW_SIZE, 9.17, dtype=np.float64)
    healthy_curr = np.full(CURRENT_WINDOW_SIZE, 0.10, dtype=np.float64)

    # Evaluate every motor once with healthy running windows; verify independent RPM EMA & history
    for idx, mid in enumerate(motor_ids):
        target_rpm = 1200.0 + idx * 10.0
        res = engine.process_windows(
            motor_id=mid,
            vibration_samples=healthy_vib,
            current_samples=healthy_curr,
            rpm=target_rpm,
            temp_c=33.0,
            apply_rpm_ema=True,
        )
        assert id(engine.predictor.artifact.estimator) == estimator_id
        assert res.inference is not None
        assert len(engine.registry.get_state(mid).health_history) == 1
        assert len(engine.registry.get_state(mid).status_history) == 1
        assert math.isclose(engine.registry.get_state(mid).filtered_rpm, 0.3 * target_rpm, rel_tol=1e-12)

    # Now disturb ONLY the first motor using a real UNBALANCE vector from dataset.txt
    unbalance_features = {
        "vib_rms": 8.84,
        "vib_mean": 8.83,
        "vib_std": 0.33,
        "current_rms": 0.24,
        "current_mean": 0.19,
        "current_std": 0.13,
        "rpm": 1339.53,
        "temp_C": 38.75,
    }
    first_id = motor_ids[0]
    for step in range(3):
        out = engine.process_features(first_id, unbalance_features)
        assert out.inference is not None
        assert out.inference.predicted_class == "UNBALANCE"
        if step < 2:
            assert out.health.confirmation_count == step + 1
        else:
            assert out.health.final_status == "UNBALANCE"

    first_state = engine.registry.get_state(first_id)
    assert len(first_state.health_history) == 4
    assert len(first_state.status_history) == 4
    assert first_state.previous_health < 100.0

    # All other motors (when motor_count > 1) must be completely unaffected
    for other_id in motor_ids[1:]:
        other_state = engine.registry.get_state(other_id)
        assert len(other_state.health_history) == 1
        assert len(other_state.status_history) == 1
        assert other_state.previous_health == 100.0
        assert other_state.abnormal_count == 0
        assert other_state.candidate_fault == "NORMAL"


def test_dynamic_registration_and_removal_mid_stream() -> None:
    engine = SharedMotorInferenceEngine(motor_ids=[])
    assert engine.motor_ids == ()

    engine.register_motor("line_a_motor")
    engine.register_motor("line_b_motor")

    normal_features = {
        "vib_rms": 9.06,
        "vib_mean": 9.06,
        "vib_std": 0.14,
        "current_rms": 0.22,
        "current_mean": 0.19,
        "current_std": 0.11,
        "rpm": 140.4,
        "temp_C": 30.94,
    }
    res_a = engine.process_features("line_a_motor", normal_features)
    assert res_a.health.final_status == "NORMAL"

    # Inject sensor error on line_b_motor; line_a_motor remains healthy and unaffected
    res_b_err = engine.process_features(
        "line_b_motor",
        {**normal_features, "temp_C": -127.0},
    )
    assert res_b_err.inference is None
    assert res_b_err.health.final_status == "SENSOR_ERROR"
    assert engine.registry.get_state("line_a_motor").status_history == ["NORMAL"]
    assert engine.registry.get_state("line_b_motor").status_history == ["SENSOR_ERROR"]

    # Remove line_b_motor and verify line_a_motor still runs on the same shared model
    engine.remove_motor("line_b_motor")
    assert engine.motor_ids == ("line_a_motor",)
    with pytest.raises(KeyError):
        engine.process_features("line_b_motor", normal_features)

    res_a2 = engine.process_features("line_a_motor", normal_features)
    assert len(engine.registry.get_state("line_a_motor").health_history) == 2
    assert res_a2.health.final_status == "NORMAL"
