"""Unit tests for the ported Motor Health Engine and 4-motor state isolation."""

from __future__ import annotations

import math

import pytest

from ml.health import (
    ABNORMAL_CONFIRM_COUNT,
    CURRENT_THRESHOLD_RMS_A,
    MOTOR_IDS,
    TEMPERATURE_THRESHOLD_C,
    MotorHealthMonitor,
    compute_maintenance_score,
    compute_motor_health,
    maintenance_advice,
)


def test_health_index_and_maintenance_score_calculations() -> None:
    # Healthy baseline (all ratios <= 0.6/0.7) -> raw_health=100, filtered=100
    health, next_prev = compute_motor_health(vib_std=0.10, current_rms=0.10, temperature=35.0, previous_health=100.0)
    assert math.isclose(health, 100.0, rel_tol=1e-12)
    assert math.isclose(next_prev, 100.0, rel_tol=1e-12)
    assert compute_maintenance_score(health) == 100
    assert maintenance_advice(100) == "Healthy"

    # Elevated vibration: vib_std = 0.70 -> ratio = 2.0 -> stress = (2.0 - 0.6) * 50 = 70 -> raw = 30
    # filtered = 0.3 * 30 + 0.7 * 100 = 79.0
    health_2, _ = compute_motor_health(vib_std=0.70, current_rms=0.10, temperature=35.0, previous_health=100.0)
    assert math.isclose(health_2, 79.0, rel_tol=1e-12)
    # Maintenance score = int(1.25 * (79 - 20)) = int(73.75) = 73
    score_2 = compute_maintenance_score(health_2)
    assert score_2 == 73
    assert maintenance_advice(score_2) == "Service Soon"

    # Low health -> Immediate Maintenance Required
    assert compute_maintenance_score(20.0) == 0
    assert maintenance_advice(0) == "Immediate Maintenance Required"

    # Invalid readings -> -1 without modifying previous_health
    bad_h, kept_prev = compute_motor_health(vib_std=-0.1, current_rms=0.1, temperature=35.0, previous_health=79.0)
    assert bad_h == -1.0
    assert math.isclose(kept_prev, 79.0, rel_tol=1e-12)
    assert compute_maintenance_score(bad_h) == -1
    assert maintenance_advice(-1) == "Sensor check required"


def test_three_window_fault_confirmation_and_reset() -> None:
    monitor = MotorHealthMonitor()
    assert ABNORMAL_CONFIRM_COUNT == 3

    # Window 1: UNBALANCE predicted -> candidate=UNBALANCE, count=1 -> still NORMAL
    a1 = monitor.evaluate("motor_1", "UNBALANCE", vib_std=0.45, current_rms=0.10, rpm=1200.0, temperature=35.0)
    assert a1.final_status == "NORMAL"
    assert a1.confirmation_count == 1
    assert a1.candidate_fault == "UNBALANCE"

    # Window 2: UNBALANCE predicted -> count=2 -> still NORMAL
    a2 = monitor.evaluate("motor_1", "UNBALANCE", vib_std=0.45, current_rms=0.10, rpm=1200.0, temperature=35.0)
    assert a2.final_status == "NORMAL"
    assert a2.confirmation_count == 2

    # Window 3: UNBALANCE predicted -> count=3 -> confirmed UNBALANCE
    a3 = monitor.evaluate("motor_1", "UNBALANCE", vib_std=0.45, current_rms=0.10, rpm=1200.0, temperature=35.0)
    assert a3.final_status == "UNBALANCE"
    assert a3.confirmation_count == 3
    assert not a3.safety_override_triggered

    # Normal reading clears confirmation state
    a4 = monitor.evaluate("motor_1", "NORMAL", vib_std=0.10, current_rms=0.10, rpm=1200.0, temperature=35.0)
    assert a4.final_status == "NORMAL"
    assert a4.confirmation_count == 0
    assert a4.candidate_fault == "NORMAL"


def test_thermal_and_current_safety_overrides() -> None:
    monitor = MotorHealthMonitor()

    # Temperature >= 60 C immediately overrides even if model says NORMAL and RPM < 100
    a_heat = monitor.evaluate(
        "motor_1",
        "NORMAL",
        vib_std=0.05,
        current_rms=0.05,
        rpm=0.0,
        temperature=TEMPERATURE_THRESHOLD_C,
    )
    assert a_heat.final_status == "OVERHEAT"
    assert a_heat.safety_override_triggered is True

    # Current RMS >= 0.25 A immediately overrides even if model says STOPPED
    a_curr = monitor.evaluate(
        "motor_2",
        "STOPPED",
        vib_std=0.05,
        current_rms=CURRENT_THRESHOLD_RMS_A,
        rpm=50.0,
        temperature=30.0,
    )
    assert a_curr.final_status == "OVERCURRENT"
    assert a_curr.safety_override_triggered is True


def test_low_health_and_sensor_error_states() -> None:
    monitor = MotorHealthMonitor()

    # Drive health below 30 using severe vibration while model says NORMAL
    last = None
    for _ in range(10):
        last = monitor.evaluate("motor_1", "NORMAL", vib_std=1.5, current_rms=0.10, rpm=1200.0, temperature=35.0)
    assert last is not None
    assert last.health_index < 30.0
    assert last.final_status == "LOW_HEALTH"
    assert last.warning is True

    # Invalid reading triggers SENSOR_ERROR and resets confirmation count
    err = monitor.evaluate("motor_1", "NORMAL", vib_std=float("nan"), current_rms=0.10, rpm=1200.0, temperature=35.0)
    assert err.final_status == "SENSOR_ERROR"
    assert err.health_index == -1.0
    assert err.maintenance_score == -1
    assert err.maintenance_advice == "Sensor check required"


def test_four_motor_state_isolation() -> None:
    monitor = MotorHealthMonitor()
    assert monitor.motor_ids == MOTOR_IDS == ("motor_1", "motor_2", "motor_3", "motor_4")

    # Degrade and confirm UNBALANCE on motor_1
    for _ in range(3):
        monitor.evaluate("motor_1", "UNBALANCE", vib_std=0.90, current_rms=0.10, rpm=1300.0, temperature=38.0)

    # Trigger SENSOR_ERROR on motor_2
    m2 = monitor.evaluate("motor_2", None, vib_std=0.10, current_rms=0.10, rpm=1300.0, temperature=38.0, sensor_valid=False)
    assert m2.final_status == "SENSOR_ERROR"

    # Trigger OVERHEAT override on motor_3
    m3 = monitor.evaluate("motor_3", "NORMAL", vib_std=0.10, current_rms=0.10, rpm=1300.0, temperature=65.0)
    assert m3.final_status == "OVERHEAT"

    # motor_4 must remain completely untouched at 100 health, NORMAL, count=0
    s4_before = monitor.get_state("motor_4")
    assert s4_before.previous_health == 100.0
    assert s4_before.abnormal_count == 0
    assert s4_before.candidate_fault == "NORMAL"

    m4 = monitor.evaluate("motor_4", "NORMAL", vib_std=0.10, current_rms=0.10, rpm=1300.0, temperature=32.0)
    assert m4.final_status == "NORMAL"
    assert m4.health_index == 100.0
    assert m4.maintenance_score == 100
    assert m4.confirmation_count == 0

    with pytest.raises(KeyError):
        monitor.get_state("motor_99")
