"""Unit tests for the transparent rule-based Risk Assessment Engine."""

from __future__ import annotations

import pytest

from ml.anomaly_detection import AnomalyResult, SharedIsolationForestDetector
from ml.baseline import MotorBaselineManager
from ml.health import MotorHealthAssessment, MotorHealthMonitor
from ml.inference import MotorFaultPredictor
from ml.risk import (
    RISK_LEVEL_HIGH,
    RISK_LEVEL_LOW,
    RISK_LEVEL_MEDIUM,
    RiskAssessmentEngine,
    RiskConfig,
)
from simulator import MultiMotorSimulator


def test_risk_levels_across_healthy_unknown_and_confirmed_fault() -> None:
    engine = RiskAssessmentEngine()

    # 1. Healthy steady operation -> LOW risk
    healthy_health = MotorHealthAssessment(
        motor_id="m1",
        final_status="NORMAL",
        model_prediction="NORMAL",
        health_index=98.0,
        maintenance_score=97,
        maintenance_advice="Healthy",
        warning=False,
        safety_override_triggered=False,
        confirmation_count=0,
        candidate_fault="NORMAL",
    )
    healthy_anom = AnomalyResult(
        motor_id="m1",
        anomaly_status="NORMAL",
        anomaly_score=-0.05,
        model_version="iforest-test",
        is_anomalous=False,
    )
    low = engine.assess("m1", health=healthy_health, anomaly=healthy_anom, sensor_valid=True)
    assert low.risk_level == RISK_LEVEL_LOW
    assert 0.0 <= low.risk_score < 30.0
    assert not low.calibration_pending

    # 2. Unknown anomaly with moderate health drop -> MEDIUM risk
    mod_health = MotorHealthAssessment(
        motor_id="m1",
        final_status="NORMAL",
        model_prediction="NORMAL",
        health_index=70.0,
        maintenance_score=62,
        maintenance_advice="Service Soon",
        warning=True,
        safety_override_triggered=False,
        confirmation_count=0,
        candidate_fault="NORMAL",
    )
    flagged_anom = AnomalyResult(
        motor_id="m1",
        anomaly_status="ANOMALY",
        anomaly_score=0.12,
        model_version="iforest-test",
        is_anomalous=True,
    )
    med = engine.assess("m1", health=mod_health, anomaly=flagged_anom, sensor_valid=True)
    assert med.risk_level == RISK_LEVEL_MEDIUM
    assert 30.0 <= med.risk_score < 65.0
    assert any("Isolation Forest" in r for r in med.contributing_reasons)

    # 3. Confirmed fault + degraded health + anomaly -> HIGH risk
    fault_health = MotorHealthAssessment(
        motor_id="m1",
        final_status="OVERHEAT",
        model_prediction="OVERHEAT",
        health_index=25.0,
        maintenance_score=6,
        maintenance_advice="Immediate Maintenance Required",
        warning=True,
        safety_override_triggered=True,
        confirmation_count=0,
        candidate_fault="NORMAL",
    )
    high = engine.assess("m1", health=fault_health, anomaly=flagged_anom, sensor_valid=True)
    assert high.risk_level == RISK_LEVEL_HIGH
    assert 65.0 <= high.risk_score <= 100.0


def test_sensor_error_and_calibrating_risk_behavior() -> None:
    engine = RiskAssessmentEngine()

    sensor_err = MotorHealthAssessment(
        motor_id="m2",
        final_status="SENSOR_ERROR",
        model_prediction=None,
        health_index=-1.0,
        maintenance_score=-1,
        maintenance_advice="Sensor check required",
        warning=False,
        safety_override_triggered=False,
        confirmation_count=0,
        candidate_fault="NORMAL",
    )
    err_risk = engine.assess("m2", health=sensor_err, sensor_valid=False)
    assert err_risk.risk_level in (RISK_LEVEL_MEDIUM, RISK_LEVEL_HIGH)
    assert err_risk.risk_score >= 50.0
    assert "sensor wiring" in err_risk.recommended_action.lower()

    cal_health = MotorHealthAssessment(
        motor_id="m3",
        final_status="NORMAL",
        model_prediction="NORMAL",
        health_index=100.0,
        maintenance_score=100,
        maintenance_advice="Healthy",
        warning=False,
        safety_override_triggered=False,
        confirmation_count=0,
        candidate_fault="NORMAL",
    )
    cal_anom = AnomalyResult(
        motor_id="m3",
        anomaly_status="CALIBRATING",
        anomaly_score=None,
        model_version="iforest-test",
        is_anomalous=False,
    )
    cal_risk = engine.assess("m3", health=cal_health, anomaly=cal_anom, sensor_valid=True)
    assert cal_risk.calibration_pending is True
    assert cal_risk.risk_level == RISK_LEVEL_LOW
    assert cal_risk.risk_score == 0.0


def test_end_to_end_pipeline_integration_and_config_validation() -> None:
    sim = MultiMotorSimulator(motor_count=4, seed=11)
    cal = sim.simulate_baseline_calibration(n_windows=20)
    train = sim.simulate_healthy_operation(n_windows=20)
    fault_run = sim.simulate_known_fault("OVERCURRENT", n_windows=5, target_motors=["motor_1"])

    predictor = MotorFaultPredictor()
    baseline_mgr = MotorBaselineManager(min_samples=20)
    detector = SharedIsolationForestDetector(baseline_mgr, random_state=42)
    detector.train_from_disjoint_splits(cal, train)
    monitor = MotorHealthMonitor(motor_ids=sim.motor_ids)
    risk_engine = RiskAssessmentEngine()

    last_m1 = None
    last_m2 = None
    for rec_1, rec_2 in zip(fault_run["motor_1"], fault_run["motor_2"]):
        inf_1 = predictor.predict_from_features(rec_1.model_input_features())
        anom_1 = detector.score("motor_1", rec_1)
        h_1 = monitor.evaluate(
            "motor_1",
            inf_1.predicted_class,
            rec_1.features["vib_std"],
            rec_1.features["current_rms"],
            rec_1.features["rpm"],
            rec_1.features["temp_C"],
        )
        last_m1 = risk_engine.assess("motor_1", health=h_1, inference=inf_1, anomaly=anom_1)

        inf_2 = predictor.predict_from_features(rec_2.model_input_features())
        anom_2 = detector.score("motor_2", rec_2)
        h_2 = monitor.evaluate(
            "motor_2",
            inf_2.predicted_class,
            rec_2.features["vib_std"],
            rec_2.features["current_rms"],
            rec_2.features["rpm"],
            rec_2.features["temp_C"],
        )
        last_m2 = risk_engine.assess("motor_2", health=h_2, inference=inf_2, anomaly=anom_2)

    assert last_m1 is not None and last_m2 is not None
    assert last_m1.risk_score > last_m2.risk_score

    with pytest.raises(ValueError):
        RiskConfig(medium_threshold=80.0, high_threshold=50.0)
    with pytest.raises(ValueError):
        RiskConfig(max_health_points=-5.0)
