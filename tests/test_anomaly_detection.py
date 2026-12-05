"""Unit tests for shared Isolation Forest anomaly detection and leakage protection."""

from __future__ import annotations

import numpy as np
import pytest

from ml.anomaly_detection import SharedIsolationForestDetector
from ml.baseline import BASELINE_STATUS_CALIBRATING, BaselineContaminationError, MotorBaselineManager
from simulator import MultiMotorSimulator, generate_window_record


@pytest.mark.parametrize("motor_count", [1, 4, 10, 20])
def test_shared_isolation_forest_training_and_unknown_anomaly_scoring(motor_count: int) -> None:
    sim = MultiMotorSimulator(motor_count=motor_count, seed=42)
    cal_split = sim.simulate_baseline_calibration(n_windows=25)
    train_split = sim.simulate_healthy_operation(n_windows=25)

    baseline_mgr = MotorBaselineManager(min_samples=20)
    detector = SharedIsolationForestDetector(
        baseline_manager=baseline_mgr,
        contamination=0.02,
        n_estimators=150,
        random_state=42,
    )
    detector.train_from_disjoint_splits(cal_split, train_split)

    assert detector.is_fitted
    assert detector.training_motor_ids == sim.motor_ids
    assert detector.training_sample_count == motor_count * 25
    estimator_id = id(detector.model)

    # Disjoint healthy holdout & unknown compound abnormality evaluation
    eval_sim = MultiMotorSimulator(motor_count=motor_count, seed=999)
    healthy_eval = eval_sim.simulate_healthy_operation(n_windows=10)
    unknown_eval = eval_sim.simulate_unknown_abnormality(
        n_windows=10,
        target_motors=[sim.motor_ids[0]],
    )

    first_id = sim.motor_ids[0]
    healthy_scores = [detector.score(first_id, rec).anomaly_score for rec in healthy_eval[first_id]]
    unknown_results = [detector.score(first_id, rec) for rec in unknown_eval[first_id]]
    unknown_scores = [res.anomaly_score for res in unknown_results]

    assert id(detector.model) == estimator_id
    assert all(s is not None for s in healthy_scores)
    assert all(s is not None for s in unknown_scores)
    # Late unknown compound windows must score strictly higher (more anomalous) than healthy baseline
    assert np.mean(unknown_scores[-5:]) > np.mean(healthy_scores)
    assert any(res.anomaly_status == "ANOMALY" for res in unknown_results[-5:])


def test_insufficient_baseline_returns_calibrating_and_dynamic_registration() -> None:
    sim = MultiMotorSimulator(motor_ids=["m1", "m2"], seed=7)
    cal = sim.simulate_baseline_calibration(n_windows=20)
    train = sim.simulate_healthy_operation(n_windows=20)

    mgr = MotorBaselineManager(min_samples=20)
    detector = SharedIsolationForestDetector(mgr, random_state=42)
    detector.train_from_disjoint_splits({"m1": cal["m1"]}, {"m1": train["m1"]})

    # Register m2 later with insufficient samples -> must return CALIBRATING
    mgr.register_motor("m2")
    for rec in cal["m2"][:5]:
        mgr.add_healthy_sample("m2", rec)

    res_cal = detector.score("m2", train["m2"][0])
    assert res_cal.anomaly_status == BASELINE_STATUS_CALIBRATING
    assert res_cal.anomaly_score is None
    assert res_cal.is_anomalous is False

    # Complete m2 baseline -> shared IsolationForest immediately scores m2 without retraining per motor
    for rec in cal["m2"][5:]:
        mgr.add_healthy_sample("m2", rec)
    res_ready = detector.score("m2", train["m2"][0])
    assert res_ready.anomaly_status in ("NORMAL", "ANOMALY")
    assert res_ready.anomaly_score is not None

    # Invalid input handling
    res_bad = detector.score("m2", train["m2"][0], sensor_valid=False)
    assert res_bad.anomaly_status == "INVALID_INPUT"
    assert res_bad.anomaly_score is None


def test_leakage_prevention_rejects_fault_or_overlapping_data() -> None:
    sim = MultiMotorSimulator(motor_ids=["m1"], seed=15)
    cal = sim.simulate_baseline_calibration(n_windows=20)
    train = sim.simulate_healthy_operation(n_windows=20)
    fault = generate_window_record("m1", scenario="OVERCURRENT", seed=77)

    mgr = MotorBaselineManager(min_samples=20)
    detector = SharedIsolationForestDetector(mgr, random_state=42)

    # Overlapping calibration and training splits rejected
    with pytest.raises(ValueError, match="Data leakage"):
        detector.train_from_disjoint_splits({"m1": cal["m1"]}, {"m1": cal["m1"]})

    # Fit baseline cleanly, then verify injected fault cannot enter IsolationForest training
    mgr.register_motor("m1")
    mgr.fit_healthy_baseline("m1", cal["m1"])

    with pytest.raises(BaselineContaminationError, match="Leakage guard"):
        detector.fit_shared_model({"m1": train["m1"] + [fault]})

    with pytest.raises(BaselineContaminationError, match="non-healthy"):
        detector.fit_shared_model(
            {"m1": train["m1"]},
            is_healthy_flags_by_motor={"m1": [True] * 19 + [False]},
        )

    # Also verify score() ignores scenario_label metadata (never uses test label as input)
    detector.fit_shared_model({"m1": train["m1"]})
    rec = train["m1"][0]
    score_from_record = detector.score("m1", rec).anomaly_score
    score_from_raw_dict = detector.score("m1", rec.model_input_features()).anomaly_score
    assert score_from_record == score_from_raw_dict
