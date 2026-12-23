"""Tests for AI-Powered Fault Explanation Engine and Intelligent Sensor Data Quality Monitoring."""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from dashboard.api_client import PredictXAPIClient
from dashboard.components.explain_quality import build_feature_contribution_chart
from ml.data_quality import (
    QUALITY_STATUS_INVALID,
    QUALITY_STATUS_STALE,
    QUALITY_STATUS_VALID,
    QUALITY_STATUS_WARNING,
    SensorDataQualityMonitor,
)
from ml.explainability import SHAP_AVAILABLE, MotorFaultExplainer
from ml.feature_extraction.motor_features import RF_FEATURE_NAMES
from simulator.generate_data import generate_motor_series, generate_window_record

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"


class _FastAPIBridgeTransport(httpx.BaseTransport):
    def __init__(self, test_client: TestClient) -> None:
        self._tc = test_client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raw_path = request.url.raw_path.decode("ascii")
        resp = self._tc.request(
            method=request.method,
            url=raw_path,
            headers={k: v for k, v in request.headers.items() if k.lower() != "host"},
            content=request.content,
        )
        return httpx.Response(
            status_code=resp.status_code,
            headers=dict(resp.headers),
            content=resp.content,
        )


def test_ai_fault_explanation_all_five_classes_exact_decomposition() -> None:
    explainer = MotorFaultExplainer()
    class_vectors = {
        "NORMAL": {
            "vib_rms": 9.028,
            "vib_mean": 9.026,
            "vib_std": 0.178,
            "current_rms": 0.214,
            "current_mean": 0.167,
            "current_std": 0.133,
            "rpm": 1334.0,
            "temp_C": 38.0,
        },
        "OVERCURRENT": {
            "vib_rms": 9.029,
            "vib_mean": 9.027,
            "vib_std": 0.185,
            "current_rms": 0.272,
            "current_mean": 0.214,
            "current_std": 0.168,
            "rpm": 1314.0,
            "temp_C": 41.0,
        },
        "OVERHEAT": {
            "vib_rms": 9.033,
            "vib_mean": 9.030,
            "vib_std": 0.218,
            "current_rms": 0.220,
            "current_mean": 0.172,
            "current_std": 0.137,
            "rpm": 1333.0,
            "temp_C": 62.5,
        },
        "STOPPED": {
            "vib_rms": 9.022,
            "vib_mean": 9.021,
            "vib_std": 0.054,
            "current_rms": 0.042,
            "current_mean": 0.022,
            "current_std": 0.036,
            "rpm": 0.0,
            "temp_C": 31.0,
        },
        "UNBALANCE": {
            "vib_rms": 9.085,
            "vib_mean": 9.066,
            "vib_std": 0.585,
            "current_rms": 0.231,
            "current_mean": 0.182,
            "current_std": 0.143,
            "rpm": 1328.0,
            "temp_C": 42.5,
        },
    }

    for expected_cls, feats in class_vectors.items():
        inf = explainer._predictor.predict_from_features(feats)
        exp = explainer.explain(feats, inference=inf)

        assert exp.predicted_class == expected_cls
        assert exp.shap_available is SHAP_AVAILABLE
        assert exp.method == "rf_tree_path_decomposition"
        assert tuple(exp.feature_contributions.keys()) == RF_FEATURE_NAMES
        # Exact mathematical additivity check against model.predict_proba
        assert math.isclose(
            exp.base_value + sum(exp.feature_contributions.values()),
            inf.probabilities[expected_cls],
            abs_tol=1e-9,
        )
        assert len(exp.top_features) == 8
        assert len(exp.sensor_observations) >= 4
        assert expected_cls in exp.explanation_summary
        assert exp.recommended_next_action
        # Chart builder builds signed horizontal bars cleanly
        fig = build_feature_contribution_chart(exp.to_dict())
        assert len(fig.data) == 1
        assert len(fig.data[0].x) == 8


def test_sensor_data_quality_monitor_all_checks_and_isolation() -> None:
    monitor = SensorDataQualityMonitor()
    t0 = datetime(2026, 12, 22, 4, 0, 0, tzinfo=timezone.utc)

    base = {
        "vib_rms": 9.028,
        "vib_mean": 9.026,
        "vib_std": 0.178,
        "current_rms": 0.214,
        "current_mean": 0.167,
        "current_std": 0.133,
        "rpm": 1334.0,
        "temp_C": 38.0,
    }

    # 1. Valid reading
    q_ok = monitor.evaluate("m1", base, timestamp_iso=t0.isoformat(), now_utc=t0)
    assert q_ok.overall_status == QUALITY_STATUS_VALID
    assert q_ok.quality_score == 100.0
    assert q_ok.suitable_for_inference is True
    assert q_ok.baseline_eligible is True

    # 2. Missing value -> INVALID
    missing = dict(base)
    missing.pop("temp_C")
    q_miss = monitor.evaluate("m1", missing, timestamp_iso=t0.isoformat(), now_utc=t0)
    assert q_miss.overall_status == QUALITY_STATUS_INVALID
    assert q_miss.suitable_for_inference is False
    assert "MISSING_VALUE" in q_miss.detected_issues

    # 3. NaN / Inf -> INVALID
    nan_payload = dict(base)
    nan_payload["vib_rms"] = float("nan")
    nan_payload["current_rms"] = float("inf")
    q_nan = monitor.evaluate("m1", nan_payload, timestamp_iso=t0.isoformat(), now_utc=t0)
    assert q_nan.overall_status == QUALITY_STATUS_INVALID
    assert "NAN_OR_INF" in q_nan.detected_issues
    assert q_nan.suitable_for_inference is False

    # 4. Disconnect sentinel / extreme out-of-range -> INVALID
    sentinel = dict(base)
    sentinel["temp_C"] = -127.0
    sentinel["rpm"] = 5200.0
    q_ext = monitor.evaluate("m1", sentinel, timestamp_iso=t0.isoformat(), now_utc=t0)
    assert q_ext.overall_status == QUALITY_STATUS_INVALID
    assert "DISCONNECT_SENTINEL" in q_ext.detected_issues
    assert "OUT_OF_RANGE" in q_ext.detected_issues

    # 5. Stale reading -> STALE (distinct from motor fault, ineligible for live calibration)
    q_stale = monitor.evaluate(
        "m1",
        base,
        timestamp_iso=(t0 - timedelta(minutes=10)).isoformat(),
        now_utc=t0,
        record_history=False,
    )
    assert q_stale.overall_status == QUALITY_STATUS_STALE
    assert "STALE_TIMESTAMP" in q_stale.detected_issues
    assert q_stale.baseline_eligible is False

    # 6. Duplicate & Stuck sensor (repeat identical non-stopped reading 4 times -> DUPLICATE + STUCK_SENSOR)
    for step in range(1, 5):
        q_rep = monitor.evaluate(
            "m1",
            base,
            timestamp_iso=(t0 + timedelta(seconds=step * 2)).isoformat(),
            now_utc=t0 + timedelta(seconds=step * 2),
        )
    assert q_rep.overall_status == QUALITY_STATUS_WARNING
    assert "DUPLICATE_READING" in q_rep.detected_issues
    assert "STUCK_SENSOR" in q_rep.detected_issues
    assert q_rep.baseline_eligible is False

    # 7. Sudden spike + abnormal rate of change against healthy m2 window
    for step in range(4):
        sample = {
            **base,
            "vib_rms": 9.028 + step * 0.005,
            "vib_mean": 9.024 + step * 0.005,
            "vib_std": 0.18 + step * 0.003,
            "current_rms": 0.214 + step * 0.002,
            "rpm": 1330.0 + step * 2.0,
        }
        assert (
            monitor.evaluate(
                "m2",
                sample,
                timestamp_iso=(t0 + timedelta(seconds=step * 2)).isoformat(),
                now_utc=t0 + timedelta(seconds=step * 2),
            ).overall_status
            == QUALITY_STATUS_VALID
        )

    spike = {**base, "rpm": 2950.0, "temp_C": 66.0}
    q_spike = monitor.evaluate(
        "m2",
        spike,
        timestamp_iso=(t0 + timedelta(seconds=7)).isoformat(),
        now_utc=t0 + timedelta(seconds=7),
    )
    assert q_spike.overall_status == QUALITY_STATUS_WARNING
    assert "SUDDEN_SPIKE" in q_spike.detected_issues
    assert "ABNORMAL_RATE_OF_CHANGE" in q_spike.detected_issues
    # m1 & m2 histories stay completely isolated
    assert monitor._history_by_motor["m1"][-1]["features"]["rpm"] == 1334.0
    assert monitor._history_by_motor["m2"][-1]["features"]["rpm"] == 2950.0


def test_backend_quality_rejection_logging_baseline_protection_and_explanations(tmp_path: Path) -> None:
    db_file = tmp_path / "intel_backend.db"
    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=5)))
    tc.post("/api/v1/motors", json={"motor_id": "iq_m1", "configuration": {"baseline_min_samples": 5}})

    # 1. Valid reading returns full sensor_quality and fault_explanation, persisted in DB
    rec0 = generate_window_record("iq_m1", scenario="NORMAL", seed=42)
    res0 = tc.post(
        "/api/v1/motors/iq_m1/readings",
        json={
            "vibration_samples": rec0.vibration_xyz.tolist(),
            "current_samples": rec0.current_samples.tolist(),
            "rpm": float(rec0.raw_rpm),
            "temp_c": float(rec0.temp_C),
            "timestamp": rec0.timestamp,
            "source": "SIMULATED",
            "confirm_healthy_baseline": True,
        },
    )
    assert res0.status_code == 201
    b0 = res0.json()
    assert b0["sensor_quality"]["overall_status"] == "VALID"
    assert b0["sensor_quality"]["quality_score"] == 100.0
    assert b0["fault_explanation"]["predicted_class"] == "NORMAL"
    assert len(b0["fault_explanation"]["top_features"]) == 8
    assert b0["baseline_sample_accepted"] is True
    # Valid data quality must NEVER auto-mark motor VERIFIED_HEALTHY
    assert b0["verification_status"] != "VERIFIED_HEALTHY_BASELINE"

    # 2. HTTP 422 invalid reading (e.g. -127 C) is NOT silently dropped: recorded in sensor_quality_events
    bad_resp = tc.post(
        "/api/v1/motors/iq_m1/readings/features",
        json={
            "vib_rms": 9.0,
            "vib_mean": 9.0,
            "vib_std": 0.2,
            "current_rms": 0.2,
            "current_mean": 0.16,
            "current_std": 0.12,
            "rpm": 1330.0,
            "temp_c": -127.0,
            "source": "HARDWARE",
        },
    )
    assert bad_resp.status_code == 422

    # 3. Direct quality/evaluate with NaN & missing field records INVALID event
    eval_nan = tc.post(
        "/api/v1/motors/iq_m1/quality/evaluate",
        content=json.dumps({"vib_rms": 9.0, "temp_C": "NaN"}),
        headers={"Content-Type": "application/json"},
    )
    assert eval_nan.status_code == 200
    assert eval_nan.json()["overall_status"] == "INVALID"
    assert eval_nan.json()["suitable_for_inference"] is False

    # 4. Stale reading cannot contaminate baseline calibration even with confirm_healthy_baseline=True
    stale_ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    stale_rec = generate_window_record("iq_m1", scenario="NORMAL", seed=77)
    stale_res = tc.post(
        "/api/v1/motors/iq_m1/readings",
        json={
            "vibration_samples": stale_rec.vibration_xyz.tolist(),
            "current_samples": stale_rec.current_samples.tolist(),
            "rpm": float(stale_rec.raw_rpm),
            "temp_c": float(stale_rec.temp_C),
            "timestamp": stale_ts,
            "source": "SIMULATED",
            "confirm_healthy_baseline": True,
        },
    )
    assert stale_res.status_code == 201
    sb = stale_res.json()
    assert sb["sensor_quality"]["overall_status"] == "STALE"
    assert sb["baseline_sample_accepted"] is False
    assert "STALE" in sb["baseline_rejection_reason"]
    assert sb["baseline_sample_count"] == 1  # Still 1 from rec0!

    q_hist = tc.get("/api/v1/motors/iq_m1/quality").json()
    assert q_hist["status_counts"]["VALID"] >= 1
    assert q_hist["status_counts"]["INVALID"] >= 2
    assert q_hist["status_counts"]["STALE"] >= 1

    exp_latest = tc.get("/api/v1/motors/iq_m1/explanation/latest")
    assert exp_latest.status_code == 200
    assert exp_latest.json()["method"] == "rf_tree_path_decomposition"


def test_dashboard_renders_explanation_and_quality_sections(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "intel_ui.db"
    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=5)))
    tc.post("/api/v1/motors", json={"motor_id": "ui_m1", "name": "UI Intelligence Motor"})

    recs = generate_motor_series("ui_m1", scenarios=["NORMAL", "UNBALANCE"], n_windows=None, seed=9)
    for rec in recs:
        tc.post(
            "/api/v1/motors/ui_m1/readings",
            json={
                "vibration_samples": rec.vibration_xyz.tolist(),
                "current_samples": rec.current_samples.tolist(),
                "rpm": float(rec.raw_rpm),
                "temp_c": float(rec.temp_C),
                "timestamp": rec.timestamp,
                "source": "SIMULATED",
            },
        )

    transport = _FastAPIBridgeTransport(tc)
    monkeypatch.setattr(
        "dashboard.components.sidebar.PredictXAPIClient",
        lambda base_url="http://127.0.0.1:8000", **kw: PredictXAPIClient(base_url=base_url, transport=transport, **kw),
    )

    for page_name in (
        "pages/0_Live_Monitor.py",
        "pages/2_Motor_Explorer.py",
        "pages/8_System_and_Sensor_Monitoring.py",
    ):
        at = AppTest.from_file(str(DASHBOARD_DIR / page_name), default_timeout=20)
        at.run()
        assert len(at.exception) == 0, f"Exception in {page_name}: {at.exception}"

    # Verify Manual Test renders both A. AI Fault Explanation and B. Sensor Data Quality on submit
    at_mt = AppTest.from_file(str(DASHBOARD_DIR / "pages/manual_test.py"), default_timeout=20)
    at_mt.run()
    at_mt.button(key="manual_analyse_btn").click().run()
    assert len(at_mt.exception) == 0
    md_text = "\n".join(m.value for m in at_mt.markdown)
    assert "A. AI Fault Explanation" in md_text
    assert "B. Sensor Data Quality" in md_text
