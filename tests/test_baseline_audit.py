"""Phase 6 audit tests for baseline calibration, eligibility, rejection logging, and verification."""

from __future__ import annotations

import logging
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from dashboard.api_client import PredictXAPIClient
from dashboard.components.live_simulation import execute_live_simulation_tick
from dashboard.components.status_indicators import format_baseline_status_panel
from simulator.generate_data import generate_motor_series, generate_window_record
from simulator.scenarios import DEFAULT_PROFILES

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"
LIVE_MONITOR_PATH = DASHBOARD_DIR / "pages" / "0_Live_Monitor.py"
MANUAL_TEST_PATH = DASHBOARD_DIR / "pages" / "manual_test.py"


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


def _patch_client(monkeypatch: pytest.MonkeyPatch, tc: TestClient) -> PredictXAPIClient:
    transport = _FastAPIBridgeTransport(tc)

    def _factory(base_url: str = "http://127.0.0.1:8000", **kwargs) -> PredictXAPIClient:
        kwargs["transport"] = transport
        return PredictXAPIClient(base_url=base_url, **kwargs)

    monkeypatch.setattr("dashboard.components.sidebar.PredictXAPIClient", _factory)
    return _factory()


def _sim_payload(rec, *, confirm_healthy: bool = False) -> dict:
    return {
        "vibration_samples": rec.vibration_xyz.tolist(),
        "current_samples": rec.current_samples.tolist(),
        "rpm": float(rec.raw_rpm),
        "temp_c": float(rec.temp_C),
        "timestamp": rec.timestamp,
        "source": "SIMULATED",
        "confirm_healthy_baseline": confirm_healthy,
        "simulation_metadata": {"origin": "LIVE_SIMULATION", "scenario_label": rec.scenario_label},
    }


def test_1_to_6_motor_registration_eligible_and_rejected_scenarios(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    db_file = tmp_path / "audit_1_6.db"
    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=5)))

    # 1. Newly created motor -> NOT_CALIBRATED, 0/5, NOT VERIFIED, WAITING FOR BASELINE
    reg = tc.post(
        "/api/v1/motors",
        json={"motor_id": "new_m1", "name": "New Motor 1", "configuration": {"baseline_min_samples": 5}},
    )
    assert reg.status_code == 201
    b0 = tc.get("/api/v1/motors/new_m1/baseline").json()
    assert b0["baseline_state"] == "NOT_CALIBRATED"
    assert b0["calibration_status"] == "CALIBRATING"
    assert b0["verification_status"] == "NOT_CALIBRATED"
    assert b0["sample_count"] == 0
    panel0 = format_baseline_status_panel(b0, anomaly_status="CALIBRATING")
    assert panel0["calibration_text"] == "0/5 samples"
    assert panel0["baseline_label"] == "NOT_CALIBRATED"
    assert panel0["health_verification"] == "NOT VERIFIED"
    assert panel0["anomaly_readiness"] == "WAITING FOR BASELINE"

    # 2. Normal simulation with confirm_healthy=True -> increments 1/5, 2/5, 3/5
    normal_recs = generate_motor_series("new_m1", scenarios="NORMAL", n_windows=4, seed=11)
    for idx, rec in enumerate(normal_recs[:3], 1):
        res = tc.post("/api/v1/motors/new_m1/readings", json=_sim_payload(rec, confirm_healthy=True)).json()
        assert res["baseline_sample_accepted"] is True
        assert res["baseline_rejection_reason"] is None
        assert res["baseline_sample_count"] == idx
        assert res["baseline_state"] == "CALIBRATING"
        assert res["anomaly_status"] == "CALIBRATING"

    # 3. Stopped/high-vib reading labeled NORMAL is rejected with logged exact reason
    caplog.set_level(logging.WARNING)
    stopped_as_normal = tc.post(
        "/api/v1/motors/new_m1/readings/features",
        json={
            "vib_rms": 9.02,
            "vib_mean": 9.02,
            "vib_std": 0.05,
            "current_rms": 0.04,
            "current_mean": 0.02,
            "current_std": 0.03,
            "rpm": 20.0,
            "temp_c": 31.0,
            "source": "SIMULATED",
            "confirm_healthy_baseline": True,
        },
    )
    assert stopped_as_normal.status_code == 201
    r_stop = stopped_as_normal.json()
    assert r_stop["baseline_sample_accepted"] is False
    assert "RPM" in r_stop["baseline_rejection_reason"]
    assert r_stop["baseline_sample_count"] == 3  # Unchanged!
    assert any("Baseline calibration sample rejected for motor=new_m1" in msg for msg in caplog.messages)

    # 4, 5, 6. Overcurrent, Overheat, Unbalance scenarios all rejected from baseline while saving telemetry
    for scen, expected_status in (
        ("OVERCURRENT", "OVERCURRENT"),
        ("OVERHEAT", "OVERHEAT"),
        ("UNBALANCE", "UNBALANCE"),
    ):
        fault_rec = generate_window_record("new_m1", scenario=scen, seed=42)
        f_resp = tc.post(
            "/api/v1/motors/new_m1/readings",
            json=_sim_payload(fault_rec, confirm_healthy=True),
        )
        assert f_resp.status_code == 201
        f_body = f_resp.json()
        assert f_body["baseline_sample_accepted"] is False
        assert scen in f_body["baseline_rejection_reason"]
        assert f_body["baseline_sample_count"] == 3  # Uncontaminated!
        assert f_body["predicted_fault"] == expected_status

    # Consecutive rejections reached 4 so far (1 stopped + 3 fault scenarios);
    # a 5th consecutive unhealthy sample transitions calibration state -> CALIBRATION_FAILED
    overheat_feat = tc.post(
        "/api/v1/motors/new_m1/readings/features",
        json={
            "vib_rms": 9.03,
            "vib_mean": 9.03,
            "vib_std": 0.21,
            "current_rms": 0.22,
            "current_mean": 0.17,
            "current_std": 0.13,
            "rpm": 1330.0,
            "temp_c": 65.0,
            "source": "SIMULATED",
            "confirm_healthy_baseline": True,
        },
    ).json()
    assert overheat_feat["baseline_sample_accepted"] is False
    assert overheat_feat["baseline_state"] == "CALIBRATION_FAILED"
    assert overheat_feat["verification_status"] == "CALIBRATION_FAILED"
    assert tc.get("/api/v1/motors/new_m1/baseline").json()["rejected_sample_count"] == 5


def test_7_to_10_insufficient_restart_completion_and_multi_motor_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "audit_7_10.db"
    settings = Settings(db_path=db_file, min_baseline_samples=20)
    app1 = create_app(settings)
    tc1 = TestClient(app1)
    client1 = _patch_client(monkeypatch, tc1)

    # Register motor_alpha (profile 0) and motor_beta (profile 1)
    tc1.post("/api/v1/motors", json={"motor_id": "motor_alpha", "name": "Alpha", "configuration": {"baseline_min_samples": 20}})
    tc1.post("/api/v1/motors", json={"motor_id": "motor_beta", "name": "Beta", "configuration": {"baseline_min_samples": 20}})

    # Collect 12/20 samples on motor_alpha (insufficient -> still CALIBRATING & WAITING FOR BASELINE)
    for step in range(12):
        _, res = execute_live_simulation_tick(
            client1,
            motor_id="motor_alpha",
            scenario_mode="Normal Operation",
            step_index=step,
            seed=42,
            profile=DEFAULT_PROFILES[0],
            confirm_healthy_baseline=True,
        )
        assert res["baseline_sample_accepted"] is True

    b12 = tc1.get("/api/v1/motors/motor_alpha/baseline").json()
    assert b12["sample_count"] == 12
    assert b12["calibration_status"] == "CALIBRATING"
    assert b12["baseline_state"] == "CALIBRATING"
    assert b12["verification_status"] == "COLLECTING_SAMPLES"
    assert b12["calibration_active"] is True
    assert tc1.get("/api/v1/motors/motor_beta/baseline").json()["sample_count"] == 0

    # Simulate backend restart (new FastAPI instance reading same SQLite file)
    app2 = create_app(settings)
    tc2 = TestClient(app2)
    client2 = _patch_client(monkeypatch, tc2)

    b_after_restart = tc2.get("/api/v1/motors/motor_alpha/baseline").json()
    assert b_after_restart["sample_count"] == 12
    assert b_after_restart["calibration_status"] == "CALIBRATING"
    assert b_after_restart["calibration_active"] is True

    # Resume ticks 13..20 (calibration completion)
    # Even without confirm_healthy_baseline=True, active persisted calibration session completes cleanly
    for step in range(12, 20):
        _, res = execute_live_simulation_tick(
            client2,
            motor_id="motor_alpha",
            scenario_mode="Normal Operation",
            step_index=step,
            seed=42,
            profile=DEFAULT_PROFILES[0],
            confirm_healthy_baseline=False,
        )
        assert res["baseline_sample_accepted"] is True

    # Sample 20 completes statistical readiness -> READY, PENDING_HEALTH_VERIFICATION, BASELINE AVAILABLE
    assert res["baseline_status"] == "READY"
    assert res["baseline_state"] == "BASELINE_READY"
    assert res["verification_status"] == "PENDING_HEALTH_VERIFICATION"
    assert res["anomaly_status"] in ("NORMAL", "ANOMALY")

    # Tick 21 runs cleanly without HTTP 400 error & preserves 20/20 baseline stats
    _, res21 = execute_live_simulation_tick(
        client2,
        motor_id="motor_alpha",
        scenario_mode="Normal Operation",
        step_index=20,
        seed=42,
        profile=DEFAULT_PROFILES[0],
        confirm_healthy_baseline=True,
    )
    assert res21["baseline_status"] == "READY"
    assert res21["baseline_sample_count"] == 20

    # motor_beta remains completely isolated at 0/20 NOT_CALIBRATED
    b_beta = tc2.get("/api/v1/motors/motor_beta/baseline").json()
    assert b_beta["sample_count"] == 0
    assert b_beta["baseline_state"] == "NOT_CALIBRATED"
    assert b_beta["verification_status"] == "NOT_CALIBRATED"

    # Page refresh / Streamlit Live Monitor renders separated statuses accurately
    at = AppTest.from_file(str(LIVE_MONITOR_PATH), default_timeout=20)
    at.run()
    assert len(at.exception) == 0
    html_all = "\n".join(m.value for m in at.markdown)
    assert "20/20 samples" in html_all
    assert "BASELINE AVAILABLE" in html_all
    assert "PENDING" in html_all
    assert "VERIFIED_HEALTHY" not in html_all


def test_11_and_12_ready_pending_verification_and_verified_motor_abnormal_reading(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "audit_11_12.db"
    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=20)))

    tc.post("/api/v1/motors", json={"motor_id": "m_ver", "configuration": {"baseline_min_samples": 20}})

    # Complete 20/20 calibration
    cal_recs = generate_motor_series("m_ver", scenarios="NORMAL", n_windows=20, seed=55)
    for rec in cal_recs:
        r = tc.post("/api/v1/motors/m_ver/readings", json=_sim_payload(rec, confirm_healthy=True))
        assert r.status_code == 201

    # 11. READY baseline remains PENDING_HEALTH_VERIFICATION until engineer verifies
    b_ready = tc.get("/api/v1/motors/m_ver/baseline").json()
    assert b_ready["calibration_status"] == "READY"
    assert b_ready["baseline_state"] == "BASELINE_READY"
    assert b_ready["verification_status"] == "PENDING_HEALTH_VERIFICATION"
    panel_ready = format_baseline_status_panel(b_ready, anomaly_status="NORMAL")
    assert panel_ready["baseline_label"] == "READY"
    assert panel_ready["health_verification"] == "PENDING"
    assert panel_ready["anomaly_readiness"] == "BASELINE AVAILABLE"

    # Engineer explicitly verifies healthy -> VERIFIED_HEALTHY_BASELINE
    ver = tc.post(
        "/api/v1/motors/m_ver/baseline/verify",
        json={
            "decision": "APPROVE",
            "healthy_condition_confirmed": True,
            "reviewer": "lead_engineer",
            "inspection_notes": "Bench inspection verified healthy.",
        },
    )
    assert ver.status_code == 200
    b_ver = ver.json()
    assert b_ver["verification_status"] == "VERIFIED_HEALTHY_BASELINE"
    panel_ver = format_baseline_status_panel(b_ver, anomaly_status="NORMAL")
    assert panel_ver["health_verification"] == "VERIFIED_HEALTHY"

    # 12. Verified motor receives new abnormal readings -> flags UNBALANCE anomaly & OVERHEAT safety override
    # while keeping verified healthy baseline statistics intact!
    stats_before = b_ver["baseline_statistics"]["stats"]
    unb_rec = generate_window_record("m_ver", scenario="UNBALANCE", seed=99)
    unb_res = tc.post("/api/v1/motors/m_ver/readings", json=_sim_payload(unb_rec, confirm_healthy=False))
    assert unb_res.status_code == 201
    ub = unb_res.json()
    assert ub["predicted_fault"] == "UNBALANCE"
    assert ub["anomaly_status"] == "ANOMALY"
    assert ub["risk_category"] in ("MEDIUM", "HIGH")

    hot_rec = generate_window_record("m_ver", scenario="OVERHEAT", seed=99)
    fault_res = tc.post("/api/v1/motors/m_ver/readings", json=_sim_payload(hot_rec, confirm_healthy=False))
    assert fault_res.status_code == 201
    fb = fault_res.json()
    assert fb["final_status"] == "OVERHEAT"
    assert fb["safety_override_triggered"] is True
    assert fb["risk_category"] in ("MEDIUM", "HIGH")

    b_after = tc.get("/api/v1/motors/m_ver/baseline").json()
    assert b_after["verification_status"] == "VERIFIED_HEALTHY_BASELINE"
    assert b_after["baseline_statistics"]["stats"] == stats_before
