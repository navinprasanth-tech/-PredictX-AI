"""Final Phase 2–9 validation tests: scenarios A–D, manual mismatch diagnosis, EMA recovery, and explainability."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from dashboard.api_client import PredictXAPIClient
from ml.feature_extraction.motor_features import RF_FEATURE_NAMES
from simulator.generate_data import generate_motor_series
from simulator.scenarios import DEFAULT_PROFILES

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"


def _cal_payload(records) -> list[dict]:
    return [
        {
            "vibration_samples": r.vibration_xyz.tolist(),
            "current_samples": r.current_samples.tolist(),
            "rpm": float(r.raw_rpm),
            "temp_c": float(r.temp_C),
            "is_healthy": True,
            "detected_abnormal": False,
            "scenario_label": r.scenario_label,
        }
        for r in records
    ]


def _setup_calibrated_motor(
    tc: TestClient,
    motor_id: str,
    *,
    profile_idx: int = 0,
    min_samples: int = 20,
    seed: int = 42,
) -> None:
    assert (
        tc.post(
            "/api/v1/motors",
            json={"motor_id": motor_id, "configuration": {"baseline_min_samples": min_samples}},
        ).status_code
        == 201
    )
    cal_series = generate_motor_series(
        motor_id,
        scenarios="NORMAL",
        n_windows=min_samples,
        profile=DEFAULT_PROFILES[profile_idx],
        seed=seed,
    )
    cal = tc.post(
        f"/api/v1/motors/{motor_id}/baseline/start",
        json={"confirm_healthy": True, "min_samples": min_samples, "samples": _cal_payload(cal_series)},
    )
    assert cal.status_code == 200
    assert cal.json()["calibration_status"] == "READY"
    ver = tc.post(
        f"/api/v1/motors/{motor_id}/baseline/verify",
        json={"decision": "APPROVE", "healthy_condition_confirmed": True, "reviewer": "qa_eng"},
    )
    assert ver.status_code == 200
    assert ver.json()["verification_status"] == "VERIFIED_HEALTHY_BASELINE"


def test_eight_feature_contract_and_phase2_manual_mismatch_behavior(tmp_path: Path) -> None:
    assert RF_FEATURE_NAMES == (
        "vib_rms",
        "vib_mean",
        "vib_std",
        "current_rms",
        "current_mean",
        "current_std",
        "rpm",
        "temp_C",
    )

    tc = TestClient(create_app(Settings(db_path=tmp_path / "phase2.db", min_baseline_samples=20)))
    _setup_calibrated_motor(tc, "m_phase2", profile_idx=0, seed=42)

    # Exact Phase 2 manual input vector
    manual_payload = {
        "vib_rms": 2.0,
        "vib_mean": 0.5,
        "vib_std": 0.8,
        "current_rms": 2.5,
        "current_mean": 2.0,
        "current_std": 0.3,
        "rpm": 1330.0,
        "temp_c": 35.0,
        "source": "SIMULATED",
    }
    res = tc.post("/api/v1/motors/m_phase2/readings/features", json=manual_payload)
    assert res.status_code == 201
    body = res.json()

    # Exact feature mapping & zero silent overwriting
    assert body["extracted_features"] == {
        "vib_rms": 2.0,
        "vib_mean": 0.5,
        "vib_std": 0.8,
        "current_rms": 2.5,
        "current_mean": 2.0,
        "current_std": 0.3,
        "rpm": 1330.0,
        "temp_C": 35.0,
    }
    # RF votes UNBALANCE (~47.7%), while safety override forces OVERCURRENT (current_rms=2.5 >= 0.25 A)
    assert body["predicted_fault"] == "UNBALANCE"
    assert body["model_confidence"] == pytest.approx(body["class_probabilities"]["UNBALANCE"], abs=1e-6)
    assert body["safety_override_triggered"] is True
    assert body["final_status"] == "OVERCURRENT"
    assert body["anomaly_status"] == "ANOMALY"
    assert body["health_index"] == 0.0
    assert body["maintenance_score"] == 0
    assert body["risk_category"] == "HIGH"
    assert body["risk_score"] > 80.0

    # Latest persisted record matches returned prediction exactly
    latest = tc.get("/api/v1/motors/m_phase2/latest").json()["latest"]
    assert latest["reading_id"] == body["reading_id"]
    assert latest["predicted_class"] == body["predicted_fault"]
    assert latest["final_status"] == body["final_status"]
    assert latest["safety_override_triggered"] is True


def test_four_motor_scenarios_and_medium_override_recommendations(tmp_path: Path) -> None:
    tc = TestClient(create_app(Settings(db_path=tmp_path / "scenarios.db", min_baseline_samples=20)))
    for mid in ("m_normal", "m_overcurr", "m_overheat", "m_unbal"):
        _setup_calibrated_motor(tc, mid, profile_idx=0, seed=42)

    # Test A: Normal operation
    r_a = tc.post(
        "/api/v1/motors/m_normal/readings/features",
        json={
            "vib_rms": 9.028,
            "vib_mean": 9.026,
            "vib_std": 0.178,
            "current_rms": 0.214,
            "current_mean": 0.167,
            "current_std": 0.133,
            "rpm": 1334.0,
            "temp_c": 38.0,
            "source": "SIMULATED",
        },
    ).json()
    assert r_a["predicted_fault"] == "NORMAL"
    assert r_a["final_status"] == "NORMAL"
    assert r_a["safety_override_triggered"] is False
    assert r_a["anomaly_status"] == "NORMAL"
    assert r_a["risk_category"] == "LOW"
    assert r_a["health_index"] >= 90.0

    # Test B: Overcurrent
    r_b = tc.post(
        "/api/v1/motors/m_overcurr/readings/features",
        json={
            "vib_rms": 9.029,
            "vib_mean": 9.027,
            "vib_std": 0.185,
            "current_rms": 0.272,
            "current_mean": 0.214,
            "current_std": 0.168,
            "rpm": 1314.0,
            "temp_c": 41.0,
            "source": "SIMULATED",
        },
    ).json()
    assert r_b["predicted_fault"] == "OVERCURRENT"
    assert r_b["safety_override_triggered"] is True
    assert r_b["final_status"] == "OVERCURRENT"
    assert r_b["risk_category"] in ("MEDIUM", "HIGH")
    assert "overcurrent" in r_b["recommended_action"].lower()

    # Test C: Overheating
    r_c = tc.post(
        "/api/v1/motors/m_overheat/readings/features",
        json={
            "vib_rms": 9.033,
            "vib_mean": 9.030,
            "vib_std": 0.218,
            "current_rms": 0.220,
            "current_mean": 0.172,
            "current_std": 0.137,
            "rpm": 1333.0,
            "temp_c": 62.5,
            "source": "SIMULATED",
        },
    ).json()
    assert r_c["predicted_fault"] == "OVERHEAT"
    assert r_c["safety_override_triggered"] is True
    assert r_c["final_status"] == "OVERHEAT"
    assert r_c["risk_category"] in ("MEDIUM", "HIGH")
    assert "overheat" in r_c["recommended_action"].lower()

    # Test D: Unbalance — 1 window candidate vs 3 consecutive windows confirmed
    unbal_feats = {
        "vib_rms": 9.085,
        "vib_mean": 9.066,
        "vib_std": 0.585,
        "current_rms": 0.231,
        "current_mean": 0.182,
        "current_std": 0.143,
        "rpm": 1328.0,
        "temp_c": 42.5,
        "source": "SIMULATED",
    }
    r_d1 = tc.post("/api/v1/motors/m_unbal/readings/features", json=unbal_feats).json()
    assert r_d1["predicted_fault"] == "UNBALANCE"
    assert r_d1["safety_override_triggered"] is False
    assert r_d1["final_status"] == "NORMAL"
    assert r_d1["confirmation_count"] == 1
    assert r_d1["anomaly_status"] == "ANOMALY"

    r_d2 = tc.post("/api/v1/motors/m_unbal/readings/features", json=unbal_feats).json()
    assert r_d2["confirmation_count"] == 2
    r_d3 = tc.post("/api/v1/motors/m_unbal/readings/features", json=unbal_feats).json()
    assert r_d3["confirmation_count"] == 3
    assert r_d3["final_status"] == "UNBALANCE"
    assert r_d3["risk_category"] == "HIGH"


def test_ema_health_recovery_and_multi_profile_isolation(tmp_path: Path) -> None:
    tc = TestClient(create_app(Settings(db_path=tmp_path / "ema.db", min_baseline_samples=20)))
    # Register two motors with distinct nominal profiles (standard_fan_1330 vs high_speed_blower_1480)
    _setup_calibrated_motor(tc, "fan_1330", profile_idx=0, seed=10)
    _setup_calibrated_motor(tc, "blower_1480", profile_idx=1, seed=20)

    # Severe spike drops fan_1330 health to 0.0 WITHOUT affecting blower_1480
    spike = tc.post(
        "/api/v1/motors/fan_1330/readings/features",
        json={
            "vib_rms": 2.0,
            "vib_mean": 0.5,
            "vib_std": 0.8,
            "current_rms": 2.5,
            "current_mean": 2.0,
            "current_std": 0.3,
            "rpm": 1330.0,
            "temp_c": 35.0,
            "source": "SIMULATED",
        },
    ).json()
    assert spike["health_index"] == 0.0

    # blower_1480 evaluates cleanly against its own high-speed baseline at full health
    blower_ok = tc.post(
        "/api/v1/motors/blower_1480/readings/features",
        json={
            "vib_rms": 9.353,
            "vib_mean": 9.351,
            "vib_std": 0.210,
            "current_rms": 0.210,
            "current_mean": 0.165,
            "current_std": 0.130,
            "rpm": 1480.0,
            "temp_c": 41.2,
            "source": "SIMULATED",
        },
    ).json()
    assert blower_ok["final_status"] == "NORMAL"
    assert blower_ok["anomaly_status"] == "NORMAL"
    assert blower_ok["health_index"] > 90.0

    # Consecutive healthy windows recover fan_1330 from 0.0 via EMA (0.3*raw + 0.7*prev)
    healthy_fan = {
        "vib_rms": 9.028,
        "vib_mean": 9.026,
        "vib_std": 0.178,
        "current_rms": 0.214,
        "current_mean": 0.167,
        "current_std": 0.133,
        "rpm": 1334.0,
        "temp_c": 38.0,
        "source": "SIMULATED",
    }
    health_trace = []
    for _ in range(6):
        step_res = tc.post("/api/v1/motors/fan_1330/readings/features", json=healthy_fan).json()
        health_trace.append(step_res["health_index"])
    assert health_trace[0] > 20.0
    assert all(b > a for a, b in zip(health_trace, health_trace[1:]))
    assert health_trace[-1] >= 75.0


def test_simulation_lab_distinguishes_rf_vote_safety_override_and_custom_metadata(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "sim_explain.db"
    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=5)))
    _setup_calibrated_motor(tc, "lab_explain_1", profile_idx=0, min_samples=5, seed=7)

    class _Bridge(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            r = tc.request(
                method=request.method,
                url=request.url.raw_path.decode("ascii"),
                headers={k: v for k, v in request.headers.items() if k.lower() != "host"},
                content=request.content,
            )
            return httpx.Response(status_code=r.status_code, headers=dict(r.headers), content=r.content)

    bridge = _Bridge()
    monkeypatch.setattr(
        "dashboard.components.sidebar.PredictXAPIClient",
        lambda base_url="http://127.0.0.1:8000", **kw: PredictXAPIClient(base_url=base_url, transport=bridge, **kw),
    )

    at = AppTest.from_file(str(DASHBOARD_DIR / "pages/5_Simulation_Lab.py"), default_timeout=15)
    at.run()
    at.selectbox(key="sim_lab_motor_choice").select("lab_explain_1").run()
    # Enter custom Phase-2 mismatch values while Normal preset was selected
    at.number_input(key="sim_vib_rms").set_value(2.0)
    at.number_input(key="sim_vib_mean").set_value(0.5)
    at.number_input(key="sim_vib_std").set_value(0.8)
    at.number_input(key="sim_curr_rms").set_value(2.5)
    at.number_input(key="sim_curr_mean").set_value(2.0)
    at.number_input(key="sim_curr_std").set_value(0.3)
    at.number_input(key="sim_rpm").set_value(1330.0)
    at.number_input(key="sim_temp_c").set_value(35.0)
    run_btn = [b for b in at.button if "Run AI Prediction" in b.label][0]
    run_btn.click().run()
    assert len(at.exception) == 0

    rendered_md = "\n".join(md.value for md in at.markdown)
    assert "Random Forest Prediction" in rendered_md
    assert "Safety Override" in rendered_md
    assert "Final Runtime Status" in rendered_md
    assert "Confirmed: OVERCURRENT (47." not in rendered_md

    # Simulation metadata must reflect CUSTOM_MANUAL rather than falsely recording NORMAL
    latest = tc.get("/api/v1/motors/lab_explain_1/latest").json()["latest"]
    assert latest["diagnostic_features"]["simulation_metadata"]["scenario_label"] == "CUSTOM_MANUAL"
