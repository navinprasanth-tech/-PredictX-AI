"""Tests for Step 7 Simulation Lab backend feature endpoint, presets, charts, and Streamlit page."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from dashboard.api_client import PredictXAPIClient
from dashboard.components.charts import (
    build_sensor_comparison_chart,
    build_simulation_gauges_chart,
)
from scripts.run_simulation import run_simulation_to_backend

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"
SIM_LAB_PATH = DASHBOARD_DIR / "pages" / "6_Simulation_Lab.py"


def _load_sim_lab_module():
    spec = importlib.util.spec_from_file_location("simulation_lab_page", SIM_LAB_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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


def _patch_client_to_fastapi(monkeypatch: pytest.MonkeyPatch, tmp_db: Path) -> TestClient:
    app = create_app(Settings(db_path=tmp_db, min_baseline_samples=5))
    tc = TestClient(app)
    transport = _FastAPIBridgeTransport(tc)

    def _factory(base_url: str = "http://127.0.0.1:8000", **kwargs) -> PredictXAPIClient:
        kwargs["transport"] = transport
        return PredictXAPIClient(base_url=base_url, **kwargs)

    monkeypatch.setattr("dashboard.components.sidebar.PredictXAPIClient", _factory)
    return tc


def test_feature_reading_endpoint_validation_and_leakage_isolation(tmp_path: Path) -> None:
    db_file = tmp_path / "feature_endpoint.db"
    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=5)))

    assert tc.post("/api/v1/motors", json={"motor_id": "lab_m1", "name": "Lab Motor 1"}).status_code == 201

    base_payload = {
        "vib_rms": 9.033,
        "vib_mean": 9.030,
        "vib_std": 0.218,
        "current_rms": 0.220,
        "current_mean": 0.172,
        "current_std": 0.137,
        "rpm": 1333.0,
        "temp_c": 62.5,
        "source": "SIMULATED",
        "simulation_metadata": {"origin": "SIMULATION_LAB", "scenario_label": "NORMAL"},
    }
    resp1 = tc.post("/api/v1/motors/lab_m1/readings/features", json=base_payload)
    assert resp1.status_code == 201
    r1 = resp1.json()
    assert r1["source"] == "SIMULATED"
    assert r1["final_status"] == "OVERHEAT"
    assert r1["safety_override_triggered"] is True
    assert r1["recommended_action"]

    # Identical numeric features with different scenario_label metadata produce identical AI outputs
    flipped_meta = dict(base_payload)
    flipped_meta["simulation_metadata"] = {"origin": "SIMULATION_LAB", "scenario_label": "UNBALANCE"}
    resp2 = tc.post("/api/v1/motors/lab_m1/readings/features", json=flipped_meta)
    assert resp2.status_code == 201
    r2 = resp2.json()
    assert r2["predicted_fault"] == r1["predicted_fault"]
    assert r2["class_probabilities"] == r1["class_probabilities"]

    # Validation & safety checks
    assert tc.post("/api/v1/motors/unknown_lab/readings/features", json=base_payload).status_code == 404

    bad_temp = dict(base_payload)
    bad_temp["temp_c"] = -127.0
    assert tc.post("/api/v1/motors/lab_m1/readings/features", json=bad_temp).status_code == 422

    bad_rpm = dict(base_payload)
    bad_rpm["rpm"] = 4500.0
    assert tc.post("/api/v1/motors/lab_m1/readings/features", json=bad_rpm).status_code == 422

    extra_field = dict(base_payload)
    extra_field["scenario_label"] = "OVERHEAT"
    assert tc.post("/api/v1/motors/lab_m1/readings/features", json=extra_field).status_code == 422

    tc.patch("/api/v1/motors/lab_m1", json={"is_active": False})
    assert tc.post("/api/v1/motors/lab_m1/readings/features", json=base_payload).status_code == 409

    # Missing model check -> 503 without fabricated predictions
    tc_missing = TestClient(
        create_app(Settings(db_path=tmp_path / "nomodel.db", model_path=tmp_path / "missing.pkl"))
    )
    tc_missing.post("/api/v1/motors", json={"motor_id": "lab_m2"})
    assert tc_missing.post("/api/v1/motors/lab_m2/readings/features", json=base_payload).status_code == 503


def test_simulation_lab_charts_and_disagreement_logic() -> None:
    mod = _load_sim_lab_module()
    normal_feats = mod.SCENARIO_PRESETS["Normal operation"]["features"]
    overheat_feats = mod.SCENARIO_PRESETS["Overheating"]["features"]

    comp_fig = build_sensor_comparison_chart(overheat_feats, normal_feats)
    assert len(comp_fig.data) == 1
    assert len(comp_fig.data[0].y) == 8

    gauges_fig = build_simulation_gauges_chart(overheat_feats, risk_score=44.5)
    assert len(gauges_fig.data) == 5

    notes_disagree = mod._build_disagreement_notes(
        {
            "predicted_fault": "NORMAL",
            "final_status": "NORMAL",
            "anomaly_status": "ANOMALY",
            "model_confidence": 0.92,
            "confirmation_count": 0,
            "safety_override_triggered": False,
        }
    )
    assert any("Disagreement" in n for n in notes_disagree)

    notes_calibrating = mod._build_disagreement_notes(
        {
            "predicted_fault": "UNBALANCE",
            "final_status": "NORMAL",
            "anomaly_status": "CALIBRATING",
            "model_confidence": 0.62,
            "confirmation_count": 1,
            "safety_override_triggered": False,
        }
    )
    assert any("CALIBRATING" in n for n in notes_calibrating)
    assert any("1/3" in n for n in notes_calibrating)
    assert any("Vote Consensus" in n for n in notes_calibrating)


def test_simulation_lab_page_end_to_end_presets_manual_override_and_history(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "sim_lab_ui.db"
    # Seed one calibrated existing motor so we test BOTH existing calibrated motors AND new custom motors
    run_simulation_to_backend(
        db_path=db_file,
        motor_count=1,
        scenarios=["NORMAL"],
        calibration_windows=5,
        windows=1,
        seed=42,
    )
    tc = _patch_client_to_fastapi(monkeypatch, db_file)

    at = AppTest.from_file(str(SIM_LAB_PATH), default_timeout=15)
    at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    # 1. Choose preset "Overcurrent", then submit Prediction on calibrated motor_1 over HTTP
    preset_sb = at.selectbox(key="sim_lab_preset")
    preset_sb.select("Overcurrent").run()
    assert abs(at.number_input(key="sim_curr_rms").value - 0.272) < 1e-6

    run_btn = [b for b in at.button if "Run AI Prediction" in b.label][0]
    run_btn.click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert tc.get("/api/v1/motors/motor_1/latest").json()["latest"]["final_status"] == "OVERCURRENT"

    # 2. Switch to custom Motor ID + Custom input manual overrides
    at.selectbox(key="sim_lab_motor_choice").select("+ Enter custom Motor ID").run()
    at.text_input(key="sim_lab_custom_motor_id").set_value("lab_custom_pump_99").run()
    at.text_input(key="sim_lab_motor_name").set_value("Lab Custom Pump 99").run()
    at.selectbox(key="sim_lab_preset").select("Custom input").run()
    at.number_input(key="sim_temp_c").set_value(68.0).run()
    at.number_input(key="sim_curr_rms").set_value(0.215).run()

    run_btn2 = [b for b in at.button if "Run AI Prediction" in b.label][0]
    run_btn2.click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    created_motor = tc.get("/api/v1/motors/lab_custom_pump_99")
    assert created_motor.status_code == 200
    assert created_motor.json()["name"] == "Lab Custom Pump 99"

    hist_sim = tc.get("/api/v1/motors/lab_custom_pump_99/history", params={"source": "SIMULATED"}).json()
    assert hist_sim["total"] == 1
    assert hist_sim["items"][0]["final_status"] == "OVERHEAT"
    assert hist_sim["items"][0]["diagnostic_features"]["simulation_metadata"]["origin"] == "SIMULATION_LAB"
    assert tc.get("/api/v1/motors/lab_custom_pump_99/history", params={"source": "HARDWARE"}).json()["total"] == 0


def test_simulation_lab_offline_backend_shows_error_without_faking(monkeypatch: pytest.MonkeyPatch) -> None:
    def _offline(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Offline test")

    transport = httpx.MockTransport(_offline)

    def _factory(base_url: str = "http://127.0.0.1:8000", **kwargs) -> PredictXAPIClient:
        kwargs["transport"] = transport
        return PredictXAPIClient(base_url=base_url, **kwargs)

    monkeypatch.setattr("dashboard.components.sidebar.PredictXAPIClient", _factory)

    at = AppTest.from_file(str(SIM_LAB_PATH), default_timeout=15)
    at.run()
    assert len(at.exception) == 0
    assert any("offline" in e.value.lower() for e in at.error)

    run_btn = [b for b in at.button if "Run AI Prediction" in b.label][0]
    run_btn.click().run()
    assert len(at.exception) == 0
    assert any("offline" in e.value.lower() for e in at.error)
