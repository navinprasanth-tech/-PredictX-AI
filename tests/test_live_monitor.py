"""Tests for simplified navigation, Live Monitor single-tick simulation, Add Motor, and Manual Test."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from dashboard.api_client import PredictXAPIClient
from dashboard.components.live_simulation import (
    LIVE_SCENARIO_OPTIONS,
    execute_live_simulation_tick,
    format_live_condition_label,
    generate_live_window_for_step,
)
from scripts.run_simulation import run_simulation_to_backend

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"
LIVE_MONITOR_PATH = DASHBOARD_DIR / "pages" / "0_Live_Monitor.py"
ADD_MOTOR_PATH = DASHBOARD_DIR / "pages" / "add_motor.py"
MANUAL_TEST_PATH = DASHBOARD_DIR / "pages" / "manual_test.py"


class _FastAPIBridgeTransport(httpx.BaseTransport):
    """Routes httpx requests from Streamlit AppTest directly into a FastAPI TestClient."""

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


def _patch_offline_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def _offline_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Simulated offline backend")

    transport = httpx.MockTransport(_offline_handler)

    def _factory(base_url: str = "http://127.0.0.1:8000", **kwargs) -> PredictXAPIClient:
        kwargs["transport"] = transport
        return PredictXAPIClient(base_url=base_url, **kwargs)

    monkeypatch.setattr("dashboard.components.sidebar.PredictXAPIClient", _factory)


def test_live_window_generation_scenarios_progression_and_metadata() -> None:
    # All 5 scenarios produce valid 150x3 vib + 500 current windows and realistic ramps
    for scen in LIVE_SCENARIO_OPTIONS:
        rec0 = generate_live_window_for_step(motor_id="motor_1", scenario_mode=scen, step_index=0, seed=42)
        rec_late = generate_live_window_for_step(motor_id="motor_1", scenario_mode=scen, step_index=35, seed=42)
        assert rec0.vibration_xyz.shape == (150, 3)
        assert rec0.current_samples.shape == (500,)
        assert rec0.source == "SIMULATED"
        assert rec0.is_historical_replay is False
        assert rec_late.vibration_xyz.shape == (150, 3)
        assert datetime.fromisoformat(rec0.timestamp).tzinfo is not None

    # Gradual Unbalance starts NORMAL then drifts vibration std upward
    u0 = generate_live_window_for_step(motor_id="motor_1", scenario_mode="Gradual Unbalance", step_index=0, seed=42)
    u10 = generate_live_window_for_step(motor_id="motor_1", scenario_mode="Gradual Unbalance", step_index=10, seed=42)
    assert u0.scenario_label == "NORMAL"
    assert u10.scenario_label == "UNBALANCE"
    assert u10.features["vib_std"] > u0.features["vib_std"]

    # Overheating climbs past 60 C
    h0 = generate_live_window_for_step(motor_id="motor_1", scenario_mode="Overheating", step_index=0, seed=42)
    h8 = generate_live_window_for_step(motor_id="motor_1", scenario_mode="Overheating", step_index=8, seed=42)
    assert h0.features["temp_C"] < 50.0
    assert h8.features["temp_C"] >= 60.0

    # Automatic Demo cycles Normal -> Unbalance -> Overcurrent -> Normal
    d_norm = generate_live_window_for_step(motor_id="motor_1", scenario_mode="Automatic Demo", step_index=1, seed=42)
    d_unb = generate_live_window_for_step(motor_id="motor_1", scenario_mode="Automatic Demo", step_index=6, seed=42)
    d_oc = generate_live_window_for_step(motor_id="motor_1", scenario_mode="Automatic Demo", step_index=12, seed=42)
    assert d_norm.scenario_label == "NORMAL"
    assert d_unb.scenario_label == "UNBALANCE"
    assert d_oc.scenario_label == "OVERCURRENT"


def test_single_tick_execution_and_plain_condition_formatting(tmp_path: Path) -> None:
    db_file = tmp_path / "tick.db"
    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=5)))
    tc.post("/api/v1/motors", json={"motor_id": "m_live_1", "name": "Live Motor 1"})
    client = PredictXAPIClient(transport=_FastAPIBridgeTransport(tc))

    rec, resp = execute_live_simulation_tick(
        client,
        motor_id="m_live_1",
        scenario_mode="Overcurrent",
        step_index=3,
        seed=42,
    )
    assert rec.scenario_label == "OVERCURRENT"
    assert resp["source"] == "SIMULATED"
    assert resp["final_status"] == "OVERCURRENT"
    assert resp["safety_override_triggered"] is True

    latest = tc.get("/api/v1/motors/m_live_1/latest").json()["latest"]
    assert latest["diagnostic_features"]["simulation_metadata"]["origin"] == "LIVE_SIMULATION"
    assert latest["diagnostic_features"]["simulation_metadata"]["simulation_step"] == 4

    assert format_live_condition_label(None)["label"] == "Waiting for readings"
    assert format_live_condition_label({"final_status": "OVERCURRENT"})["label"] == "High current detected"
    assert format_live_condition_label({"final_status": "OVERHEAT"})["label"] == "Temperature warning"
    assert format_live_condition_label({"final_status": "UNBALANCE"})["label"] == "Unbalance detected"
    assert format_live_condition_label({"final_status": "STOPPED"})["label"] == "Motor stopped"
    assert format_live_condition_label({"final_status": "NORMAL", "anomaly_status": "CALIBRATING"})["label"] == "Calibrating"


def test_live_monitor_start_tick_stop_and_calibrating_honesty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "live_ui.db"
    tc = _patch_client_to_fastapi(monkeypatch, db_file)

    # Register an uncalibrated motor with 0 readings
    assert (
        tc.post("/api/v1/motors", json={"motor_id": "m_uncal", "name": "Uncalibrated Pump"}).status_code
        == 201
    )

    at = AppTest.from_file(str(LIVE_MONITOR_PATH), default_timeout=20)
    at.session_state["live_sim_seed_override"] = 42
    at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 0

    # Initially no readings exist -> WAITING FOR READINGS, 0 readings stored in DB
    md_initial = "\n".join(m.value for m in at.markdown)
    assert "Waiting for readings" in md_initial
    assert tc.get("/api/v1/motors/m_uncal/history").json()["total"] == 0

    # Select Overcurrent scenario and click START SIMULATION -> submits exactly 1 reading
    at.selectbox(key="live_scenario_select").select("Overcurrent").run()
    at.button(key="live_start_sim_btn").click().run()
    assert len(at.exception) == 0
    assert at.session_state["live_sim_running"] is True
    assert at.session_state["live_sim_step"] == 1
    assert tc.get("/api/v1/motors/m_uncal/history").json()["total"] == 1

    # Step 1 (step_index=0 of Overcurrent) starts NORMAL, and because baseline is uncalibrated -> CALIBRATING
    md_tick1 = "\n".join(m.value for m in at.markdown)
    assert "LIVE SIMULATION RUNNING" in md_tick1
    assert "CALIBRATING" in md_tick1

    # Simulate periodic fragment rerun -> submits Tick #2 (exactly 1 additional reading)
    at.run()
    assert len(at.exception) == 0
    assert at.session_state["live_sim_step"] == 2
    assert tc.get("/api/v1/motors/m_uncal/history").json()["total"] == 2

    # Next tick (step_index=2) enters OVERCURRENT phase -> FastAPI detects OVERCURRENT
    at.run()
    assert at.session_state["live_sim_step"] == 3
    assert tc.get("/api/v1/motors/m_uncal/history").json()["total"] == 3
    assert tc.get("/api/v1/motors/m_uncal/latest").json()["latest"]["final_status"] == "OVERCURRENT"
    md_tick3 = "\n".join(m.value for m in at.markdown)
    assert "High current detected" in md_tick3

    # Click STOP SIMULATION -> halts immediately and future reruns submit ZERO extra readings
    at.button(key="live_stop_sim_btn").click().run()
    assert len(at.exception) == 0
    assert at.session_state["live_sim_running"] is False
    assert tc.get("/api/v1/motors/m_uncal/history").json()["total"] == 3

    at.run()
    assert tc.get("/api/v1/motors/m_uncal/history").json()["total"] == 3
    md_stopped = "\n".join(m.value for m in at.markdown)
    assert "SIMULATION STOPPED" in md_stopped


def test_live_monitor_offline_and_api_failure_stops_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Case 1: Backend initially offline -> clean error, no fake readings
    _patch_offline_client(monkeypatch)
    at_off = AppTest.from_file(str(LIVE_MONITOR_PATH), default_timeout=15)
    at_off.run()
    assert len(at_off.exception) == 0
    assert any("offline" in e.value.lower() for e in at_off.error)
    assert at_off.session_state["live_sim_running"] is False

    # Case 2: Backend stops simulation gracefully if submission returns HTTP error (e.g. motor deactivated)
    db_file = tmp_path / "fail_sim.db"
    tc = _patch_client_to_fastapi(monkeypatch, db_file)
    tc.post("/api/v1/motors", json={"motor_id": "m_fail", "name": "Fail Test Motor"})

    at = AppTest.from_file(str(LIVE_MONITOR_PATH), default_timeout=15)
    at.run()
    at.button(key="live_start_sim_btn").click().run()
    assert at.session_state["live_sim_running"] is True

    # Deactivate motor externally before next periodic tick -> backend rejects with 409 MOTOR_INACTIVE
    tc.patch("/api/v1/motors/m_fail", json={"is_active": False})
    at.run()
    assert len(at.exception) == 0
    assert at.session_state["live_sim_running"] is False
    assert len(at.error) >= 1


def test_add_motor_creates_db_record_waiting_for_readings_and_manual_test_works(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "add_and_manual.db"
    tc = _patch_client_to_fastapi(monkeypatch, db_file)

    # 1. Add Motor creates real database record with zero readings and not physically verified
    at_add = AppTest.from_file(str(ADD_MOTOR_PATH), default_timeout=15)
    at_add.run()
    assert len(at_add.exception) == 0

    at_add.text_input(key="add_motor_id_input").input("blower_east_12")
    at_add.text_input(key="add_motor_name_input").input("East Blower 12")
    at_add.text_input(key="add_motor_type_input").input("3-Phase Induction")
    at_add.text_input(key="add_motor_manufacturer_input").input("ABB")
    at_add.number_input(key="add_motor_power_input").set_value(15.0)
    at_add.text_input(key="add_motor_location_input").input("Line 4")
    at_add.text_area(key="add_motor_desc_input").input("Primary cooling blower")
    reg_btn = [b for b in at_add.button if "Register Motor" in b.label][0]
    reg_btn.click().run()

    assert len(at_add.exception) == 0
    assert len(at_add.error) == 0
    assert any("blower_east_12" in s.value for s in at_add.success)
    assert any("WAITING FOR READINGS" in i.value for i in at_add.info)

    created = tc.get("/api/v1/motors/blower_east_12").json()
    assert created["verification_status"] == "NOT_CALIBRATED"
    assert created["calibration_status"] == "CALIBRATING"
    assert tc.get("/api/v1/motors/blower_east_12/latest").json()["has_readings"] is False

    # Verify default app.py entrypoint loads Live Monitor and lists the new motor as Waiting for readings
    at_app = AppTest.from_file(str(DASHBOARD_DIR / "app.py"), default_timeout=15)
    at_app.run()
    assert len(at_app.exception) == 0
    assert at_app.selectbox(key="live_motor_select").value == "blower_east_12"
    assert "Waiting for readings" in "\n".join(m.value for m in at_app.markdown)

    # 2. Manual Test submits 8 features independently to FastAPI /readings/features
    run_simulation_to_backend(
        db_path=db_file,
        motor_count=1,
        scenarios=["NORMAL"],
        calibration_windows=5,
        windows=1,
        seed=7,
    )
    at_mt = AppTest.from_file(str(MANUAL_TEST_PATH), default_timeout=15)
    at_mt.run()
    assert len(at_mt.exception) == 0

    at_mt.selectbox(key="manual_motor_select").set_value("blower_east_12").run()
    at_mt.number_input(key="mt_vib_rms").set_value(9.030).run()
    at_mt.number_input(key="mt_vib_mean").set_value(9.027).run()
    at_mt.number_input(key="mt_vib_std").set_value(0.210).run()
    at_mt.number_input(key="mt_curr_rms").set_value(0.220).run()
    at_mt.number_input(key="mt_curr_mean").set_value(0.172).run()
    at_mt.number_input(key="mt_curr_std").set_value(0.135).run()
    at_mt.number_input(key="mt_rpm").set_value(1332.0).run()
    at_mt.number_input(key="mt_temp_c").set_value(64.0).run()

    at_mt.button(key="manual_analyse_btn").click().run()
    assert len(at_mt.exception) == 0
    assert len(at_mt.error) == 0
    mt_latest = tc.get("/api/v1/motors/blower_east_12/latest").json()["latest"]
    assert mt_latest["final_status"] == "OVERHEAT"
    assert mt_latest["diagnostic_features"]["simulation_metadata"]["origin"] == "MANUAL_TEST"
    assert "Temperature warning" in "\n".join(m.value for m in at_mt.markdown)
