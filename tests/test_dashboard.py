"""Unit and integration tests for Step 6 Streamlit dashboard pages, charts, and risk badges."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.main import create_app
from dashboard.api_client import PredictXAPIClient
from dashboard.components.charts import (
    build_class_probabilities_chart,
    build_current_chart,
    build_fault_occurrence_chart,
    build_fleet_risk_chart,
    build_health_trend_chart,
    build_risk_trend_chart,
    build_rpm_chart,
    build_temperature_chart,
    build_vibration_chart,
    history_records_to_dataframe,
)
from dashboard.components.status_indicators import (
    risk_badge_html,
    source_badge_html,
    status_badge_html,
)
from scripts.run_simulation import run_simulation_to_backend

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"


class _FastAPIBridgeTransport(httpx.BaseTransport):
    """Routes synchronous httpx HTTP calls from Streamlit AppTest to a FastAPI TestClient."""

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
    def _offline_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Backend offline for test")

    transport = httpx.MockTransport(_offline_handler)

    def _factory(base_url: str = "http://127.0.0.1:8000", **kwargs) -> PredictXAPIClient:
        kwargs["transport"] = transport
        return PredictXAPIClient(base_url=base_url, **kwargs)

    monkeypatch.setattr("dashboard.components.sidebar.PredictXAPIClient", _factory)


def test_risk_badges_and_plotly_historical_charts(tmp_path: Path) -> None:
    assert "HIGH RISK" in risk_badge_html("HIGH")
    assert "MEDIUM RISK" in risk_badge_html("MEDIUM")
    assert "LOW RISK" in risk_badge_html("LOW")
    assert "NO TELEMETRY" in risk_badge_html(None)
    assert "OVERHEAT" in status_badge_html("OVERHEAT")
    assert "HARDWARE" in source_badge_html("HARDWARE")
    assert "SIMULATED" in source_badge_html("SIMULATED")

    # Populate a real temporary SQLite DB via Step 5 simulator integration and fetch over HTTP
    db_file = tmp_path / "charts.db"
    summary = run_simulation_to_backend(
        db_path=db_file,
        motor_count=2,
        scenarios=["NORMAL", "OVERHEAT"],
        calibration_windows=5,
        windows=5,
        seed=42,
    )
    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=5)))
    client = PredictXAPIClient(transport=_FastAPIBridgeTransport(tc))

    overview = client.get_overview()
    fleet_fig = build_fleet_risk_chart(overview)
    assert len(fleet_fig.data) == 1

    items, total = client.fetch_history_records("motor_2")
    assert total == 5
    df = history_records_to_dataframe(items)
    assert len(df) == 5
    assert df["timestamp"].is_monotonic_increasing

    for fig in (
        build_temperature_chart(df),
        build_current_chart(df),
        build_vibration_chart(df),
        build_rpm_chart(df),
        build_health_trend_chart(df),
        build_risk_trend_chart(df),
        build_fault_occurrence_chart(df),
        build_class_probabilities_chart({"NORMAL": 0.1, "OVERHEAT": 0.9}),
    ):
        assert len(fig.data) >= 1
    assert summary["total_readings_stored"] == 10


def test_dashboard_backend_unavailable_and_empty_registry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Offline backend across main app + Fleet Overview renders cleanly without fabricated data
    _patch_offline_client(monkeypatch)
    for script in ("app.py", "pages/1_Fleet_Overview.py", "pages/2_Motor_Management.py"):
        at = AppTest.from_file(str(DASHBOARD_DIR / script), default_timeout=15)
        at.run()
        assert len(at.exception) == 0
        assert any("offline" in e.value.lower() for e in at.error)

    # 2. Empty motor registry (0 motors) handles all 6 entrypoints cleanly
    _patch_client_to_fastapi(monkeypatch, tmp_path / "empty.db")
    for script in (
        "app.py",
        "pages/1_Fleet_Overview.py",
        "pages/2_Motor_Management.py",
        "pages/3_Motor_Diagnostics.py",
        "pages/4_Historical_Analytics.py",
        "pages/5_Maintenance_Recommendations.py",
    ):
        at = AppTest.from_file(str(DASHBOARD_DIR / script), default_timeout=15)
        at.run()
        assert len(at.exception) == 0, f"Unhandled exception on empty DB for {script}: {at.exception}"
        assert len(at.error) == 0


def test_dashboard_multi_motor_workflows_and_missing_sensor_data(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "fleet.db"
    # Seed 6 dynamic motors via Step 5 simulator (arbitrary > 4 motor count)
    run_simulation_to_backend(
        db_path=db_file,
        motor_count=6,
        scenarios=["NORMAL", "OVERCURRENT", "OVERHEAT", "UNBALANCE", "STOPPED", "UNKNOWN_COMPOUND"],
        calibration_windows=5,
        windows=5,
        seed=42,
    )
    tc = _patch_client_to_fastapi(monkeypatch, db_file)

    # Also register a 7th motor with ZERO readings to verify missing-sensor-data state
    tc.post("/api/v1/motors", json={"motor_id": "spare_no_data", "name": "Spare Motor"})

    # 1. Home & Fleet Overview dynamically display all 7 motors without crashing
    for script in ("app.py", "pages/1_Fleet_Overview.py", "pages/5_Maintenance_Recommendations.py"):
        at = AppTest.from_file(str(DASHBOARD_DIR / script), default_timeout=15)
        at.run()
        assert len(at.exception) == 0
        assert len(at.error) == 0

    # 2. Motor Management registration workflow over HTTP (registers 8th motor)
    at_mgmt = AppTest.from_file(str(DASHBOARD_DIR / "pages/2_Motor_Management.py"), default_timeout=15)
    at_mgmt.run()
    assert len(at_mgmt.exception) == 0
    at_mgmt.text_input(key="reg_motor_id").input("pump_ui_registered_08")
    at_mgmt.text_input(key="reg_motor_name").input("UI Registered Pump 8")
    # Click "Register Motor" form submit button
    register_btn = [b for b in at_mgmt.button if "Register Motor" in b.label][0]
    register_btn.click().run()
    assert len(at_mgmt.exception) == 0
    assert len(at_mgmt.error) == 0, f"Unexpected form error: {[e.value for e in at_mgmt.error]}"
    assert tc.get("/api/v1/motors/pump_ui_registered_08").status_code == 200

    # 3. Diagnostics handles populated motor and missing-data motor without inventing telemetry
    at_diag = AppTest.from_file(str(DASHBOARD_DIR / "pages/3_Motor_Diagnostics.py"), default_timeout=15)
    at_diag.run()
    assert len(at_diag.exception) == 0
    # Switch selectbox to motor with zero readings
    motor_select = [sb for sb in at_diag.selectbox if sb.label == "Select Motor"][0]
    motor_select.select("spare_no_data").run()
    assert len(at_diag.exception) == 0
    assert any("has no recorded telemetry" in w.value for w in at_diag.warning)

    # 4. Historical Analytics renders populated history and missing-data empty state cleanly
    at_hist = AppTest.from_file(str(DASHBOARD_DIR / "pages/4_Historical_Analytics.py"), default_timeout=15)
    at_hist.run()
    assert len(at_hist.exception) == 0
    hist_select = [sb for sb in at_hist.selectbox if sb.label == "Motor"][0]
    hist_select.select("spare_no_data").run()
    assert len(at_hist.exception) == 0
    assert any("No historical telemetry" in w.value for w in at_hist.warning)
