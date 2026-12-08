"""Comprehensive unit & integration tests for the 8-page redesigned PredictX AI dashboard."""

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
from dashboard.components.charts import (
    build_baseline_comparison_chart,
    build_class_probabilities_chart,
    build_condition_distribution_chart,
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
    evaluate_data_freshness,
    risk_badge_html,
    sensor_reliability_badge_html,
    source_badge_html,
    status_badge_html,
    verification_badge_html,
)
from scripts.run_simulation import run_simulation_to_backend

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"

ALL_PAGE_SCRIPTS: tuple[str, ...] = (
    "app.py",
    "pages/1_Operations_Overview.py",
    "pages/2_Motor_Explorer.py",
    "pages/3_Health_and_Baseline.py",
    "pages/4_Alerts_and_Maintenance.py",
    "pages/5_Simulation_Lab.py",
    "pages/6_Model_Benchmark_Lab.py",
    "pages/7_Motor_Management_Passport.py",
    "pages/8_System_and_Sensor_Monitoring.py",
)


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


def test_badges_freshness_stale_and_plotly_charts(tmp_path: Path) -> None:
    assert "HIGH RISK" in risk_badge_html("HIGH")
    assert "MEDIUM RISK" in risk_badge_html("MEDIUM")
    assert "LOW RISK" in risk_badge_html("LOW")
    assert "NO TELEMETRY" in risk_badge_html(None)
    assert "OVERHEAT" in status_badge_html("OVERHEAT")
    assert "HARDWARE" in source_badge_html("HARDWARE")
    assert "SIMULATED" in source_badge_html("SIMULATED")
    assert "UNKNOWN SOURCE" in source_badge_html(None)
    assert "CALIBRATION READY" in verification_badge_html("CALIBRATION_READY")
    assert "PENDING HEALTH VERIFICATION" in verification_badge_html("PENDING_HEALTH_VERIFICATION")
    assert "PROVISIONAL BASELINE" in verification_badge_html("PROVISIONAL_BASELINE")
    assert "VERIFIED HEALTHY BASELINE" in verification_badge_html("VERIFIED_HEALTHY_BASELINE")
    assert "BASELINE NEEDS REVIEW" in verification_badge_html("BASELINE_NEEDS_REVIEW")

    # Freshness / stale / historical replay checks
    old_ts = (datetime.now(timezone.utc) - timedelta(minutes=15)).isoformat()
    very_old_ts = (datetime.now(timezone.utc) - timedelta(days=5, hours=3)).isoformat()
    fresh_ts = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
    assert evaluate_data_freshness(old_ts, stale_threshold_seconds=60)["status"] == "STALE"
    assert evaluate_data_freshness(old_ts, stale_threshold_seconds=60)["is_stale"] is True
    assert "5d 3h" in evaluate_data_freshness(very_old_ts, stale_threshold_seconds=60)["label"]
    assert evaluate_data_freshness(fresh_ts, stale_threshold_seconds=60)["status"] == "FRESH"
    assert evaluate_data_freshness(very_old_ts, stale_threshold_seconds=60, is_historical_replay=True)["status"] == "HISTORICAL_REPLAY"
    assert evaluate_data_freshness(very_old_ts, stale_threshold_seconds=60, is_historical_replay=True)["is_stale"] is False
    assert "HISTORICAL REPLAY" in sensor_reliability_badge_html(very_old_ts, stale_threshold_seconds=60, is_historical_replay=True)
    assert evaluate_data_freshness(None)["status"] == "MISSING"
    assert "STALE" in sensor_reliability_badge_html(old_ts, stale_threshold_seconds=60)

    # Populate temporary SQLite DB via Step 5 simulator and verify all Plotly chart builders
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
    assert len(build_fleet_risk_chart(overview).data) == 1
    assert len(build_condition_distribution_chart(overview["motors"]).data) == 1

    baseline = client.get_baseline("motor_2")
    stats = baseline["baseline_statistics"]["stats"]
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
        build_baseline_comparison_chart(
            df,
            feature_key="vib_rms",
            title="Vib vs Baseline",
            yaxis_title="m/s^2",
            baseline_stats=stats,
            calibration_ready=True,
        ),
    ):
        assert len(fig.data) >= 1
    assert summary["total_readings_stored"] == 10


def test_dashboard_offline_and_empty_registry_across_all_pages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Offline backend across main landing & core pages renders cleanly without fake data
    _patch_offline_client(monkeypatch)
    for script in ("app.py", "pages/1_Operations_Overview.py", "pages/4_Alerts_and_Maintenance.py"):
        at = AppTest.from_file(str(DASHBOARD_DIR / script), default_timeout=15)
        at.run()
        assert len(at.exception) == 0
        assert any("offline" in e.value.lower() for e in at.error)

    # 2. Empty motor registry (0 motors) handles all 9 scripts cleanly
    _patch_client_to_fastapi(monkeypatch, tmp_path / "empty.db")
    for script in ALL_PAGE_SCRIPTS:
        at = AppTest.from_file(str(DASHBOARD_DIR / script), default_timeout=15)
        at.run()
        assert len(at.exception) == 0, f"Unhandled exception on empty DB for {script}: {at.exception}"
        assert len(at.error) == 0


def test_all_eight_pages_multi_motor_views_onboarding_and_workflows(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "full_fleet.db"
    run_simulation_to_backend(
        db_path=db_file,
        motor_count=6,
        scenarios=["NORMAL", "OVERCURRENT", "OVERHEAT", "UNBALANCE", "STOPPED", "UNKNOWN_COMPOUND"],
        calibration_windows=5,
        windows=5,
        seed=42,
    )
    tc = _patch_client_to_fastapi(monkeypatch, db_file)

    # Add a 7th uncalibrated motor with ZERO readings to verify missing sensor/baseline states
    tc.post("/api/v1/motors", json={"motor_id": "spare_no_data", "name": "Spare Standby"})

    # 1. Run every single page in BOTH Engineer View (default) and Technical View
    for script in ALL_PAGE_SCRIPTS:
        at = AppTest.from_file(str(DASHBOARD_DIR / script), default_timeout=15)
        at.run()
        assert len(at.exception) == 0, f"Engineer View error in {script}: {at.exception}"
        assert len(at.error) == 0

        # Toggle to Technical View via sidebar radio
        at.radio(key="sidebar_view_mode_radio").set_value("Technical View").run()
        assert len(at.exception) == 0, f"Technical View error in {script}: {at.exception}"

    # 2. Smart Motor Onboarding Mode 2 (Existing/Used Motor) via Page 7
    at_mgmt = AppTest.from_file(str(DASHBOARD_DIR / "pages/7_Motor_Management_Passport.py"), default_timeout=15)
    at_mgmt.run()
    at_mgmt.selectbox(key="onboard_mode_select").select("EXISTING_USED_MOTOR").run()
    at_mgmt.text_input(key="reg_motor_id").input("used_conveyor_08")
    at_mgmt.text_input(key="reg_motor_name").input("Used Conveyor 8")
    reg_btn = [b for b in at_mgmt.button if "Register Motor" in b.label][0]
    reg_btn.click().run()
    assert len(at_mgmt.exception) == 0
    assert len(at_mgmt.error) == 0
    created_resp = tc.get("/api/v1/motors/used_conveyor_08")
    assert created_resp.status_code == 200
    assert created_resp.json()["configuration"]["passport"]["onboarding_mode"] == "EXISTING_USED_MOTOR"

    # 3. Missing readings guard in Motor Explorer & missing baseline guard in Health & Baseline
    at_exp = AppTest.from_file(str(DASHBOARD_DIR / "pages/2_Motor_Explorer.py"), default_timeout=15)
    at_exp.run()
    at_exp.selectbox(key="explorer_motor_select").select("spare_no_data").run()
    assert len(at_exp.exception) == 0
    assert any("no recorded sensor readings" in w.value for w in at_exp.warning)

    at_hb = AppTest.from_file(str(DASHBOARD_DIR / "pages/3_Health_and_Baseline.py"), default_timeout=15)
    at_hb.run()
    at_hb.selectbox(key="hb_motor_select").select("spare_no_data").run()
    assert len(at_hb.exception) == 0
    assert any("not valid yet" in w.value for w in at_hb.warning)
