"""Focused regression tests for baseline verification, legacy compatibility, timestamps, and dashboard counters."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from backend.config import Settings
from backend.database import DatabaseManager, utc_now_iso
from backend.main import create_app
from dashboard.api_client import PredictXAPIClient
from scripts.run_simulation import run_simulation_to_backend
from simulator.generate_data import HISTORICAL_REPLAY_EPOCH, generate_motor_series

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"


def _cal_sample_payload(records) -> list[dict]:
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


def test_20_calibration_samples_never_auto_verify_healthy(tmp_path: Path) -> None:
    db_file = tmp_path / "verify_sep.db"
    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=20)))

    # Mode 1 New Motor WITH inspection_approved=True still separates calibration READY from VERIFIED_HEALTHY_BASELINE
    reg = tc.post(
        "/api/v1/motors",
        json={
            "motor_id": "new_pump_20",
            "name": "New Pump 20",
            "configuration": {
                "baseline_min_samples": 20,
                "passport": {
                    "onboarding_mode": "NEW_MOTOR",
                    "initial_condition": "VERIFIED_HEALTHY",
                    "inspection_approved": True,
                },
            },
        },
    )
    assert reg.status_code == 201
    assert reg.json()["verification_status"] == "NOT_CALIBRATED"

    series = generate_motor_series("new_pump_20", scenarios="NORMAL", n_windows=20, seed=55)
    partial = tc.post(
        "/api/v1/motors/new_pump_20/baseline/start",
        json={"confirm_healthy": True, "min_samples": 20, "samples": _cal_sample_payload(series[:10])},
    )
    assert partial.status_code == 200
    assert partial.json()["calibration_status"] == "CALIBRATING"
    assert partial.json()["verification_status"] == "COLLECTING_SAMPLES"

    completed = tc.post(
        "/api/v1/motors/new_pump_20/baseline/start",
        json={"confirm_healthy": True, "min_samples": 20, "samples": _cal_sample_payload(series[10:])},
    )
    assert completed.status_code == 200
    c_body = completed.json()
    assert c_body["calibration_status"] == "READY"
    assert c_body["sample_count"] == 20
    assert c_body["verification_status"] == "CALIBRATION_READY"
    assert c_body["verification_status"] != "VERIFIED_HEALTHY_BASELINE"

    # Explicit verification promotes CALIBRATION_READY -> VERIFIED_HEALTHY_BASELINE
    approved = tc.post(
        "/api/v1/motors/new_pump_20/baseline/verify",
        json={
            "decision": "APPROVE",
            "healthy_condition_confirmed": True,
            "reviewer": "chief_engineer",
            "inspection_notes": "Vibration and temp checked after 20-window calibration.",
        },
    )
    assert approved.status_code == 200
    assert approved.json()["verification_status"] == "VERIFIED_HEALTHY_BASELINE"

    # Engineer can later flag for review -> BASELINE_NEEDS_REVIEW
    flagged = tc.post(
        "/api/v1/motors/new_pump_20/baseline/verify",
        json={
            "decision": "REVIEW_REQUIRED",
            "healthy_condition_confirmed": False,
            "reviewer": "chief_engineer",
            "inspection_notes": "Schedule alignment re-check",
        },
    )
    assert flagged.status_code == 200
    assert flagged.json()["verification_status"] == "BASELINE_NEEDS_REVIEW"


def test_legacy_motor_without_passport_not_auto_verified_and_stats_preserved(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    db = DatabaseManager(db_file)
    db.initialize_schema()

    legacy_series = generate_motor_series("legacy_motor_1", scenarios="NORMAL", n_windows=20, seed=19)
    healthy_vectors = [
        [
            r.features["vib_rms"],
            r.features["vib_mean"],
            r.features["vib_std"],
            r.features["current_rms"],
            r.features["current_mean"],
            r.features["current_std"],
            r.features["rpm"],
            r.features["temp_C"],
        ]
        for r in legacy_series
    ]
    legacy_stats = {
        "median": dict(legacy_series[0].features),
        "mad": {k: 0.01 for k in legacy_series[0].features},
        "scale": {k: 0.02 for k in legacy_series[0].features},
        "scale_sources": {k: "mad_floored" for k in legacy_series[0].features},
        "feature_min": dict(legacy_series[0].features),
        "feature_max": dict(legacy_series[0].features),
        "sample_count": 20,
    }
    legacy_cfg = {
        "vib_std_threshold": 0.35,
        "current_rms_threshold": 0.25,
        "temperature_threshold_c": 60.0,
        "baseline_min_samples": 20,
    }
    legacy_blob = {
        "min_samples": 20,
        "healthy_samples": healthy_vectors,
        "stats": legacy_stats,
        "sample_count": 20,
    }
    auto_ver_blob = {
        "min_samples": 20,
        "healthy_samples": healthy_vectors,
        "stats": legacy_stats,
        "verification": {
            "status": "VERIFIED_HEALTHY_BASELINE",
            "verified_by": "onboarding_confirmation",
            "verified_at": "2026-12-05T15:06:32+00:00",
        },
    }

    now = utc_now_iso()
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            "INSERT INTO motors (motor_id, name, description, created_at, is_active, configuration) VALUES (?, ?, ?, ?, 1, ?)",
            ("legacy_motor_1", "Legacy 1", "No passport or verification", now, json.dumps(legacy_cfg)),
        )
        conn.execute(
            "INSERT INTO motor_baselines (motor_id, baseline_statistics, calibration_status, sample_count, updated_at) VALUES (?, ?, 'READY', 20, ?)",
            ("legacy_motor_1", json.dumps(legacy_blob), "2026-12-05T15:06:32+00:00"),
        )
        conn.execute(
            "INSERT INTO motors (motor_id, name, description, created_at, is_active, configuration) VALUES (?, ?, ?, ?, 1, ?)",
            ("legacy_auto_2", "Legacy Auto 2", "Prior auto-approved without engineer decision", now, json.dumps(legacy_cfg)),
        )
        conn.execute(
            "INSERT INTO motor_baselines (motor_id, baseline_statistics, calibration_status, sample_count, updated_at) VALUES (?, ?, 'READY', 20, ?)",
            ("legacy_auto_2", json.dumps(auto_ver_blob), "2026-12-05T15:06:32+00:00"),
        )
        conn.commit()

    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=20)))

    b1 = tc.get("/api/v1/motors/legacy_motor_1/baseline").json()
    b2 = tc.get("/api/v1/motors/legacy_auto_2/baseline").json()
    assert b1["calibration_status"] == "READY"
    assert b1["verification_status"] == "PENDING_HEALTH_VERIFICATION"
    assert b2["verification_status"] == "PENDING_HEALTH_VERIFICATION"
    assert b1["baseline_statistics"]["stats"] == legacy_stats
    assert b2["baseline_statistics"]["stats"] == legacy_stats

    # Explicit engineer approval promotes legacy motor without discarding existing stats
    ver_resp = tc.post(
        "/api/v1/motors/legacy_motor_1/baseline/verify",
        json={
            "decision": "APPROVE",
            "healthy_condition_confirmed": True,
            "reviewer": "inspector_1",
            "inspection_notes": "Legacy unit verified healthy",
        },
    )
    assert ver_resp.status_code == 200
    assert ver_resp.json()["verification_status"] == "VERIFIED_HEALTHY_BASELINE"
    assert ver_resp.json()["baseline_statistics"]["stats"] == legacy_stats


def test_simulation_preserves_existing_baselines_unless_reset_and_utc_ordering(tmp_path: Path) -> None:
    db_file = tmp_path / "sim_preserve.db"

    # Run 1 calibrates 2 motors and inserts current-UTC readings
    run1 = run_simulation_to_backend(
        db_path=db_file,
        motor_count=2,
        scenarios=["NORMAL", "OVERHEAT"],
        calibration_windows=5,
        windows=4,
        seed=42,
    )
    assert run1["baseline_actions"] == {"motor_1": "CALIBRATED_NEW", "motor_2": "CALIBRATED_NEW"}

    tc = TestClient(create_app(Settings(db_path=db_file, min_baseline_samples=5)))
    # Approve motor_1 baseline and capture baseline statistics + updated_at
    tc.post(
        "/api/v1/motors/motor_1/baseline/verify",
        json={"decision": "APPROVE", "healthy_condition_confirmed": True, "reviewer": "qa_eng"},
    )
    b1_before = tc.get("/api/v1/motors/motor_1/baseline").json()
    assert b1_before["verification_status"] == "VERIFIED_HEALTHY_BASELINE"

    latest1_before = tc.get("/api/v1/motors/motor_1/latest").json()["latest"]
    ts_before = datetime.fromisoformat(latest1_before["timestamp"])
    assert abs((datetime.now(timezone.utc) - ts_before).total_seconds()) < 60.0
    assert latest1_before["diagnostic_features"]["simulation_metadata"]["historical_replay"] is False

    # Run 2 (ordinary run WITHOUT reset_baselines=True) must append readings & preserve motor_1 baseline
    run2 = run_simulation_to_backend(
        db_path=db_file,
        motor_count=2,
        scenarios=["NORMAL", "OVERCURRENT"],
        calibration_windows=5,
        windows=3,
        seed=99,
    )
    assert run2["baseline_actions"] == {"motor_1": "PRESERVED_EXISTING", "motor_2": "PRESERVED_EXISTING"}
    assert run2["overview"]["total_readings"] == 14  # (4*2) + (3*2)

    b1_after = tc.get("/api/v1/motors/motor_1/baseline").json()
    assert b1_after["verification_status"] == "VERIFIED_HEALTHY_BASELINE"
    assert b1_after["updated_at"] == b1_before["updated_at"]
    assert b1_after["baseline_statistics"]["stats"] == b1_before["baseline_statistics"]["stats"]

    # Historical replay run writes past epoch timestamps tagged historical_replay=True
    # and must NOT displace newer live readings in /latest
    run_hist = run_simulation_to_backend(
        db_path=db_file,
        motor_count=2,
        scenarios=["UNBALANCE", "OVERHEAT"],
        calibration_windows=5,
        windows=2,
        seed=7,
        historical_replay=True,
    )
    assert run_hist["historical_replay"] is True
    assert run_hist["baseline_actions"] == {"motor_1": "PRESERVED_EXISTING", "motor_2": "PRESERVED_EXISTING"}
    latest1_after_hist = tc.get("/api/v1/motors/motor_1/latest").json()["latest"]
    assert datetime.fromisoformat(latest1_after_hist["timestamp"]) > HISTORICAL_REPLAY_EPOCH + timedelta(days=1)

    # Run 3 WITH explicit reset_baselines=True recalibrates and clears previous approval
    run3 = run_simulation_to_backend(
        db_path=db_file,
        motor_count=2,
        scenarios=["NORMAL", "NORMAL"],
        calibration_windows=5,
        windows=2,
        seed=123,
        reset_baselines=True,
    )
    assert run3["baseline_actions"] == {
        "motor_1": "RESET_AND_RECALIBRATED",
        "motor_2": "RESET_AND_RECALIBRATED",
    }
    b1_reset = tc.get("/api/v1/motors/motor_1/baseline").json()
    assert b1_reset["calibration_status"] == "READY"
    assert b1_reset["verification_status"] == "PENDING_HEALTH_VERIFICATION"


def test_overview_counters_distinguish_healthy_low_risk_verified_and_stale(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "counters.db"
    app = create_app(Settings(db_path=db_file, min_baseline_samples=5))
    tc = TestClient(app)

    # 1. m_healthy: Mode 1 verified healthy baseline + fresh NORMAL reading -> Healthy=1, LowRisk=1, Verified=1
    tc.post("/api/v1/motors", json={"motor_id": "m_healthy", "configuration": {"baseline_min_samples": 5}})
    s_ok = generate_motor_series("m_healthy", scenarios="NORMAL", n_windows=5, seed=1)
    tc.post("/api/v1/motors/m_healthy/baseline/start", json={"confirm_healthy": True, "min_samples": 5, "samples": _cal_sample_payload(s_ok)})
    tc.post("/api/v1/motors/m_healthy/baseline/verify", json={"decision": "APPROVE", "healthy_condition_confirmed": True, "reviewer": "eng"})
    tc.post(
        "/api/v1/motors/m_healthy/readings",
        json={
            "vibration_samples": s_ok[-1].vibration_xyz.tolist(),
            "current_samples": s_ok[-1].current_samples.tolist(),
            "rpm": float(s_ok[-1].raw_rpm),
            "temp_c": float(s_ok[-1].temp_C),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": "SIMULATED",
        },
    )

    # 2. m_low_watch: unverified READY baseline + fresh reading with NORMAL status, LOW risk, ANOMALY -> LowRisk=2, Healthy still 1
    tc.post("/api/v1/motors", json={"motor_id": "m_low_watch", "configuration": {"baseline_min_samples": 5}})
    s_watch = generate_motor_series("m_low_watch", scenarios="NORMAL", n_windows=5, seed=2)
    tc.post("/api/v1/motors/m_low_watch/baseline/start", json={"confirm_healthy": True, "min_samples": 5, "samples": _cal_sample_payload(s_watch)})
    # Submit mild out-of-baseline shift (RF NORMAL, < safety thresholds) so IF flags ANOMALY while Risk remains LOW
    watch_resp = tc.post(
        "/api/v1/motors/m_low_watch/readings/features",
        json={
            "vib_rms": 9.55,
            "vib_mean": 9.54,
            "vib_std": 0.18,
            "current_rms": 0.22,
            "current_mean": 0.17,
            "current_std": 0.13,
            "rpm": 1650.0,
            "temp_c": 46.0,
            "timestamp": (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
            "source": "SIMULATED",
        },
    ).json()
    assert watch_resp["final_status"] == "NORMAL"
    assert watch_resp["anomaly_status"] == "ANOMALY"
    assert watch_resp["risk_category"] == "LOW"

    # 3. m_calibrating: 0 samples -> Under Calibration=1
    tc.post("/api/v1/motors", json={"motor_id": "m_calibrating", "configuration": {"baseline_min_samples": 5}})

    ov = tc.get("/api/v1/overview").json()
    assert ov["total_registered_motors"] == 3
    assert ov["healthy_motor_count"] == 1
    assert ov["low_risk_motor_count"] == 2
    assert ov["verified_baseline_motor_count"] == 1
    assert ov["ready_motor_count"] == 2
    assert ov["pending_verification_motor_count"] == 1
    assert ov["calibrating_motor_count"] == 1

    # Verify Operations Overview page renders distinct labels without error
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
    at = AppTest.from_file(str(DASHBOARD_DIR / "pages/1_Operations_Overview.py"), default_timeout=15)
    at.run()
    assert len(at.exception) == 0
    html_text = "\n".join(md.value for md in at.markdown)
    for expected_label in (
        "Healthy Motors",
        "Low-Risk Motors",
        "Verified Baselines",
        "Undergoing Calibration",
        "Stale Readings",
    ):
        assert expected_label in html_text
