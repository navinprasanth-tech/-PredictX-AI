"""API endpoint and safety/error-handling tests for PredictX AI FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from ml.feature_extraction.motor_features import RF_FEATURE_NAMES
from simulator.generate_data import generate_motor_series, generate_window_record


def _make_client(tmp_path: Path, **setting_overrides) -> TestClient:
    defaults = {
        "db_path": tmp_path / "api_test.db",
        "min_baseline_samples": 5,
    }
    defaults.update(setting_overrides)
    app = create_app(Settings(**defaults))
    return TestClient(app)


def _reading_payload_from_sim(record, *, confirm_healthy: bool = False) -> dict:
    return {
        "vibration_samples": record.vibration_xyz.tolist(),
        "current_samples": record.current_samples.tolist(),
        "rpm": float(record.raw_rpm),
        "temp_c": float(record.temp_C),
        "timestamp": record.timestamp,
        "source": "SIMULATED",
        "simulation_metadata": {"scenario_label": record.scenario_label},
        "confirm_healthy_baseline": confirm_healthy,
    }


def test_motor_crud_dynamic_ids_and_inactive_protection(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    health_resp = client.get("/api/v1/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "READY"
    assert health_resp.json()["model_ready"] is True

    # Register arbitrary motor IDs
    for idx, mid in enumerate(["chiller-01", "lineA_conveyor_9", "fan-west-3"]):
        resp = client.post(
            "/api/v1/motors",
            json={
                "motor_id": mid,
                "name": f"Motor {idx + 1}",
                "description": "Dynamic test unit",
                "configuration": {
                    "vib_std_threshold": 0.40,
                    "current_rms_threshold": 0.25,
                    "temperature_threshold_c": 60.0,
                    "baseline_min_samples": 5,
                },
            },
        )
        assert resp.status_code == 201
        body = resp.json()
        assert body["motor_id"] == mid
        assert body["calibration_status"] == "CALIBRATING"

    # Duplicate motor rejected with 409 Conflict
    dup = client.post("/api/v1/motors", json={"motor_id": "chiller-01"})
    assert dup.status_code == 409

    # Retrieve single and paginated list
    list_resp = client.get("/api/v1/motors?limit=2&offset=1")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 3
    assert len(list_resp.json()["motors"]) == 2

    # Ingest one reading, then deactivate motor and confirm reading history stays accessible
    sim_rec = generate_window_record("chiller-01", scenario="NORMAL", seed=7)
    r_ok = client.post("/api/v1/motors/chiller-01/readings", json=_reading_payload_from_sim(sim_rec))
    assert r_ok.status_code == 201

    patch_resp = client.patch("/api/v1/motors/chiller-01", json={"is_active": False, "name": "Retired Chiller"})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["is_active"] is False
    assert patch_resp.json()["name"] == "Retired Chiller"

    # Readings rejected while motor is inactive (409 Conflict)
    r_inactive = client.post("/api/v1/motors/chiller-01/readings", json=_reading_payload_from_sim(sim_rec))
    assert r_inactive.status_code == 409

    # History preserved after deactivation
    hist = client.get("/api/v1/motors/chiller-01/history")
    assert hist.status_code == 200
    assert hist.json()["total"] == 1


def test_sensor_validation_incompatible_records_and_unknown_motor(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    client.post("/api/v1/motors", json={"motor_id": "m-val"})

    # Unknown motor -> 404
    sim_rec = generate_window_record("m-val", scenario="NORMAL", seed=12)
    valid_payload = _reading_payload_from_sim(sim_rec)
    assert client.post("/api/v1/motors/nonexistent-motor/readings", json=valid_payload).status_code == 404
    assert client.get("/api/v1/motors/nonexistent-motor").status_code == 404
    assert client.get("/api/v1/motors/nonexistent-motor/baseline").status_code == 404
    assert client.get("/api/v1/motors/nonexistent-motor/latest").status_code == 404

    # 1. Wrong vibration count (e.g. CWRU 4096 or wrong length) rejected -> 422
    bad_cwru_len = dict(valid_payload)
    bad_cwru_len["vibration_samples"] = [9.0] * 4096
    assert client.post("/api/v1/motors/m-val/readings", json=bad_cwru_len).status_code == 422

    # 2. Wrong current count -> 422
    bad_curr = dict(valid_payload)
    bad_curr["current_samples"] = [0.2] * 100
    assert client.post("/api/v1/motors/m-val/readings", json=bad_curr).status_code == 422

    # 3. DS18B20 disconnect sentinel -127 C rejected -> 422
    bad_temp = dict(valid_payload)
    bad_temp["temp_c"] = -127.0
    assert client.post("/api/v1/motors/m-val/readings", json=bad_temp).status_code == 422

    # 4. Incompatible Paderborn extra key or scenario_label top-level field rejected -> 422
    paderborn_payload = dict(valid_payload)
    paderborn_payload["vibration_1"] = [0.1, 0.2]
    assert client.post("/api/v1/motors/m-val/readings", json=paderborn_payload).status_code == 422

    label_payload = dict(valid_payload)
    label_payload["scenario_label"] = "NORMAL"
    assert client.post("/api/v1/motors/m-val/readings", json=label_payload).status_code == 422

    # 5. Sub-floor vibration magnitude (< 0.1 m/s^2) rejected by Step 2 domain validator -> 422
    floor_payload = dict(valid_payload)
    floor_payload["vibration_samples"] = [0.01] * 150
    floor_resp = client.post("/api/v1/motors/m-val/readings", json=floor_payload)
    assert floor_resp.status_code == 422
    assert floor_resp.json()["error_code"] == "INVALID_SENSOR_INPUT"

    # 6. Valid 1D magnitude HARDWARE payload succeeds -> 201 and exact 8 features returned
    hw_payload = {
        "vibration_samples": sim_rec.vibration_magnitude.tolist(),
        "current_samples": sim_rec.current_samples.tolist(),
        "rpm": float(sim_rec.raw_rpm),
        "temp_c": float(sim_rec.temp_C),
        "source": "HARDWARE",
    }
    ok_resp = client.post("/api/v1/motors/m-val/readings", json=hw_payload)
    assert ok_resp.status_code == 201
    data = ok_resp.json()
    assert tuple(data["extracted_features"].keys()) == RF_FEATURE_NAMES
    assert data["source"] == "HARDWARE"
    assert data["anomaly_status"] == "CALIBRATING"
    assert data["anomaly_score"] is None


def test_missing_model_returns_503_without_fabricated_predictions(tmp_path: Path) -> None:
    missing_model = tmp_path / "does_not_exist.pkl"
    client = _make_client(tmp_path, model_path=missing_model)

    health = client.get("/api/v1/health")
    assert health.status_code == 503
    h_body = health.json()
    assert h_body["status"] == "NOT_READY"
    assert h_body["model_ready"] is False
    assert h_body["model_status"] == "UNAVAILABLE"
    assert h_body["model_error"] is not None

    client.post("/api/v1/motors", json={"motor_id": "m-nomodel"})
    sim_rec = generate_window_record("m-nomodel", scenario="NORMAL", seed=5)
    pred_resp = client.post("/api/v1/motors/m-nomodel/readings", json=_reading_payload_from_sim(sim_rec))
    assert pred_resp.status_code == 503
    assert pred_resp.json()["error_code"] == "MODEL_NOT_READY"
    assert client.get("/api/v1/motors/m-nomodel/latest").json()["has_readings"] is False


def test_baseline_calibration_guards_and_no_auto_normal_trust(tmp_path: Path) -> None:
    client = _make_client(tmp_path, min_baseline_samples=5)
    client.post(
        "/api/v1/motors",
        json={"motor_id": "m-base", "configuration": {"baseline_min_samples": 5}},
    )

    healthy_series = generate_motor_series("m-base", scenarios="NORMAL", n_windows=6, seed=99)

    # 1. NORMAL readings WITHOUT explicit confirm_healthy_baseline NEVER advance calibration
    for rec in healthy_series[:3]:
        resp = client.post("/api/v1/motors/m-base/readings", json=_reading_payload_from_sim(rec))
        assert resp.status_code == 201
        assert resp.json()["predicted_fault"] == "NORMAL"
        assert resp.json()["baseline_status"] == "CALIBRATING"

    b_status = client.get("/api/v1/motors/m-base/baseline").json()
    assert b_status["calibration_status"] == "CALIBRATING"
    assert b_status["sample_count"] == 0

    # 2. confirm_healthy=False rejected on baseline/start
    bad_confirm = client.post(
        "/api/v1/motors/m-base/baseline/start",
        json={"confirm_healthy": False},
    )
    assert bad_confirm.status_code == 400

    # 3. Abnormal / overheat samples rejected before polluting baseline
    fault_rec = generate_window_record("m-base", scenario="OVERHEAT", seed=101)
    contaminated = client.post(
        "/api/v1/motors/m-base/baseline/start",
        json={
            "confirm_healthy": True,
            "min_samples": 5,
            "samples": [
                {
                    "features": fault_rec.model_input_features(),
                    "is_healthy": True,
                }
            ],
        },
    )
    assert contaminated.status_code == 400
    assert client.get("/api/v1/motors/m-base/baseline").json()["sample_count"] == 0

    # 4. Valid confirmed healthy batch reaches READY
    cal_payload = {
        "confirm_healthy": True,
        "min_samples": 5,
        "reset_existing": True,
        "samples": [
            {
                "vibration_samples": rec.vibration_xyz.tolist(),
                "current_samples": rec.current_samples.tolist(),
                "rpm": float(rec.raw_rpm),
                "temp_c": float(rec.temp_C),
                "is_healthy": True,
                "detected_abnormal": False,
                "scenario_label": rec.scenario_label,
            }
            for rec in healthy_series[:5]
        ],
    }
    ready_resp = client.post("/api/v1/motors/m-base/baseline/start", json=cal_payload)
    assert ready_resp.status_code == 200
    assert ready_resp.json()["calibration_status"] == "READY"
    assert ready_resp.json()["sample_count"] == 5
    assert "median" in ready_resp.json()["baseline_statistics"]["stats"]


def test_history_pagination_time_filter_and_overview_endpoint(tmp_path: Path) -> None:
    client = _make_client(tmp_path, min_baseline_samples=5)
    client.post("/api/v1/motors", json={"motor_id": "m-ok"})
    client.post("/api/v1/motors", json={"motor_id": "m-hot"})

    ok_series = generate_motor_series("m-ok", scenarios="NORMAL", n_windows=3, seed=10)
    hot_series = generate_motor_series("m-hot", scenarios="OVERHEAT", n_windows=3, seed=20)
    for rec in ok_series:
        assert client.post("/api/v1/motors/m-ok/readings", json=_reading_payload_from_sim(rec)).status_code == 201
    for rec in hot_series:
        assert client.post("/api/v1/motors/m-hot/readings", json=_reading_payload_from_sim(rec)).status_code == 201

    hist = client.get(
        "/api/v1/motors/m-ok/history",
        params={
            "start_time": ok_series[1].timestamp,
            "end_time": ok_series[2].timestamp,
            "limit": 1,
            "offset": 0,
        },
    )
    assert hist.status_code == 200
    h_data = hist.json()
    assert h_data["total"] == 2
    assert len(h_data["items"]) == 1
    assert h_data["items"][0]["timestamp"] == ok_series[2].timestamp

    ov = client.get("/api/v1/overview")
    assert ov.status_code == 200
    ov_data = ov.json()
    assert ov_data["total_registered_motors"] == 2
    assert ov_data["total_readings"] == 6
    assert ov_data["medium_risk_motor_count"] + ov_data["high_risk_motor_count"] == 1
    assert ov_data["low_risk_motor_count"] == 1
    by_id = {m["motor_id"]: m for m in ov_data["motors"]}
    assert by_id["m-hot"]["latest_final_status"] == "OVERHEAT"
    assert by_id["m-hot"]["latest_risk_score"] > by_id["m-ok"]["latest_risk_score"]


def test_smart_onboarding_baseline_verification_and_alert_workflow(tmp_path: Path) -> None:
    client = _make_client(tmp_path, min_baseline_samples=5)

    # Mode 2 Existing/Used Motor must NOT auto-verify healthy even after min_samples collected
    reg = client.post(
        "/api/v1/motors",
        json={
            "motor_id": "used-pump-7",
            "name": "Used Coolant Pump 7",
            "configuration": {
                "baseline_min_samples": 5,
                "passport": {
                    "onboarding_mode": "EXISTING_USED_MOTOR",
                    "motor_type": "3-Phase TEFC",
                    "approximate_age_years": 4.5,
                    "operating_hours": 18200.0,
                    "initial_condition": "NEEDS_INSPECTION",
                    "inspection_approved": False,
                },
            },
        },
    )
    assert reg.status_code == 201
    assert reg.json()["verification_status"] == "NOT_CALIBRATED"

    healthy_series = generate_motor_series("used-pump-7", scenarios="NORMAL", n_windows=5, seed=77)
    cal_resp = client.post(
        "/api/v1/motors/used-pump-7/baseline/start",
        json={
            "confirm_healthy": True,
            "min_samples": 5,
            "require_inspection_approval": True,
            "samples": [
                {
                    "vibration_samples": r.vibration_xyz.tolist(),
                    "current_samples": r.current_samples.tolist(),
                    "rpm": float(r.raw_rpm),
                    "temp_c": float(r.temp_C),
                    "is_healthy": True,
                    "scenario_label": r.scenario_label,
                }
                for r in healthy_series
            ],
        },
    )
    assert cal_resp.status_code == 200
    assert cal_resp.json()["calibration_status"] == "READY"
    assert cal_resp.json()["verification_status"] == "PENDING_HEALTH_VERIFICATION"

    # Approval requires healthy_condition_confirmed=True
    bad_approve = client.post(
        "/api/v1/motors/used-pump-7/baseline/verify",
        json={"decision": "APPROVE", "healthy_condition_confirmed": False, "reviewer": "alice"},
    )
    assert bad_approve.status_code == 400

    approved = client.post(
        "/api/v1/motors/used-pump-7/baseline/verify",
        json={
            "decision": "APPROVE",
            "healthy_condition_confirmed": True,
            "reviewer": "alice",
            "inspection_notes": "Alignment & bearings checked",
        },
    )
    assert approved.status_code == 200
    assert approved.json()["verification_status"] == "VERIFIED_HEALTHY_BASELINE"

    # Send overheat alert & test persistent workflow state transition
    hot_rec = generate_window_record("used-pump-7", scenario="OVERHEAT", seed=88)
    reading_res = client.post("/api/v1/motors/used-pump-7/readings", json=_reading_payload_from_sim(hot_rec))
    assert reading_res.status_code == 201
    reading_id = reading_res.json()["reading_id"]

    wf = client.patch(
        f"/api/v1/alerts/{reading_id}",
        json={
            "workflow_status": "UNDER_INSPECTION",
            "assigned_engineer": "bob",
            "action_notes": "Checking cooling fan",
        },
    )
    assert wf.status_code == 200
    assert wf.json()["workflow_status"] == "UNDER_INSPECTION"

    latest = client.get("/api/v1/motors/used-pump-7/latest").json()["latest"]
    assert latest["workflow_status"] == "UNDER_INSPECTION"
    assert latest["assigned_engineer"] == "bob"

    events = client.get("/api/v1/motors/used-pump-7/maintenance-events").json()
    assert events["total"] >= 3


