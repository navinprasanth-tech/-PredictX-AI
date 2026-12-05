"""End-to-end backend integration tests: persistence across restart, multi-motor isolation, and simulation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from scripts.run_simulation import run_simulation_to_backend
from simulator import MultiMotorSimulator


def test_state_restored_across_backend_restart_and_shared_model(tmp_path: Path) -> None:
    db_file = tmp_path / "persistent_predictx.db"
    settings = Settings(db_path=db_file, min_baseline_samples=10)

    # Boot 1: register 2 motors, calibrate baselines, ingest healthy & overheat fault windows
    app1 = create_app(settings)
    client1 = TestClient(app1)
    assert app1.state.backend_service.shared_predictor_id is not None

    sim = MultiMotorSimulator(motor_ids=["pump_east", "pump_west"], seed=42)
    cal = sim.simulate_baseline_calibration(n_windows=12)

    for mid in sim.motor_ids:
        assert client1.post(
            "/api/v1/motors",
            json={"motor_id": mid, "configuration": {"baseline_min_samples": 10}},
        ).status_code == 201
        cal_res = client1.post(
            f"/api/v1/motors/{mid}/baseline/start",
            json={
                "confirm_healthy": True,
                "min_samples": 10,
                "samples": [
                    {
                        "vibration_samples": r.vibration_xyz.tolist(),
                        "current_samples": r.current_samples.tolist(),
                        "rpm": float(r.raw_rpm),
                        "temp_c": float(r.temp_C),
                        "is_healthy": True,
                        "scenario_label": r.scenario_label,
                    }
                    for r in cal[mid]
                ],
            },
        )
        assert cal_res.status_code == 200
        assert cal_res.json()["calibration_status"] == "READY"

    # Send UNKNOWN_COMPOUND to pump_east and NORMAL to pump_west
    fleet_run = sim.simulate_unknown_abnormality(n_windows=5, target_motors=["pump_east"])
    for r_east, r_west in zip(fleet_run["pump_east"], fleet_run["pump_west"]):
        res_east = client1.post(
            "/api/v1/motors/pump_east/readings",
            json={
                "vibration_samples": r_east.vibration_xyz.tolist(),
                "current_samples": r_east.current_samples.tolist(),
                "rpm": float(r_east.raw_rpm),
                "temp_c": float(r_east.temp_C),
                "timestamp": r_east.timestamp,
                "source": "SIMULATED",
                "simulation_metadata": {"scenario_label": r_east.scenario_label},
            },
        )
        res_west = client1.post(
            "/api/v1/motors/pump_west/readings",
            json={
                "vibration_samples": r_west.vibration_xyz.tolist(),
                "current_samples": r_west.current_samples.tolist(),
                "rpm": float(r_west.raw_rpm),
                "temp_c": float(r_west.temp_C),
                "timestamp": r_west.timestamp,
                "source": "SIMULATED",
                "simulation_metadata": {"scenario_label": r_west.scenario_label},
            },
        )
        assert res_east.status_code == 201
        assert res_west.status_code == 201

    latest_east_before = client1.get("/api/v1/motors/pump_east/latest").json()["latest"]
    assert latest_east_before["anomaly_status"] == "ANOMALY"
    assert latest_east_before["risk_score"] > 0.0

    # Boot 2: fresh app instance pointing to same SQLite DB simulates server restart
    app2 = create_app(settings)
    client2 = TestClient(app2)

    health2 = client2.get("/api/v1/health").json()
    assert health2["model_ready"] is True
    assert health2["isolation_forest_fitted"] is True
    assert health2["ready_baseline_motors"] == 2
    assert health2["total_registered_motors"] == 2

    # Restored baseline stays READY and subsequent scoring works immediately without recalibrating
    assert client2.get("/api/v1/motors/pump_east/baseline").json()["calibration_status"] == "READY"
    next_west = sim.simulate_healthy_operation(n_windows=1)["pump_west"][0]
    post_restart = client2.post(
        "/api/v1/motors/pump_west/readings",
        json={
            "vibration_samples": next_west.vibration_xyz.tolist(),
            "current_samples": next_west.current_samples.tolist(),
            "rpm": float(next_west.raw_rpm),
            "temp_c": float(next_west.temp_C),
            "timestamp": next_west.timestamp,
            "source": "HARDWARE",
        },
    )
    assert post_restart.status_code == 201
    assert post_restart.json()["baseline_status"] == "READY"
    assert post_restart.json()["anomaly_status"] in ("NORMAL", "ANOMALY")

    # History query time filtering works after restart
    hist = client2.get(
        "/api/v1/motors/pump_west/history",
        params={"source": "HARDWARE", "limit": 10, "offset": 0},
    ).json()
    assert hist["total"] == 1
    assert hist["items"][0]["source"] == "HARDWARE"


def test_simulator_runner_multi_motor_pipeline_and_overview(tmp_path: Path) -> None:
    db_file = tmp_path / "sim_fleet.db"
    summary = run_simulation_to_backend(
        db_path=db_file,
        motor_count=6,
        scenarios=["NORMAL", "OVERCURRENT", "OVERHEAT", "UNBALANCE", "STOPPED", "UNKNOWN_COMPOUND"],
        calibration_windows=10,
        windows=5,
        seed=42,
    )

    assert summary["total_readings_stored"] == 30
    overview = summary["overview"]
    assert overview["total_registered_motors"] == 6
    assert overview["ready_motor_count"] == 6
    assert overview["total_readings"] == 30
    assert overview["high_risk_motor_count"] >= 2

    by_id = {m["motor_id"]: m for m in overview["motors"]}
    # NORMAL motor_1 remains LOW risk; faulted motors escalate to MEDIUM/HIGH above baseline
    assert by_id["motor_1"]["latest_risk_category"] == "LOW"
    assert by_id["motor_2"]["latest_final_status"] == "OVERCURRENT"
    assert by_id["motor_2"]["latest_risk_category"] in ("MEDIUM", "HIGH")
    assert by_id["motor_2"]["latest_risk_score"] > by_id["motor_1"]["latest_risk_score"]
    assert by_id["motor_3"]["latest_final_status"] == "OVERHEAT"
    assert by_id["motor_3"]["latest_risk_category"] in ("MEDIUM", "HIGH")
    assert by_id["motor_4"]["latest_final_status"] == "UNBALANCE"
    assert by_id["motor_4"]["latest_risk_category"] == "HIGH"
    assert by_id["motor_5"]["latest_final_status"] == "STOPPED"
    assert by_id["motor_6"]["latest_anomaly_status"] == "ANOMALY"
