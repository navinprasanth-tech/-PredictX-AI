"""Unit tests for Step 5 SQLite database schema, foreign keys, transactions, and queries."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from backend.database import DatabaseManager, DatabaseOperationError, utc_now_iso
from backend.repositories import MotorRepository, ReadingPredictionRepository


def _sample_features(rpm: float = 1330.0, temp_c: float = 38.0) -> dict[str, float]:
    return {
        "vib_rms": 9.03,
        "vib_mean": 9.02,
        "vib_std": 0.18,
        "current_rms": 0.21,
        "current_mean": 0.17,
        "current_std": 0.13,
        "rpm": rpm,
        "temp_C": temp_c,
    }


def test_schema_tables_indexes_and_foreign_keys(tmp_path: Path) -> None:
    db_path = tmp_path / "predictx_schema.db"
    db = DatabaseManager(db_path)
    db.initialize_schema()
    assert db.ping() is True

    with db.read_connection() as conn:
        tables = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"motors", "readings", "predictions", "motor_baselines"}.issubset(tables)

        indexes = {
            row["name"]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        }
        assert {
            "idx_motors_is_active",
            "idx_readings_motor_timestamp",
            "idx_predictions_reading_id",
            "idx_baselines_status",
        }.issubset(indexes)

        fk_enabled = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk_enabled == 1

    # Foreign-key check: inserting a reading for an unregistered motor must fail
    reading_repo = ReadingPredictionRepository(db)
    with pytest.raises(DatabaseOperationError):
        reading_repo.save_reading_and_prediction(
            reading={
                "reading_id": "rdg_orphan",
                "motor_id": "missing_motor",
                "timestamp": utc_now_iso(),
                "source": "HARDWARE",
                "extracted_features": _sample_features(),
                "diagnostic_features": {},
                "sensor_reliability": {"sensor_valid": True},
            },
            prediction={
                "prediction_id": "prd_orphan",
                "predicted_class": "NORMAL",
                "confidence": 0.99,
                "class_probabilities": {"NORMAL": 0.99},
                "anomaly_status": "CALIBRATING",
                "anomaly_score": None,
                "health_index": 99.0,
                "maintenance_score": 98,
                "risk_score": 0.0,
                "risk_category": "LOW",
                "maintenance_recommendation": "Continue routine monitoring.",
                "final_status": "NORMAL",
                "safety_override_triggered": False,
                "confirmation_count": 0,
                "contributing_reasons": [],
                "calibration_pending": True,
            },
        )


def test_motor_deactivation_preserves_history_and_strict_json(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "predictx_history.db")
    db.initialize_schema()
    motor_repo = MotorRepository(db)
    reading_repo = ReadingPredictionRepository(db)

    now = utc_now_iso()
    motor_repo.create_motor_with_baseline(
        motor_id="custom-pump-A",
        name="Coolant Pump A",
        description="Primary cooling loop",
        created_at=now,
        is_active=True,
        configuration={"vib_std_threshold": 0.35, "baseline_min_samples": 20},
        baseline_statistics={"min_samples": 20, "healthy_samples": [], "stats": None},
        calibration_status="CALIBRATING",
        sample_count=0,
    )

    timestamps = [
        "2026-01-01T00:00:00+00:00",
        "2026-01-01T00:00:02+00:00",
        "2026-01-01T00:00:04+00:00",
    ]
    for idx, ts in enumerate(timestamps):
        risk_cat = "HIGH" if idx == 2 else "LOW"
        reading_repo.save_reading_and_prediction(
            reading={
                "reading_id": f"rdg_{idx}",
                "motor_id": "custom-pump-A",
                "timestamp": ts,
                "source": "SIMULATED" if idx < 2 else "HARDWARE",
                "extracted_features": _sample_features(),
                "diagnostic_features": {"fft_dominant_freq_hz": 22.0},
                "sensor_reliability": {"sensor_valid": True, "vib_samples": 150, "current_samples": 500},
            },
            prediction={
                "prediction_id": f"prd_{idx}",
                "predicted_class": "OVERHEAT" if idx == 2 else "NORMAL",
                "confidence": 0.95,
                "class_probabilities": {"NORMAL": 0.05 if idx == 2 else 0.95},
                "anomaly_status": "CALIBRATING",
                "anomaly_score": None,
                "health_index": 40.0 if idx == 2 else 99.0,
                "maintenance_score": 25 if idx == 2 else 98,
                "risk_score": 72.0 if idx == 2 else 1.0,
                "risk_category": risk_cat,
                "maintenance_recommendation": "Inspect motor" if idx == 2 else "Continue routine monitoring.",
                "final_status": "OVERHEAT" if idx == 2 else "NORMAL",
                "safety_override_triggered": idx == 2,
                "confirmation_count": 0,
                "contributing_reasons": ["Safety threshold override"] if idx == 2 else [],
                "calibration_pending": True,
            },
        )

    # Verify raw 150/500 sensor windows are NOT stored in readings table
    with db.read_connection() as conn:
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(readings)").fetchall()}
        assert "vibration_samples" not in cols
        assert "current_samples" not in cols
        raw_row = conn.execute("SELECT extracted_features FROM readings WHERE reading_id='rdg_0'").fetchone()
        assert set(json.loads(raw_row["extracted_features"]).keys()) == set(_sample_features().keys())

    # Deactivate motor and verify reading/prediction history remains intact
    updated = motor_repo.update_motor("custom-pump-A", is_active=False)
    assert updated is not None and updated["is_active"] is False

    latest = reading_repo.get_latest_for_motor("custom-pump-A")
    assert latest is not None and latest["reading_id"] == "rdg_2"
    assert latest["risk_category"] == "HIGH"

    items, total = reading_repo.get_history_for_motor(
        "custom-pump-A",
        limit=1,
        offset=1,
        start_time="2026-01-01T00:00:00+00:00",
        end_time="2026-01-01T00:00:04+00:00",
    )
    assert total == 3
    assert len(items) == 1
    assert items[0]["reading_id"] == "rdg_1"

    overview_rows, total_readings = reading_repo.get_fleet_overview_rows()
    assert total_readings == 3
    assert len(overview_rows) == 1
    assert overview_rows[0]["latest_risk_category"] == "HIGH"
