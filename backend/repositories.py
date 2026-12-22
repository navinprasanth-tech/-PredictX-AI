"""Parameterized SQLite repositories for motors, baselines, readings, and predictions."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from backend.database import DatabaseManager, json_dumps_strict


def _decode_json(raw: str) -> Any:
    return json.loads(raw)


class MotorRepository:
    """Data-access layer for ``motors`` and ``motor_baselines`` tables."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def create_motor_with_baseline(
        self,
        *,
        motor_id: str,
        name: str,
        description: str,
        created_at: str,
        is_active: bool,
        configuration: dict[str, Any],
        baseline_statistics: dict[str, Any],
        calibration_status: str,
        sample_count: int,
    ) -> dict[str, Any]:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO motors (motor_id, name, description, created_at, is_active, configuration)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    motor_id,
                    name,
                    description,
                    created_at,
                    1 if is_active else 0,
                    json_dumps_strict(configuration),
                ),
            )
            conn.execute(
                """
                INSERT INTO motor_baselines (motor_id, baseline_statistics, calibration_status, sample_count, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    motor_id,
                    json_dumps_strict(baseline_statistics),
                    calibration_status,
                    int(sample_count),
                    created_at,
                ),
            )
        motor = self.get_motor(motor_id)
        if motor is None:  # pragma: no cover - unreachable after insert
            raise RuntimeError(f"Failed to reload inserted motor {motor_id!r}")
        return motor

    def get_motor(self, motor_id: str) -> dict[str, Any] | None:
        with self._db.read_connection() as conn:
            row = conn.execute(
                """
                SELECT m.motor_id, m.name, m.description, m.created_at, m.is_active, m.configuration,
                       b.calibration_status, b.sample_count, b.updated_at AS baseline_updated_at,
                       b.baseline_statistics
                FROM motors m
                LEFT JOIN motor_baselines b ON b.motor_id = m.motor_id
                WHERE m.motor_id = ?
                """,
                (motor_id,),
            ).fetchone()
        return self._row_to_motor(row) if row is not None else None

    def list_motors(
        self,
        *,
        active_only: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where_sql = ""
        params: list[Any] = []
        if active_only is not None:
            where_sql = "WHERE m.is_active = ?"
            params.append(1 if active_only else 0)

        with self._db.read_connection() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM motors m {where_sql}",
                tuple(params),
            ).fetchone()
            rows = conn.execute(
                f"""
                SELECT m.motor_id, m.name, m.description, m.created_at, m.is_active, m.configuration,
                       b.calibration_status, b.sample_count, b.updated_at AS baseline_updated_at,
                       b.baseline_statistics
                FROM motors m
                LEFT JOIN motor_baselines b ON b.motor_id = m.motor_id
                {where_sql}
                ORDER BY m.created_at ASC, m.motor_id ASC
                LIMIT ? OFFSET ?
                """,
                tuple(params) + (int(limit), int(offset)),
            ).fetchall()

        total = int(total_row["cnt"]) if total_row is not None else 0
        return [self._row_to_motor(r) for r in rows], total

    def list_all_motors_and_baselines(self) -> list[dict[str, Any]]:
        """Load every motor and its baseline record for startup state restoration."""
        with self._db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT m.motor_id, m.name, m.description, m.created_at, m.is_active, m.configuration,
                       b.calibration_status, b.sample_count, b.updated_at AS baseline_updated_at,
                       b.baseline_statistics
                FROM motors m
                LEFT JOIN motor_baselines b ON b.motor_id = m.motor_id
                ORDER BY m.created_at ASC, m.motor_id ASC
                """
            ).fetchall()
        return [self._row_to_motor(r) for r in rows]

    def update_motor(
        self,
        motor_id: str,
        *,
        name: str | None = None,
        description: str | None = None,
        is_active: bool | None = None,
        configuration: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        assignments: list[str] = []
        params: list[Any] = []
        if name is not None:
            assignments.append("name = ?")
            params.append(name)
        if description is not None:
            assignments.append("description = ?")
            params.append(description)
        if is_active is not None:
            assignments.append("is_active = ?")
            params.append(1 if is_active else 0)
        if configuration is not None:
            assignments.append("configuration = ?")
            params.append(json_dumps_strict(configuration))

        if assignments:
            params.append(motor_id)
            with self._db.transaction() as conn:
                conn.execute(
                    f"UPDATE motors SET {', '.join(assignments)} WHERE motor_id = ?",
                    tuple(params),
                )
        return self.get_motor(motor_id)

    def upsert_baseline(
        self,
        *,
        motor_id: str,
        baseline_statistics: dict[str, Any],
        calibration_status: str,
        sample_count: int,
        updated_at: str,
        conn: sqlite3.Connection | None = None,
    ) -> None:
        sql = """
            INSERT INTO motor_baselines (motor_id, baseline_statistics, calibration_status, sample_count, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(motor_id) DO UPDATE SET
                baseline_statistics = excluded.baseline_statistics,
                calibration_status = excluded.calibration_status,
                sample_count = excluded.sample_count,
                updated_at = excluded.updated_at
        """
        args = (
            motor_id,
            json_dumps_strict(baseline_statistics),
            calibration_status,
            int(sample_count),
            updated_at,
        )
        if conn is not None:
            conn.execute(sql, args)
        else:
            with self._db.transaction() as tx_conn:
                tx_conn.execute(sql, args)

    def get_baseline(self, motor_id: str) -> dict[str, Any] | None:
        with self._db.read_connection() as conn:
            row = conn.execute(
                """
                SELECT motor_id, baseline_statistics, calibration_status, sample_count, updated_at
                FROM motor_baselines
                WHERE motor_id = ?
                """,
                (motor_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "motor_id": row["motor_id"],
            "baseline_statistics": _decode_json(row["baseline_statistics"]),
            "calibration_status": row["calibration_status"],
            "sample_count": int(row["sample_count"]),
            "updated_at": row["updated_at"],
        }

    @staticmethod
    def _row_to_motor(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "motor_id": row["motor_id"],
            "name": row["name"],
            "description": row["description"],
            "created_at": row["created_at"],
            "is_active": bool(row["is_active"]),
            "configuration": _decode_json(row["configuration"]),
            "calibration_status": row["calibration_status"] or "CALIBRATING",
            "sample_count": int(row["sample_count"]) if row["sample_count"] is not None else 0,
            "baseline_updated_at": row["baseline_updated_at"],
            "baseline_statistics": (
                _decode_json(row["baseline_statistics"])
                if row["baseline_statistics"] is not None
                else {}
            ),
        }


class ReadingPredictionRepository:
    """Data-access layer for ``readings`` and ``predictions`` tables."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def save_reading_and_prediction(
        self,
        *,
        reading: dict[str, Any],
        prediction: dict[str, Any],
        baseline_update: dict[str, Any] | None = None,
        quality_event: dict[str, Any] | None = None,
        fault_explanation: dict[str, Any] | None = None,
    ) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO readings (
                    reading_id, motor_id, timestamp, source,
                    extracted_features, diagnostic_features, sensor_reliability
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    reading["reading_id"],
                    reading["motor_id"],
                    reading["timestamp"],
                    reading["source"],
                    json_dumps_strict(reading["extracted_features"]),
                    json_dumps_strict(reading["diagnostic_features"]),
                    json_dumps_strict(reading["sensor_reliability"]),
                ),
            )
            conn.execute(
                """
                INSERT INTO predictions (
                    prediction_id, reading_id, predicted_class, confidence,
                    class_probabilities, anomaly_status, anomaly_score,
                    health_index, maintenance_score, risk_score,
                    risk_category, maintenance_recommendation,
                    final_status, safety_override_triggered, confirmation_count,
                    contributing_reasons, calibration_pending
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prediction["prediction_id"],
                    reading["reading_id"],
                    prediction["predicted_class"],
                    float(prediction["confidence"]),
                    json_dumps_strict(prediction["class_probabilities"]),
                    prediction["anomaly_status"],
                    prediction["anomaly_score"],
                    float(prediction["health_index"]),
                    int(prediction["maintenance_score"]),
                    float(prediction["risk_score"]),
                    prediction["risk_category"],
                    prediction["maintenance_recommendation"],
                    prediction["final_status"],
                    1 if prediction["safety_override_triggered"] else 0,
                    int(prediction["confirmation_count"]),
                    json_dumps_strict(prediction["contributing_reasons"]),
                    1 if prediction["calibration_pending"] else 0,
                ),
            )
            if baseline_update is not None:
                conn.execute(
                    """
                    INSERT INTO motor_baselines (
                        motor_id, baseline_statistics, calibration_status, sample_count, updated_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(motor_id) DO UPDATE SET
                        baseline_statistics = excluded.baseline_statistics,
                        calibration_status = excluded.calibration_status,
                        sample_count = excluded.sample_count,
                        updated_at = excluded.updated_at
                    """,
                    (
                        baseline_update["motor_id"],
                        json_dumps_strict(baseline_update["baseline_statistics"]),
                        baseline_update["calibration_status"],
                        int(baseline_update["sample_count"]),
                        baseline_update["updated_at"],
                    ),
                )
            if quality_event is not None:
                conn.execute(
                    """
                    INSERT INTO sensor_quality_events (
                        quality_event_id, motor_id, reading_id, timestamp, source,
                        overall_status, quality_score, suitable_for_inference,
                        detected_issues, sensor_results, explanation, raw_summary
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        quality_event["quality_event_id"],
                        quality_event["motor_id"],
                        quality_event.get("reading_id"),
                        quality_event["timestamp"],
                        quality_event.get("source", "SIMULATED"),
                        quality_event["overall_status"],
                        float(quality_event["quality_score"]),
                        1 if quality_event["suitable_for_inference"] else 0,
                        json_dumps_strict(quality_event.get("detected_issues", [])),
                        json_dumps_strict(quality_event.get("sensor_results", {})),
                        quality_event["explanation"],
                        json_dumps_strict(quality_event.get("raw_summary", {})),
                    ),
                )
            if fault_explanation is not None:
                conn.execute(
                    """
                    INSERT INTO fault_explanations (
                        explanation_id, reading_id, prediction_id, motor_id, timestamp,
                        predicted_class, confidence, method, base_value,
                        feature_contributions, top_features, sensor_observations,
                        explanation_summary, recommended_next_action
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        fault_explanation["explanation_id"],
                        fault_explanation["reading_id"],
                        fault_explanation["prediction_id"],
                        fault_explanation["motor_id"],
                        fault_explanation["timestamp"],
                        fault_explanation["predicted_class"],
                        float(fault_explanation["confidence"]),
                        fault_explanation["method"],
                        float(fault_explanation["base_value"]),
                        json_dumps_strict(fault_explanation["feature_contributions"]),
                        json_dumps_strict(fault_explanation["top_features"]),
                        json_dumps_strict(fault_explanation["sensor_observations"]),
                        fault_explanation["explanation_summary"],
                        fault_explanation["recommended_next_action"],
                    ),
                )

    def get_latest_for_motor(self, motor_id: str) -> dict[str, Any] | None:
        with self._db.read_connection() as conn:
            row = conn.execute(
                """
                SELECT r.reading_id, r.motor_id, r.timestamp, r.source,
                       r.extracted_features, r.diagnostic_features, r.sensor_reliability,
                       p.prediction_id, p.predicted_class, p.confidence, p.class_probabilities,
                       p.anomaly_status, p.anomaly_score, p.health_index, p.maintenance_score,
                       p.risk_score, p.risk_category, p.maintenance_recommendation,
                       p.final_status, p.safety_override_triggered, p.confirmation_count,
                       p.contributing_reasons, p.calibration_pending,
                       COALESCE(aw.workflow_status, 'NEW') AS workflow_status,
                       COALESCE(aw.assigned_engineer, '') AS assigned_engineer,
                       COALESCE(aw.action_notes, '') AS action_notes,
                       aw.updated_at AS workflow_updated_at,
                       sqe.quality_event_id AS sqe_id,
                       sqe.overall_status AS sqe_status,
                       sqe.quality_score AS sqe_score,
                       sqe.suitable_for_inference AS sqe_suitable,
                       sqe.detected_issues AS sqe_issues,
                       sqe.sensor_results AS sqe_sensor_results,
                       sqe.explanation AS sqe_explanation,
                       fe.explanation_id AS fe_id,
                       fe.method AS fe_method,
                       fe.base_value AS fe_base_value,
                       fe.feature_contributions AS fe_contributions,
                       fe.top_features AS fe_top_features,
                       fe.sensor_observations AS fe_observations,
                       fe.explanation_summary AS fe_summary,
                       fe.recommended_next_action AS fe_next_action
                FROM readings r
                INNER JOIN predictions p ON p.reading_id = r.reading_id
                LEFT JOIN alert_workflows aw ON aw.reading_id = r.reading_id
                LEFT JOIN sensor_quality_events sqe ON sqe.reading_id = r.reading_id
                LEFT JOIN fault_explanations fe ON fe.reading_id = r.reading_id
                WHERE r.motor_id = ?
                ORDER BY r.timestamp DESC, r.rowid DESC
                LIMIT 1
                """,
                (motor_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_recent_for_motor(self, motor_id: str, limit: int = 20) -> list[dict[str, Any]]:
        """Return recent readings/predictions in chronological order (oldest first) for state restore."""
        with self._db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT r.reading_id, r.motor_id, r.timestamp, r.source,
                       r.extracted_features, r.diagnostic_features, r.sensor_reliability,
                       p.prediction_id, p.predicted_class, p.confidence, p.class_probabilities,
                       p.anomaly_status, p.anomaly_score, p.health_index, p.maintenance_score,
                       p.risk_score, p.risk_category, p.maintenance_recommendation,
                       p.final_status, p.safety_override_triggered, p.confirmation_count,
                       p.contributing_reasons, p.calibration_pending,
                       COALESCE(aw.workflow_status, 'NEW') AS workflow_status,
                       COALESCE(aw.assigned_engineer, '') AS assigned_engineer,
                       COALESCE(aw.action_notes, '') AS action_notes,
                       aw.updated_at AS workflow_updated_at
                FROM readings r
                INNER JOIN predictions p ON p.reading_id = r.reading_id
                LEFT JOIN alert_workflows aw ON aw.reading_id = r.reading_id
                WHERE r.motor_id = ?
                ORDER BY r.timestamp DESC, r.rowid DESC
                LIMIT ?
                """,
                (motor_id, int(limit)),
            ).fetchall()
        records = [self._row_to_record(r) for r in rows]
        records.reverse()
        return records

    def get_history_for_motor(
        self,
        motor_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
        start_time: str | None = None,
        end_time: str | None = None,
        source: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        clauses = ["r.motor_id = ?"]
        params: list[Any] = [motor_id]
        if start_time is not None:
            clauses.append("r.timestamp >= ?")
            params.append(start_time)
        if end_time is not None:
            clauses.append("r.timestamp <= ?")
            params.append(end_time)
        if source is not None:
            clauses.append("r.source = ?")
            params.append(source)

        where_sql = " AND ".join(clauses)
        with self._db.read_connection() as conn:
            total_row = conn.execute(
                f"""
                SELECT COUNT(*) AS cnt
                FROM readings r
                INNER JOIN predictions p ON p.reading_id = r.reading_id
                WHERE {where_sql}
                """,
                tuple(params),
            ).fetchone()
            rows = conn.execute(
                f"""
                SELECT r.reading_id, r.motor_id, r.timestamp, r.source,
                       r.extracted_features, r.diagnostic_features, r.sensor_reliability,
                       p.prediction_id, p.predicted_class, p.confidence, p.class_probabilities,
                       p.anomaly_status, p.anomaly_score, p.health_index, p.maintenance_score,
                       p.risk_score, p.risk_category, p.maintenance_recommendation,
                       p.final_status, p.safety_override_triggered, p.confirmation_count,
                       p.contributing_reasons, p.calibration_pending,
                       COALESCE(aw.workflow_status, 'NEW') AS workflow_status,
                       COALESCE(aw.assigned_engineer, '') AS assigned_engineer,
                       COALESCE(aw.action_notes, '') AS action_notes,
                       aw.updated_at AS workflow_updated_at,
                       sqe.quality_event_id AS sqe_id,
                       sqe.overall_status AS sqe_status,
                       sqe.quality_score AS sqe_score,
                       sqe.suitable_for_inference AS sqe_suitable,
                       sqe.detected_issues AS sqe_issues,
                       sqe.sensor_results AS sqe_sensor_results,
                       sqe.explanation AS sqe_explanation,
                       fe.explanation_id AS fe_id,
                       fe.method AS fe_method,
                       fe.base_value AS fe_base_value,
                       fe.feature_contributions AS fe_contributions,
                       fe.top_features AS fe_top_features,
                       fe.sensor_observations AS fe_observations,
                       fe.explanation_summary AS fe_summary,
                       fe.recommended_next_action AS fe_next_action
                FROM readings r
                INNER JOIN predictions p ON p.reading_id = r.reading_id
                LEFT JOIN alert_workflows aw ON aw.reading_id = r.reading_id
                LEFT JOIN sensor_quality_events sqe ON sqe.reading_id = r.reading_id
                LEFT JOIN fault_explanations fe ON fe.reading_id = r.reading_id
                WHERE {where_sql}
                ORDER BY r.timestamp DESC, r.rowid DESC
                LIMIT ? OFFSET ?
                """,
                tuple(params) + (int(limit), int(offset)),
            ).fetchall()

        total = int(total_row["cnt"]) if total_row is not None else 0
        return [self._row_to_record(r) for r in rows], total

    def get_fleet_overview_rows(self) -> tuple[list[dict[str, Any]], int]:
        """Return per-motor summary joined with latest reading/prediction and total readings."""
        with self._db.read_connection() as conn:
            total_row = conn.execute("SELECT COUNT(*) AS cnt FROM readings").fetchone()
            rows = conn.execute(
                """
                SELECT m.motor_id, m.name, m.is_active, m.configuration,
                       b.calibration_status, b.sample_count, b.baseline_statistics,
                       r.reading_id, r.timestamp AS latest_timestamp, r.source AS latest_source,
                       r.diagnostic_features AS latest_diagnostic_features,
                       p.predicted_class AS latest_predicted_class,
                       p.final_status AS latest_final_status,
                       p.confidence AS latest_confidence,
                       p.anomaly_status AS latest_anomaly_status,
                       p.anomaly_score AS latest_anomaly_score,
                       p.health_index AS latest_health_index,
                       p.maintenance_score AS latest_maintenance_score,
                       p.risk_score AS latest_risk_score,
                       p.risk_category AS latest_risk_category,
                       p.maintenance_recommendation AS latest_recommendation
                FROM motors m
                LEFT JOIN motor_baselines b ON b.motor_id = m.motor_id
                LEFT JOIN readings r ON r.reading_id = (
                    SELECT r2.reading_id
                    FROM readings r2
                    WHERE r2.motor_id = m.motor_id
                    ORDER BY r2.timestamp DESC, r2.rowid DESC
                    LIMIT 1
                )
                LEFT JOIN predictions p ON p.reading_id = r.reading_id
                ORDER BY m.created_at ASC, m.motor_id ASC
                """
            ).fetchall()

        total_readings = int(total_row["cnt"]) if total_row is not None else 0
        items: list[dict[str, Any]] = []
        for row in rows:
            diag = (
                _decode_json(row["latest_diagnostic_features"])
                if row["latest_diagnostic_features"] is not None
                else {}
            )
            sim_meta = diag.get("simulation_metadata") if isinstance(diag, dict) else None
            origin = str(sim_meta.get("origin")) if isinstance(sim_meta, dict) and sim_meta.get("origin") else None
            is_hist = bool(
                isinstance(sim_meta, dict)
                and (
                    bool(sim_meta.get("historical_replay", False))
                    or str(sim_meta.get("origin", "")).upper() == "HISTORICAL_REPLAY"
                )
            )
            items.append(
                {
                    "motor_id": row["motor_id"],
                    "name": row["name"],
                    "is_active": bool(row["is_active"]),
                    "configuration": _decode_json(row["configuration"]),
                    "calibration_status": row["calibration_status"] or "CALIBRATING",
                    "sample_count": int(row["sample_count"]) if row["sample_count"] is not None else 0,
                    "baseline_statistics": (
                        _decode_json(row["baseline_statistics"])
                        if row["baseline_statistics"] is not None
                        else {}
                    ),
                    "latest_reading_id": row["reading_id"],
                    "latest_timestamp": row["latest_timestamp"],
                    "latest_source": row["latest_source"],
                    "latest_predicted_class": row["latest_predicted_class"],
                    "latest_final_status": row["latest_final_status"],
                    "latest_confidence": (
                        float(row["latest_confidence"]) if row["latest_confidence"] is not None else None
                    ),
                    "latest_anomaly_status": row["latest_anomaly_status"],
                    "latest_anomaly_score": (
                        float(row["latest_anomaly_score"])
                        if row["latest_anomaly_score"] is not None
                        else None
                    ),
                    "latest_health_index": (
                        float(row["latest_health_index"]) if row["latest_health_index"] is not None else None
                    ),
                    "latest_maintenance_score": (
                        int(row["latest_maintenance_score"])
                        if row["latest_maintenance_score"] is not None
                        else None
                    ),
                    "latest_risk_score": (
                        float(row["latest_risk_score"]) if row["latest_risk_score"] is not None else None
                    ),
                    "latest_risk_category": row["latest_risk_category"],
                    "latest_recommendation": row["latest_recommendation"],
                    "latest_is_historical_replay": is_hist,
                    "latest_simulation_origin": origin,
                }
            )
        return items, total_readings

    def get_reading_motor_id(self, reading_id: str) -> str | None:
        with self._db.read_connection() as conn:
            row = conn.execute(
                "SELECT motor_id FROM readings WHERE reading_id = ?",
                (reading_id,),
            ).fetchone()
        return str(row["motor_id"]) if row is not None else None

    def update_alert_workflow(
        self,
        *,
        event_id: str,
        reading_id: str,
        motor_id: str,
        workflow_status: str,
        assigned_engineer: str,
        action_notes: str,
        updated_at: str,
    ) -> dict[str, Any]:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO alert_workflows (
                    reading_id, motor_id, workflow_status, assigned_engineer, action_notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(reading_id) DO UPDATE SET
                    workflow_status = excluded.workflow_status,
                    assigned_engineer = excluded.assigned_engineer,
                    action_notes = excluded.action_notes,
                    updated_at = excluded.updated_at
                """,
                (reading_id, motor_id, workflow_status, assigned_engineer, action_notes, updated_at),
            )
            conn.execute(
                """
                INSERT INTO maintenance_events (
                    event_id, motor_id, reading_id, event_type, status, engineer, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    motor_id,
                    reading_id,
                    "ALERT_TRIAGE",
                    workflow_status,
                    assigned_engineer,
                    action_notes,
                    updated_at,
                ),
            )
        return {
            "reading_id": reading_id,
            "motor_id": motor_id,
            "workflow_status": workflow_status,
            "assigned_engineer": assigned_engineer,
            "action_notes": action_notes,
            "updated_at": updated_at,
        }

    def append_maintenance_event(
        self,
        *,
        event_id: str,
        motor_id: str,
        reading_id: str | None,
        event_type: str,
        status: str,
        engineer: str,
        notes: str,
        created_at: str,
    ) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO maintenance_events (
                    event_id, motor_id, reading_id, event_type, status, engineer, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (event_id, motor_id, reading_id, event_type, status, engineer, notes, created_at),
            )

    def list_maintenance_events(
        self,
        motor_id: str,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        with self._db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT event_id, motor_id, reading_id, event_type, status, engineer, notes, created_at
                FROM maintenance_events
                WHERE motor_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (motor_id, int(limit)),
            ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "motor_id": r["motor_id"],
                "reading_id": r["reading_id"],
                "event_type": r["event_type"],
                "status": r["status"],
                "engineer": r["engineer"],
                "notes": r["notes"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def record_quality_event(self, event: dict[str, Any]) -> None:
        """Persist a sensor quality validation event (including rejected/invalid payloads)."""
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO sensor_quality_events (
                    quality_event_id, motor_id, reading_id, timestamp, source,
                    overall_status, quality_score, suitable_for_inference,
                    detected_issues, sensor_results, explanation, raw_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event["quality_event_id"],
                    event["motor_id"],
                    event.get("reading_id"),
                    event["timestamp"],
                    event.get("source", "UNKNOWN"),
                    event["overall_status"],
                    float(event["quality_score"]),
                    1 if event["suitable_for_inference"] else 0,
                    json_dumps_strict(event.get("detected_issues", [])),
                    json_dumps_strict(event.get("sensor_results", {})),
                    event["explanation"],
                    json_dumps_strict(event.get("raw_summary", {})),
                ),
            )

    def list_quality_events(
        self,
        motor_id: str,
        *,
        limit: int = 50,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """List recent sensor quality events and summary status counts for one motor."""
        with self._db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT quality_event_id, motor_id, reading_id, timestamp, source,
                       overall_status, quality_score, suitable_for_inference,
                       detected_issues, sensor_results, explanation, raw_summary
                FROM sensor_quality_events
                WHERE motor_id = ?
                ORDER BY timestamp DESC, rowid DESC
                LIMIT ?
                """,
                (motor_id, int(limit)),
            ).fetchall()
            count_rows = conn.execute(
                """
                SELECT overall_status, COUNT(*) AS cnt
                FROM sensor_quality_events
                WHERE motor_id = ?
                GROUP BY overall_status
                """,
                (motor_id,),
            ).fetchall()

        counts = {"VALID": 0, "WARNING": 0, "INVALID": 0, "STALE": 0}
        for cr in count_rows:
            counts[str(cr["overall_status"])] = int(cr["cnt"])

        events = [
            {
                "quality_event_id": r["quality_event_id"],
                "motor_id": r["motor_id"],
                "reading_id": r["reading_id"],
                "timestamp": r["timestamp"],
                "source": r["source"],
                "overall_status": r["overall_status"],
                "quality_score": float(r["quality_score"]),
                "suitable_for_inference": bool(r["suitable_for_inference"]),
                "detected_issues": _decode_json(r["detected_issues"]),
                "sensor_results": _decode_json(r["sensor_results"]),
                "explanation": r["explanation"],
                "raw_summary": _decode_json(r["raw_summary"]),
            }
            for r in rows
        ]
        return events, counts

    def get_latest_explanation_for_motor(self, motor_id: str) -> dict[str, Any] | None:
        """Fetch latest stored fault explanation for ``motor_id``, if any."""
        with self._db.read_connection() as conn:
            row = conn.execute(
                """
                SELECT explanation_id, reading_id, prediction_id, motor_id, timestamp,
                       predicted_class, confidence, method, base_value,
                       feature_contributions, top_features, sensor_observations,
                       explanation_summary, recommended_next_action
                FROM fault_explanations
                WHERE motor_id = ?
                ORDER BY timestamp DESC, rowid DESC
                LIMIT 1
                """,
                (motor_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "explanation_id": row["explanation_id"],
            "reading_id": row["reading_id"],
            "prediction_id": row["prediction_id"],
            "motor_id": row["motor_id"],
            "timestamp": row["timestamp"],
            "predicted_class": row["predicted_class"],
            "confidence": float(row["confidence"]),
            "method": row["method"],
            "base_value": float(row["base_value"]),
            "feature_contributions": _decode_json(row["feature_contributions"]),
            "top_features": _decode_json(row["top_features"]),
            "sensor_observations": _decode_json(row["sensor_observations"]),
            "explanation_summary": row["explanation_summary"],
            "recommended_next_action": row["recommended_next_action"],
        }

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        sensor_quality = None
        if "sqe_id" in keys and row["sqe_id"] is not None:
            sensor_quality = {
                "quality_event_id": row["sqe_id"],
                "motor_id": row["motor_id"],
                "reading_id": row["reading_id"],
                "timestamp": row["timestamp"],
                "source": row["source"],
                "overall_status": row["sqe_status"],
                "quality_score": float(row["sqe_score"]),
                "suitable_for_inference": bool(row["sqe_suitable"]),
                "detected_issues": _decode_json(row["sqe_issues"]),
                "sensor_results": _decode_json(row["sqe_sensor_results"]),
                "explanation": row["sqe_explanation"],
            }
        fault_explanation = None
        if "fe_id" in keys and row["fe_id"] is not None:
            fault_explanation = {
                "explanation_id": row["fe_id"],
                "reading_id": row["reading_id"],
                "prediction_id": row["prediction_id"],
                "motor_id": row["motor_id"],
                "timestamp": row["timestamp"],
                "predicted_class": row["predicted_class"],
                "confidence": float(row["confidence"]),
                "method": row["fe_method"],
                "base_value": float(row["fe_base_value"]),
                "feature_contributions": _decode_json(row["fe_contributions"]),
                "top_features": _decode_json(row["fe_top_features"]),
                "sensor_observations": _decode_json(row["fe_observations"]),
                "explanation_summary": row["fe_summary"],
                "recommended_next_action": row["fe_next_action"],
            }
        return {
            "reading_id": row["reading_id"],
            "motor_id": row["motor_id"],
            "timestamp": row["timestamp"],
            "source": row["source"],
            "extracted_features": _decode_json(row["extracted_features"]),
            "diagnostic_features": _decode_json(row["diagnostic_features"]),
            "sensor_reliability": _decode_json(row["sensor_reliability"]),
            "prediction_id": row["prediction_id"],
            "predicted_class": row["predicted_class"],
            "confidence": float(row["confidence"]),
            "class_probabilities": _decode_json(row["class_probabilities"]),
            "anomaly_status": row["anomaly_status"],
            "anomaly_score": (
                float(row["anomaly_score"]) if row["anomaly_score"] is not None else None
            ),
            "health_index": float(row["health_index"]),
            "maintenance_score": int(row["maintenance_score"]),
            "risk_score": float(row["risk_score"]),
            "risk_category": row["risk_category"],
            "maintenance_recommendation": row["maintenance_recommendation"],
            "final_status": row["final_status"],
            "safety_override_triggered": bool(row["safety_override_triggered"]),
            "confirmation_count": int(row["confirmation_count"]),
            "contributing_reasons": _decode_json(row["contributing_reasons"]),
            "calibration_pending": bool(row["calibration_pending"]),
            "workflow_status": row["workflow_status"] if "workflow_status" in keys else "NEW",
            "assigned_engineer": row["assigned_engineer"] if "assigned_engineer" in keys else "",
            "action_notes": row["action_notes"] if "action_notes" in keys else "",
            "workflow_updated_at": row["workflow_updated_at"] if "workflow_updated_at" in keys else None,
            "sensor_quality": sensor_quality,
            "fault_explanation": fault_explanation,
        }
