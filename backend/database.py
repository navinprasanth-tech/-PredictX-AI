"""SQLite database schema, connection management, and transaction helpers."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class DatabaseOperationError(RuntimeError):
    """Raised when a SQLite query, transaction, or schema check fails."""


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def normalize_utc_timestamp(value: datetime | str | None) -> str:
    """Normalize an optional datetime or ISO string into a UTC ISO-8601 string."""
    if value is None:
        return utc_now_iso()
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("Timestamp string must not be empty")
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    raise ValueError(f"Unsupported timestamp type: {type(value).__name__}")


def json_dumps_strict(data: Any) -> str:
    """Serialize structured fields as strict JSON (rejecting NaN/Infinity)."""
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS motors (
        motor_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
        configuration TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS readings (
        reading_id TEXT PRIMARY KEY,
        motor_id TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        source TEXT NOT NULL CHECK (source IN ('SIMULATED', 'HARDWARE')),
        extracted_features TEXT NOT NULL,
        diagnostic_features TEXT NOT NULL,
        sensor_reliability TEXT NOT NULL,
        FOREIGN KEY (motor_id) REFERENCES motors(motor_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS predictions (
        prediction_id TEXT PRIMARY KEY,
        reading_id TEXT NOT NULL UNIQUE,
        predicted_class TEXT NOT NULL,
        confidence REAL NOT NULL,
        class_probabilities TEXT NOT NULL,
        anomaly_status TEXT NOT NULL,
        anomaly_score REAL,
        health_index REAL NOT NULL,
        maintenance_score INTEGER NOT NULL,
        risk_score REAL NOT NULL,
        risk_category TEXT NOT NULL,
        maintenance_recommendation TEXT NOT NULL,
        final_status TEXT NOT NULL,
        safety_override_triggered INTEGER NOT NULL DEFAULT 0 CHECK (safety_override_triggered IN (0, 1)),
        confirmation_count INTEGER NOT NULL DEFAULT 0,
        contributing_reasons TEXT NOT NULL DEFAULT '[]',
        calibration_pending INTEGER NOT NULL DEFAULT 1 CHECK (calibration_pending IN (0, 1)),
        FOREIGN KEY (reading_id) REFERENCES readings(reading_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS motor_baselines (
        motor_id TEXT PRIMARY KEY,
        baseline_statistics TEXT NOT NULL,
        calibration_status TEXT NOT NULL CHECK (calibration_status IN ('CALIBRATING', 'READY')),
        sample_count INTEGER NOT NULL DEFAULT 0 CHECK (sample_count >= 0),
        updated_at TEXT NOT NULL,
        FOREIGN KEY (motor_id) REFERENCES motors(motor_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS alert_workflows (
        reading_id TEXT PRIMARY KEY,
        motor_id TEXT NOT NULL,
        workflow_status TEXT NOT NULL DEFAULT 'NEW' CHECK (
            workflow_status IN ('NEW', 'ACKNOWLEDGED', 'UNDER_INSPECTION', 'RESOLVED')
        ),
        assigned_engineer TEXT NOT NULL DEFAULT '',
        action_notes TEXT NOT NULL DEFAULT '',
        updated_at TEXT NOT NULL,
        FOREIGN KEY (reading_id) REFERENCES readings(reading_id) ON DELETE RESTRICT,
        FOREIGN KEY (motor_id) REFERENCES motors(motor_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS maintenance_events (
        event_id TEXT PRIMARY KEY,
        motor_id TEXT NOT NULL,
        reading_id TEXT,
        event_type TEXT NOT NULL,
        status TEXT NOT NULL,
        engineer TEXT NOT NULL DEFAULT '',
        notes TEXT NOT NULL DEFAULT '',
        created_at TEXT NOT NULL,
        FOREIGN KEY (motor_id) REFERENCES motors(motor_id) ON DELETE RESTRICT,
        FOREIGN KEY (reading_id) REFERENCES readings(reading_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sensor_quality_events (
        quality_event_id TEXT PRIMARY KEY,
        motor_id TEXT NOT NULL,
        reading_id TEXT,
        timestamp TEXT NOT NULL,
        source TEXT NOT NULL DEFAULT 'UNKNOWN',
        overall_status TEXT NOT NULL CHECK (overall_status IN ('VALID', 'WARNING', 'INVALID', 'STALE')),
        quality_score REAL NOT NULL,
        suitable_for_inference INTEGER NOT NULL CHECK (suitable_for_inference IN (0, 1)),
        detected_issues TEXT NOT NULL DEFAULT '[]',
        sensor_results TEXT NOT NULL DEFAULT '{}',
        explanation TEXT NOT NULL,
        raw_summary TEXT NOT NULL DEFAULT '{}',
        FOREIGN KEY (motor_id) REFERENCES motors(motor_id) ON DELETE RESTRICT,
        FOREIGN KEY (reading_id) REFERENCES readings(reading_id) ON DELETE RESTRICT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS fault_explanations (
        explanation_id TEXT PRIMARY KEY,
        reading_id TEXT NOT NULL UNIQUE,
        prediction_id TEXT NOT NULL UNIQUE,
        motor_id TEXT NOT NULL,
        timestamp TEXT NOT NULL,
        predicted_class TEXT NOT NULL,
        confidence REAL NOT NULL,
        method TEXT NOT NULL,
        base_value REAL NOT NULL,
        feature_contributions TEXT NOT NULL,
        top_features TEXT NOT NULL,
        sensor_observations TEXT NOT NULL,
        explanation_summary TEXT NOT NULL,
        recommended_next_action TEXT NOT NULL,
        FOREIGN KEY (reading_id) REFERENCES readings(reading_id) ON DELETE RESTRICT,
        FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE RESTRICT,
        FOREIGN KEY (motor_id) REFERENCES motors(motor_id) ON DELETE RESTRICT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_motors_is_active ON motors(is_active)",
    "CREATE INDEX IF NOT EXISTS idx_readings_motor_timestamp ON readings(motor_id, timestamp DESC)",
    "CREATE INDEX IF NOT EXISTS idx_readings_timestamp ON readings(timestamp DESC)",
    "CREATE INDEX IF NOT EXISTS idx_readings_source ON readings(source)",
    "CREATE INDEX IF NOT EXISTS idx_predictions_reading_id ON predictions(reading_id)",
    "CREATE INDEX IF NOT EXISTS idx_predictions_risk_category ON predictions(risk_category)",
    "CREATE INDEX IF NOT EXISTS idx_baselines_status ON motor_baselines(calibration_status)",
    "CREATE INDEX IF NOT EXISTS idx_alert_workflows_motor ON alert_workflows(motor_id, workflow_status)",
    "CREATE INDEX IF NOT EXISTS idx_maint_events_motor_time ON maintenance_events(motor_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_quality_events_motor_time ON sensor_quality_events(motor_id, timestamp DESC)",
    "CREATE INDEX IF NOT EXISTS idx_quality_events_status ON sensor_quality_events(overall_status)",
    "CREATE INDEX IF NOT EXISTS idx_fault_exp_motor_time ON fault_explanations(motor_id, timestamp DESC)",
)


class DatabaseManager:
    """Thread-safe SQLite database manager with foreign keys and transaction control."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)

    @property
    def db_path(self) -> Path:
        return self._db_path

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with foreign keys and row factory enabled."""
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self._db_path),
                timeout=30.0,
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 5000")
            try:
                conn.execute("PRAGMA journal_mode = WAL")
            except sqlite3.OperationalError:
                pass
            return conn
        except sqlite3.Error as exc:
            raise DatabaseOperationError(f"Failed to connect to SQLite database {self._db_path}: {exc}") from exc

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Execute queries inside an explicit IMMEDIATE/DEFERRED SQLite transaction."""
        conn = self.connect()
        try:
            conn.execute("BEGIN")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise DatabaseOperationError(f"SQLite transaction failed: {exc}") from exc
        except Exception:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Provide a closed-on-exit read-only connection context."""
        conn = self.connect()
        try:
            yield conn
        except sqlite3.Error as exc:
            raise DatabaseOperationError(f"SQLite read failed: {exc}") from exc
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create tables and indexes idempotently."""
        with self.transaction() as conn:
            for stmt in _SCHEMA_STATEMENTS:
                conn.execute(stmt)

    def ping(self) -> bool:
        """Verify database reachability and schema presence."""
        try:
            with self.read_connection() as conn:
                conn.execute("SELECT 1").fetchone()
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM sqlite_master WHERE type='table' "
                    "AND name IN ('motors', 'readings', 'predictions', 'motor_baselines')"
                ).fetchone()
                return row is not None and int(row["cnt"]) == 4
        except Exception:
            return False
