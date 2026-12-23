"""Live single-tick motor simulation helpers and plain-language diagnostic formatters."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.api_client import PredictXAPIClient
from dashboard.config import THEME_COLORS
from simulator.generate_data import SimulatedWindowRecord, generate_motor_series
from simulator.scenarios import DEFAULT_PROFILES, MotorOperatingProfile

LIVE_SCENARIO_OPTIONS: tuple[str, ...] = (
    "Normal Operation",
    "Gradual Unbalance",
    "Overcurrent",
    "Overheating",
    "Automatic Demo",
)

LIVE_SCENARIO_DESCRIPTIONS: dict[str, str] = {
    "Normal Operation": "Stable steady-state speed, current, temperature, and vibration.",
    "Gradual Unbalance": "Starts healthy, then rotational vibration drifts upward until detected.",
    "Overcurrent": "Starts healthy, then electrical current rises above the safety limit.",
    "Overheating": "Starts healthy, then motor surface temperature climbs past 60 °C.",
    "Automatic Demo": "Guided sequence: Normal -> Unbalance -> Overcurrent -> Recovery.",
}

MAX_FRONTEND_TREND_POINTS = 40

_AUTOMATIC_DEMO_CYCLE: tuple[str, ...] = (
    ("NORMAL",) * 4
    + ("UNBALANCE",) * 7
    + ("OVERCURRENT",) * 6
    + ("NORMAL",) * 5
)


def select_profile_for_motor(motor_id: str) -> MotorOperatingProfile:
    """Deterministically pick a realistic bench motor profile for a given motor_id."""
    if not DEFAULT_PROFILES:
        return MotorOperatingProfile(profile_name="default_1330")
    idx = sum(ord(ch) for ch in motor_id) % len(DEFAULT_PROFILES)
    return DEFAULT_PROFILES[idx]


def build_scenario_sequence_for_step(scenario_mode: str, step_index: int) -> tuple[list[str], int]:
    """Return bounded scenario history ending at ``step_index`` and a chunk seed offset."""
    if step_index < 0:
        raise ValueError(f"step_index must be >= 0, got {step_index}")

    if scenario_mode == "Normal Operation":
        pos = step_index % 30
        return ["NORMAL"] * (pos + 1), (step_index // 30) * 97

    fault_map = {
        "Gradual Unbalance": "UNBALANCE",
        "Overcurrent": "OVERCURRENT",
        "Overheating": "OVERHEAT",
    }
    if scenario_mode in fault_map:
        fault_name = fault_map[scenario_mode]
        if step_index < 30:
            full_seq = ["NORMAL", "NORMAL"] + [fault_name] * 28
            return full_seq[: step_index + 1], 0
        pos = step_index % 10
        return ["NORMAL", "NORMAL"] + [fault_name] * (20 + pos), (step_index // 10) * 97

    if scenario_mode == "Automatic Demo":
        cycle_len = len(_AUTOMATIC_DEMO_CYCLE)
        pos = step_index % cycle_len
        return list(_AUTOMATIC_DEMO_CYCLE[: pos + 1]), (step_index // cycle_len) * 97

    raise ValueError(f"Unsupported live scenario {scenario_mode!r}; expected one of {LIVE_SCENARIO_OPTIONS}")


def generate_live_window_for_step(
    *,
    motor_id: str,
    scenario_mode: str,
    step_index: int,
    seed: int = 42,
    profile: MotorOperatingProfile | None = None,
    now_utc: datetime | None = None,
) -> SimulatedWindowRecord:
    """Generate one synthetic 100 Hz vibration + 500-sample current window via ``generate_motor_series``."""
    seq, chunk_offset = build_scenario_sequence_for_step(scenario_mode, int(step_index))
    resolved_profile = profile if profile is not None else select_profile_for_motor(motor_id)
    ts_dt = now_utc if now_utc is not None else datetime.now(timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=timezone.utc)

    series = generate_motor_series(
        motor_id=motor_id,
        scenarios=seq,
        profile=resolved_profile,
        seed=int(seed) + chunk_offset,
        start_time=ts_dt,
        apply_rpm_ema=True,
        historical_replay=False,
    )
    record = series[-1]
    return replace(record, timestamp=ts_dt.isoformat(), is_historical_replay=False)


def build_live_reading_payload(
    record: SimulatedWindowRecord,
    *,
    scenario_mode: str,
    step_index: int,
    confirm_healthy_baseline: bool = False,
) -> dict[str, Any]:
    """Convert one ``SimulatedWindowRecord`` into a FastAPI ``POST /readings`` request body."""
    return {
        "vibration_samples": record.vibration_xyz.tolist(),
        "current_samples": record.current_samples.tolist(),
        "rpm": float(record.raw_rpm),
        "temp_c": float(record.temp_C),
        "timestamp": record.timestamp,
        "source": "SIMULATED",
        "apply_rpm_ema": True,
        "confirm_healthy_baseline": bool(confirm_healthy_baseline),
        "simulation_metadata": {
            "origin": "LIVE_SIMULATION",
            "historical_replay": False,
            "scenario_label": record.scenario_label,
            "scenario_mode": scenario_mode,
            "simulation_step": int(step_index) + 1,
        },
    }


def execute_live_simulation_tick(
    client: PredictXAPIClient,
    *,
    motor_id: str,
    scenario_mode: str,
    step_index: int,
    seed: int = 42,
    profile: MotorOperatingProfile | None = None,
    confirm_healthy_baseline: bool = False,
) -> tuple[SimulatedWindowRecord, dict[str, Any]]:
    """Generate exactly one sensor window and submit it to FastAPI ``POST /motors/{id}/readings``."""
    record = generate_live_window_for_step(
        motor_id=motor_id,
        scenario_mode=scenario_mode,
        step_index=step_index,
        seed=seed,
        profile=profile,
    )
    payload = build_live_reading_payload(
        record,
        scenario_mode=scenario_mode,
        step_index=step_index,
        confirm_healthy_baseline=confirm_healthy_baseline,
    )
    response = client.submit_sensor_reading(motor_id, payload)
    return record, response


def normalize_analysis_payload(
    record: Mapping[str, Any] | None,
    *,
    baseline_resp: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Unify ``ReadingAnalysisResponse`` (POST) and ``HistoricalRecordResponse`` (GET latest/history)."""
    if not record:
        return None
    rf_pred = str(record.get("predicted_fault") or record.get("predicted_class") or "UNKNOWN")
    confidence = float(
        record.get("model_confidence")
        if record.get("model_confidence") is not None
        else record.get("confidence", 0.0)
    )
    rec_action = str(
        record.get("recommended_action")
        or record.get("maintenance_recommendation")
        or "Continue standard monitoring."
    )
    baseline_status = str(
        record.get("baseline_status")
        or (baseline_resp or {}).get("calibration_status")
        or "CALIBRATING"
    )
    verification_status = str(
        record.get("verification_status")
        or (baseline_resp or {}).get("verification_status")
        or ("NOT_CALIBRATED" if baseline_status == "CALIBRATING" else "PENDING_HEALTH_VERIFICATION")
    )
    baseline_state = str(
        record.get("baseline_state")
        or (baseline_resp or {}).get("baseline_state")
        or ("BASELINE_READY" if baseline_status == "READY" else "NOT_CALIBRATED")
    )
    sim_meta = ((record.get("diagnostic_features") or {}).get("simulation_metadata") or {})
    sensor_rel = dict(record.get("sensor_reliability") or {})
    return {
        "reading_id": record.get("reading_id"),
        "motor_id": record.get("motor_id"),
        "timestamp": record.get("timestamp"),
        "source": str(record.get("source") or "SIMULATED"),
        "extracted_features": dict(record.get("extracted_features") or {}),
        "predicted_fault": rf_pred,
        "final_status": str(record.get("final_status") or rf_pred),
        "model_confidence": confidence,
        "class_probabilities": dict(record.get("class_probabilities") or {}),
        "anomaly_status": str(record.get("anomaly_status") or "CALIBRATING"),
        "anomaly_score": record.get("anomaly_score"),
        "baseline_status": baseline_status,
        "baseline_state": baseline_state,
        "verification_status": verification_status,
        "baseline_sample_count": (
            record.get("baseline_sample_count")
            if record.get("baseline_sample_count") is not None
            else (baseline_resp or {}).get("sample_count")
        ),
        "baseline_min_samples": (
            record.get("baseline_min_samples")
            if record.get("baseline_min_samples") is not None
            else (baseline_resp or {}).get("min_samples")
        ),
        "baseline_sample_accepted": (
            record.get("baseline_sample_accepted")
            if "baseline_sample_accepted" in record
            else sensor_rel.get("baseline_sample_accepted")
        ),
        "baseline_rejection_reason": (
            record.get("baseline_rejection_reason")
            if "baseline_rejection_reason" in record
            else sensor_rel.get("baseline_rejection_reason")
        ),
        "health_index": float(record.get("health_index", 0.0)),
        "maintenance_score": int(record.get("maintenance_score", 0)),
        "risk_score": float(record.get("risk_score", 0.0)),
        "risk_category": str(record.get("risk_category") or "LOW"),
        "recommended_action": rec_action,
        "safety_override_triggered": bool(record.get("safety_override_triggered", False)),
        "confirmation_count": int(record.get("confirmation_count", 0)),
        "simulation_origin": sim_meta.get("origin"),
        "scenario_label": sim_meta.get("scenario_label"),
        "sensor_quality": record.get("sensor_quality"),
        "fault_explanation": record.get("fault_explanation"),
    }


def format_live_condition_label(analysis: Mapping[str, Any] | None) -> dict[str, str]:
    """Return plain-language condition headline, detail, and visual tone for Live Monitor."""
    if not analysis:
        return {
            "label": "Waiting for readings",
            "tone": "neutral",
            "detail": "No sensor readings received for this motor yet. Start simulation or connect telemetry.",
        }

    final_st = str(analysis.get("final_status") or "NORMAL").upper()
    rf_pred = str(analysis.get("predicted_fault") or "NORMAL").upper()
    anom_st = str(analysis.get("anomaly_status") or "CALIBRATING").upper()
    conf_count = int(analysis.get("confirmation_count", 0))
    baseline_st = str(analysis.get("baseline_status") or "CALIBRATING").upper()
    ver_st = str(analysis.get("verification_status") or "NOT_CALIBRATED").upper()
    rec_action = str(analysis.get("recommended_action") or "")

    if final_st == "SENSOR_ERROR":
        return {"label": "Sensor error detected", "tone": "high", "detail": rec_action}
    if final_st == "OVERCURRENT":
        return {"label": "High current detected", "tone": "high", "detail": rec_action}
    if final_st == "OVERHEAT":
        return {"label": "Temperature warning", "tone": "high", "detail": rec_action}
    if final_st == "UNBALANCE":
        return {"label": "Unbalance detected", "tone": "high", "detail": rec_action}
    if final_st == "LOW_HEALTH":
        return {"label": "Critical health warning", "tone": "high", "detail": rec_action}
    if final_st == "STOPPED":
        return {"label": "Motor stopped", "tone": "neutral", "detail": rec_action}

    if anom_st == "ANOMALY":
        return {
            "label": "Unusual behaviour detected",
            "tone": "medium",
            "detail": rec_action or "Readings deviate from this motor's calibrated baseline.",
        }

    if rf_pred not in ("NORMAL", "STOPPED"):
        return {
            "label": f"Early warning · {rf_pred.replace('_', ' ').title()} ({conf_count}/3)",
            "tone": "medium",
            "detail": rec_action or f"AI pattern seen ({conf_count}/3 consecutive windows needed for fault confirmation).",
        }

    if anom_st == "CALIBRATING" or baseline_st == "CALIBRATING":
        return {
            "label": "Calibrating",
            "tone": "medium",
            "detail": "Sensors within provisional safety limits; healthy baseline is not calibrated yet for anomaly scoring.",
        }

    if ver_st != "VERIFIED_HEALTHY_BASELINE":
        return {
            "label": "Healthy",
            "tone": "low",
            "detail": "Operating within normal baseline envelope (baseline pending engineer inspection verification).",
        }

    return {
        "label": "Healthy",
        "tone": "low",
        "detail": rec_action or "Motor operating within verified healthy baseline limits.",
    }


def build_live_health_risk_chart(df: pd.DataFrame) -> go.Figure:
    """Compact dual-line live chart for Health Index & Risk Score (latest 30-60 points)."""
    fig = go.Figure()
    if not df.empty:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["health_index"],
                mode="lines+markers",
                name="Health Index (0–100)",
                line=dict(color=THEME_COLORS["low"], width=2.5),
                marker=dict(size=5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["risk_score"],
                mode="lines+markers",
                name="Risk Score (0–100)",
                line=dict(color=THEME_COLORS["high"], width=2.3),
                marker=dict(size=5),
            )
        )

    fig.add_hline(y=65.0, line_dash="dash", line_color=THEME_COLORS["high"])
    fig.add_hline(y=30.0, line_dash="dot", line_color=THEME_COLORS["medium"])
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_COLORS["bg_surface"],
        plot_bgcolor=THEME_COLORS["bg_surface"],
        font=dict(color=THEME_COLORS["text_primary"], size=12),
        hovermode="x unified",
        margin=dict(l=40, r=20, t=36, b=32),
        height=310,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        yaxis=dict(title="Score (0–100)", range=[-5, 105], gridcolor=THEME_COLORS["border"]),
        xaxis=dict(gridcolor=THEME_COLORS["border"]),
    )
    return fig


def build_live_sensor_chart(df: pd.DataFrame) -> go.Figure:
    """Compact 2x2 live sensor trend chart for Vibration Std, Current RMS, Temp, and RPM."""
    fig = make_subplots(
        rows=2,
        cols=2,
        shared_xaxes=True,
        vertical_spacing=0.14,
        horizontal_spacing=0.08,
        subplot_titles=("Vibration RMS (m/s²)", "Current RMS (A)", "Temperature (°C)", "Speed (RPM)"),
    )
    if not df.empty:
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["vib_rms"], mode="lines+markers", name="Vib RMS", line=dict(color="#38BDF8", width=2)),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["current_rms"], mode="lines+markers", name="Current RMS", line=dict(color="#A78BFA", width=2)),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["temp_C"], mode="lines+markers", name="Temp °C", line=dict(color="#FB923C", width=2)),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["rpm"], mode="lines+markers", name="RPM", line=dict(color="#2DD4BF", width=2)),
            row=2,
            col=2,
        )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_COLORS["bg_surface"],
        plot_bgcolor=THEME_COLORS["bg_surface"],
        font=dict(color=THEME_COLORS["text_primary"], size=11),
        showlegend=False,
        margin=dict(l=35, r=20, t=40, b=30),
        height=310,
    )
    fig.update_xaxes(showgrid=True, gridcolor=THEME_COLORS["border"])
    fig.update_yaxes(showgrid=True, gridcolor=THEME_COLORS["border"])
    return fig
