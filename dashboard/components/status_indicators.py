"""Industrial SCADA dark design system, KPI cards, badges, and condition helpers."""

from __future__ import annotations

import html
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from dashboard.api_client import APIClientError, BackendConnectionError, BackendHTTPError
from dashboard.config import (
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_STALE_THRESHOLD_SECONDS,
    THEME_COLORS,
)


def apply_industrial_theme() -> None:
    """Inject refined dark navy & charcoal industrial CSS tokens and card styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {THEME_COLORS["bg_canvas"]};
            color: {THEME_COLORS["text_primary"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {THEME_COLORS["bg_surface"]};
            border-right: 1px solid {THEME_COLORS["border"]};
        }}
        .px-header {{
            padding: 1rem 1.25rem;
            border: 1px solid {THEME_COLORS["border"]};
            border-left: 4px solid {THEME_COLORS["cyan"]};
            border-radius: 10px;
            background-color: {THEME_COLORS["bg_surface"]};
            margin-bottom: 1rem;
        }}
        .px-brand {{
            font-size: 0.76rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {THEME_COLORS["cyan"]};
            font-weight: 700;
        }}
        .px-title {{
            font-size: 1.5rem;
            font-weight: 700;
            color: {THEME_COLORS["text_primary"]};
            margin: 0.15rem 0 0.2rem 0;
        }}
        .px-subtitle {{
            font-size: 0.9rem;
            color: {THEME_COLORS["text_muted"]};
            margin: 0;
        }}
        .px-kpi {{
            background-color: {THEME_COLORS["bg_surface"]};
            border: 1px solid {THEME_COLORS["border"]};
            border-radius: 10px;
            padding: 0.85rem 1rem;
            height: 100%;
        }}
        .px-kpi-label {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {THEME_COLORS["text_muted"]};
            margin-bottom: 0.25rem;
        }}
        .px-kpi-value {{
            font-size: 1.55rem;
            font-weight: 700;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            line-height: 1.2;
        }}
        .px-kpi-sub {{
            font-size: 0.78rem;
            color: {THEME_COLORS["text_muted"]};
            margin-top: 0.25rem;
        }}
        .px-motor-card, .px-panel {{
            background-color: {THEME_COLORS["bg_surface"]};
            border: 1px solid {THEME_COLORS["border"]};
            border-radius: 10px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.65rem;
        }}
        .px-badge {{
            display: inline-block;
            padding: 0.15rem 0.52rem;
            border-radius: 999px;
            font-size: 0.71rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-right: 0.3rem;
            margin-bottom: 0.2rem;
        }}
        .px-mono {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }}
        .px-hero-card {{
            background-color: {THEME_COLORS["bg_surface"]};
            border: 1px solid {THEME_COLORS["border"]};
            border-radius: 12px;
            padding: 1.15rem 1.35rem;
            height: 100%;
        }}
        .px-hero-label {{
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {THEME_COLORS["text_muted"]};
            margin-bottom: 0.3rem;
        }}
        .px-hero-status {{
            font-size: 1.75rem;
            font-weight: 700;
            line-height: 1.15;
            margin-bottom: 0.35rem;
        }}
        .px-hero-detail {{
            font-size: 0.92rem;
            color: {THEME_COLORS["text_primary"]};
            opacity: 0.9;
        }}
        .px-sensor-card {{
            background-color: {THEME_COLORS["bg_surface"]};
            border: 1px solid {THEME_COLORS["border"]};
            border-radius: 10px;
            padding: 0.9rem 1rem;
            height: 100%;
        }}
        .px-sensor-val {{
            font-size: 1.65rem;
            font-weight: 700;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            color: {THEME_COLORS["text_primary"]};
            line-height: 1.2;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(page_title: str, description: str | None = None, *, view_mode: str | None = None) -> None:
    """Render clean industrial page banner with active view-mode tag."""
    sub = description or APP_SUBTITLE
    mode_tag = (
        f'<span class="px-badge" style="color:#38BDF8; background-color:#0C4A6E55; border:1px solid #38BDF844;">'
        f"{html.escape(view_mode)}</span>"
        if view_mode
        else ""
    )
    st.markdown(
        f"""
        <div class="px-header">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div class="px-brand">{html.escape(APP_TITLE)} &middot; {html.escape(APP_SUBTITLE)}</div>
                <div>{mode_tag}</div>
            </div>
            <div class="px-title">{html.escape(page_title)}</div>
            <p class="px-subtitle">{html.escape(sub)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _badge(text: str, fg: str, bg: str) -> str:
    return (
        f'<span class="px-badge" style="color:{fg}; background-color:{bg}; border:1px solid {fg}44;">'
        f"{html.escape(text)}</span>"
    )


def risk_badge_html(category: str | None) -> str:
    cat = (category or "NO_DATA").upper()
    if cat == "HIGH":
        return _badge("HIGH RISK", "#FCA5A5", "#7F1D1D66")
    if cat == "MEDIUM":
        return _badge("MEDIUM RISK", "#FCD34D", "#78350F66")
    if cat == "LOW":
        return _badge("LOW RISK", "#6EE7B7", "#064E3B66")
    return _badge("NO TELEMETRY", THEME_COLORS["neutral"], "#1E293B")


def status_badge_html(status: str | None) -> str:
    st_val = (status or "UNKNOWN").upper()
    if st_val in ("NORMAL", "READY", "BASELINE_READY", "ACTIVE", "HEALTHY", "RESOLVED", "VERIFIED_HEALTHY"):
        return _badge(st_val.replace("_", " "), "#6EE7B7", "#064E3B55")
    if st_val in (
        "CALIBRATING",
        "MEDIUM",
        "WARNING",
        "ACKNOWLEDGED",
        "UNDER_INSPECTION",
        "PROVISIONAL_BASELINE",
        "PENDING_HEALTH_VERIFICATION",
        "CALIBRATION_READY",
    ):
        return _badge(st_val.replace("_", " "), "#FCD34D", "#78350F55")
    if st_val in (
        "OVERHEAT",
        "OVERCURRENT",
        "UNBALANCE",
        "ANOMALY",
        "LOW_HEALTH",
        "SENSOR_ERROR",
        "UNAVAILABLE",
        "BASELINE_NEEDS_REVIEW",
        "CALIBRATION_FAILED",
    ):
        return _badge(st_val.replace("_", " "), "#FCA5A5", "#7F1D1D55")
    return _badge(st_val.replace("_", " "), "#CBD5E1", "#33415588")


def verification_badge_html(verification_status: str | None) -> str:
    v = (verification_status or "NOT_CALIBRATED").upper()
    if v == "VERIFIED_HEALTHY_BASELINE":
        return _badge("VERIFIED HEALTHY BASELINE", "#6EE7B7", "#064E3B66")
    if v == "VERIFIED_HEALTHY":
        return _badge("VERIFIED_HEALTHY", "#6EE7B7", "#064E3B66")
    if v == "CALIBRATION_READY":
        return _badge("CALIBRATION READY", "#7DD3FC", "#0C4A6E66")
    if v == "PENDING_HEALTH_VERIFICATION":
        return _badge("PENDING HEALTH VERIFICATION", "#FCD34D", "#78350F66")
    if v == "PROVISIONAL_BASELINE":
        return _badge("PROVISIONAL BASELINE", "#FCD34D", "#78350F66")
    if v == "COLLECTING_SAMPLES":
        return _badge("CALIBRATING", "#7DD3FC", "#0C4A6E66")
    if v == "BASELINE_NEEDS_REVIEW":
        return _badge("BASELINE NEEDS REVIEW", "#FCA5A5", "#7F1D1D66")
    if v == "CALIBRATION_FAILED":
        return _badge("CALIBRATION FAILED", "#FCA5A5", "#7F1D1D66")
    return _badge("NOT CALIBRATED", THEME_COLORS["neutral"], "#1E293B")


def format_baseline_status_panel(
    baseline_resp: dict[str, Any] | None,
    *,
    anomaly_status: str | None = None,
) -> dict[str, Any]:
    """Return 4 clearly separated calibration & verification indicators for UI panels."""
    b = baseline_resp or {}
    collected = int(b.get("sample_count", 0))
    required = max(1, int(b.get("min_samples", 20)))
    cal_status = str(b.get("calibration_status", "CALIBRATING")).upper()
    v_status = str(b.get("verification_status", "NOT_CALIBRATED")).upper()
    b_state = str(b.get("baseline_state") or "").upper()
    cal_active = bool(b.get("calibration_active", False))

    if not b_state:
        if v_status == "CALIBRATION_FAILED":
            b_state = "CALIBRATION_FAILED"
        elif cal_status == "READY" and collected >= required:
            b_state = "BASELINE_READY"
        elif collected > 0 or cal_active:
            b_state = "CALIBRATING"
        else:
            b_state = "NOT_CALIBRATED"

    if b_state == "CALIBRATION_FAILED":
        baseline_label = "CALIBRATION_FAILED"
        baseline_tone = "high"
    elif b_state == "BASELINE_READY":
        baseline_label = "READY"
        baseline_tone = "low"
    elif b_state == "CALIBRATING":
        baseline_label = "CALIBRATING"
        baseline_tone = "medium"
    else:
        baseline_label = "NOT_CALIBRATED"
        baseline_tone = "neutral"

    if v_status == "VERIFIED_HEALTHY_BASELINE":
        ver_label = "VERIFIED_HEALTHY"
        ver_tone = "low"
    elif v_status in ("PENDING_HEALTH_VERIFICATION", "CALIBRATION_READY", "PROVISIONAL_BASELINE"):
        ver_label = "PENDING"
        ver_tone = "medium"
    elif v_status == "BASELINE_NEEDS_REVIEW":
        ver_label = "NEEDS REVIEW"
        ver_tone = "high"
    elif v_status == "CALIBRATION_FAILED":
        ver_label = "CALIBRATION_FAILED"
        ver_tone = "high"
    else:
        ver_label = "NOT VERIFIED"
        ver_tone = "neutral"

    if cal_status == "READY" and (anomaly_status not in (None, "CALIBRATING")):
        anom_label = "BASELINE AVAILABLE"
        anom_tone = "low"
    elif cal_status == "READY":
        anom_label = "BASELINE AVAILABLE"
        anom_tone = "low"
    else:
        anom_label = "WAITING FOR BASELINE"
        anom_tone = "medium"

    return {
        "calibration_text": f"{collected}/{required} samples",
        "collected": collected,
        "required": required,
        "baseline_label": baseline_label,
        "baseline_tone": baseline_tone,
        "health_verification": ver_label,
        "verification_tone": ver_tone,
        "anomaly_readiness": anom_label,
        "anomaly_tone": anom_tone,
        "rejected_sample_count": int(b.get("rejected_sample_count", 0)),
        "last_rejection_reason": b.get("last_rejection_reason"),
    }


def source_badge_html(source: str | None) -> str:
    src = (source or "UNKNOWN / NOT PROVIDED").upper()
    if src == "HARDWARE":
        return _badge("HARDWARE", "#5EEAD4", "#134E4A66")
    if src == "SIMULATED":
        return _badge("SIMULATED", "#DDD6FE", "#4C1D9566")
    return _badge("UNKNOWN SOURCE", THEME_COLORS["neutral"], "#1E293B")


def _format_duration_compact(seconds: float) -> str:
    secs = max(0, int(seconds))
    days, rem = divmod(secs, 86400)
    hours, rem = divmod(rem, 3600)
    mins, rem_s = divmod(rem, 60)
    if days >= 1:
        return f"{days}d {hours}h"
    if hours >= 1:
        return f"{hours}h {mins}m"
    if mins >= 1:
        return f"{mins}m"
    return f"{rem_s}s"


def evaluate_data_freshness(
    timestamp_iso: str | None,
    *,
    stale_threshold_seconds: int = DEFAULT_STALE_THRESHOLD_SECONDS,
    sensor_valid: bool = True,
    is_historical_replay: bool = False,
) -> dict[str, Any]:
    """Evaluate reading freshness honestly from UTC timestamp, replay flags, and validity."""
    if not sensor_valid:
        return {"status": "INVALID", "is_stale": False, "age_seconds": None, "label": "Invalid sensor values"}
    if not timestamp_iso:
        return {"status": "MISSING", "is_stale": False, "age_seconds": None, "label": "No readings received"}
    try:
        raw = str(timestamp_iso).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        raw_age_s = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds()
    except ValueError:
        return {"status": "UNKNOWN", "is_stale": False, "age_seconds": None, "label": "Unparseable timestamp"}

    if is_historical_replay:
        age_s = max(0.0, raw_age_s)
        return {
            "status": "HISTORICAL_REPLAY",
            "is_stale": False,
            "age_seconds": age_s,
            "label": f"Historical replay ({_format_duration_compact(age_s)} ago)",
        }

    if raw_age_s < -5.0:
        return {
            "status": "FUTURE_TIMESTAMP",
            "is_stale": False,
            "age_seconds": raw_age_s,
            "label": f"Future timestamp (+{_format_duration_compact(abs(raw_age_s))})",
        }

    age_s = max(0.0, raw_age_s)
    if age_s > float(stale_threshold_seconds):
        return {
            "status": "STALE",
            "is_stale": True,
            "age_seconds": age_s,
            "label": f"Stale ({_format_duration_compact(age_s)} old)",
        }
    return {
        "status": "FRESH",
        "is_stale": False,
        "age_seconds": age_s,
        "label": f"Fresh ({int(age_s)}s ago)",
    }


def sensor_reliability_badge_html(
    timestamp_iso: str | None,
    *,
    stale_threshold_seconds: int = DEFAULT_STALE_THRESHOLD_SECONDS,
    sensor_valid: bool = True,
    is_historical_replay: bool = False,
) -> str:
    info = evaluate_data_freshness(
        timestamp_iso,
        stale_threshold_seconds=stale_threshold_seconds,
        sensor_valid=sensor_valid,
        is_historical_replay=is_historical_replay,
    )
    st_code = info["status"]
    if st_code == "FRESH":
        return _badge("SENSORS OK · FRESH", "#6EE7B7", "#064E3B55")
    if st_code == "HISTORICAL_REPLAY":
        return _badge(info["label"].upper(), "#DDD6FE", "#4C1D9555")
    if st_code == "FUTURE_TIMESTAMP":
        return _badge("CLOCK SKEW", "#FCD34D", "#78350F55")
    if st_code == "STALE":
        return _badge(f"STALE · {info['label'].upper()}", "#FCD34D", "#78350F55")
    if st_code == "INVALID":
        return _badge("SENSOR ERROR", "#FCA5A5", "#7F1D1D55")
    return _badge("NO TELEMETRY", THEME_COLORS["neutral"], "#1E293B")


def describe_motor_condition_plain_english(
    motor: dict[str, Any],
    *,
    latest_record: dict[str, Any] | None = None,
) -> str:
    """Return engineer-friendly condition summary grounded strictly in backend state."""
    latest_status = motor.get("latest_final_status")
    risk_cat = motor.get("latest_risk_category")
    v_status = motor.get("verification_status")
    cal_status = motor.get("calibration_status")
    anom = motor.get("latest_anomaly_status")
    rf_pred = motor.get("latest_predicted_class")

    if latest_status is None and motor.get("latest_reading_id") is None:
        return "Sensor data unavailable"
    if latest_status == "SENSOR_ERROR":
        return "Sensor error detected — verify wiring"
    if latest_status == "OVERHEAT":
        return "Temperature warning — cooling & load check needed"
    if latest_status == "OVERCURRENT":
        return "Current abnormal — inspect electrical load"
    if latest_status == "UNBALANCE":
        return "Vibration above healthy reference"
    if risk_cat == "HIGH":
        return "High-priority inspection required"
    if latest_status == "STOPPED":
        return "Motor stationary (0 RPM)"
    if anom == "ANOMALY" or (rf_pred not in (None, "NORMAL", "STOPPED")):
        if latest_record and latest_record.get("extracted_features", {}).get("vib_std", 0.0) > 0.30:
            return "Vibration above healthy reference"
        return "Elevated anomaly deviation observed"
    if cal_status != "READY" or v_status in ("NOT_CALIBRATED", "COLLECTING_SAMPLES"):
        return "Baseline calibration incomplete"
    if v_status == "BASELINE_NEEDS_REVIEW":
        return "Operating status normal — baseline flagged for engineer review"
    if v_status == "CALIBRATION_READY":
        return "Operating normally (calibration ready — healthy verification pending)"
    if v_status in ("PENDING_HEALTH_VERIFICATION", "PROVISIONAL_BASELINE"):
        return "Operating normally (baseline pending healthy verification)"
    return "Operating normally"


def render_metric_card(
    label: str,
    value: str,
    sublabel: str | None = None,
    *,
    tone: str = "accent",
) -> None:
    """Render an industrial KPI metric card with controlled tone color."""
    color_map = {
        "accent": THEME_COLORS["accent"],
        "cyan": THEME_COLORS["cyan"],
        "low": THEME_COLORS["low"],
        "medium": THEME_COLORS["medium"],
        "high": THEME_COLORS["high"],
        "neutral": THEME_COLORS["neutral"],
    }
    val_color = color_map.get(tone, THEME_COLORS["text_primary"])
    sub_html = f'<div class="px-kpi-sub">{html.escape(sublabel)}</div>' if sublabel else ""
    st.markdown(
        f"""
        <div class="px-kpi">
            <div class="px-kpi-label">{html.escape(label)}</div>
            <div class="px-kpi-value" style="color:{val_color};">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(
    title: str,
    message: str,
    *,
    action_label: str | None = None,
    target_page: str | None = None,
    button_key: str = "empty_action_btn",
) -> None:
    """Clean industrial empty state card with optional navigation button."""
    st.markdown(
        f"""
        <div class="px-panel" style="text-align:center; padding:1.75rem 1.25rem;">
            <div style="font-size:1.15rem; font-weight:700; color:{THEME_COLORS["text_primary"]}; margin-bottom:0.35rem;">
                {html.escape(title)}
            </div>
            <div style="font-size:0.9rem; color:{THEME_COLORS["text_muted"]};">
                {html.escape(message)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if action_label and target_page:
        col_l, col_m, col_r = st.columns([2, 1.5, 2])
        with col_m:
            if st.button(action_label, key=button_key, type="primary", width="stretch"):
                st.switch_page(target_page)


def render_ai_vs_confirmed_notice() -> None:
    """Clarify AI output boundaries vs confirmed faults, probabilities, and RUL."""
    st.info(
        "**Model Interpretation & Safety Boundaries:** Random Forest classification reports pattern vote "
        "proportions across 5 states (`NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`); "
        "Isolation Forest detects deviation from this motor's healthy baseline; Risk Score (0–100) and "
        "Health Index (0–100) are operational triage indicators—**not** calibrated failure probabilities or "
        "Remaining Useful Life (RUL)."
    )


def render_backend_error(exc: Exception, backend_url: str) -> None:
    """Display an explicit backend offline or HTTP error without fabricating fallback data."""
    if isinstance(exc, BackendConnectionError):
        st.error(
            f"**Backend Offline / Unreachable** (`{backend_url}`)\n\n"
            f"{exc}\n\n"
            "Start the FastAPI backend:\n"
            "```\npython -m uvicorn backend.main:app --host 127.0.0.1 --port 8000\n```"
        )
    elif isinstance(exc, BackendHTTPError):
        if exc.status_code == 503:
            st.warning(f"**Backend Model Not Ready (HTTP 503 · {exc.error_code})**\n\n{exc.detail}")
        else:
            st.error(f"**Backend API Error (HTTP {exc.status_code} · {exc.error_code})**\n\n{exc.detail}")
    elif isinstance(exc, APIClientError):
        st.error(f"**API Client Error:** {exc}")
    else:
        st.error(f"**Unexpected Error:** {exc}")
