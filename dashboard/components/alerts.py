"""Reusable AlertCard and MaintenanceActionCard components with persistent FastAPI triage."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from dashboard.api_client import APIClientError, PredictXAPIClient
from dashboard.components.status_indicators import (
    render_backend_error,
    risk_badge_html,
    source_badge_html,
    status_badge_html,
)
from dashboard.config import THEME_COLORS, VIEW_MODE_TECHNICAL

WORKFLOW_STATES: tuple[str, ...] = (
    "NEW",
    "ACKNOWLEDGED",
    "UNDER_INSPECTION",
    "RESOLVED",
)

WORKFLOW_LABELS: dict[str, str] = {
    "NEW": "New",
    "ACKNOWLEDGED": "Acknowledged",
    "UNDER_INSPECTION": "Under Inspection",
    "RESOLVED": "Resolved",
}


def _simple_alert_description(alert: dict[str, Any]) -> str:
    final_status = str(alert.get("final_status", "NORMAL"))
    rf_cls = str(alert.get("predicted_class", "NORMAL"))
    anom = str(alert.get("anomaly_status", "CALIBRATING"))
    if final_status == "SENSOR_ERROR":
        return "Sensor readings are missing or invalid. Verify sensor wiring and power."
    if final_status == "OVERHEAT":
        return "Temperature exceeds the configured safety threshold."
    if final_status == "OVERCURRENT":
        return "Current readings indicate an abnormal electrical load condition."
    if final_status == "UNBALANCE":
        return "Vibration is above the healthy reference (unbalance signature)."
    if anom == "ANOMALY":
        return "Multi-sensor readings deviate from this motor's established healthy reference."
    if rf_cls not in ("NORMAL", "STOPPED"):
        return f"Unconfirmed AI candidate ({rf_cls}); physical confirmation still pending."
    return "Elevated risk condition flagged for routine engineer review."


def render_alert_card(
    alert: dict[str, Any],
    *,
    client: PredictXAPIClient,
    view_mode: str,
    baseline_resp: dict[str, Any] | None = None,
    key_prefix: str = "alert",
) -> None:
    """Render AlertCard + MaintenanceActionCard with persistent backend workflow transition."""
    reading_id = str(alert.get("reading_id", ""))
    motor_id = str(alert.get("motor_id", ""))
    risk_cat = str(alert.get("risk_category", "LOW"))
    risk_score = float(alert.get("risk_score", 0.0))
    rf_cls = str(alert.get("predicted_class", "NORMAL"))
    final_st = str(alert.get("final_status", "NORMAL"))
    anom_st = str(alert.get("anomaly_status", "CALIBRATING"))
    anom_score = alert.get("anomaly_score")
    wf_status = str(alert.get("workflow_status", "NEW"))
    feats = alert.get("extracted_features") or {}
    simple_desc = _simple_alert_description(alert)

    # Baseline deviation snippet ONLY when baseline is READY and stats exist
    deviation_summary = "Baseline not calibrated / provisional"
    stats = ((baseline_resp or {}).get("baseline_statistics") or {}).get("stats")
    if stats and (baseline_resp or {}).get("calibration_status") == "READY":
        med = stats.get("median") or {}
        scale = stats.get("scale") or {}
        parts: list[str] = []
        for fkey, flabel in (("vib_rms", "Vib"), ("current_rms", "Curr"), ("temp_C", "Temp")):
            if fkey in feats and fkey in med and fkey in scale and float(scale[fkey]) > 0:
                z = (float(feats[fkey]) - float(med[fkey])) / float(scale[fkey])
                if abs(z) >= 1.5:
                    parts.append(f"{flabel} {z:+.1f}σ")
        deviation_summary = ", ".join(parts) if parts else "Within ±1.5σ healthy envelope"

    border_color = (
        THEME_COLORS["high"]
        if risk_cat == "HIGH"
        else (THEME_COLORS["medium"] if risk_cat == "MEDIUM" else THEME_COLORS["border"])
    )

    st.markdown(
        f"""
        <div class="px-panel" style="border-left:4px solid {border_color};">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <strong class="px-mono" style="font-size:1.02rem;">{html.escape(motor_id)}</strong>
                    <span style="color:{THEME_COLORS['text_muted']}; margin-left:0.5rem; font-size:0.84rem;">{html.escape(simple_desc)}</span>
                </div>
                <div>
                    {risk_badge_html(risk_cat)}
                    {status_badge_html(final_st)}
                    {status_badge_html(wf_status)}
                    {source_badge_html(alert.get('source'))}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_info, col_action = st.columns([1.45, 1.0])
    with col_info:
        st.markdown(
            f"- **Timestamp (UTC):** `{alert.get('timestamp')}` · **Risk Score:** `{risk_score:.1f}/100`\n"
            f"- **Measurements:** Vib RMS `{float(feats.get('vib_rms', 0.0)):.3f} m/s²` · "
            f"Current `{float(feats.get('current_rms', 0.0)):.3f} A` · "
            f"Temp `{float(feats.get('temp_C', 0.0)):.1f} °C` · RPM `{float(feats.get('rpm', 0.0)):.0f}`\n"
            f"- **Random Forest:** `{rf_cls}` (`{float(alert.get('confidence', 0.0)):.1%}` vote prop.) · "
            f"**Isolation Forest:** `{anom_st}`"
            + (f" (`{float(anom_score):.4f}`)" if anom_score is not None else "")
            + f"\n- **Baseline Deviation:** `{deviation_summary}`\n"
            f"- **Suggested Inspection:** {alert.get('maintenance_recommendation', 'Inspect motor.')}"
        )
        if view_mode == VIEW_MODE_TECHNICAL:
            st.caption(
                f"Reading ID: `{reading_id}` · Confirmation: `{alert.get('confirmation_count', 0)}/3` · "
                f"Safety Override: `{alert.get('safety_override_triggered', False)}` · "
                f"Assigned: `{alert.get('assigned_engineer') or 'Unassigned'}`"
            )
        reasons = alert.get("contributing_reasons") or []
        if reasons:
            with st.expander("Supporting Evidence & Contributing Reasons", expanded=False):
                for r in reasons:
                    st.markdown(f"- {r}")

    with col_action:
        with st.form(f"{key_prefix}_wf_{reading_id}"):
            st.caption("Maintenance Action Workflow (Persisted via FastAPI)")
            idx_default = WORKFLOW_STATES.index(wf_status) if wf_status in WORKFLOW_STATES else 0
            next_state = st.selectbox(
                "Alert Status",
                options=list(WORKFLOW_STATES),
                format_func=lambda s: WORKFLOW_LABELS.get(s, s),
                index=idx_default,
                key=f"{key_prefix}_sel_{reading_id}",
            )
            engineer = st.text_input(
                "Engineer",
                value=str(alert.get("assigned_engineer") or ""),
                placeholder="Name / Shift ID",
                key=f"{key_prefix}_eng_{reading_id}",
            )
            notes = st.text_input(
                "Inspection / Action Notes",
                value=str(alert.get("action_notes") or ""),
                placeholder="Bearing check, thermal inspection...",
                key=f"{key_prefix}_note_{reading_id}",
            )
            saved = st.form_submit_button("Save Action State", width="stretch")
            if saved:
                try:
                    resp = client.update_alert_workflow(
                        reading_id,
                        {
                            "workflow_status": next_state,
                            "assigned_engineer": engineer.strip(),
                            "action_notes": notes.strip(),
                        },
                    )
                    st.success(f"Saved status `{WORKFLOW_LABELS.get(resp['workflow_status'], resp['workflow_status'])}` to backend.")
                    st.rerun()
                except APIClientError as exc:
                    render_backend_error(exc, client.base_url)


def render_maintenance_action_card(event: dict[str, Any]) -> None:
    """Display one persisted maintenance or baseline inspection audit record."""
    st.markdown(
        f"- `{event.get('created_at')}` · **{event.get('event_type')}** -> "
        f"`{event.get('status')}` by `{event.get('engineer') or 'system'}`"
        + (f" — {event['notes']}" if event.get("notes") else "")
    )
