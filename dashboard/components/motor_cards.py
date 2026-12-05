"""Dynamic multi-motor card grid component (supports 0..N arbitrary motors)."""

from __future__ import annotations

import html
from typing import Any, Sequence

import streamlit as st

from dashboard.components.status_indicators import (
    risk_badge_html,
    source_badge_html,
    status_badge_html,
)
from dashboard.config import THEME_COLORS


def _fmt_float(value: Any, suffix: str = "", precision: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{precision}f}{suffix}"


def _render_single_card(motor: dict[str, Any]) -> None:
    motor_id = str(motor.get("motor_id", "unknown"))
    name = str(motor.get("name") or motor_id)
    is_active = bool(motor.get("is_active", True))
    cal_status = str(motor.get("calibration_status", "CALIBRATING"))
    sample_count = int(motor.get("sample_count", 0))

    risk_cat = motor.get("latest_risk_category")
    risk_score = motor.get("latest_risk_score")
    health_idx = motor.get("latest_health_index")
    maint_score = motor.get("latest_maintenance_score")
    pred_cls = motor.get("latest_predicted_class")
    final_status = motor.get("latest_final_status")
    anom_status = motor.get("latest_anomaly_status")
    src = motor.get("latest_source")
    rec = motor.get("latest_recommendation") or "No telemetry received yet."
    latest_ts = motor.get("latest_timestamp") or "No readings"

    border_color = THEME_COLORS["border"]
    if risk_cat == "HIGH":
        border_color = THEME_COLORS["high"]
    elif risk_cat == "MEDIUM":
        border_color = THEME_COLORS["medium"]
    elif risk_cat == "LOW":
        border_color = THEME_COLORS["low"]

    active_badge = status_badge_html("ACTIVE" if is_active else "INACTIVE")
    cal_badge = status_badge_html(cal_status)
    src_badge = source_badge_html(src) if src else ""

    st.markdown(
        f"""
        <div class="px-motor-card" style="border-left: 4px solid {border_color};">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.5rem;">
                <div>
                    <div class="px-mono" style="font-size:1.05rem; font-weight:700; color:{THEME_COLORS["text_primary"]};">
                        {html.escape(motor_id)}
                    </div>
                    <div style="font-size:0.84rem; color:{THEME_COLORS["text_muted"]}; margin-bottom:0.4rem;">
                        {html.escape(name)}
                    </div>
                </div>
                <div>{risk_badge_html(risk_cat)}</div>
            </div>
            <div style="margin-bottom:0.55rem;">
                {active_badge} {cal_badge} {src_badge}
            </div>
            <div style="display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap:0.4rem; font-size:0.84rem; margin-bottom:0.55rem;">
                <div><span style="color:{THEME_COLORS["text_muted"]};">RF Class:</span> <strong class="px-mono">{html.escape(str(pred_cls or "—"))}</strong></div>
                <div><span style="color:{THEME_COLORS["text_muted"]};">Confirmed Status:</span> <strong class="px-mono">{html.escape(str(final_status or "—"))}</strong></div>
                <div><span style="color:{THEME_COLORS["text_muted"]};">Health Index:</span> <strong class="px-mono">{_fmt_float(health_idx, "/100")}</strong></div>
                <div><span style="color:{THEME_COLORS["text_muted"]};">Risk Score:</span> <strong class="px-mono">{_fmt_float(risk_score, "/100")}</strong></div>
                <div><span style="color:{THEME_COLORS["text_muted"]};">Anomaly:</span> <strong class="px-mono">{html.escape(str(anom_status or "—"))}</strong></div>
                <div><span style="color:{THEME_COLORS["text_muted"]};">Maint / Cal:</span> <strong class="px-mono">{maint_score if maint_score is not None else "—"} pts · {sample_count}</strong></div>
            </div>
            <div style="font-size:0.8rem; color:{THEME_COLORS["text_muted"]}; border-top:1px solid {THEME_COLORS["border"]}; padding-top:0.45rem;">
                <div><strong>Action:</strong> {html.escape(str(rec))}</div>
                <div style="margin-top:0.15rem;">Updated: <span class="px-mono">{html.escape(str(latest_ts))}</span></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_motor_cards(
    motors: Sequence[dict[str, Any]],
    *,
    columns_per_row: int = 3,
) -> None:
    """Render an adaptive grid of cards for arbitrary numbers of registered motors."""
    motor_list = list(motors)
    if not motor_list:
        st.info(
            "No motors are registered in the backend yet. "
            "Register motors in **Motor Management** or run `scripts/run_simulation.py`."
        )
        return

    cols_count = max(1, int(columns_per_row))
    for start in range(0, len(motor_list), cols_count):
        row_items = motor_list[start : start + cols_count]
        cols = st.columns(cols_count)
        for col, motor in zip(cols, row_items):
            with col:
                _render_single_card(motor)
