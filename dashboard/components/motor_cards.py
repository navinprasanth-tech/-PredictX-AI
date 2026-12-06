"""MotorStatusCard component supporting 0..N arbitrary motors and Explorer navigation."""

from __future__ import annotations

import html
from typing import Any, Sequence

import streamlit as st

from dashboard.components.status_indicators import (
    describe_motor_condition_plain_english,
    render_empty_state,
    risk_badge_html,
    sensor_reliability_badge_html,
    source_badge_html,
    status_badge_html,
    verification_badge_html,
)
from dashboard.config import DEFAULT_STALE_THRESHOLD_SECONDS, THEME_COLORS


def _fmt_float(value: Any, suffix: str = "", precision: int = 1) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{precision}f}{suffix}"


def _render_single_card(
    motor: dict[str, Any],
    *,
    view_motor_target: str | None = "pages/2_Motor_Explorer.py",
    stale_threshold_s: int = DEFAULT_STALE_THRESHOLD_SECONDS,
) -> None:
    motor_id = str(motor.get("motor_id", "unknown"))
    name = str(motor.get("name") or motor_id)
    is_active = bool(motor.get("is_active", True))
    cal_status = str(motor.get("calibration_status", "CALIBRATING"))
    v_status = motor.get("verification_status") or (
        "PENDING_HEALTH_VERIFICATION" if cal_status == "READY" else "NOT_CALIBRATED"
    )
    sample_count = int(motor.get("sample_count", 0))
    is_historical_replay = bool(motor.get("latest_is_historical_replay", False))

    risk_cat = motor.get("latest_risk_category")
    risk_score = motor.get("latest_risk_score")
    health_idx = motor.get("latest_health_index")
    final_status = motor.get("latest_final_status")
    src = motor.get("latest_source")
    latest_ts = motor.get("latest_timestamp")
    condition_text = describe_motor_condition_plain_english(motor)

    border_color = THEME_COLORS["border"]
    if risk_cat == "HIGH":
        border_color = THEME_COLORS["high"]
    elif risk_cat == "MEDIUM":
        border_color = THEME_COLORS["medium"]
    elif risk_cat == "LOW":
        border_color = THEME_COLORS["low"]

    active_badge = status_badge_html("ACTIVE" if is_active else "INACTIVE")
    ver_badge = verification_badge_html(v_status)
    src_badge = source_badge_html(src)
    rel_badge = sensor_reliability_badge_html(
        latest_ts,
        stale_threshold_seconds=stale_threshold_s,
        sensor_valid=(final_status != "SENSOR_ERROR"),
        is_historical_replay=is_historical_replay,
    )

    st.markdown(
        f"""
        <div class="px-motor-card" style="border-left: 4px solid {border_color};">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:0.5rem;">
                <div>
                    <div class="px-mono" style="font-size:1.05rem; font-weight:700; color:{THEME_COLORS["text_primary"]};">
                        {html.escape(motor_id)}
                    </div>
                    <div style="font-size:0.84rem; color:{THEME_COLORS["text_muted"]}; margin-bottom:0.35rem;">
                        {html.escape(name)}
                    </div>
                </div>
                <div>{risk_badge_html(risk_cat)}</div>
            </div>
            <div style="font-size:0.88rem; font-weight:600; color:{THEME_COLORS["text_primary"]}; margin-bottom:0.45rem;">
                {html.escape(condition_text)}
            </div>
            <div style="margin-bottom:0.55rem;">
                {active_badge} {ver_badge} {src_badge} {rel_badge}
            </div>
            <div style="display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap:0.35rem; font-size:0.82rem; margin-bottom:0.5rem;">
                <div><span style="color:{THEME_COLORS["text_muted"]};">Health Index:</span> <strong class="px-mono">{_fmt_float(health_idx, "/100")}</strong></div>
                <div><span style="color:{THEME_COLORS["text_muted"]};">Risk Score:</span> <strong class="px-mono">{_fmt_float(risk_score, "/100")}</strong></div>
                <div><span style="color:{THEME_COLORS["text_muted"]};">Runtime Status:</span> <strong class="px-mono">{html.escape(str(final_status or "—"))}</strong></div>
                <div><span style="color:{THEME_COLORS["text_muted"]};">Stats Calibration:</span> <strong class="px-mono">{html.escape(cal_status)} ({sample_count})</strong></div>
            </div>
            <div style="font-size:0.78rem; color:{THEME_COLORS["text_muted"]}; border-top:1px solid {THEME_COLORS["border"]}; padding-top:0.4rem;">
                Latest Reading: <span class="px-mono">{html.escape(str(latest_ts or "No telemetry yet"))}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if view_motor_target:
        if st.button("View Motor", key=f"view_motor_{motor_id}", width="stretch"):
            st.session_state["selected_motor_id"] = motor_id
            st.switch_page(view_motor_target)


def render_motor_cards(
    motors: Sequence[dict[str, Any]],
    *,
    columns_per_row: int = 3,
    view_motor_target: str | None = "pages/2_Motor_Explorer.py",
    stale_threshold_s: int = DEFAULT_STALE_THRESHOLD_SECONDS,
) -> None:
    """Render responsive card grid for arbitrary numbers of registered motors."""
    motor_list = list(motors)
    if not motor_list:
        render_empty_state(
            "No Registered Motors",
            "Register a motor via Smart Motor Onboarding or run the Step 3 simulator to populate fleet telemetry.",
            action_label="Register Motor",
            target_page="pages/7_Motor_Management_Passport.py",
            button_key="empty_register_motor_btn",
        )
        return

    cols_count = max(1, int(columns_per_row))
    for start in range(0, len(motor_list), cols_count):
        row_items = motor_list[start : start + cols_count]
        cols = st.columns(cols_count)
        for col, motor in zip(cols, row_items):
            with col:
                _render_single_card(
                    motor,
                    view_motor_target=view_motor_target,
                    stale_threshold_s=stale_threshold_s,
                )
