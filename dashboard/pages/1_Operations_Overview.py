"""Page 1: Operations Overview — Main industrial fleet landing page."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.charts import (
    build_condition_distribution_chart,
    build_fleet_risk_chart,
    history_records_to_dataframe,
)
from dashboard.components.motor_cards import render_motor_cards
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    describe_motor_condition_plain_english,
    evaluate_data_freshness,
    render_ai_vs_confirmed_notice,
    render_backend_error,
    render_empty_state,
    render_metric_card,
    render_page_header,
)
from dashboard.config import APP_SUBTITLE, APP_TITLE, THEME_COLORS, VIEW_MODE_TECHNICAL


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Operations Overview | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    client, refresh_seconds, _ = render_sidebar()
    view_mode = st.session_state.get("view_mode", "Engineer View")

    render_page_header(
        "Operations Overview",
        f"{APP_SUBTITLE} · Real-time fleet health summary, risk status, and monitoring activity.",
        view_mode=view_mode,
    )

    @st.fragment(run_every=refresh_seconds)
    def _render_overview_body() -> None:
        try:
            overview = client.get_overview()
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        motors = list(overview.get("motors") or [])
        total_motors = int(overview.get("total_registered_motors", 0))
        healthy_cnt = int(overview.get("healthy_motor_count", 0))
        low_risk_cnt = int(overview.get("low_risk_motor_count", 0))
        med_cnt = int(overview.get("medium_risk_motor_count", 0))
        high_cnt = int(overview.get("high_risk_motor_count", 0))
        cal_cnt = int(overview.get("calibrating_motor_count", 0))
        ready_cnt = int(overview.get("ready_motor_count", 0))
        verified_bl_cnt = int(overview.get("verified_baseline_motor_count", 0))
        pending_ver_cnt = int(overview.get("pending_verification_motor_count", 0))
        attention_cnt = med_cnt + high_cnt

        stale_threshold_s = int(st.session_state.get("stale_threshold_s", 120))
        stale_cnt = 0
        hist_replay_cnt = 0
        no_data_cnt = 0
        for m in motors:
            fresh = evaluate_data_freshness(
                m.get("latest_timestamp"),
                stale_threshold_seconds=stale_threshold_s,
                sensor_valid=(m.get("latest_final_status") != "SENSOR_ERROR"),
                is_historical_replay=bool(m.get("latest_is_historical_replay", False)),
            )
            if fresh["status"] == "STALE":
                stale_cnt += 1
            elif fresh["status"] == "HISTORICAL_REPLAY":
                hist_replay_cnt += 1
            elif fresh["status"] == "MISSING":
                no_data_cnt += 1

        active_alerts = sum(
            1
            for m in motors
            if m.get("latest_risk_category") in ("MEDIUM", "HIGH")
            or m.get("latest_final_status") not in (None, "NORMAL", "STOPPED")
            or m.get("latest_anomaly_status") == "ANOMALY"
        )

        # Row 1: Fleet Operations & Risk Separation
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_metric_card(
                "Registered Motors",
                str(total_motors),
                f"Active: {overview.get('active_motors', 0)} · Inactive: {overview.get('inactive_motors', 0)}",
                tone="accent",
            )
        with k2:
            render_metric_card(
                "Healthy Motors",
                str(healthy_cnt),
                "NORMAL status + LOW risk + no anomaly",
                tone="low" if healthy_cnt > 0 else "neutral",
            )
        with k3:
            render_metric_card(
                "Low-Risk Motors",
                str(low_risk_cnt),
                f"Includes {max(0, low_risk_cnt - healthy_cnt)} anomaly watch" if low_risk_cnt > healthy_cnt else "LOW risk score category",
                tone="low" if low_risk_cnt > 0 else "neutral",
            )
        with k4:
            render_metric_card(
                "Needing Attention",
                str(attention_cnt),
                f"High Risk: {high_cnt} · Medium Risk: {med_cnt}",
                tone="high" if high_cnt > 0 else ("medium" if attention_cnt > 0 else "neutral"),
            )

        # Row 2: Baseline Verification, Calibration & Telemetry Freshness
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_metric_card(
                "Verified Baselines",
                str(verified_bl_cnt),
                f"Stats ready: {ready_cnt} · Pending verification: {pending_ver_cnt}",
                tone="low" if verified_bl_cnt == total_motors and total_motors > 0 else "medium",
            )
        with b2:
            render_metric_card(
                "Undergoing Calibration",
                str(cal_cnt),
                "Collecting samples (< min required)",
                tone="medium" if cal_cnt > 0 else "low",
            )
        with b3:
            render_metric_card(
                "Stale Readings",
                str(stale_cnt),
                f"Threshold: {stale_threshold_s}s · Replay: {hist_replay_cnt} · No data: {no_data_cnt}",
                tone="medium" if stale_cnt > 0 else "low",
            )
        with b4:
            render_metric_card(
                "Active Alerts",
                str(active_alerts),
                f"Total stored readings: {overview.get('total_readings', 0)}",
                tone="high" if active_alerts > 0 else "low",
            )

        if not motors:
            st.markdown("")
            render_empty_state(
                "No Motors Registered Yet",
                "Start by registering a new or existing motor in Motor Management & Passport, or run the simulator.",
                action_label="Register Motor",
                target_page="pages/7_Motor_Management_Passport.py",
                button_key="overview_empty_reg_btn",
            )
            return

        st.markdown("### Fleet Monitoring Cards")
        f1, f2 = st.columns([1, 2])
        with f1:
            include_inactive = st.checkbox("Show inactive motors", value=True, key="ov_show_inactive")
        with f2:
            risk_filter = st.multiselect(
                "Filter by risk status",
                options=["HIGH", "MEDIUM", "LOW", "NO_DATA"],
                default=["HIGH", "MEDIUM", "LOW", "NO_DATA"],
                key="ov_risk_filter",
            )

        filtered_motors = [
            m
            for m in motors
            if (include_inactive or m.get("is_active"))
            and ((m.get("latest_risk_category") or "NO_DATA") in risk_filter)
        ]
        render_motor_cards(
            filtered_motors,
            columns_per_row=3,
            view_motor_target="pages/2_Motor_Explorer.py",
            stale_threshold_s=int(st.session_state.get("stale_threshold_s", 120)),
        )

        # Additional visuals (strictly from actual backend data)
        st.markdown("### Fleet Health & Condition Analytics")
        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(build_fleet_risk_chart(overview), width="stretch")
        with c_right:
            st.plotly_chart(build_condition_distribution_chart(motors), width="stretch")

        # Fetch real recent activity & trend across up to 12 active motors (bounded to avoid backend flooding)
        recent_events: list[dict] = []
        trend_traces: list[tuple[str, pd.DataFrame]] = []
        for m in motors[:12]:
            mid = str(m["motor_id"])
            try:
                hist = client.get_motor_history(mid, limit=20, offset=0)
                items = list(hist.get("items") or [])
                if items:
                    df_m = history_records_to_dataframe(items)
                    if not df_m.empty:
                        trend_traces.append((mid, df_m))
                    for item in items[:5]:
                        recent_events.append(item)
            except APIClientError:
                pass

        t_col, a_col = st.columns([1.3, 1.0])
        with t_col:
            st.markdown("#### Fleet Health Trend (Actual Stored Readings)")
            if trend_traces:
                fig_health = go.Figure()
                for mid, df_m in trend_traces:
                    fig_health.add_trace(
                        go.Scatter(
                            x=df_m["timestamp"],
                            y=df_m["health_index"],
                            mode="lines+markers",
                            name=mid,
                        )
                    )
                fig_health.add_hline(y=75.0, line_dash="dash", line_color=THEME_COLORS["medium"])
                fig_health.add_hline(y=30.0, line_dash="dash", line_color=THEME_COLORS["high"])
                fig_health.update_layout(
                    template="plotly_dark",
                    paper_bgcolor=THEME_COLORS["bg_surface"],
                    plot_bgcolor=THEME_COLORS["bg_surface"],
                    yaxis=dict(title="Health Index (0–100)", range=[-5, 105], gridcolor=THEME_COLORS["border"]),
                    xaxis=dict(gridcolor=THEME_COLORS["border"]),
                    margin=dict(l=40, r=20, t=25, b=35),
                    height=320,
                )
                st.plotly_chart(fig_health, width="stretch")
            else:
                st.info("No historical health readings stored yet.")

        with a_col:
            st.markdown("#### Recent Alerts & Latest Monitoring Activity")
            alert_rows = [
                e
                for e in recent_events
                if e.get("risk_category") in ("MEDIUM", "HIGH")
                or e.get("final_status") not in ("NORMAL", "STOPPED", None)
                or e.get("anomaly_status") == "ANOMALY"
            ]
            alert_rows.sort(key=lambda r: str(r.get("timestamp", "")), reverse=True)
            display_rows = alert_rows[:8] if alert_rows else sorted(recent_events, key=lambda r: str(r.get("timestamp", "")), reverse=True)[:8]
            if display_rows:
                act_df = pd.DataFrame(
                    [
                        {
                            "Motor": r.get("motor_id"),
                            "Status": r.get("final_status"),
                            "Risk": r.get("risk_category"),
                            "Source": r.get("source"),
                            "Time (UTC)": r.get("timestamp"),
                        }
                        for r in display_rows
                    ]
                )
                st.dataframe(act_df, width="stretch", hide_index=True)
            else:
                st.info("No monitoring events or alerts recorded yet.")

        if view_mode == VIEW_MODE_TECHNICAL:
            with st.expander("Technical Fleet Summary Table", expanded=False):
                tech_df = pd.DataFrame(
                    [
                        {
                            "Motor ID": m.get("motor_id"),
                            "Plain Summary": describe_motor_condition_plain_english(m),
                            "Calibration": m.get("calibration_status"),
                            "Verification": m.get("verification_status"),
                            "RF Class": m.get("latest_predicted_class"),
                            "Confidence": m.get("latest_confidence"),
                            "Anomaly": m.get("latest_anomaly_status"),
                            "Health": m.get("latest_health_index"),
                            "Risk Score": m.get("latest_risk_score"),
                        }
                        for m in motors
                    ]
                )
                st.dataframe(tech_df, width="stretch", hide_index=True)

        render_ai_vs_confirmed_notice()

    _render_overview_body()


if __name__ == "__main__":
    main()
