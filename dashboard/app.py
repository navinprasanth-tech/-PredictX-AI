"""PredictX AI Streamlit Command Center entrypoint (`streamlit run dashboard/app.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.motor_cards import render_motor_cards
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_ai_vs_confirmed_notice,
    render_backend_error,
    render_metric_card,
    render_page_header,
)
from dashboard.config import APP_SUBTITLE, APP_TITLE


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_TITLE} | {APP_SUBTITLE}",
        page_icon=":gear:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_industrial_theme()
    client, refresh_seconds, _ = render_sidebar()
    render_page_header(
        "Operations Command Center",
        "Real-time HTTP interface to FastAPI fault classification, baseline calibration, anomaly detection, and risk triage.",
    )

    # Navigation shortcuts across pages
    nav_cols = st.columns(6)
    with nav_cols[0]:
        st.page_link("pages/1_Fleet_Overview.py", label="1. Fleet Overview", width="stretch")
    with nav_cols[1]:
        st.page_link("pages/2_Motor_Management.py", label="2. Motor Management", width="stretch")
    with nav_cols[2]:
        st.page_link("pages/3_Motor_Diagnostics.py", label="3. Motor Diagnostics", width="stretch")
    with nav_cols[3]:
        st.page_link("pages/4_Historical_Analytics.py", label="4. Historical Analytics", width="stretch")
    with nav_cols[4]:
        st.page_link(
            "pages/5_Maintenance_Recommendations.py",
            label="5. Maintenance",
            width="stretch",
        )
    with nav_cols[5]:
        st.page_link("pages/6_Simulation_Lab.py", label="6. Simulation Lab", width="stretch")

    @st.fragment(run_every=refresh_seconds)
    def _render_command_summary() -> None:
        health = client.check_health()
        if not health.reachable:
            st.error(
                f"**FastAPI Backend Offline** (`{client.base_url}`)\n\n"
                f"{health.error or 'Connection failed.'}\n\n"
                "Launch backend:\n"
                "```\npython -m uvicorn backend.main:app --host 127.0.0.1 --port 8000\n```"
            )
            return

        if health.http_status == 503:
            st.warning(
                f"**ML Model Not Ready (HTTP 503):** {(health.payload or {}).get('model_error') or 'Check model artifact.'}"
            )

        try:
            overview = client.get_overview()
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_metric_card(
                "Registered Motors",
                str(overview.get("total_registered_motors", 0)),
                f"Active: {overview.get('active_motors', 0)} · Inactive: {overview.get('inactive_motors', 0)}",
                tone="accent",
            )
        with k2:
            render_metric_card(
                "Healthy (Low Risk)",
                str(overview.get("low_risk_motor_count", 0)),
                f"Baselines Ready: {overview.get('ready_motor_count', 0)}",
                tone="low",
            )
        with k3:
            render_metric_card(
                "Medium Risk",
                str(overview.get("medium_risk_motor_count", 0)),
                f"Calibrating: {overview.get('calibrating_motor_count', 0)}",
                tone="medium",
            )
        with k4:
            high_cnt = int(overview.get("high_risk_motor_count", 0))
            render_metric_card(
                "High Risk",
                str(high_cnt),
                "Immediate inspection queue" if high_cnt > 0 else "No critical motors",
                tone="high" if high_cnt > 0 else "neutral",
            )
        with k5:
            render_metric_card(
                "Total Readings",
                str(overview.get("total_readings", 0)),
                f"RF Model: {'READY' if overview.get('model_ready') else 'UNAVAILABLE'}",
                tone="low" if overview.get("model_ready") else "high",
            )

        st.markdown("### Active Fleet Snapshot")
        render_motor_cards(overview.get("motors", []), columns_per_row=3)
        render_ai_vs_confirmed_notice()

    _render_command_summary()


if __name__ == "__main__":
    main()
