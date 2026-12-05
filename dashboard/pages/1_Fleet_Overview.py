"""Page 1: Fleet Overview — KPI summary, risk distribution, and dynamic motor cards."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.charts import build_fleet_risk_chart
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
        page_title=f"Fleet Overview | {APP_TITLE}",
        page_icon=":factory:",
        layout="wide",
    )
    apply_industrial_theme()
    client, refresh_seconds, _ = render_sidebar()
    render_page_header(
        "Fleet Overview",
        f"{APP_SUBTITLE} · Live fleet summary via GET /api/v1/overview (arbitrary motor counts).",
    )

    @st.fragment(run_every=refresh_seconds)
    def _render_overview_body() -> None:
        try:
            overview = client.get_overview()
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        total_motors = int(overview.get("total_registered_motors", 0))
        active_motors = int(overview.get("active_motors", 0))
        low_risk = int(overview.get("low_risk_motor_count", 0))
        med_risk = int(overview.get("medium_risk_motor_count", 0))
        high_risk = int(overview.get("high_risk_motor_count", 0))
        ready_baselines = int(overview.get("ready_motor_count", 0))
        calibrating_baselines = int(overview.get("calibrating_motor_count", 0))
        motors = list(overview.get("motors") or [])

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_metric_card(
                "Total Registered",
                str(total_motors),
                f"Readings stored: {overview.get('total_readings', 0)}",
                tone="accent",
            )
        with c2:
            render_metric_card(
                "Active Motors",
                str(active_motors),
                f"Inactive: {overview.get('inactive_motors', 0)}",
                tone="accent",
            )
        with c3:
            render_metric_card(
                "Healthy (Low Risk)",
                str(low_risk),
                f"Baselines READY: {ready_baselines}",
                tone="low",
            )
        with c4:
            render_metric_card(
                "Medium Risk",
                str(med_risk),
                f"Calibrating: {calibrating_baselines}",
                tone="medium",
            )
        with c5:
            render_metric_card(
                "High Risk",
                str(high_risk),
                "Requires attention" if high_risk > 0 else "None flagged",
                tone="high" if high_risk > 0 else "neutral",
            )

        st.markdown("### Fleet Health Summary")
        left_col, right_col = st.columns([1.2, 1.8])
        with left_col:
            st.plotly_chart(build_fleet_risk_chart(overview), width="stretch")
        with right_col:
            if motors:
                summary_df = pd.DataFrame(
                    [
                        {
                            "Motor ID": m.get("motor_id"),
                            "Name": m.get("name"),
                            "Active": "Yes" if m.get("is_active") else "No",
                            "Baseline": f"{m.get('calibration_status')} ({m.get('sample_count', 0)})",
                            "Source": m.get("latest_source") or "—",
                            "RF Class": m.get("latest_predicted_class") or "—",
                            "Confirmed Status": m.get("latest_final_status") or "—",
                            "Health": m.get("latest_health_index"),
                            "Risk": m.get("latest_risk_category") or "NO_DATA",
                            "Risk Score": m.get("latest_risk_score"),
                        }
                        for m in motors
                    ]
                )
                st.dataframe(summary_df, width="stretch", hide_index=True)
            else:
                st.info("No registered motors returned by backend.")

        st.markdown("### Dynamic Motor Cards")
        filter_col1, filter_col2 = st.columns([1, 2])
        with filter_col1:
            show_inactive = st.checkbox("Include inactive motors", value=True)
        with filter_col2:
            risk_filter = st.multiselect(
                "Filter by risk category",
                options=["HIGH", "MEDIUM", "LOW", "NO_DATA"],
                default=["HIGH", "MEDIUM", "LOW", "NO_DATA"],
            )

        filtered = []
        for m in motors:
            if not show_inactive and not m.get("is_active"):
                continue
            rcat = m.get("latest_risk_category") or "NO_DATA"
            if rcat in risk_filter:
                filtered.append(m)

        render_motor_cards(filtered, columns_per_row=3)
        render_ai_vs_confirmed_notice()

    _render_overview_body()


if __name__ == "__main__":
    main()
