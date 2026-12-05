"""Page 4: Historical Analytics — Paginated & time-filtered Plotly trends across sensors & risks."""

from __future__ import annotations

import sys
from datetime import datetime, time, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.charts import (
    build_current_chart,
    build_fault_occurrence_chart,
    build_health_trend_chart,
    build_risk_trend_chart,
    build_rpm_chart,
    build_temperature_chart,
    build_vibration_chart,
    history_records_to_dataframe,
)
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_backend_error,
    render_metric_card,
    render_page_header,
)
from dashboard.config import APP_TITLE


def main() -> None:
    st.set_page_config(
        page_title=f"Historical Analytics | {APP_TITLE}",
        page_icon=":chart_with_upwards_trend:",
        layout="wide",
    )
    apply_industrial_theme()
    client, refresh_seconds, _ = render_sidebar()
    render_page_header(
        "Historical Analytics",
        "Interactive Plotly trends queried from FastAPI pagination & UTC time filters.",
    )

    try:
        listing = client.list_motors(limit=500)
    except APIClientError as exc:
        render_backend_error(exc, client.base_url)
        return

    motors = list(listing.get("motors") or [])
    if not motors:
        st.info("No registered motors found. Register a motor first to view history.")
        return

    f1, f2, f3, f4, f5 = st.columns([1.4, 1.0, 1.0, 1.0, 0.9])
    with f1:
        selected_id = st.selectbox("Motor", options=[m["motor_id"] for m in motors])
    with f2:
        source_filter = st.selectbox("Source Filter", options=["ALL", "HARDWARE", "SIMULATED"])
    with f3:
        use_time_filter = st.checkbox("Filter by UTC Date Range", value=False)
    with f4:
        page_size = st.selectbox("Page Size", options=[25, 50, 100, 200], index=2)
    with f5:
        page_num = st.number_input("Page #", min_value=1, value=1, step=1)

    start_iso: str | None = None
    end_iso: str | None = None
    if use_time_filter:
        d1, d2 = st.columns(2)
        today_utc = datetime.now(timezone.utc).date()
        with d1:
            start_date = st.date_input("Start Date (UTC)", value=today_utc)
        with d2:
            end_date = st.date_input("End Date (UTC)", value=today_utc)
        if start_date > end_date:
            st.error("Start Date must be earlier than or equal to End Date.")
            return
        start_iso = datetime.combine(start_date, time.min, tzinfo=timezone.utc).isoformat()
        end_iso = datetime.combine(end_date, time.max, tzinfo=timezone.utc).isoformat()

    offset = (int(page_num) - 1) * int(page_size)
    motor_detail = next((m for m in motors if m["motor_id"] == selected_id), {})
    cfg = motor_detail.get("configuration") or {}

    @st.fragment(run_every=refresh_seconds)
    def _render_analytics_body() -> None:
        try:
            hist = client.get_motor_history(
                selected_id,
                limit=int(page_size),
                offset=int(offset),
                start_time=start_iso,
                end_time=end_iso,
                source=None if source_filter == "ALL" else source_filter,
            )
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        total = int(hist.get("total", 0))
        items = list(hist.get("items") or [])

        k1, k2, k3 = st.columns(3)
        with k1:
            render_metric_card("Matching Records", str(total), f"Page {page_num} · Showing {len(items)}", tone="accent")
        with k2:
            render_metric_card("Motor State", "ACTIVE" if motor_detail.get("is_active") else "INACTIVE", f"Baseline: {motor_detail.get('calibration_status')}", tone="neutral")
        with k3:
            render_metric_card("Source Filter", source_filter, "Paginated FastAPI HTTP query", tone="accent")

        if not items:
            st.warning(
                f"No historical telemetry matches motor `{selected_id}` for the selected page/time filter."
            )
            return

        df = history_records_to_dataframe(items)

        row1_l, row1_r = st.columns(2)
        with row1_l:
            st.plotly_chart(
                build_temperature_chart(df, temp_threshold_c=float(cfg.get("temperature_threshold_c", 60.0))),
                width="stretch",
            )
        with row1_r:
            st.plotly_chart(
                build_current_chart(df, current_threshold_a=float(cfg.get("current_rms_threshold", 0.25))),
                width="stretch",
            )

        row2_l, row2_r = st.columns(2)
        with row2_l:
            st.plotly_chart(
                build_vibration_chart(df, vib_std_threshold=float(cfg.get("vib_std_threshold", 0.35))),
                width="stretch",
            )
        with row2_r:
            st.plotly_chart(build_rpm_chart(df), width="stretch")

        row3_l, row3_r = st.columns(2)
        with row3_l:
            st.plotly_chart(build_health_trend_chart(df), width="stretch")
        with row3_r:
            st.plotly_chart(build_risk_trend_chart(df), width="stretch")

        st.plotly_chart(build_fault_occurrence_chart(df), width="stretch")

    _render_analytics_body()


if __name__ == "__main__":
    main()
