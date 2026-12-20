"""PredictX AI simplified command centre entrypoint (`streamlit run dashboard/app.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.components.status_indicators import apply_industrial_theme
from dashboard.config import APP_SUBTITLE, APP_TITLE


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_TITLE} | {APP_SUBTITLE}",
        page_icon=":gear:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_industrial_theme()

    pages = {
        "PredictX AI": [
            st.Page(
                "pages/0_Live_Monitor.py",
                title="Live Monitor",
                icon=":material/sensors:",
                default=True,
            ),
            st.Page(
                "pages/add_motor.py",
                title="Add Motor",
                icon=":material/add_circle:",
            ),
            st.Page(
                "pages/manual_test.py",
                title="Manual Test",
                icon=":material/tune:",
            ),
        ],
        "Research & Benchmarks": [
            st.Page(
                "pages/dataset_model_insights.py",
                title="Dataset & Model Insights",
                icon=":material/insights:",
            ),
            st.Page(
                "pages/6_Model_Benchmark_Lab.py",
                title="Model Benchmark Lab",
                icon=":material/analytics:",
            ),
        ],
        "Advanced Tools": [
            st.Page(
                "pages/1_Operations_Overview.py",
                title="Operations Overview",
                icon=":material/monitoring:",
            ),
            st.Page(
                "pages/2_Motor_Explorer.py",
                title="Motor Explorer",
                icon=":material/precision_manufacturing:",
            ),
            st.Page(
                "pages/3_Health_and_Baseline.py",
                title="Health & Baseline",
                icon=":material/ssid_chart:",
            ),
            st.Page(
                "pages/4_Alerts_and_Maintenance.py",
                title="Alerts & Maintenance",
                icon=":material/notifications_active:",
            ),
            st.Page(
                "pages/7_Motor_Management_Passport.py",
                title="Motor Management & Passport",
                icon=":material/badge:",
            ),
            st.Page(
                "pages/8_System_and_Sensor_Monitoring.py",
                title="System & Sensor Monitoring",
                icon=":material/dns:",
            ),
            st.Page(
                "pages/5_Simulation_Lab.py",
                title="Classic Simulation Lab",
                icon=":material/science:",
            ),
        ],
    }
    nav = st.navigation(pages, position="sidebar", expanded=5)
    nav.run()


if __name__ == "__main__":
    main()
