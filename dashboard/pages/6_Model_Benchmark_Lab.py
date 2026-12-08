"""Page 6: Model Benchmark Lab — Historical CWRU, Paderborn, and Main PredictX AI Model overview."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.components.benchmarks import (
    render_cwru_benchmark_tab,
    render_main_model_tab,
    render_paderborn_benchmark_tab,
)
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_page_header,
)
from dashboard.config import APP_TITLE


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Model Benchmark Lab | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    client, _, _ = render_sidebar()
    view_mode = st.session_state.get("view_mode", "Engineer View")

    render_page_header(
        "Model Benchmark Lab",
        "Separate public bearing benchmarks (CWRU 23-feature & Paderborn 77-feature) vs Main Deployed 8-Feature Random Forest.",
        view_mode=view_mode,
    )

    health = client.check_health()
    tab_cwru, tab_pb, tab_main = st.tabs(
        [
            "Tab A · CWRU Dataset",
            "Tab B · Paderborn Dataset",
            "Tab C · Main PredictX AI Model",
        ]
    )

    with tab_cwru:
        render_cwru_benchmark_tab()

    with tab_pb:
        render_paderborn_benchmark_tab()

    with tab_main:
        render_main_model_tab(health.payload if health.reachable else None)


if __name__ == "__main__":
    main()
