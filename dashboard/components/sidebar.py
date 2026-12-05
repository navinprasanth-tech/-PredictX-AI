"""Shared sidebar with branding, backend connection health, and controlled refresh."""

from __future__ import annotations

import streamlit as st

from dashboard.api_client import PredictXAPIClient
from dashboard.components.status_indicators import status_badge_html
from dashboard.config import (
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_BACKEND_URL,
    DEFAULT_TIMEOUT_SECONDS,
    REFRESH_OPTIONS_SECONDS,
)


def render_sidebar() -> tuple[PredictXAPIClient, int | None, bool]:
    """Render sidebar controls and return ``(api_client, refresh_seconds, manual_refresh)``."""
    if "backend_url" not in st.session_state:
        st.session_state["backend_url"] = DEFAULT_BACKEND_URL
    if "request_timeout_s" not in st.session_state:
        st.session_state["request_timeout_s"] = DEFAULT_TIMEOUT_SECONDS
    if "refresh_label" not in st.session_state:
        st.session_state["refresh_label"] = "Manual only"

    with st.sidebar:
        st.markdown(f"### {APP_TITLE}")
        st.caption(APP_SUBTITLE)
        st.divider()

        st.markdown("#### Backend Connection")
        url_input = st.text_input(
            "FastAPI Base URL",
            value=st.session_state["backend_url"],
            help="HTTP endpoint of the running PredictX AI FastAPI backend.",
        )
        timeout_input = st.number_input(
            "Timeout (seconds)",
            min_value=1.0,
            max_value=30.0,
            value=float(st.session_state["request_timeout_s"]),
            step=1.0,
        )

        cleaned_url = (url_input or DEFAULT_BACKEND_URL).strip().rstrip("/")
        if cleaned_url.startswith(("http://", "https://")):
            st.session_state["backend_url"] = cleaned_url
        else:
            st.warning("URL must start with http:// or https://; keeping previous valid URL.")
            cleaned_url = st.session_state["backend_url"]
        st.session_state["request_timeout_s"] = float(timeout_input)

        client = PredictXAPIClient(cleaned_url, timeout_seconds=float(timeout_input))
        health = client.check_health()

        if not health.reachable:
            st.error("Backend Status: OFFLINE")
            st.caption(health.error or "No response from FastAPI server.")
        elif health.http_status == 200 and health.payload:
            st.success("Backend Status: READY")
            p = health.payload
            st.markdown(
                f"{status_badge_html('READY')} "
                f"Model: `{p.get('model_status', 'UNKNOWN')}` · "
                f"Motors: `{p.get('total_registered_motors', 0)}`",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Isolation Forest: `{'FITTED' if p.get('isolation_forest_fitted') else 'PENDING CALIBRATION'}` · "
                f"Ready baselines: `{p.get('ready_baseline_motors', 0)}`"
            )
        else:
            st.warning(f"Backend Status: NOT READY (HTTP {health.http_status})")
            if health.error:
                st.caption(health.error)

        st.divider()
        st.markdown("#### Data Refresh Control")
        refresh_clicked = st.button("Refresh Now", width="stretch")
        refresh_label = st.selectbox(
            "Auto-Refresh Cadence",
            options=list(REFRESH_OPTIONS_SECONDS.keys()),
            index=list(REFRESH_OPTIONS_SECONDS.keys()).index(st.session_state["refresh_label"]),
            help="Minimum 5s cadence prevents flooding the FastAPI backend.",
        )
        st.session_state["refresh_label"] = refresh_label
        refresh_seconds = REFRESH_OPTIONS_SECONDS[refresh_label]
        if refresh_seconds is not None:
            st.caption(f"Periodic HTTP poll active: every {refresh_seconds}s")

        st.divider()
        st.caption("Local HTTP client only · Never accesses SQLite directly.")

    return client, refresh_seconds, refresh_clicked
