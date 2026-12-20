"""Global sidebar: branding, Engineer/Technical View switcher, backend status, and refresh."""

from __future__ import annotations

import streamlit as st

from dashboard.api_client import PredictXAPIClient
from dashboard.components.status_indicators import status_badge_html
from dashboard.config import (
    APP_SUBTITLE,
    APP_TITLE,
    DEFAULT_BACKEND_URL,
    DEFAULT_STALE_THRESHOLD_SECONDS,
    DEFAULT_TIMEOUT_SECONDS,
    REFRESH_OPTIONS_SECONDS,
    VIEW_MODE_ENGINEER,
    VIEW_MODE_TECHNICAL,
)


def render_sidebar(*, compact: bool = False) -> tuple[PredictXAPIClient, int | None, bool]:
    """Render shared sidebar controls and return ``(api_client, refresh_seconds, manual_refresh)``."""
    if "backend_url" not in st.session_state:
        st.session_state["backend_url"] = DEFAULT_BACKEND_URL
    if "request_timeout_s" not in st.session_state:
        st.session_state["request_timeout_s"] = DEFAULT_TIMEOUT_SECONDS
    if "refresh_label" not in st.session_state:
        st.session_state["refresh_label"] = "Manual only"
    if "view_mode" not in st.session_state:
        st.session_state["view_mode"] = VIEW_MODE_ENGINEER
    if "stale_threshold_s" not in st.session_state:
        st.session_state["stale_threshold_s"] = DEFAULT_STALE_THRESHOLD_SECONDS

    refresh_clicked = False
    refresh_seconds: int | None = None

    with st.sidebar:
        st.markdown(f"### {APP_TITLE}")
        st.caption(APP_SUBTITLE)
        st.divider()

        if compact:
            cleaned_url = st.session_state["backend_url"]
            timeout_val = float(st.session_state["request_timeout_s"])

            with st.expander("Connection & View Settings", expanded=False):
                view_mode = st.radio(
                    "Operator Perspective",
                    options=[VIEW_MODE_ENGINEER, VIEW_MODE_TECHNICAL],
                    index=0 if st.session_state["view_mode"] == VIEW_MODE_ENGINEER else 1,
                    key="sidebar_view_mode_radio",
                    help="Engineer View focuses on plain-English status and actions; Technical View reveals ML internals.",
                )
                st.session_state["view_mode"] = view_mode
                url_input = st.text_input(
                    "FastAPI Base URL",
                    value=cleaned_url,
                    key="compact_backend_url_input",
                    help="HTTP endpoint of the running PredictX AI FastAPI backend.",
                )
                timeout_input = st.number_input(
                    "Timeout (seconds)",
                    min_value=1.0,
                    max_value=30.0,
                    value=timeout_val,
                    step=1.0,
                    key="compact_timeout_input",
                )
                cand_url = (url_input or DEFAULT_BACKEND_URL).strip().rstrip("/")
                if cand_url.startswith(("http://", "https://")):
                    cleaned_url = cand_url
                    st.session_state["backend_url"] = cleaned_url
                else:
                    st.warning("URL must start with http:// or https://.")
                timeout_val = float(timeout_input)
                st.session_state["request_timeout_s"] = timeout_val

            client = PredictXAPIClient(cleaned_url, timeout_seconds=timeout_val)
            health = client.check_health()
            st.session_state["last_health_check"] = health

            if not health.reachable:
                st.error("Backend: OFFLINE")
                st.caption(health.error or "Start FastAPI backend at 127.0.0.1:8000.")
            elif health.http_status == 200 and health.payload:
                p = health.payload
                st.success("Backend: CONNECTED")
                st.caption(
                    f"Model: `{p.get('model_status', 'READY')}` · "
                    f"Motors: `{p.get('total_registered_motors', 0)}`"
                )
            else:
                st.warning(f"Backend: NOT READY (HTTP {health.http_status})")
                if health.error:
                    st.caption(health.error)
            return client, None, False

        st.markdown("#### Display Mode")
        view_mode = st.radio(
            "Operator Perspective",
            options=[VIEW_MODE_ENGINEER, VIEW_MODE_TECHNICAL],
            index=0 if st.session_state["view_mode"] == VIEW_MODE_ENGINEER else 1,
            key="sidebar_view_mode_radio",
            help="Engineer View focuses on plain-English status and actions; Technical View reveals ML internals.",
        )
        st.session_state["view_mode"] = view_mode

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
        st.session_state["last_health_check"] = health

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
                f"Anomaly IF: `{'FITTED' if p.get('isolation_forest_fitted') else 'PENDING'}` · "
                f"Ready Baselines: `{p.get('ready_baseline_motors', 0)}`"
            )
        else:
            st.warning(f"Backend Status: NOT READY (HTTP {health.http_status})")
            if health.error:
                st.caption(health.error)

        st.divider()
        st.markdown("#### Refresh Control")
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
            st.caption(f"Controlled HTTP poll: every {refresh_seconds}s")

    return client, refresh_seconds, refresh_clicked
