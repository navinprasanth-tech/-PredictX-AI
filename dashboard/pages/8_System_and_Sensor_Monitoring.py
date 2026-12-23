"""Page 8: System & Sensor Monitoring — Data freshness, reliability, and ESP32-S3 readiness."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.explain_quality import render_sensor_quality_section
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    evaluate_data_freshness,
    render_backend_error,
    render_metric_card,
    render_page_header,
)
from dashboard.config import (
    APP_TITLE,
    DEFAULT_STALE_THRESHOLD_SECONDS,
    PLANNED_ESP32_SENSOR_STACK,
)


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"System & Sensor Monitoring | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    client, refresh_seconds, _ = render_sidebar()
    view_mode = st.session_state.get("view_mode", "Engineer View")

    render_page_header(
        "System & Sensor Monitoring",
        "Data source transparency (SIMULATED vs HARDWARE), freshness / stale checks, and future ESP32-S3 integration interface.",
        view_mode=view_mode,
    )

    st.info(
        "**Hardware Connectivity Notice:** No physical ESP32-S3 hardware is connected in this deployment. "
        "Any motor receiving `source=SIMULATED` data is explicitly labeled synthetic and never claimed as live hardware."
    )

    stale_s = st.number_input(
        "Stale Data Warning Threshold (seconds)",
        min_value=10,
        max_value=86400,
        value=int(st.session_state.get("stale_threshold_s", DEFAULT_STALE_THRESHOLD_SECONDS)),
        step=30,
        key="sys_stale_threshold_input",
    )
    st.session_state["stale_threshold_s"] = int(stale_s)

    @st.fragment(run_every=refresh_seconds)
    def _render_sys_body() -> None:
        health = client.check_health()
        try:
            overview = client.get_overview()
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        motors = list(overview.get("motors") or [])
        h_payload = health.payload or {}
        hw_count = sum(1 for m in motors if m.get("latest_source") == "HARDWARE")
        sim_count = sum(1 for m in motors if m.get("latest_source") == "SIMULATED")

        stale_cnt = 0
        hist_cnt = 0
        missing_cnt = 0
        err_cnt = 0
        sensor_rows = []
        for m in motors:
            ts = m.get("latest_timestamp")
            final_st = m.get("latest_final_status")
            sensor_valid = final_st != "SENSOR_ERROR"
            is_hist = bool(m.get("latest_is_historical_replay", False))
            fresh = evaluate_data_freshness(
                ts,
                stale_threshold_seconds=int(stale_s),
                sensor_valid=sensor_valid,
                is_historical_replay=is_hist,
            )
            if fresh["status"] == "STALE":
                stale_cnt += 1
            elif fresh["status"] == "HISTORICAL_REPLAY":
                hist_cnt += 1
            elif fresh["status"] == "MISSING":
                missing_cnt += 1
            elif fresh["status"] == "INVALID":
                err_cnt += 1

            sensor_rows.append(
                {
                    "Motor ID": m.get("motor_id"),
                    "Active": "Yes" if m.get("is_active") else "No",
                    "Data Source": m.get("latest_source") or "UNKNOWN / NOT PROVIDED",
                    "Last Reading (UTC)": ts or "None",
                    "Freshness / Replay State": fresh["label"],
                    "Sensor Validity": "ERROR" if not sensor_valid else ("NO DATA" if ts is None else "VALID"),
                    "Baseline Verification": m.get("verification_status", "NOT_CALIBRATED"),
                }
            )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_metric_card("Backend & ML API", str(h_payload.get("status", "UNKNOWN")), f"DB Ready: {h_payload.get('database_ready', False)} · RF Ready: {h_payload.get('model_ready', False)}", tone="low" if h_payload.get("model_ready") else "high")
        with k2:
            render_metric_card("Hardware Sources", str(hw_count), f"Simulated sources: {sim_count}", tone="accent")
        with k3:
            render_metric_card("Stale / Missing / Replay", f"{stale_cnt} / {missing_cnt} / {hist_cnt}", f"Stale threshold: {stale_s}s", tone="medium" if (stale_cnt + missing_cnt) > 0 else "low")
        with k4:
            render_metric_card("Sensor Errors", str(err_cnt), "SENSOR_ERROR readings flagged", tone="high" if err_cnt > 0 else "low")

        st.markdown("### Fleet Sensor Connectivity & Freshness")
        if sensor_rows:
            st.dataframe(pd.DataFrame(sensor_rows), width="stretch", hide_index=True)
        else:
            st.info("No registered motors to monitor.")

        if motors:
            st.markdown("### B. Motor Sensor Data Quality & Rejected-Reading Log")
            q_mid = st.selectbox(
                "Inspect Data Quality Events for Motor",
                options=[str(m["motor_id"]) for m in motors],
                key="sys_quality_motor_select",
            )
            try:
                q_hist = client.get_motor_quality(q_mid, limit=30)
                render_sensor_quality_section(
                    (q_hist.get("events") or [None])[0],
                    quality_history=q_hist,
                    key_prefix="sys_qual",
                )
            except APIClientError as exc:
                render_backend_error(exc, client.base_url)

        st.divider()
        st.markdown("### Planned ESP32-S3 Edge Sensor Architecture (Prototype Specification — Not Connected)")
        st.caption(
            "Target Pipeline: `ESP32-S3 -> Wi-Fi -> FastAPI -> AI Engine -> SQLite -> Streamlit Dashboard`. "
            "Edge gateways should buffer sensor windows and transmit periodic batch payloads (e.g., ~2 s target, configurable & subject to hardware validation)—never one HTTP request per 100 Hz sample."
        )
        st.dataframe(pd.DataFrame(PLANNED_ESP32_SENSOR_STACK), width="stretch", hide_index=True)

        with st.expander("Expected Hardware HTTP Payload Contracts (FastAPI Endpoints)", expanded=False):
            st.markdown(
                "**Option A — Raw Window Submission (`POST /api/v1/motors/{motor_id}/readings`):**\n"
                "- Required: `150` vibration samples (`1D` or `150x3`), `500` current samples, scalar `rpm`, scalar `temp_c`, `source=\"HARDWARE\"`.\n\n"
                "**Option B — Edge-Extracted 8-Feature Submission (`POST /api/v1/motors/{motor_id}/readings/features`):**\n"
                "```json\n"
                "{\n"
                '  "vib_rms": 9.03, "vib_mean": 9.02, "vib_std": 0.18,\n'
                '  "current_rms": 0.22, "current_mean": 0.17, "current_std": 0.13,\n'
                '  "rpm": 1332.0, "temp_c": 38.5,\n'
                '  "source": "HARDWARE"\n'
                "}\n"
                "```\n"
                "See [`HARDWARE_INTEGRATION_GUIDE.md`](HARDWARE_INTEGRATION_GUIDE.md) for full details."
            )

    _render_sys_body()


if __name__ == "__main__":
    main()
