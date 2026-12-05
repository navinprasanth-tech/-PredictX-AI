"""Page 2: Motor Management — Registration, activation/deactivation, config, and baseline status."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_backend_error,
    render_metric_card,
    render_page_header,
    status_badge_html,
)
from dashboard.config import APP_TITLE


def main() -> None:
    st.set_page_config(
        page_title=f"Motor Management | {APP_TITLE}",
        page_icon=":wrench:",
        layout="wide",
    )
    apply_industrial_theme()
    client, _, _ = render_sidebar()
    render_page_header(
        "Motor Management & Baseline Calibration",
        "Register arbitrary motors, toggle active monitoring state, inspect per-motor thresholds, and manage healthy baselines via FastAPI.",
    )

    tab_dir, tab_reg = st.tabs(["Registered Motors & Baselines", "Register New Motor"])

    with tab_reg:
        st.markdown("#### Register Arbitrary Motor")
        with st.form("register_motor_form", clear_on_submit=False):
            r_col1, r_col2 = st.columns(2)
            with r_col1:
                new_motor_id = st.text_input("Motor ID *", key="reg_motor_id", placeholder="e.g. conveyor_north_05")
                new_name = st.text_input("Display Name", key="reg_motor_name", placeholder="e.g. North Line Conveyor 5")
                new_desc = st.text_area("Description", key="reg_motor_desc", placeholder="Location, drive rating, duty cycle...")
                new_active = st.checkbox("Active immediately", key="reg_motor_active", value=True)
            with r_col2:
                vib_thresh = st.number_input("Vibration Std Threshold (m/s²)", min_value=0.05, max_value=20.0, value=0.35, step=0.05)
                curr_thresh = st.number_input("Current RMS Threshold (A)", min_value=0.05, max_value=200.0, value=0.25, step=0.05)
                temp_thresh = st.number_input("Temperature Threshold (°C)", min_value=10.0, max_value=125.0, value=60.0, step=1.0)
                min_cal = st.number_input("Baseline Min Healthy Samples", min_value=3, max_value=200, value=20, step=1)

            submitted = st.form_submit_button("Register Motor", type="primary")
            if submitted:
                cleaned_id = new_motor_id.strip()
                if not cleaned_id:
                    st.error("Motor ID cannot be empty.")
                else:
                    payload = {
                        "motor_id": cleaned_id,
                        "name": new_name.strip() or cleaned_id,
                        "description": new_desc.strip(),
                        "is_active": bool(new_active),
                        "configuration": {
                            "vib_std_threshold": float(vib_thresh),
                            "current_rms_threshold": float(curr_thresh),
                            "temperature_threshold_c": float(temp_thresh),
                            "baseline_min_samples": int(min_cal),
                        },
                    }
                    try:
                        created = client.register_motor(payload)
                        st.success(f"Registered motor `{created['motor_id']}` (status: {created['calibration_status']}).")
                    except APIClientError as exc:
                        render_backend_error(exc, client.base_url)

    with tab_dir:
        try:
            listing = client.list_motors(limit=500, offset=0)
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        motors = list(listing.get("motors") or [])
        st.caption(f"Total registered motors: **{listing.get('total', len(motors))}** (dynamically loaded from FastAPI)")

        if not motors:
            st.info("No motors registered yet. Use the **Register New Motor** tab above.")
            return

        table_df = pd.DataFrame(
            [
                {
                    "Motor ID": m.get("motor_id"),
                    "Name": m.get("name"),
                    "Active": bool(m.get("is_active")),
                    "Baseline Status": m.get("calibration_status"),
                    "Samples": m.get("sample_count", 0),
                    "Created (UTC)": m.get("created_at"),
                }
                for m in motors
            ]
        )
        st.dataframe(table_df, width="stretch", hide_index=True)

        selected_id = st.selectbox(
            "Select motor for inspection & lifecycle actions",
            options=[m["motor_id"] for m in motors],
        )

        try:
            detail = client.get_motor(selected_id)
            baseline = client.get_baseline(selected_id)
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        st.markdown(f"#### Motor Details · `{selected_id}`")
        st.markdown(
            f"{status_badge_html('ACTIVE' if detail.get('is_active') else 'INACTIVE')} "
            f"{status_badge_html(baseline.get('calibration_status'))}",
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        cfg = detail.get("configuration") or {}
        with m1:
            render_metric_card("Baseline Status", str(baseline.get("calibration_status")), f"{baseline.get('sample_count', 0)} / {baseline.get('min_samples', 20)} samples", tone="low" if baseline.get("calibration_status") == "READY" else "medium")
        with m2:
            render_metric_card("Vib Std Threshold", f"{float(cfg.get('vib_std_threshold', 0.35)):.2f} m/s²", "Health & monitoring cutoff", tone="accent")
        with m3:
            render_metric_card("Current Threshold", f"{float(cfg.get('current_rms_threshold', 0.25)):.2f} A", "Safety override threshold", tone="accent")
        with m4:
            render_metric_card("Temp Threshold", f"{float(cfg.get('temperature_threshold_c', 60.0)):.1f} °C", "Safety override threshold", tone="accent")

        act_col, cal_col = st.columns(2)
        with act_col:
            st.markdown("##### Activation & Configuration")
            current_active = bool(detail.get("is_active"))
            toggle_label = "Deactivate Motor" if current_active else "Activate Motor"
            st.caption("Deactivating stops live telemetry ingestion while preserving all historical readings and baselines.")
            if st.button(toggle_label, width="stretch"):
                try:
                    client.update_motor(selected_id, {"is_active": not current_active})
                    st.success(f"Updated `{selected_id}` active state to {not current_active}.")
                    st.rerun()
                except APIClientError as exc:
                    render_backend_error(exc, client.base_url)

            with st.form(f"update_cfg_{selected_id}"):
                edit_name = st.text_input("Name", value=str(detail.get("name", "")))
                edit_desc = st.text_input("Description", value=str(detail.get("description", "")))
                save_meta = st.form_submit_button("Save Metadata")
                if save_meta:
                    try:
                        client.update_motor(
                            selected_id,
                            {"name": edit_name.strip() or selected_id, "description": edit_desc.strip()},
                        )
                        st.success("Motor metadata updated.")
                        st.rerun()
                    except APIClientError as exc:
                        render_backend_error(exc, client.base_url)

        with cal_col:
            st.markdown("##### Baseline Calibration Controls")
            stats_obj = (baseline.get("baseline_statistics") or {}).get("stats")
            if stats_obj and baseline.get("calibration_status") == "READY":
                st.success("Robust per-motor healthy baseline is READY.")
                med_map = stats_obj.get("median") or {}
                mad_map = stats_obj.get("mad") or {}
                scale_map = stats_obj.get("scale") or {}
                stats_df = pd.DataFrame(
                    [
                        {
                            "Feature": feat,
                            "Median": med_map.get(feat),
                            "MAD": mad_map.get(feat),
                            "Scale": scale_map.get(feat),
                        }
                        for feat in med_map.keys()
                    ]
                )
                st.dataframe(stats_df, width="stretch", hide_index=True)
            else:
                st.warning(
                    f"Baseline is `{baseline.get('calibration_status')}` "
                    f"({baseline.get('sample_count', 0)}/{baseline.get('min_samples', 20)} confirmed healthy samples). "
                    "A `NORMAL` AI prediction alone never updates the baseline automatically."
                )

            with st.form(f"reset_baseline_{selected_id}"):
                confirm_healthy = st.checkbox(
                    "I explicitly confirm the motor is physically healthy and ready for clean baseline calibration",
                    value=False,
                )
                req_samples = st.number_input(
                    "Required Healthy Samples",
                    min_value=3,
                    max_value=500,
                    value=int(baseline.get("min_samples", 20)),
                )
                reset_btn = st.form_submit_button("Start / Reset Baseline Calibration")
                if reset_btn:
                    try:
                        resp = client.start_baseline(
                            selected_id,
                            {
                                "confirm_healthy": bool(confirm_healthy),
                                "min_samples": int(req_samples),
                                "reset_existing": True,
                            },
                        )
                        st.success(f"Calibration state for `{selected_id}`: {resp.get('calibration_status')}")
                        st.rerun()
                    except APIClientError as exc:
                        render_backend_error(exc, client.base_url)


if __name__ == "__main__":
    main()
