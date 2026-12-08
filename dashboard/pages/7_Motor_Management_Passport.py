"""Page 7: Motor Management & Smart Motor Onboarding / Motor Passport."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.alerts import render_maintenance_action_card
from dashboard.components.passport import render_calibration_progress, render_motor_passport
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_backend_error,
    render_page_header,
)
from dashboard.config import APP_TITLE


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Motor Management & Passport | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    client, _, _ = render_sidebar()
    view_mode = st.session_state.get("view_mode", "Engineer View")

    render_page_header(
        "Motor Management & Motor Passport",
        "Smart motor onboarding (New / Existing Used / Unknown Condition), Motor Passport profiles, lifecycle controls, and baseline approval.",
        view_mode=view_mode,
    )

    health_check = client.check_health()
    health_payload = health_check.payload if health_check.reachable else None

    tab_dir, tab_onboard = st.tabs(["Motor Passport & Lifecycle", "Smart Motor Onboarding"])

    with tab_onboard:
        st.markdown("#### Smart Motor Onboarding")
        st.info(
            "**Baseline Safety Rule:** Completing 20 calibration samples marks statistical readiness (`CALIBRATION_READY` or `PENDING_HEALTH_VERIFICATION`), "
            "**not** automatic physical health proof. Promotion to `VERIFIED_HEALTHY_BASELINE` always requires explicit healthy-condition verification."
        )

        onboarding_mode = st.selectbox(
            "Onboarding Mode",
            options=["NEW_MOTOR", "EXISTING_USED_MOTOR", "UNKNOWN_CONDITION"],
            format_func=lambda m: {
                "NEW_MOTOR": "Mode 1 · New Motor (fresh installation)",
                "EXISTING_USED_MOTOR": "Mode 2 · Existing / Used Motor (requires inspection before healthy approval)",
                "UNKNOWN_CONDITION": "Mode 3 · Unknown / Unverified Condition (provisional monitoring only)",
            }[m],
            key="onboard_mode_select",
        )

        with st.form("smart_motor_onboarding_form", clear_on_submit=False):
            col_a, col_b = st.columns(2)
            with col_a:
                new_motor_id = st.text_input("Motor ID *", key="reg_motor_id", placeholder="e.g. coolant_pump_north_05")
                new_name = st.text_input("Motor Name", key="reg_motor_name", placeholder="e.g. North Coolant Pump 5")
                motor_type = st.text_input("Motor Type (optional)", placeholder="e.g. 3-Phase Induction TEFC", key="reg_motor_type")
                manufacturer = st.text_input("Manufacturer (optional)", placeholder="e.g. Siemens / ABB / Unknown", key="reg_manufacturer")
                power_kw = st.number_input("Power Rating (kW, 0 if unknown)", min_value=0.0, max_value=50000.0, value=0.0, step=0.5, key="reg_power_kw")
                location = st.text_input("Plant Location (optional)", placeholder="e.g. Bay 2 · Cooling Line", key="reg_location")
                description = st.text_area("Notes / Description", placeholder="Duty cycle or installation notes...", key="reg_desc")

            with col_b:
                install_date = st.text_input("Installation Date (optional, YYYY-MM-DD or Unknown)", value="", key="reg_install_date")
                know_age = st.checkbox("Approximate age is known", value=(onboarding_mode == "EXISTING_USED_MOTOR"), key="reg_know_age")
                approx_age = st.number_input("Approximate Age (years)", min_value=0.0, max_value=100.0, value=0.0, step=0.5, key="reg_age", disabled=not know_age)
                know_hours = st.checkbox("Operating hours are known", value=False, key="reg_know_hrs")
                op_hours = st.number_input("Operating Hours", min_value=0.0, max_value=5000000.0, value=0.0, step=50.0, key="reg_hours", disabled=not know_hours)

                if onboarding_mode == "NEW_MOTOR":
                    initial_cond = st.selectbox("Initial Condition", options=["VERIFIED_HEALTHY", "UNKNOWN", "NEEDS_INSPECTION"], key="reg_init_cond")
                    inspection_ok = st.checkbox("Commissioning inspection passed for Mode 1 healthy baseline eligibility", value=True, key="reg_insp_ok")
                elif onboarding_mode == "EXISTING_USED_MOTOR":
                    initial_cond = st.selectbox("Initial Inspection Condition", options=["NEEDS_INSPECTION", "VERIFIED_HEALTHY", "DEGRADED", "UNKNOWN"], key="reg_init_cond")
                    inspection_ok = st.checkbox("Physical inspection completed & verified healthy before baseline approval", value=False, key="reg_insp_ok")
                else:
                    initial_cond = "UNKNOWN"
                    inspection_ok = False
                    st.caption("Mode 3 enforces provisional monitoring (`inspection_approved=False`) until physical inspection completes.")

                maint_hist = st.text_input("Maintenance History (optional)", placeholder="e.g. Rewound 2024 / Unknown", key="reg_maint_hist")
                bearing_hist = st.text_input("Bearing Replacement History (optional)", placeholder="e.g. SKF 6205 replaced 2025 / Unknown", key="reg_bearing_hist")

            with st.expander("Sensor Thresholds & Calibration Configuration (Provisional Defaults)", expanded=False):
                t1, t2, t3, t4 = st.columns(4)
                vib_thresh = t1.number_input("Vib Std Threshold (m/s²)", min_value=0.05, max_value=20.0, value=0.35, step=0.05)
                curr_thresh = t2.number_input("Current RMS Threshold (A)", min_value=0.05, max_value=200.0, value=0.25, step=0.05)
                temp_thresh = t3.number_input("Temperature Threshold (°C)", min_value=10.0, max_value=125.0, value=60.0, step=1.0)
                min_cal = t4.number_input("Baseline Min Healthy Samples", min_value=3, max_value=200, value=20, step=1)
                active_now = st.checkbox("Active immediately", value=True, key="reg_motor_active")

            submitted = st.form_submit_button("Register Motor", type="primary")
            if submitted:
                cleaned_id = new_motor_id.strip()
                if not cleaned_id:
                    st.error("Motor ID cannot be empty.")
                else:
                    passport_payload: dict[str, Any] = {
                        "onboarding_mode": onboarding_mode,
                        "motor_type": motor_type.strip(),
                        "manufacturer": manufacturer.strip(),
                        "power_rating_kw": float(power_kw) if power_kw > 0.0 else None,
                        "installation_date": install_date.strip() or None,
                        "approximate_age_years": float(approx_age) if know_age else None,
                        "operating_hours": float(op_hours) if know_hours else None,
                        "location": location.strip(),
                        "initial_condition": initial_cond,
                        "maintenance_history": maint_hist.strip(),
                        "bearing_replacement_history": bearing_hist.strip(),
                        "inspection_approved": bool(inspection_ok),
                    }
                    payload = {
                        "motor_id": cleaned_id,
                        "name": new_name.strip() or cleaned_id,
                        "description": description.strip(),
                        "is_active": bool(active_now),
                        "configuration": {
                            "vib_std_threshold": float(vib_thresh),
                            "current_rms_threshold": float(curr_thresh),
                            "temperature_threshold_c": float(temp_thresh),
                            "baseline_min_samples": int(min_cal),
                            "passport": passport_payload,
                        },
                    }
                    try:
                        created = client.register_motor(payload)
                        st.session_state["selected_motor_id"] = created["motor_id"]
                        st.success(
                            f"Onboarded `{created['motor_id']}` (`{onboarding_mode}`) · "
                            f"Baseline status: `{created.get('verification_status', created['calibration_status'])}`."
                        )
                    except APIClientError as exc:
                        render_backend_error(exc, client.base_url)

    with tab_dir:
        try:
            listing = client.list_motors(limit=500)
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        motors = list(listing.get("motors") or [])
        st.caption(f"Registered motors in SQLite registry: **{listing.get('total', len(motors))}**")
        if not motors:
            st.info("No motors registered yet. Use the **Smart Motor Onboarding** tab to add motors.")
            return

        dir_df = pd.DataFrame(
            [
                {
                    "Motor ID": m.get("motor_id"),
                    "Name": m.get("name"),
                    "Onboarding Mode": ((m.get("configuration") or {}).get("passport") or {}).get("onboarding_mode", "NEW_MOTOR"),
                    "Active": bool(m.get("is_active")),
                    "Verification Status": m.get("verification_status", "NOT_CALIBRATED"),
                    "Samples": m.get("sample_count", 0),
                    "Created (UTC)": m.get("created_at"),
                }
                for m in motors
            ]
        )
        st.dataframe(dir_df, width="stretch", hide_index=True)

        motor_ids = [str(m["motor_id"]) for m in motors]
        default_id = st.session_state.get("selected_motor_id")
        default_idx = motor_ids.index(default_id) if default_id in motor_ids else 0
        selected_id = st.selectbox("Select Motor Passport", options=motor_ids, index=default_idx, key="mgmt_passport_select")
        st.session_state["selected_motor_id"] = selected_id

        try:
            detail = client.get_motor(selected_id)
            baseline = client.get_baseline(selected_id)
            latest_resp = client.get_latest_reading(selected_id)
            events_resp = client.list_maintenance_events(selected_id, limit=20)
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        latest_rec = latest_resp.get("latest") if latest_resp.get("has_readings") else None
        st.markdown("### Motor Passport")
        render_motor_passport(detail, latest_record=latest_rec, health_payload=health_payload)

        st.markdown("#### Baseline Calibration & Verification Status")
        render_calibration_progress(baseline)

        act_col, cal_col = st.columns(2)
        with act_col:
            st.markdown("#### Lifecycle & Metadata")
            is_active = bool(detail.get("is_active"))
            toggle_lbl = "Deactivate Motor" if is_active else "Activate Motor"
            st.caption("Deactivating protects the motor from new telemetry while preserving all history and baseline data.")
            if st.button(toggle_lbl, key=f"toggle_active_{selected_id}", width="stretch"):
                try:
                    client.update_motor(selected_id, {"is_active": not is_active})
                    st.success(f"Updated `{selected_id}` active state to `{not is_active}`.")
                    st.rerun()
                except APIClientError as exc:
                    render_backend_error(exc, client.base_url)

        with cal_col:
            st.markdown("#### Start / Reset Baseline Calibration")
            passport = (detail.get("configuration") or {}).get("passport") or {}
            mode = str(passport.get("onboarding_mode", "NEW_MOTOR"))
            require_insp = mode != "NEW_MOTOR"
            with st.form(f"mgmt_start_cal_{selected_id}"):
                confirm_healthy = st.checkbox("Explicitly confirm healthy calibration session", value=False)
                explicit_reset = st.checkbox(
                    "Explicitly reset & overwrite existing baseline samples",
                    value=(int(baseline.get("sample_count", 0)) == 0),
                )
                req_samples = st.number_input("Required Healthy Samples", min_value=3, max_value=500, value=int(baseline.get("min_samples", 20)))
                insp_note = st.text_input("Calibration / Commissioning Note", placeholder="Inspection reference")
                start_btn = st.form_submit_button("Start / Update Calibration", width="stretch")
                if start_btn:
                    try:
                        resp = client.start_baseline(
                            selected_id,
                            {
                                "confirm_healthy": bool(confirm_healthy),
                                "min_samples": int(req_samples),
                                "reset_existing": bool(explicit_reset),
                                "require_inspection_approval": require_insp,
                                "inspection_notes": insp_note.strip(),
                            },
                        )
                        st.success(f"Calibration status for `{selected_id}`: `{resp.get('verification_status')}`.")
                        st.rerun()
                    except APIClientError as exc:
                        render_backend_error(exc, client.base_url)

        events = list(events_resp.get("events") or [])
        with st.expander(f"Maintenance & Verification Events ({len(events)})", expanded=False):
            if events:
                for ev in events:
                    render_maintenance_action_card(ev)
            else:
                st.caption("No events recorded yet.")


if __name__ == "__main__":
    main()
