"""Screen 2: Add Motor — Simple motor registration workflow without fake readings."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError, HealthCheckResult
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_backend_error,
    render_page_header,
)
from dashboard.config import APP_TITLE


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Add Motor | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    client, _, _ = render_sidebar(compact=True)
    health: HealthCheckResult | None = st.session_state.get("last_health_check")

    render_page_header(
        "Add Motor",
        "Register a new industrial motor in SQLite. Newly registered motors wait for real or simulated telemetry.",
    )

    if health is not None and not health.reachable:
        st.error(
            f"**Backend Offline (`{client.base_url}`)** — Start FastAPI before registering motors.\n\n"
            "`python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`"
        )
        return

    with st.form("add_motor_simple_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            motor_id = st.text_input(
                "Motor ID *",
                placeholder="e.g. coolant_pump_05",
                key="add_motor_id_input",
            )
            motor_name = st.text_input(
                "Motor Name",
                placeholder="e.g. Coolant Circulation Pump 5",
                key="add_motor_name_input",
            )
            motor_type = st.text_input(
                "Motor Type",
                placeholder="e.g. 3-Phase Induction TEFC",
                key="add_motor_type_input",
            )
        with c2:
            manufacturer = st.text_input(
                "Manufacturer (optional)",
                placeholder="e.g. Siemens / ABB",
                key="add_motor_manufacturer_input",
            )
            power_kw = st.number_input(
                "Power Rating in kW (optional, 0 if unknown)",
                min_value=0.0,
                max_value=50000.0,
                value=0.0,
                step=0.5,
                key="add_motor_power_input",
            )
            location = st.text_input(
                "Location (optional)",
                placeholder="e.g. Bay 2 · Assembly Line",
                key="add_motor_location_input",
            )

        description = st.text_area(
            "Description (optional)",
            placeholder="Operating role, load notes, or installation remarks...",
            height=80,
            key="add_motor_desc_input",
        )

        st.caption(
            "Safety policy: New motors start in **NOT_CALIBRATED** (`WAITING FOR READINGS`) and are never assumed physically healthy without inspection and telemetry."
        )
        submitted = st.form_submit_button("Register Motor", type="primary", width="stretch")

        if submitted:
            cleaned_id = motor_id.strip()
            if not cleaned_id or any(ch in cleaned_id for ch in ("/", "\\", "\x00")):
                st.error("Motor ID must be non-empty without '/', '\\', or control characters.")
            else:
                payload: dict[str, Any] = {
                    "motor_id": cleaned_id,
                    "name": motor_name.strip() or cleaned_id,
                    "description": description.strip(),
                    "is_active": True,
                    "configuration": {
                        "passport": {
                            "onboarding_mode": "NEW_MOTOR",
                            "motor_type": motor_type.strip(),
                            "manufacturer": manufacturer.strip(),
                            "power_rating_kw": float(power_kw) if power_kw > 0.0 else None,
                            "location": location.strip(),
                            "initial_condition": "UNKNOWN",
                            "inspection_approved": False,
                        }
                    },
                }
                try:
                    created = client.register_motor(payload)
                    st.session_state["selected_motor_id"] = created["motor_id"]
                    st.session_state["live_sim_running"] = False
                    st.session_state["add_motor_last_created"] = created
                except APIClientError as exc:
                    render_backend_error(exc, client.base_url)

    last_created = st.session_state.get("add_motor_last_created")
    if last_created:
        mid = str(last_created["motor_id"])
        st.success(
            f"Motor **{mid}** (`{last_created.get('name', mid)}`) registered successfully in the backend registry."
        )
        st.info(
            f"Status for `{mid}`: **WAITING FOR READINGS** · Baseline: `{last_created.get('verification_status', 'NOT_CALIBRATED')}` (no synthetic or fake readings created)."
        )
        if st.button("Open in Live Monitor", type="primary", key="goto_live_after_add"):
            st.switch_page("pages/0_Live_Monitor.py")

    st.divider()
    st.markdown("#### Registered Motors")
    try:
        overview = client.get_overview()
        motors = list(overview.get("motors") or [])
        if motors:
            rows = []
            for m in motors:
                has_data = m.get("latest_reading_id") is not None
                rows.append(
                    {
                        "Motor ID": m.get("motor_id"),
                        "Name": m.get("name"),
                        "Status": m.get("latest_final_status") if has_data else "WAITING FOR READINGS",
                        "Baseline": m.get("verification_status", "NOT_CALIBRATED"),
                        "Source": m.get("latest_source") if has_data else "NONE",
                    }
                )
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        else:
            st.caption("No motors registered yet.")
    except APIClientError as exc:
        render_backend_error(exc, client.base_url)


if __name__ == "__main__":
    main()
