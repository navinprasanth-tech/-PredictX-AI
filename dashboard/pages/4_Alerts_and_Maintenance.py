"""Page 4: Alerts & Maintenance — Prioritized alert triage and persistent workflow tracking."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.alerts import render_alert_card, render_maintenance_action_card
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_ai_vs_confirmed_notice,
    render_backend_error,
    render_empty_state,
    render_metric_card,
    render_page_header,
)
from dashboard.config import APP_TITLE, RISK_ORDER


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Alerts & Maintenance | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    client, refresh_seconds, _ = render_sidebar()
    view_mode = st.session_state.get("view_mode", "Engineer View")

    render_page_header(
        "Alerts & Maintenance Centre",
        "High-risk-first alert triage, supporting multi-sensor evidence, and persistent inspection workflow states.",
        view_mode=view_mode,
    )

    @st.fragment(run_every=refresh_seconds)
    def _render_alerts_body() -> None:
        try:
            overview = client.get_overview()
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        motors = list(overview.get("motors") or [])
        if not motors:
            render_empty_state(
                "No Motors Registered",
                "Register motors and submit telemetry to monitor alerts and maintenance actions.",
                action_label="Register Motor",
                target_page="pages/7_Motor_Management_Passport.py",
                button_key="alerts_empty_reg_btn",
            )
            return

        baselines_by_motor: dict[str, dict] = {}
        alerts: list[dict] = []
        for m in motors:
            mid = str(m["motor_id"])
            try:
                baselines_by_motor[mid] = client.get_baseline(mid)
                hist = client.get_motor_history(mid, limit=40, offset=0)
                for row in hist.get("items") or []:
                    if (
                        row.get("risk_category") in ("MEDIUM", "HIGH")
                        or row.get("final_status") not in ("NORMAL", "STOPPED", None)
                        or row.get("anomaly_status") == "ANOMALY"
                    ):
                        alerts.append(row)
            except APIClientError:
                pass

        alerts.sort(
            key=lambda a: (
                RISK_ORDER.get(str(a.get("risk_category")), 99),
                -float(a.get("risk_score", 0.0)),
                str(a.get("timestamp", "")),
            )
        )

        high_alerts = sum(1 for a in alerts if a.get("risk_category") == "HIGH")
        med_alerts = sum(1 for a in alerts if a.get("risk_category") == "MEDIUM")
        open_alerts = sum(1 for a in alerts if a.get("workflow_status", "NEW") != "RESOLVED")

        k1, k2, k3 = st.columns(3)
        with k1:
            render_metric_card("High-Severity Alerts", str(high_alerts), "Top priority queue", tone="high" if high_alerts > 0 else "neutral")
        with k2:
            render_metric_card("Medium-Severity Alerts", str(med_alerts), "Watchlist / anomaly deviations", tone="medium" if med_alerts > 0 else "neutral")
        with k3:
            render_metric_card("Open Workflow Items", str(open_alerts), f"Total flagged alerts: {len(alerts)}", tone="accent")

        render_ai_vs_confirmed_notice()

        f1, f2, f3 = st.columns(3)
        with f1:
            motor_filter = st.selectbox("Filter by Motor", options=["ALL"] + [str(m["motor_id"]) for m in motors])
        with f2:
            sev_filter = st.multiselect("Severity", options=["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM", "LOW"])
        with f3:
            wf_filter = st.multiselect(
                "Workflow Status",
                options=["NEW", "ACKNOWLEDGED", "UNDER_INSPECTION", "RESOLVED"],
                default=["NEW", "ACKNOWLEDGED", "UNDER_INSPECTION", "RESOLVED"],
            )

        filtered = [
            a
            for a in alerts
            if (motor_filter == "ALL" or a.get("motor_id") == motor_filter)
            and a.get("risk_category") in sev_filter
            and a.get("workflow_status", "NEW") in wf_filter
        ]

        if not filtered:
            st.success("No alerts match the current filters.")
        else:
            st.markdown(f"### Active & Historical Alerts ({len(filtered)} shown)")
            for idx, alert in enumerate(filtered[:25]):
                mid = str(alert.get("motor_id"))
                render_alert_card(
                    alert,
                    client=client,
                    view_mode=view_mode,
                    baseline_resp=baselines_by_motor.get(mid),
                    key_prefix=f"am_{idx}",
                )

        # Persisted Maintenance Action Log
        st.divider()
        st.markdown("### Persisted Maintenance & Inspection History")
        hist_motor = st.selectbox(
            "View Audit Log for Motor",
            options=[str(m["motor_id"]) for m in motors],
            key="maint_log_motor_sel",
        )
        try:
            ev_resp = client.list_maintenance_events(hist_motor, limit=30)
            events = list(ev_resp.get("events") or [])
            if events:
                for ev in events:
                    render_maintenance_action_card(ev)
            else:
                st.caption(f"No maintenance or baseline verification actions saved for `{hist_motor}` yet.")
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)

    _render_alerts_body()


if __name__ == "__main__":
    main()
