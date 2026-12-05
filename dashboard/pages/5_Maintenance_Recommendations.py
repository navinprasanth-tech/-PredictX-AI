"""Page 5: Maintenance Recommendations — Prioritized triage queue (high-risk first) & alerts."""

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
    render_ai_vs_confirmed_notice,
    render_backend_error,
    render_metric_card,
    render_page_header,
    risk_badge_html,
    status_badge_html,
)
from dashboard.config import APP_TITLE, RISK_ORDER


def _sort_key(motor: dict) -> tuple[int, float, str]:
    rcat = motor.get("latest_risk_category")
    rank = RISK_ORDER.get(str(rcat), 99)
    score = float(motor.get("latest_risk_score") or -1.0)
    return (rank, -score, str(motor.get("motor_id", "")))


def main() -> None:
    st.set_page_config(
        page_title=f"Maintenance Recommendations | {APP_TITLE}",
        page_icon=":clipboard:",
        layout="wide",
    )
    apply_industrial_theme()
    client, refresh_seconds, _ = render_sidebar()
    render_page_header(
        "Maintenance Recommendations & Alert Triage",
        "High-risk motors prioritized first, explicitly separating unconfirmed AI signals from confirmed physical faults.",
    )

    @st.fragment(run_every=refresh_seconds)
    def _render_maintenance_body() -> None:
        try:
            overview = client.get_overview()
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        motors = sorted(list(overview.get("motors") or []), key=_sort_key)
        render_ai_vs_confirmed_notice()

        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card(
                "High-Risk Priority Queue",
                str(overview.get("high_risk_motor_count", 0)),
                "Sorted to top of triage list",
                tone="high" if int(overview.get("high_risk_motor_count", 0)) > 0 else "neutral",
            )
        with c2:
            render_metric_card(
                "Medium-Risk Watchlist",
                str(overview.get("medium_risk_motor_count", 0)),
                "Elevated monitoring / unmodeled anomaly",
                tone="medium",
            )
        with c3:
            render_metric_card(
                "Low-Risk / Routine",
                str(overview.get("low_risk_motor_count", 0)),
                f"Total motors: {overview.get('total_registered_motors', 0)}",
                tone="low",
            )

        if not motors:
            st.info("No registered motors to inspect.")
            return

        st.markdown("### Prioritized Motor Maintenance Queue")
        for m in motors:
            motor_id = str(m.get("motor_id"))
            risk_cat = m.get("latest_risk_category")
            risk_score = m.get("latest_risk_score")

            latest_rec: dict | None = None
            alert_items: list[dict] = []
            try:
                latest_resp = client.get_latest_reading(motor_id)
                latest_rec = latest_resp.get("latest") if latest_resp.get("has_readings") else None
                hist_resp = client.get_motor_history(motor_id, limit=30, offset=0)
                for row in hist_resp.get("items") or []:
                    if (
                        row.get("final_status") not in ("NORMAL", "STOPPED", None)
                        or row.get("anomaly_status") == "ANOMALY"
                        or row.get("risk_category") in ("MEDIUM", "HIGH")
                    ):
                        alert_items.append(row)
            except APIClientError:
                pass

            score_txt = f"{float(risk_score):.1f}/100" if risk_score is not None else "No telemetry"
            expanded_default = risk_cat in ("HIGH", "MEDIUM")
            with st.expander(
                f"{motor_id} — {m.get('name')} · Risk: {risk_cat or 'NO_DATA'} ({score_txt})",
                expanded=expanded_default,
            ):
                if latest_rec is None:
                    st.info("No telemetry ingested for this motor yet.")
                    continue

                rf_pred = str(latest_rec.get("predicted_class", "NORMAL"))
                final_status = str(latest_rec.get("final_status", "NORMAL"))
                conf_count = int(latest_rec.get("confirmation_count", 0))
                safety_override = bool(latest_rec.get("safety_override_triggered", False))

                if safety_override:
                    confirmation_state = f"CONFIRMED BY SAFETY THRESHOLD OVERRIDE ({final_status})"
                elif final_status not in ("NORMAL", "STOPPED"):
                    confirmation_state = f"CONFIRMED FAULT ({final_status} · 3/3 consecutive windows)"
                elif rf_pred not in ("NORMAL", "STOPPED"):
                    confirmation_state = f"UNCONFIRMED AI CANDIDATE ({rf_pred} · {conf_count}/3 windows; NOT yet confirmed fault)"
                elif latest_rec.get("anomaly_status") == "ANOMALY":
                    confirmation_state = "BASELINE ANOMALY ONLY (Deviation detected; NOT a confirmed fault class)"
                else:
                    confirmation_state = "ROUTINE / NORMAL CONDITION"

                st.markdown(
                    f"{risk_badge_html(risk_cat)} {status_badge_html(final_status)} "
                    f"**Status Classification:** `{confirmation_state}`",
                    unsafe_allow_html=True,
                )

                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown(f"- **AI Predicted Condition (RF):** `{rf_pred}` (`{float(latest_rec.get('confidence', 0.0)):.1%}` vote proportion)")
                    st.markdown(f"- **Anomaly Status:** `{latest_rec.get('anomaly_status')}`")
                    st.markdown(f"- **Maintenance Status:** `{latest_rec.get('maintenance_score')}/100 pts` · Health Index `{float(latest_rec.get('health_index', -1.0)):.1f}/100`")
                    st.markdown(f"- **Suggested Inspection Action:** {latest_rec.get('maintenance_recommendation')}")
                with col_r:
                    st.markdown("**Contributing Reasons:**")
                    for reason in latest_rec.get("contributing_reasons") or ["None reported"]:
                        st.markdown(f"- {reason}")

                st.markdown("**Previous Alerts (Latest 30 Windows):**")
                if alert_items:
                    alert_df = pd.DataFrame(
                        [
                            {
                                "Timestamp": al.get("timestamp"),
                                "Source": al.get("source"),
                                "RF Candidate": al.get("predicted_class"),
                                "Confirmed Status": al.get("final_status"),
                                "Anomaly": al.get("anomaly_status"),
                                "Risk": f"{al.get('risk_category')} ({float(al.get('risk_score', 0.0)):.1f})",
                                "Action": al.get("maintenance_recommendation"),
                            }
                            for al in alert_items[:10]
                        ]
                    )
                    st.dataframe(alert_df, width="stretch", hide_index=True)
                else:
                    st.caption("No prior warnings, anomalies, or confirmed fault alerts in the latest 30 windows.")

    _render_maintenance_body()


if __name__ == "__main__":
    main()
