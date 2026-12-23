"""Page 2: Motor Explorer — Detailed telemetry, AI assessment, Explainable AI, and time-filtered timeline."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.alerts import render_maintenance_action_card
from dashboard.components.explain_quality import (
    render_ai_fault_explanation_section,
    render_sensor_quality_section,
)
from dashboard.components.charts import (
    build_class_probabilities_chart,
    build_current_chart,
    build_health_trend_chart,
    build_risk_trend_chart,
    build_rpm_chart,
    build_temperature_chart,
    build_vibration_chart,
    history_records_to_dataframe,
)
from dashboard.components.passport import render_abnormality_explanation
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    describe_motor_condition_plain_english,
    render_ai_vs_confirmed_notice,
    render_backend_error,
    render_empty_state,
    render_metric_card,
    render_page_header,
    risk_badge_html,
    sensor_reliability_badge_html,
    source_badge_html,
    status_badge_html,
    verification_badge_html,
)
from dashboard.config import APP_TITLE, VIEW_MODE_TECHNICAL


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Motor Explorer | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    client, refresh_seconds, _ = render_sidebar()
    view_mode = st.session_state.get("view_mode", "Engineer View")

    render_page_header(
        "Motor Explorer",
        "Detailed motor telemetry, AI diagnostics, plain-English abnormality evidence, and historical timeline.",
        view_mode=view_mode,
    )

    try:
        listing = client.list_motors(limit=500)
    except APIClientError as exc:
        render_backend_error(exc, client.base_url)
        return

    motors = list(listing.get("motors") or [])
    if not motors:
        render_empty_state(
            "No Motors Available to Inspect",
            "Register a motor in Motor Management & Passport to begin monitoring.",
            action_label="Register Motor",
            target_page="pages/7_Motor_Management_Passport.py",
            button_key="explorer_empty_reg_btn",
        )
        return

    motor_ids = [str(m["motor_id"]) for m in motors]
    default_id = st.session_state.get("selected_motor_id")
    default_idx = motor_ids.index(default_id) if default_id in motor_ids else 0
    selected_id = st.selectbox(
        "Select Motor",
        options=motor_ids,
        index=default_idx,
        key="explorer_motor_select",
    )
    st.session_state["selected_motor_id"] = selected_id

    @st.fragment(run_every=refresh_seconds)
    def _render_explorer_body() -> None:
        try:
            motor_detail = client.get_motor(selected_id)
            baseline_resp = client.get_baseline(selected_id)
            latest_resp = client.get_latest_reading(selected_id)
            events_resp = client.list_maintenance_events(selected_id, limit=20)
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        cfg = motor_detail.get("configuration") or {}
        passport = cfg.get("passport") or {}
        has_readings = bool(latest_resp.get("has_readings")) and bool(latest_resp.get("latest"))
        latest = latest_resp.get("latest") if has_readings else None

        # Motor Header Card
        plain_cond = describe_motor_condition_plain_english(
            {
                "latest_final_status": latest.get("final_status") if latest else None,
                "latest_risk_category": latest.get("risk_category") if latest else None,
                "verification_status": baseline_resp.get("verification_status"),
                "calibration_status": baseline_resp.get("calibration_status"),
                "latest_anomaly_status": latest.get("anomaly_status") if latest else None,
                "latest_predicted_class": latest.get("predicted_class") if latest else None,
                "latest_reading_id": latest.get("reading_id") if latest else None,
            },
            latest_record=latest,
        )
        src = latest.get("source") if latest else None
        last_ts = latest.get("timestamp") if latest else None
        stale_s = int(st.session_state.get("stale_threshold_s", 120))
        sim_meta = ((latest or {}).get("diagnostic_features") or {}).get("simulation_metadata") or {}
        is_hist_replay = bool(sim_meta.get("historical_replay", False)) or str(sim_meta.get("origin", "")).upper() == "HISTORICAL_REPLAY"

        st.markdown(
            f"**{selected_id}** · {motor_detail.get('name')} &nbsp; "
            f"{status_badge_html('ACTIVE' if motor_detail.get('is_active') else 'INACTIVE')} "
            f"{verification_badge_html(baseline_resp.get('verification_status'))} "
            f"{source_badge_html(src)} "
            f"{sensor_reliability_badge_html(last_ts, stale_threshold_seconds=stale_s, sensor_valid=(latest is None or latest.get('final_status') != 'SENSOR_ERROR'), is_historical_replay=is_hist_replay)}",
            unsafe_allow_html=True,
        )
        h_cols = st.columns(5)
        h_cols[0].caption(f"**Condition:** {plain_cond}")
        h_cols[1].caption(f"**Motor Type:** {passport.get('motor_type') or 'Unknown'}")
        h_cols[2].caption(f"**Installed:** {passport.get('installation_date') or 'Unknown'}")
        age_txt = f"{passport['approximate_age_years']} yrs" if passport.get("approximate_age_years") is not None else "Unknown"
        hrs_txt = f"{passport['operating_hours']} hrs" if passport.get("operating_hours") is not None else "Unknown"
        h_cols[3].caption(f"**Age / Hours:** {age_txt} · {hrs_txt}")
        h_cols[4].caption(f"**Last Updated (UTC):** {last_ts or 'No readings'}")

        if not has_readings or latest is None:
            st.warning(
                f"Motor `{selected_id}` has no recorded sensor readings yet. "
                "Values are not invented when telemetry is missing."
            )
            return

        feats = latest.get("extracted_features") or {}
        st.markdown("### Live / Latest Sensor Metrics")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            render_metric_card(
                "Vibration RMS",
                f"{float(feats.get('vib_rms', 0.0)):.3f} m/s²",
                f"Std: {float(feats.get('vib_std', 0.0)):.3f} m/s² · {last_ts}",
                tone="accent",
            )
        with s2:
            render_metric_card(
                "Current RMS",
                f"{float(feats.get('current_rms', 0.0)):.3f} A",
                f"Mean: {float(feats.get('current_mean', 0.0)):.3f} A · {last_ts}",
                tone="accent",
            )
        with s3:
            render_metric_card(
                "Temperature",
                f"{float(feats.get('temp_C', 0.0)):.1f} °C",
                f"Threshold: {float(cfg.get('temperature_threshold_c', 60.0)):.1f} °C",
                tone="high" if float(feats.get("temp_C", 0.0)) >= float(cfg.get("temperature_threshold_c", 60.0)) else "accent",
            )
        with s4:
            render_metric_card(
                "Rotational Speed",
                f"{float(feats.get('rpm', 0.0)):.0f} RPM",
                f"Source: {src}",
                tone="cyan",
            )

        st.markdown("### AI Assessment & Explainability")
        risk_cat = str(latest.get("risk_category", "LOW"))
        risk_tone = "high" if risk_cat == "HIGH" else ("medium" if risk_cat == "MEDIUM" else "low")
        h_idx = float(latest.get("health_index", -1.0))
        h_tone = "low" if h_idx >= 75.0 else ("medium" if h_idx >= 30.0 else "high")
        anom_st = str(latest.get("anomaly_status", "CALIBRATING"))
        anom_tone = "high" if anom_st == "ANOMALY" else ("medium" if anom_st == "CALIBRATING" else "low")

        override_active = bool(latest.get("safety_override_triggered", False))
        final_st = str(latest.get("final_status", "NORMAL"))
        rf_cls = str(latest.get("predicted_class", "—"))
        rf_conf = float(latest.get("confidence", 0.0))
        conf_count = int(latest.get("confirmation_count", 0))

        a1, a2, a3, a4 = st.columns(4)
        with a1:
            render_metric_card(
                "Random Forest Prediction",
                rf_cls,
                f"RF vote share: {rf_conf:.1%} (Not failure prob.)",
                tone="medium" if rf_cls not in ("NORMAL", "STOPPED") else "low",
            )
        with a2:
            render_metric_card(
                "Isolation Forest Anomaly",
                anom_st,
                f"IF Score: {float(latest['anomaly_score']):.4f}" if latest.get("anomaly_score") is not None else "Baseline calibrating",
                tone=anom_tone,
            )
        with a3:
            render_metric_card(
                "Safety Override",
                f"TRIGGERED ({final_st})" if override_active else "Not Triggered",
                "Safety limit threshold bypassed RF" if override_active else "Within safety limits",
                tone="high" if override_active else "low",
            )
        with a4:
            final_sub = (
                "Deterministic safety override"
                if override_active
                else f"Confirmation window: {conf_count}/3"
            )
            render_metric_card(
                "Final Runtime Status",
                final_st,
                final_sub,
                tone="high" if final_st in ("OVERHEAT", "OVERCURRENT", "UNBALANCE", "LOW_HEALTH") else "low",
            )

        b1, b2, b3 = st.columns(3)
        with b1:
            render_metric_card(
                "Health Index",
                f"{h_idx:.1f} / 100",
                "Condition indicator (Not RUL)",
                tone=h_tone,
            )
        with b2:
            render_metric_card(
                "Maintenance Score",
                f"{int(latest.get('maintenance_score', -1))} pts",
                "Threshold-scaled indicator (Not RUL)",
                tone=h_tone,
            )
        with b3:
            render_metric_card(
                "Risk Score",
                f"{float(latest.get('risk_score', 0.0)):.1f} / 100",
                f"Category: {risk_cat} · Operational triage (Not prob.)",
                tone=risk_tone,
            )

        rec_fn = st.error if risk_cat == "HIGH" else (st.warning if risk_cat == "MEDIUM" else st.success)
        rec_fn(f"**Recommended Action:** {latest.get('maintenance_recommendation', 'Continue routine monitoring.')}")

        render_abnormality_explanation(latest, baseline_resp=baseline_resp, motor_cfg=cfg)

        with st.expander("A. AI Fault Explanation (RF Tree-Path Contributions)", expanded=True):
            render_ai_fault_explanation_section(latest.get("fault_explanation"), key_prefix="exp_page")

        with st.expander("B. Sensor Data Quality Check", expanded=False):
            try:
                q_hist = client.get_motor_quality(selected_id, limit=25)
            except APIClientError:
                q_hist = None
            render_sensor_quality_section(
                latest.get("sensor_quality"),
                quality_history=q_hist,
                key_prefix="exp_qual",
            )

        if view_mode == VIEW_MODE_TECHNICAL:
            st.markdown("#### Technical View Details")
            t_l, t_r = st.columns([1.1, 1.0])
            with t_l:
                probs = latest.get("class_probabilities") or {}
                if probs:
                    st.plotly_chart(build_class_probabilities_chart(probs), width="stretch")
            with t_r:
                st.markdown("**Extracted 8-Feature Vector & Identifiers**")
                st.dataframe(pd.DataFrame([feats]), width="stretch", hide_index=True)
                st.caption(
                    f"Reading ID: `{latest.get('reading_id')}` · Prediction ID: `{latest.get('prediction_id')}` · "
                    f"Baseline Verification: `{baseline_resp.get('verification_status')}`"
                )

        # Historical Monitoring Charts with Time Filters
        st.markdown("### Motor Health Timeline & Historical Trends")
        tf_col1, tf_col2 = st.columns([1.2, 2.0])
        with tf_col1:
            time_window = st.selectbox(
                "Time Range Filter",
                options=["All available history", "Last hour", "Last 24 hours", "Last 7 days"],
                index=0,
                key="explorer_time_filter",
            )

        start_iso: str | None = None
        now_utc = datetime.now(timezone.utc)
        if time_window == "Last hour":
            start_iso = (now_utc - timedelta(hours=1)).isoformat()
        elif time_window == "Last 24 hours":
            start_iso = (now_utc - timedelta(hours=24)).isoformat()
        elif time_window == "Last 7 days":
            start_iso = (now_utc - timedelta(days=7)).isoformat()

        try:
            items, total = client.fetch_history_records(
                selected_id,
                page_size=200,
                max_records=600,
                start_time=start_iso,
            )
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        with tf_col2:
            st.caption(f"Showing **{len(items)}** of **{total}** stored records matching `{time_window}`.")

        if items:
            df_hist = history_records_to_dataframe(items)
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    build_vibration_chart(df_hist, vib_std_threshold=float(cfg.get("vib_std_threshold", 0.35))),
                    width="stretch",
                )
            with c2:
                st.plotly_chart(
                    build_current_chart(df_hist, current_threshold_a=float(cfg.get("current_rms_threshold", 0.25))),
                    width="stretch",
                )
            c3, c4 = st.columns(2)
            with c3:
                st.plotly_chart(
                    build_temperature_chart(df_hist, temp_threshold_c=float(cfg.get("temperature_threshold_c", 60.0))),
                    width="stretch",
                )
            with c4:
                st.plotly_chart(build_rpm_chart(df_hist), width="stretch")

            c5, c6 = st.columns(2)
            with c5:
                st.plotly_chart(build_health_trend_chart(df_hist), width="stretch")
            with c6:
                st.plotly_chart(build_risk_trend_chart(df_hist), width="stretch")
        else:
            st.info(f"No readings recorded inside `{time_window}` for `{selected_id}`.")

        events = list(events_resp.get("events") or [])
        with st.expander(f"Maintenance & Verification Timeline ({len(events)} recorded events)", expanded=False):
            if events:
                for ev in events:
                    render_maintenance_action_card(ev)
            else:
                st.caption("No persisted maintenance or baseline inspection events yet.")

        render_ai_vs_confirmed_notice()

    _render_explorer_body()


if __name__ == "__main__":
    main()
