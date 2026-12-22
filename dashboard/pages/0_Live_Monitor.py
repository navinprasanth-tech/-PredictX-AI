"""Screen 1 (Default): Live Monitor — Simple, real-time motor monitoring and tick-by-tick simulation."""

from __future__ import annotations

import html
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError, HealthCheckResult
from dashboard.components.charts import history_records_to_dataframe
from dashboard.components.live_simulation import (
    LIVE_SCENARIO_DESCRIPTIONS,
    LIVE_SCENARIO_OPTIONS,
    MAX_FRONTEND_TREND_POINTS,
    build_live_health_risk_chart,
    build_live_sensor_chart,
    execute_live_simulation_tick,
    format_live_condition_label,
    normalize_analysis_payload,
    select_profile_for_motor,
)
from dashboard.components.explain_quality import (
    quality_status_badge_html,
    render_ai_fault_explanation_section,
    render_sensor_quality_section,
)
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    format_baseline_status_panel,
    render_backend_error,
    render_empty_state,
    render_metric_card,
    risk_badge_html,
    source_badge_html,
    status_badge_html,
    verification_badge_html,
)
from dashboard.config import APP_SUBTITLE, APP_TITLE, THEME_COLORS

LIVE_SIM_INTERVAL_SECONDS = 1.5


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Live Monitor | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def _init_live_state() -> None:
    defaults: dict[str, Any] = {
        "live_sim_running": False,
        "live_sim_motor_id": None,
        "live_sim_scenario": LIVE_SCENARIO_OPTIONS[0],
        "live_sim_step": 0,
        "live_sim_seed": 42,
        "live_sim_last_result": None,
        "live_sim_last_error": None,
        "live_sim_chart_mode": "Health & Risk",
        "live_sim_collect_baseline": False,
        "live_collect_cal_for_motor": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _on_start_simulation() -> None:
    motor_id = st.session_state.get("live_motor_select")
    scenario = st.session_state.get("live_scenario_select") or LIVE_SCENARIO_OPTIONS[0]
    if not motor_id:
        return
    st.session_state["selected_motor_id"] = motor_id
    st.session_state["live_sim_motor_id"] = motor_id
    st.session_state["live_sim_scenario"] = scenario
    st.session_state["live_sim_step"] = 0
    if "live_sim_seed_override" in st.session_state:
        st.session_state["live_sim_seed"] = int(st.session_state["live_sim_seed_override"])
    else:
        st.session_state["live_sim_seed"] = (int(datetime.now(timezone.utc).timestamp()) % 100000) + 1
    st.session_state["live_sim_last_error"] = None
    st.session_state["live_sim_collect_baseline"] = bool(st.session_state.get("live_collect_cal_chk", False))
    st.session_state["live_sim_running"] = True


def _on_stop_simulation() -> None:
    st.session_state["live_sim_running"] = False


def _render_top_banner(health: HealthCheckResult | None) -> None:
    if health is None or not health.reachable:
        conn_badge = '<span class="px-badge" style="color:#FCA5A5; background-color:#7F1D1D66; border:1px solid #EF444455;">BACKEND OFFLINE</span>'
    elif health.http_status == 200:
        conn_badge = '<span class="px-badge" style="color:#6EE7B7; background-color:#064E3B66; border:1px solid #10B98155;">BACKEND CONNECTED</span>'
    else:
        conn_badge = '<span class="px-badge" style="color:#FCD34D; background-color:#78350F66; border:1px solid #F59E0B55;">MODEL NOT READY</span>'

    st.markdown(
        f"""
        <div class="px-header" style="margin-bottom:0.85rem;">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <div class="px-brand">{html.escape(APP_TITLE)} &middot; LIVE MONITOR</div>
                    <div class="px-title" style="font-size:1.4rem;">{html.escape(APP_SUBTITLE)}</div>
                </div>
                <div>{conn_badge}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sensor_card(label: str, value_text: str, unit_text: str, subtext: str, *, accent: str) -> None:
    st.markdown(
        f"""
        <div class="px-sensor-card" style="border-top:3px solid {accent};">
            <div class="px-kpi-label">{html.escape(label)}</div>
            <div class="px-sensor-val">{html.escape(value_text)} <span style="font-size:0.9rem; font-weight:500; color:{THEME_COLORS['text_muted']};">{html.escape(unit_text)}</span></div>
            <div class="px-kpi-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_live_dashboard_content(
    *,
    analysis: dict[str, Any] | None,
    baseline_resp: dict[str, Any] | None,
    history_items: list[dict[str, Any]],
    quality_history: dict[str, Any] | None,
    is_running: bool,
    sim_step: int,
    sim_scenario: str,
) -> None:
    cond = format_live_condition_label(analysis)
    tone_color = {
        "low": THEME_COLORS["low"],
        "medium": THEME_COLORS["medium"],
        "high": THEME_COLORS["high"],
        "neutral": THEME_COLORS["neutral"],
    }.get(cond["tone"], THEME_COLORS["accent"])

    # Simulation Mode / Telemetry Source Indicator Bar
    if is_running:
        mode_pill = (
            f'<span class="px-badge" style="color:#6EE7B7; background-color:#064E3B66; border:1px solid #10B98155;">'
            f'LIVE SIMULATION RUNNING &middot; STEP #{sim_step}</span>'
            f'<span class="px-badge" style="color:#DDD6FE; background-color:#4C1D9566; border:1px solid #A78BFA55;">'
            f'{html.escape(sim_scenario)}</span>'
        )
    else:
        mode_pill = (
            '<span class="px-badge" style="color:#CBD5E1; background-color:#33415588; border:1px solid #64748B55;">'
            'SIMULATION STOPPED</span>'
        )

    src_badge = source_badge_html(analysis.get("source")) if analysis else '<span class="px-badge" style="color:#94A3B8; background-color:#1E293B;">WAITING FOR DATA</span>'
    ts_str = str(analysis.get("timestamp") or "No timestamp") if analysis else "No readings yet"
    ver_status = (
        analysis.get("verification_status")
        if analysis
        else (baseline_resp or {}).get("verification_status", "NOT_CALIBRATED")
    )
    q_obj = (analysis or {}).get("sensor_quality")
    q_badge = quality_status_badge_html(q_obj.get("overall_status")) if q_obj else ""

    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem; margin:0.4rem 0 0.75rem 0;">
            <div>{mode_pill} {src_badge} {verification_badge_html(ver_status)} {q_badge}</div>
            <div class="px-mono" style="font-size:0.78rem; color:{THEME_COLORS['text_muted']};">Last reading: {html.escape(ts_str[:19].replace('T', ' '))} UTC</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row A: One Large Motor Condition Indicator + Health Index & Risk Score
    hero_col, h_col, r_col = st.columns([2.2, 1.0, 1.0])
    with hero_col:
        risk_badge = risk_badge_html(analysis.get("risk_category")) if analysis else ""
        st.markdown(
            f"""
            <div class="px-hero-card" style="border-left:5px solid {tone_color};">
                <div class="px-hero-label">Motor Condition Indicator {risk_badge}</div>
                <div class="px-hero-status" style="color:{tone_color};">{html.escape(cond['label'])}</div>
                <div class="px-hero-detail">{html.escape(cond['detail'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_col:
        if analysis:
            hv = float(analysis["health_index"])
            ht = "low" if hv >= 75.0 else ("medium" if hv >= 30.0 else "high")
            render_metric_card("Health Index", f"{hv:.1f} / 100", "Condition indicator (not RUL)", tone=ht)
        else:
            render_metric_card("Health Index", "—", "Waiting for readings", tone="neutral")
    with r_col:
        if analysis:
            rv = float(analysis["risk_score"])
            rc = str(analysis["risk_category"])
            rt = "high" if rc == "HIGH" else ("medium" if rc == "MEDIUM" else "low")
            render_metric_card("Risk Score", f"{rv:.1f} / 100", f"{rc} RISK (triage score, not prob.)", tone=rt)
        else:
            render_metric_card("Risk Score", "—", "Waiting for readings", tone="neutral")

    st.markdown("")

    # Row B: Four Sensor Cards (Vibration, Current, Temperature, RPM)
    feats = (analysis or {}).get("extracted_features") or {}
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        if analysis and "vib_rms" in feats:
            _render_sensor_card(
                "Vibration",
                f"{float(feats['vib_rms']):.3f}",
                "m/s²",
                f"Dynamic std: {float(feats.get('vib_std', 0.0)):.3f} m/s²",
                accent="#38BDF8",
            )
        else:
            _render_sensor_card("Vibration", "—", "m/s²", "Waiting for readings", accent=THEME_COLORS["border"])
    with s2:
        if analysis and "current_rms" in feats:
            _render_sensor_card(
                "Current",
                f"{float(feats['current_rms']):.3f}",
                "A",
                f"Mean: {float(feats.get('current_mean', 0.0)):.3f} A",
                accent="#A78BFA",
            )
        else:
            _render_sensor_card("Current", "—", "A", "Waiting for readings", accent=THEME_COLORS["border"])
    with s3:
        if analysis and "temp_C" in feats:
            _render_sensor_card(
                "Temperature",
                f"{float(feats['temp_C']):.1f}",
                "°C",
                "Surface sensor reading",
                accent="#FB923C",
            )
        else:
            _render_sensor_card("Temperature", "—", "°C", "Waiting for readings", accent=THEME_COLORS["border"])
    with s4:
        if analysis and "rpm" in feats:
            _render_sensor_card(
                "RPM",
                f"{float(feats['rpm']):.0f}",
                "RPM",
                "Filtered rotational speed",
                accent="#2DD4BF",
            )
        else:
            _render_sensor_card("RPM", "—", "RPM", "Waiting for readings", accent=THEME_COLORS["border"])

    st.markdown("")

    # Row C: Compact AI Diagnosis & Fault Status Strip
    if analysis:
        d1, d2, d3, d4 = st.columns(4)
        rf_pred = analysis["predicted_fault"]
        rf_conf = analysis["model_confidence"]
        anom_st = analysis["anomaly_status"]
        anom_score = analysis.get("anomaly_score")
        override = analysis["safety_override_triggered"]
        final_st = analysis["final_status"]

        with d1:
            render_metric_card(
                "Random Forest AI",
                rf_pred,
                f"Class prob. share: {rf_conf:.1%}",
                tone="medium" if rf_pred not in ("NORMAL", "STOPPED") else "low",
            )
        with d2:
            if anom_st == "CALIBRATING":
                collected = int((baseline_resp or {}).get("sample_count", 0))
                req = int((baseline_resp or {}).get("min_samples", 20))
                render_metric_card(
                    "Anomaly Detection",
                    "WAITING FOR BASELINE",
                    f"Calibration {collected}/{req} · Status: CALIBRATING",
                    tone="medium",
                )
            else:
                score_txt = f"IF score: {float(anom_score):.3f}" if anom_score is not None else "BASELINE AVAILABLE"
                render_metric_card(
                    "Anomaly Detection",
                    anom_st,
                    score_txt,
                    tone="high" if anom_st == "ANOMALY" else "low",
                )
        with d3:
            render_metric_card(
                "Safety Override",
                f"TRIGGERED ({final_st})" if override else "Not Triggered",
                "Hard threshold breach" if override else "Within safety thresholds",
                tone="high" if override else "low",
            )
        with d4:
            render_metric_card(
                "Confirmed Status",
                final_st,
                f"3-window check: {analysis['confirmation_count']}/3",
                tone="high" if final_st in ("OVERCURRENT", "OVERHEAT", "UNBALANCE", "LOW_HEALTH") else "low",
            )

        st.markdown(f"**Recommended Action:** {analysis['recommended_action']}")

    # Separated Baseline Calibration, Health Verification & Anomaly Readiness Panel
    bl_panel = format_baseline_status_panel(
        baseline_resp,
        anomaly_status=(analysis.get("anomaly_status") if analysis else None),
    )
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        render_metric_card("Calibration", bl_panel["calibration_text"], "Eligible healthy samples", tone=bl_panel["baseline_tone"])
    with b2:
        render_metric_card("Baseline", bl_panel["baseline_label"], "Statistical reference state", tone=bl_panel["baseline_tone"])
    with b3:
        render_metric_card("Health Verification", bl_panel["health_verification"], "Engineer inspection approval", tone=bl_panel["verification_tone"])
    with b4:
        render_metric_card("Anomaly Detection Readiness", bl_panel["anomaly_readiness"], "Shared Isolation Forest", tone=bl_panel["anomaly_tone"])

    rej_reason = (analysis or {}).get("baseline_rejection_reason") or bl_panel.get("last_rejection_reason")
    if rej_reason:
        st.warning(
            f"**Baseline Sample Rejected:** {rej_reason} "
            f"(Total rejected: {bl_panel['rejected_sample_count']}). Telemetry and fault status were recorded without contaminating the healthy baseline."
        )
    elif bl_panel["baseline_label"] == "READY" and bl_panel["health_verification"] == "PENDING":
        st.caption(
            "Baseline statistics are **READY** for anomaly detection, while **Health verification** remains **PENDING** — synthetic or uninspected calibration never proves physical health."
        )

    # Row D: One Clear Live Trend Chart Area (max 40 recent points)
    st.markdown("#### Live Trend")
    if history_items:
        chart_df = history_records_to_dataframe(history_items[-MAX_FRONTEND_TREND_POINTS:])
        chart_mode = st.radio(
            "Chart View",
            options=["Health & Risk", "Sensor Trends"],
            horizontal=True,
            key="live_sim_chart_mode",
            label_visibility="collapsed",
        )
        if chart_mode == "Health & Risk":
            st.plotly_chart(build_live_health_risk_chart(chart_df), width="stretch")
        else:
            st.plotly_chart(build_live_sensor_chart(chart_df), width="stretch")
    else:
        st.info("No live trend points yet. Click **START SIMULATION** to stream readings to FastAPI.")

    # Row E: Expandable Advanced Intelligence Panels (keeps Live Monitor minimal)
    with st.expander("A. AI Fault Explanation — Why Random Forest predicted this condition", expanded=False):
        render_ai_fault_explanation_section(
            (analysis or {}).get("fault_explanation"),
            key_prefix="live_exp",
        )

    with st.expander("B. Sensor Data Quality — Signal Checks, Score & Rejection Log", expanded=False):
        render_sensor_quality_section(
            (analysis or {}).get("sensor_quality"),
            quality_history=quality_history,
            key_prefix="live_qual",
        )

    # Row F: Small Recent Reading / Event History
    with st.expander("Recent Readings (Last 30)", expanded=bool(history_items)):
        if history_items:
            recent_rows = []
            for item in history_items[:30]:
                meta = ((item.get("diagnostic_features") or {}).get("simulation_metadata") or {})
                f = item.get("extracted_features") or {}
                recent_rows.append(
                    {
                        "Time (UTC)": str(item.get("timestamp", ""))[:19].replace("T", " "),
                        "Source": item.get("source"),
                        "Origin": meta.get("origin") or item.get("source"),
                        "Vib RMS": round(float(f.get("vib_rms", 0.0)), 3) if "vib_rms" in f else None,
                        "Current (A)": round(float(f.get("current_rms", 0.0)), 3) if "current_rms" in f else None,
                        "Temp (°C)": round(float(f.get("temp_C", 0.0)), 1) if "temp_C" in f else None,
                        "AI Fault": item.get("predicted_class"),
                        "Status": item.get("final_status"),
                        "Anomaly": item.get("anomaly_status"),
                        "Health": round(float(item.get("health_index", 0.0)), 1),
                        "Risk": f"{item.get('risk_category')} ({float(item.get('risk_score', 0.0)):.1f})",
                    }
                )
            st.dataframe(pd.DataFrame(recent_rows), width="stretch", hide_index=True)
        else:
            st.caption("No stored readings for this motor yet.")


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    _init_live_state()

    client, _, _ = render_sidebar(compact=True)
    health: HealthCheckResult | None = st.session_state.get("last_health_check")
    _render_top_banner(health)

    if health is not None and not health.reachable:
        st.session_state["live_sim_running"] = False
        st.error(
            f"**Backend Offline (`{client.base_url}`)** — Start the FastAPI backend to monitor motors or run live simulation.\n\n"
            "`python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`"
        )
        return

    try:
        listing = client.list_motors(limit=500)
    except APIClientError as exc:
        st.session_state["live_sim_running"] = False
        render_backend_error(exc, client.base_url)
        return

    motors = list(listing.get("motors") or [])
    if not motors:
        st.session_state["live_sim_running"] = False
        render_empty_state(
            "No Motors Registered Yet",
            "Register a motor first, then return here to monitor live telemetry or run a simulation.",
            action_label="Add Motor",
            target_page="pages/add_motor.py",
            button_key="live_empty_add_motor_btn",
        )
        return

    motor_by_id = {str(m["motor_id"]): m for m in motors}
    motor_ids = list(motor_by_id.keys())

    preferred_id = st.session_state.get("selected_motor_id")
    if preferred_id in motor_ids:
        default_idx = motor_ids.index(preferred_id)
    else:
        default_idx = 0
        st.session_state["selected_motor_id"] = motor_ids[0]

    is_running = bool(st.session_state.get("live_sim_running", False))
    if is_running and st.session_state.get("live_sim_motor_id") not in motor_by_id:
        st.session_state["live_sim_running"] = False
        is_running = False

    # Top Control Bar (outside periodic fragment so Start/Stop always responds immediately)
    c_motor, c_scen, c_start, c_stop = st.columns([1.4, 1.5, 0.9, 0.9])
    with c_motor:
        selected_motor_id = st.selectbox(
            "Motor",
            options=motor_ids,
            index=default_idx,
            format_func=lambda mid: f"{mid} — {motor_by_id[mid].get('name', mid)}",
            key="live_motor_select",
            disabled=is_running,
        )
        st.session_state["selected_motor_id"] = selected_motor_id
    with c_scen:
        scenario_mode = st.selectbox(
            "Simulation Scenario",
            options=list(LIVE_SCENARIO_OPTIONS),
            key="live_scenario_select",
            disabled=is_running,
            help="Reuses the Step 3 synthetic sensor waveform generator.",
        )

    selected_motor_meta = motor_by_id[selected_motor_id]
    motor_active = bool(selected_motor_meta.get("is_active", True))
    model_ready = bool((health.payload or {}).get("model_ready", True)) if health else False
    motor_needs_cal = str(selected_motor_meta.get("calibration_status", "CALIBRATING")) != "READY"
    if st.session_state.get("live_collect_cal_for_motor") != selected_motor_id:
        st.session_state["live_collect_cal_for_motor"] = selected_motor_id
        st.session_state["live_collect_cal_chk"] = motor_needs_cal

    with c_start:
        st.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
        st.button(
            "START SIMULATION",
            type="primary",
            width="stretch",
            disabled=is_running or not motor_active or not model_ready,
            on_click=_on_start_simulation,
            key="live_start_sim_btn",
        )
    with c_stop:
        st.markdown("<div style='height:1.68rem;'></div>", unsafe_allow_html=True)
        st.button(
            "STOP SIMULATION",
            type="secondary",
            width="stretch",
            disabled=not is_running,
            on_click=_on_stop_simulation,
            key="live_stop_sim_btn",
        )

    if motor_needs_cal:
        st.checkbox(
            "Collect eligible NORMAL samples into baseline calibration (requires engineer verification before VERIFIED_HEALTHY)",
            key="live_collect_cal_chk",
            disabled=is_running,
        )

    if not motor_active:
        st.warning(f"Motor `{selected_motor_id}` is inactive. Activate it in Advanced Tools before submitting readings.")
    else:
        st.caption(f"Scenario info: {LIVE_SCENARIO_DESCRIPTIONS[scenario_mode]}")

    if st.session_state.get("live_sim_last_error"):
        st.error(f"Simulation halted on backend error: {st.session_state['live_sim_last_error']}")

    run_interval = LIVE_SIM_INTERVAL_SECONDS if st.session_state.get("live_sim_running") else None

    @st.fragment(run_every=run_interval)
    def _live_monitor_stream() -> None:
        running_now = bool(st.session_state.get("live_sim_running", False))
        active_mid = str(st.session_state.get("live_sim_motor_id") or selected_motor_id)
        if active_mid != selected_motor_id:
            active_mid = selected_motor_id
            running_now = False
            st.session_state["live_sim_running"] = False

        active_scenario = str(st.session_state.get("live_sim_scenario") or scenario_mode)
        step_idx = int(st.session_state.get("live_sim_step", 0))
        seed = int(st.session_state.get("live_sim_seed", 42))

        latest_analysis: dict[str, Any] | None = None
        baseline_resp: dict[str, Any] | None = None
        history_items: list[dict[str, Any]] = []
        quality_history: dict[str, Any] | None = None

        if running_now:
            try:
                collect_bl = bool(st.session_state.get("live_sim_collect_baseline", False))
                _, api_response = execute_live_simulation_tick(
                    client,
                    motor_id=active_mid,
                    scenario_mode=active_scenario,
                    step_index=step_idx,
                    seed=seed,
                    profile=select_profile_for_motor(active_mid),
                    confirm_healthy_baseline=collect_bl,
                )
                if api_response.get("baseline_status") == "READY":
                    st.session_state["live_sim_collect_baseline"] = False
                st.session_state["live_sim_step"] = step_idx + 1
                st.session_state["live_sim_last_result"] = api_response
                st.session_state["live_sim_last_error"] = None
                step_idx = step_idx + 1
                baseline_resp = client.get_baseline(active_mid)
                hist_resp = client.get_motor_history(active_mid, limit=MAX_FRONTEND_TREND_POINTS, offset=0)
                history_items = list(hist_resp.get("items") or [])
                quality_history = client.get_motor_quality(active_mid, limit=25)
                latest_analysis = normalize_analysis_payload(api_response, baseline_resp=baseline_resp)
            except APIClientError as exc:
                st.session_state["live_sim_running"] = False
                st.session_state["live_sim_last_error"] = str(exc)
                render_backend_error(exc, client.base_url)
                return
        else:
            try:
                baseline_resp = client.get_baseline(active_mid)
                latest_resp = client.get_latest_reading(active_mid)
                hist_resp = client.get_motor_history(active_mid, limit=MAX_FRONTEND_TREND_POINTS, offset=0)
                history_items = list(hist_resp.get("items") or [])
                quality_history = client.get_motor_quality(active_mid, limit=25)
                raw_latest = latest_resp.get("latest") if latest_resp.get("has_readings") else None
                latest_analysis = normalize_analysis_payload(raw_latest, baseline_resp=baseline_resp)
            except APIClientError as exc:
                render_backend_error(exc, client.base_url)
                return

        _render_live_dashboard_content(
            analysis=latest_analysis,
            baseline_resp=baseline_resp,
            history_items=history_items,
            quality_history=quality_history,
            is_running=running_now,
            sim_step=step_idx,
            sim_scenario=active_scenario,
        )

    _live_monitor_stream()


if __name__ == "__main__":
    main()
