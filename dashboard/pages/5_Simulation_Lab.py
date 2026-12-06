"""Page 5: Simulation Lab — Interactive scenario sandbox + Fault Scenario Replay via FastAPI."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.charts import (
    build_class_probabilities_chart,
    build_fault_replay_trend_chart,
    build_sensor_comparison_chart,
    build_simulation_gauges_chart,
)
from dashboard.components.passport import render_abnormality_explanation
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_ai_vs_confirmed_notice,
    render_backend_error,
    render_metric_card,
    render_page_header,
    risk_badge_html,
    source_badge_html,
    status_badge_html,
)
from dashboard.config import APP_TITLE, VIEW_MODE_TECHNICAL
from simulator.generate_data import HISTORICAL_REPLAY_EPOCH, WINDOW_STEP_SECONDS, generate_motor_series

# Representative synthetic presets matching Step 3 (STEP3_REPORT.md) ranges.
# NOTE: Representative synthetic demonstration presets, NOT calibrated industrial thresholds.
SCENARIO_PRESETS: dict[str, dict[str, Any]] = {
    "Normal operation": {
        "code": "NORMAL",
        "description": "Representative healthy steady-state values from Step 3 synthetic baseline.",
        "features": {
            "vib_rms": 9.028,
            "vib_mean": 9.026,
            "vib_std": 0.178,
            "current_rms": 0.214,
            "current_mean": 0.167,
            "current_std": 0.133,
            "temp_C": 38.0,
            "rpm": 1334.0,
        },
    },
    "Overcurrent": {
        "code": "OVERCURRENT",
        "description": "Elevated current draw (~0.27 A RMS) with slight speed sag and mild heating.",
        "features": {
            "vib_rms": 9.029,
            "vib_mean": 9.027,
            "vib_std": 0.185,
            "current_rms": 0.272,
            "current_mean": 0.214,
            "current_std": 0.168,
            "temp_C": 41.0,
            "rpm": 1314.0,
        },
    },
    "Overheating": {
        "code": "OVERHEAT",
        "description": "Elevated surface temperature (>= 60 C provisional threshold) at nominal load.",
        "features": {
            "vib_rms": 9.033,
            "vib_mean": 9.030,
            "vib_std": 0.218,
            "current_rms": 0.220,
            "current_mean": 0.172,
            "current_std": 0.137,
            "temp_C": 62.5,
            "rpm": 1333.0,
        },
    },
    "Stopped motor": {
        "code": "STOPPED",
        "description": "Stationary motor (0 RPM, residual sub-deadband current, ambient vibration floor).",
        "features": {
            "vib_rms": 9.022,
            "vib_mean": 9.021,
            "vib_std": 0.054,
            "current_rms": 0.042,
            "current_mean": 0.022,
            "current_std": 0.036,
            "temp_C": 31.0,
            "rpm": 0.0,
        },
    },
    "Unbalance": {
        "code": "UNBALANCE",
        "description": "Elevated rotational vibration std (~0.58 m/s^2) simulating rotor unbalance.",
        "features": {
            "vib_rms": 9.085,
            "vib_mean": 9.066,
            "vib_std": 0.585,
            "current_rms": 0.231,
            "current_mean": 0.182,
            "current_std": 0.143,
            "temp_C": 42.5,
            "rpm": 1328.0,
        },
    },
    "Custom input": {
        "code": "CUSTOM",
        "description": "Manual user-defined synthetic feature vector for interactive what-if testing.",
        "features": None,
    },
}

_WIDGET_TO_FEATURE: dict[str, str] = {
    "sim_vib_rms": "vib_rms",
    "sim_vib_mean": "vib_mean",
    "sim_vib_std": "vib_std",
    "sim_curr_rms": "current_rms",
    "sim_curr_mean": "current_mean",
    "sim_curr_std": "current_std",
    "sim_temp_c": "temp_C",
    "sim_rpm": "rpm",
}

REPLAY_SEQUENCES: dict[str, list[str]] = {
    "Normal -> Gradual Unbalance -> Overcurrent (9 windows)": [
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "UNBALANCE",
        "UNBALANCE",
        "UNBALANCE",
        "OVERCURRENT",
        "OVERCURRENT",
        "OVERCURRENT",
    ],
    "Normal -> Thermal Overheat Ramp (8 windows)": [
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "OVERHEAT",
        "OVERHEAT",
        "OVERHEAT",
        "OVERHEAT",
        "OVERHEAT",
    ],
    "Normal -> Unknown Compound Anomaly (8 windows)": [
        "NORMAL",
        "NORMAL",
        "NORMAL",
        "UNKNOWN_COMPOUND",
        "UNKNOWN_COMPOUND",
        "UNKNOWN_COMPOUND",
        "UNKNOWN_COMPOUND",
        "UNKNOWN_COMPOUND",
    ],
}


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Simulation Lab | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def _apply_preset_values(preset_name: str) -> None:
    preset = SCENARIO_PRESETS.get(preset_name)
    if not preset or preset["features"] is None:
        return
    feats = preset["features"]
    for widget_key, feat_key in _WIDGET_TO_FEATURE.items():
        st.session_state[widget_key] = float(feats[feat_key])


def _on_preset_change() -> None:
    selected = st.session_state.get("sim_lab_preset", "Normal operation")
    _apply_preset_values(selected)


def _init_session_defaults() -> None:
    if "sim_lab_preset" not in st.session_state:
        st.session_state["sim_lab_preset"] = "Normal operation"
    defaults = SCENARIO_PRESETS["Normal operation"]["features"]
    for widget_key, feat_key in _WIDGET_TO_FEATURE.items():
        if widget_key not in st.session_state:
            st.session_state[widget_key] = float(defaults[feat_key])


def _build_disagreement_notes(result: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    rf_cls = str(result.get("predicted_fault", "NORMAL"))
    final_status = str(result.get("final_status", "NORMAL"))
    anom_status = str(result.get("anomaly_status", "CALIBRATING"))
    conf = float(result.get("model_confidence", 0.0))
    conf_count = int(result.get("confirmation_count", 0))
    override = bool(result.get("safety_override_triggered", False))

    if anom_status == "CALIBRATING":
        notes.append(
            "Isolation Forest baseline is `CALIBRATING`: anomaly detection is pending healthy calibration and did not score deviation."
        )
    elif rf_cls == "NORMAL" and anom_status == "ANOMALY":
        notes.append(
            "Classifier vs Anomaly Detector Disagreement: Random Forest predicted `NORMAL`, while Isolation Forest flagged `ANOMALY`."
        )
    elif rf_cls not in ("NORMAL", "STOPPED") and anom_status == "NORMAL":
        notes.append(
            f"Classifier vs Anomaly Detector Disagreement: Random Forest flagged `{rf_cls}`, while Isolation Forest scored `NORMAL` relative to this motor's fitted baseline."
        )

    if override:
        notes.append(
            f"Deterministic Safety Override Active: Runtime health engine overrode status to `{final_status}` based on threshold limits."
        )
    elif rf_cls not in ("NORMAL", "STOPPED") and final_status == "NORMAL":
        notes.append(
            f"Unconfirmed Classifier Candidate: Random Forest predicted `{rf_cls}` (confirmation {conf_count}/3 consecutive windows); physical fault confirmation is still pending."
        )

    if conf < 0.70:
        notes.append(
            f"Moderate/Low Classifier Vote Consensus: Random Forest top vote proportion is `{conf:.1%}`."
        )
    return notes


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    _init_session_defaults()
    client, _, _ = render_sidebar()
    view_mode = st.session_state.get("view_mode", "Engineer View")

    render_page_header(
        "Simulation Lab",
        "Interactive synthetic sensor sandbox and Fault Scenario Replay routed through FastAPI AI pipelines.",
        view_mode=view_mode,
    )

    st.info(
        "**Synthetic Sandbox Notice:** All inputs and replay streams on this page are **synthetic simulations** (`source=SIMULATED`). "
        "Scenario presets reflect Step 3 bench distributions and are **not** calibrated industrial thresholds."
    )

    registered_motors: list[dict[str, Any]] = []
    backend_online = True
    try:
        listing = client.list_motors(limit=500)
        registered_motors = list(listing.get("motors") or [])
    except APIClientError as exc:
        backend_online = False
        render_backend_error(exc, client.base_url)

    existing_ids = [str(m["motor_id"]) for m in registered_motors]
    motor_by_id = {str(m["motor_id"]): m for m in registered_motors}

    st.markdown("### 1. Motor Selection & Preset Configuration")
    cfg_col1, cfg_col2, cfg_col3 = st.columns(3)
    custom_option = "+ Enter custom Motor ID"
    selector_options = existing_ids + [custom_option] if existing_ids else [custom_option]

    with cfg_col1:
        id_choice = st.selectbox("Target Motor ID", options=selector_options, key="sim_lab_motor_choice")
        if id_choice == custom_option:
            target_motor_id = st.text_input(
                "Custom Motor ID *",
                value=st.session_state.get("sim_lab_custom_motor_id", "sim_lab_motor_1"),
                key="sim_lab_custom_motor_id",
            ).strip()
        else:
            target_motor_id = id_choice

    existing_meta = motor_by_id.get(target_motor_id, {})
    default_name = str(existing_meta.get("name") or target_motor_id or "Simulated Lab Motor")
    if st.session_state.get("sim_lab_last_target_id") != target_motor_id:
        st.session_state["sim_lab_last_target_id"] = target_motor_id
        st.session_state["sim_lab_motor_name"] = default_name

    with cfg_col2:
        motor_name = st.text_input(
            "Motor Name",
            key="sim_lab_motor_name",
            disabled=bool(existing_meta),
        ).strip()
    with cfg_col3:
        preset_name = st.selectbox(
            "Operating Scenario Preset",
            options=list(SCENARIO_PRESETS.keys()),
            key="sim_lab_preset",
            on_change=_on_preset_change,
        )
        st.caption(SCENARIO_PRESETS[preset_name]["description"])

    tab_single, tab_replay = st.tabs(["Single-Window Manual Simulation", "Fault Scenario Replay"])

    with tab_single:
        st.markdown("### 2. Simulated Sensor Inputs (Manual Overrides Allowed)")
        s_row1_1, s_row1_2, s_row1_3, s_row1_4 = st.columns(4)
        with s_row1_1:
            vib_rms = st.number_input("Vibration RMS (m/s², simulated)", min_value=0.0, max_value=50.0, step=0.01, format="%.3f", key="sim_vib_rms")
        with s_row1_2:
            vib_mean = st.number_input("Vibration Mean (m/s², simulated)", min_value=0.0, max_value=50.0, step=0.01, format="%.3f", key="sim_vib_mean")
        with s_row1_3:
            vib_std = st.number_input("Vibration Std (m/s², simulated)", min_value=0.0, max_value=25.0, step=0.01, format="%.3f", key="sim_vib_std")
        with s_row1_4:
            rpm_val = st.number_input("Rotational Speed (RPM, simulated)", min_value=0.0, max_value=3000.0, step=10.0, format="%.1f", key="sim_rpm")

        s_row2_1, s_row2_2, s_row2_3, s_row2_4 = st.columns(4)
        with s_row2_1:
            curr_rms = st.number_input("Current RMS (A, simulated)", min_value=0.0, max_value=100.0, step=0.005, format="%.3f", key="sim_curr_rms")
        with s_row2_2:
            curr_mean = st.number_input("Current Mean (A, simulated)", min_value=0.0, max_value=100.0, step=0.005, format="%.3f", key="sim_curr_mean")
        with s_row2_3:
            curr_std = st.number_input("Current Std (A, simulated)", min_value=0.0, max_value=100.0, step=0.005, format="%.3f", key="sim_curr_std")
        with s_row2_4:
            temp_c = st.number_input("Temperature (°C, simulated)", min_value=-55.0, max_value=125.0, step=0.5, format="%.1f", key="sim_temp_c")

        run_clicked = st.button("Run AI Prediction", type="primary", width="stretch")

        if run_clicked:
            if not target_motor_id or any(ch in target_motor_id for ch in ("/", "\\", "\x00")):
                st.error("Motor ID must be non-empty without '/', '\\', or control characters.")
            elif temp_c == -127.0:
                st.error("Temperature -127.0 °C corresponds to DS18B20 disconnect sentinel and is invalid.")
            elif not backend_online:
                st.error("Cannot run AI prediction while FastAPI backend is offline.")
            else:
                try:
                    if target_motor_id not in motor_by_id:
                        client.register_motor(
                            {
                                "motor_id": target_motor_id,
                                "name": motor_name or target_motor_id,
                                "description": "Created from Simulation Lab",
                                "is_active": True,
                            }
                        )
                    preset_cfg = SCENARIO_PRESETS.get(preset_name) or {}
                    preset_feats = preset_cfg.get("features")
                    submitted_map = {
                        "vib_rms": float(vib_rms),
                        "vib_mean": float(vib_mean),
                        "vib_std": float(vib_std),
                        "current_rms": float(curr_rms),
                        "current_mean": float(curr_mean),
                        "current_std": float(curr_std),
                        "rpm": float(rpm_val),
                        "temp_C": float(temp_c),
                    }
                    matches_preset = isinstance(preset_feats, dict) and all(
                        abs(submitted_map[k] - float(preset_feats[k])) <= 1e-6
                        for k in submitted_map
                    )
                    effective_scenario_label = (
                        preset_cfg.get("code", "CUSTOM") if matches_preset else "CUSTOM_MANUAL"
                    )
                    effective_preset_name = (
                        preset_name if matches_preset else f"{preset_name} (custom-edited)"
                    )
                    response = client.submit_feature_reading(
                        target_motor_id,
                        {
                            "vib_rms": float(vib_rms),
                            "vib_mean": float(vib_mean),
                            "vib_std": float(vib_std),
                            "current_rms": float(curr_rms),
                            "current_mean": float(curr_mean),
                            "current_std": float(curr_std),
                            "rpm": float(rpm_val),
                            "temp_c": float(temp_c),
                            "source": "SIMULATED",
                            "simulation_metadata": {
                                "origin": "SIMULATION_LAB",
                                "scenario_label": effective_scenario_label,
                                "preset_name": effective_preset_name,
                            },
                        },
                    )
                    st.session_state["sim_lab_last_result"] = response
                    st.session_state["sim_lab_last_motor_cfg"] = (
                        existing_meta.get("configuration")
                        or {"temperature_threshold_c": 60.0, "current_rms_threshold": 0.25, "vib_std_threshold": 0.35}
                    )
                except APIClientError as exc:
                    render_backend_error(exc, client.base_url)

        last_result: dict[str, Any] | None = st.session_state.get("sim_lab_last_result")
        if last_result is not None:
            st.divider()
            st.markdown("### 3. Backend AI Prediction, Baseline Comparison & Risk Results")
            rcat = str(last_result.get("risk_category", "LOW"))
            risk_tone = "high" if rcat == "HIGH" else ("medium" if rcat == "MEDIUM" else "low")
            h_val = float(last_result.get("health_index", -1.0))
            h_tone = "low" if h_val >= 75.0 else ("medium" if h_val >= 30.0 else "high")
            anom_status = str(last_result.get("anomaly_status", "CALIBRATING"))
            anom_tone = "high" if anom_status == "ANOMALY" else ("medium" if anom_status == "CALIBRATING" else "low")

            st.markdown(
                f"**Motor ID:** `{last_result.get('motor_id')}` &nbsp; "
                f"{source_badge_html(last_result.get('source'))} "
                f"{risk_badge_html(rcat)} "
                f"{status_badge_html(last_result.get('final_status'))}",
                unsafe_allow_html=True,
            )

            m1, m2, m3, m4 = st.columns(4)
            override_active = bool(last_result.get("safety_override_triggered", False))
            final_st = str(last_result.get("final_status", "NORMAL"))
            rf_fault = str(last_result.get("predicted_fault", "—"))
            rf_conf = float(last_result.get("model_confidence", 0.0))
            conf_count = int(last_result.get("confirmation_count", 0))
            with m1:
                render_metric_card(
                    "Random Forest Prediction",
                    rf_fault,
                    f"RF vote share: {rf_conf:.1%} (Not failure prob.)",
                    tone="medium" if rf_fault not in ("NORMAL", "STOPPED") else "low",
                )
            with m2:
                a_score = last_result.get("anomaly_score")
                render_metric_card(
                    "Anomaly Detection",
                    anom_status,
                    f"IF Score: {a_score:.4f}" if a_score is not None else f"Baseline: {last_result.get('baseline_status')}",
                    tone=anom_tone,
                )
            with m3:
                render_metric_card(
                    "Safety Override",
                    f"TRIGGERED ({final_st})" if override_active else "Not Triggered",
                    "Hard safety limit exceeded" if override_active else "Within configured safety limits",
                    tone="high" if override_active else "low",
                )
            with m4:
                final_sub = (
                    "Forced by safety threshold rule"
                    if override_active
                    else (
                        "Critical health override (<30)"
                        if final_st == "LOW_HEALTH"
                        else f"Confirmation window: {conf_count}/3"
                    )
                )
                render_metric_card(
                    "Final Runtime Status",
                    final_st,
                    final_sub,
                    tone="high" if final_st in ("OVERHEAT", "OVERCURRENT", "UNBALANCE", "LOW_HEALTH") else "low",
                )

            m5, m6, m7 = st.columns(3)
            with m5:
                render_metric_card("Health Index", f"{h_val:.1f} / 100", "Condition indicator (Not RUL)", tone=h_tone)
            with m6:
                render_metric_card("Maintenance Score", f"{int(last_result.get('maintenance_score', -1))} pts", f"{last_result.get('maintenance_advice', '—')} (Not RUL)", tone=h_tone)
            with m7:
                render_metric_card("Risk Score", f"{float(last_result.get('risk_score', 0.0)):.1f} / 100", f"Category: {rcat} · Operational triage (Not prob.)", tone=risk_tone)

            rec_text = last_result.get("recommended_action") or last_result.get("maintenance_recommendation") or "None"
            rec_fn = st.error if rcat == "HIGH" else (st.warning if rcat == "MEDIUM" else st.success)
            rec_fn(f"**Maintenance Recommendation:** {rec_text}")

            with st.expander("Reference Sensor Domain & Units Guide (Pretrained Model Contract)", expanded=False):
                st.markdown(
                    "- **Vibration Magnitude (`vib_rms`, `vib_mean`):** Expects accelerometer magnitude **with Earth gravity retained** (`~9.0–9.4 m/s²` normal). Dynamic spread `vib_std` normal is `~0.16–0.22 m/s²` (default warning limit `0.35 m/s²`).\n"
                    "- **Rectified Current (`current_rms`, `current_mean`):** Trained on ACS37800 bench data (`~0.21–0.23 A` normal; default safety override threshold `0.25 A`). Entering multi-amp values (`>= 0.25 A`) intentionally triggers **Safety Override: OVERCURRENT**.\n"
                    "- **Temperature (`temp_C`):** Normal steady range `~35–42 °C`; default thermal safety override `60.0 °C`.\n"
                    "- **Speed (`rpm`):** Normal operating band `~1150–1500 RPM`; `< 100 RPM` classifies as `STOPPED`."
                )

            for note in _build_disagreement_notes(last_result):
                st.warning(note)

            # Baseline comparison & explainability using actual backend baseline
            try:
                b_resp = client.get_baseline(str(last_result.get("motor_id")))
            except APIClientError:
                b_resp = None
            render_abnormality_explanation(
                {
                    "extracted_features": last_result.get("extracted_features"),
                    "predicted_class": last_result.get("predicted_fault"),
                    "confidence": last_result.get("model_confidence"),
                    "final_status": last_result.get("final_status"),
                    "anomaly_status": last_result.get("anomaly_status"),
                    "anomaly_score": last_result.get("anomaly_score"),
                    "risk_category": last_result.get("risk_category"),
                    "confirmation_count": last_result.get("confirmation_count"),
                    "safety_override_triggered": last_result.get("safety_override_triggered"),
                },
                baseline_resp=b_resp,
                motor_cfg=st.session_state.get("sim_lab_last_motor_cfg") or {},
            )

            submitted_feats = dict(last_result.get("extracted_features") or {})
            motor_cfg = st.session_state.get("sim_lab_last_motor_cfg") or {}

            st.plotly_chart(
                build_simulation_gauges_chart(
                    submitted_feats,
                    risk_score=float(last_result.get("risk_score", 0.0)),
                    temp_threshold_c=float(motor_cfg.get("temperature_threshold_c", 60.0)),
                    current_threshold_a=float(motor_cfg.get("current_rms_threshold", 0.25)),
                ),
                width="stretch",
            )

            c_l, c_r = st.columns([1.3, 1.0])
            with c_l:
                st.plotly_chart(
                    build_sensor_comparison_chart(submitted_feats, SCENARIO_PRESETS["Normal operation"]["features"]),
                    width="stretch",
                )
            with c_r:
                probs = last_result.get("class_probabilities") or {}
                if probs:
                    st.plotly_chart(build_class_probabilities_chart(probs), width="stretch")

            if view_mode == VIEW_MODE_TECHNICAL:
                st.dataframe(pd.DataFrame([submitted_feats]), width="stretch", hide_index=True)

            render_ai_vs_confirmed_notice()

    with tab_replay:
        st.markdown("### Fault Scenario Replay (Real Simulator -> FastAPI Pipeline)")
        st.caption(
            "Generates a multi-window tri-axial 150-sample vibration + 500-sample current sequence via the Step 3 "
            "simulator and submits each window chronologically through `POST /api/v1/motors/{id}/readings`."
        )
        rp_col1, rp_col2, rp_col3 = st.columns([1.8, 1.2, 0.8])
        with rp_col1:
            replay_seq_name = st.selectbox("Replay Progression Scenario", options=list(REPLAY_SEQUENCES.keys()), key="sim_replay_seq")
        with rp_col2:
            replay_ts_mode = st.selectbox(
                "Replay Timestamp Mode",
                options=["Current UTC (Live Simulation)", "Historical Replay (Fixed Epoch)"],
                key="sim_replay_ts_mode",
            )
        with rp_col3:
            replay_seed = st.number_input("Replay Seed", min_value=1, max_value=99999, value=42, step=1, key="sim_replay_seed")

        run_replay = st.button("Run Fault Scenario Replay", type="primary", key="run_fault_replay_btn", width="stretch")
        if run_replay:
            if not target_motor_id or any(ch in target_motor_id for ch in ("/", "\\", "\x00")):
                st.error("Motor ID must be valid before starting replay.")
            elif not backend_online:
                st.error("Cannot run Fault Scenario Replay while FastAPI backend is offline.")
            else:
                try:
                    if target_motor_id not in motor_by_id:
                        client.register_motor(
                            {
                                "motor_id": target_motor_id,
                                "name": motor_name or target_motor_id,
                                "description": "Created for Simulation Lab Fault Replay",
                                "is_active": True,
                            }
                        )
                    scenario_seq = REPLAY_SEQUENCES[replay_seq_name]
                    is_hist_replay = replay_ts_mode.startswith("Historical Replay")
                    if is_hist_replay:
                        replay_start = HISTORICAL_REPLAY_EPOCH
                    else:
                        replay_start = datetime.now(timezone.utc) - timedelta(
                            seconds=max(0, len(scenario_seq) - 1) * WINDOW_STEP_SECONDS
                        )
                    series = generate_motor_series(
                        motor_id=target_motor_id,
                        scenarios=scenario_seq,
                        seed=int(replay_seed),
                        start_time=replay_start,
                        historical_replay=is_hist_replay,
                    )
                    replay_rows: list[dict[str, Any]] = []
                    for step_idx, rec in enumerate(series, 1):
                        res = client.submit_sensor_reading(
                            target_motor_id,
                            {
                                "vibration_samples": rec.vibration_xyz.tolist(),
                                "current_samples": rec.current_samples.tolist(),
                                "rpm": float(rec.raw_rpm),
                                "temp_c": float(rec.temp_C),
                                "timestamp": rec.timestamp,
                                "source": "SIMULATED",
                                "simulation_metadata": {
                                    "origin": "HISTORICAL_REPLAY" if is_hist_replay else "FAULT_REPLAY",
                                    "historical_replay": bool(rec.is_historical_replay),
                                    "scenario_label": rec.scenario_label,
                                    "replay_step": step_idx,
                                },
                            },
                        )
                        replay_rows.append(
                            {
                                "step": step_idx,
                                "scenario_metadata": rec.scenario_label,
                                "predicted_fault": res.get("predicted_fault"),
                                "final_status": res.get("final_status"),
                                "anomaly_status": res.get("anomaly_status"),
                                "health_index": float(res.get("health_index", 0.0)),
                                "risk_score": float(res.get("risk_score", 0.0)),
                                "risk_category": res.get("risk_category"),
                                "safety_override": bool(res.get("safety_override_triggered", False)),
                                "confirmation": f"{res.get('confirmation_count', 0)}/3",
                            }
                        )
                    st.session_state["sim_replay_results"] = replay_rows
                except APIClientError as exc:
                    render_backend_error(exc, client.base_url)

        replay_rows = st.session_state.get("sim_replay_results")
        if replay_rows:
            replay_df = pd.DataFrame(replay_rows)
            st.plotly_chart(build_fault_replay_trend_chart(replay_df), width="stretch")
            st.dataframe(replay_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("### 4. Recent Simulation History (Simulated vs Hardware Clearly Separated)")
    if backend_online and target_motor_id:
        try:
            sim_hist = client.get_motor_history(target_motor_id, limit=25, offset=0, source="SIMULATED")
            hw_hist = client.get_motor_history(target_motor_id, limit=1, offset=0, source="HARDWARE")
            sim_items = list(sim_hist.get("items") or [])
            st.caption(
                f"Motor `{target_motor_id}` · Stored `SIMULATED` records: **{sim_hist.get('total', 0)}** · "
                f"Stored `HARDWARE` records: **{hw_hist.get('total', 0)}** (excluded from simulation history)"
            )
            if sim_items:
                hist_df = pd.DataFrame(
                    [
                        {
                            "Timestamp": it.get("timestamp"),
                            "Origin": ((it.get("diagnostic_features") or {}).get("simulation_metadata") or {}).get("origin", "BATCH_SIMULATOR"),
                            "Scenario Metadata": ((it.get("diagnostic_features") or {}).get("simulation_metadata") or {}).get("scenario_label", "—"),
                            "Source": it.get("source"),
                            "RF Condition": it.get("predicted_class"),
                            "Confirmed Status": it.get("final_status"),
                            "Anomaly": it.get("anomaly_status"),
                            "Health": it.get("health_index"),
                            "Risk": f"{it.get('risk_category')} ({float(it.get('risk_score', 0.0)):.1f})",
                        }
                        for it in sim_items
                    ]
                )
                st.dataframe(hist_df, width="stretch", hide_index=True)
            else:
                st.info(f"No simulated readings stored for `{target_motor_id}` yet.")
        except APIClientError as exc:
            if getattr(exc, "status_code", None) == 404:
                st.info(f"`{target_motor_id}` is not registered yet. Submitting **Run AI Prediction** will register it.")
            else:
                render_backend_error(exc, client.base_url)


if __name__ == "__main__":
    main()
