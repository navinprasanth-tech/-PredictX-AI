"""Page 6: Simulation Lab — Interactive scenario preset & manual feature sandbox via FastAPI."""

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
from dashboard.components.charts import (
    build_class_probabilities_chart,
    build_sensor_comparison_chart,
    build_simulation_gauges_chart,
)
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
from dashboard.config import APP_TITLE

# Representative synthetic operating presets matching Step 3 (STEP3_REPORT.md) ranges.
# NOTE: These are synthetic demonstration presets, NOT calibrated industrial thresholds.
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
            "Classifier vs Anomaly Detector Disagreement: Random Forest predicted `NORMAL`, while Isolation Forest flagged `ANOMALY` (deviation from this motor's healthy envelope that may reflect an unmodeled operating shift)."
        )
    elif rf_cls not in ("NORMAL", "STOPPED") and anom_status == "NORMAL":
        notes.append(
            f"Classifier vs Anomaly Detector Disagreement: Random Forest flagged `{rf_cls}`, while Isolation Forest scored `NORMAL` relative to this motor's fitted baseline."
        )

    if override:
        notes.append(
            f"Deterministic Safety Override Active: Runtime health engine overrode status to `{final_status}` based on threshold limits regardless of tree-vote smoothing."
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
    st.set_page_config(
        page_title=f"Simulation Lab | {APP_TITLE}",
        page_icon=":test_tube:",
        layout="wide",
    )
    apply_industrial_theme()
    _init_session_defaults()
    client, _, _ = render_sidebar()
    render_page_header(
        "Simulation Lab",
        "Interactive synthetic sensor sandbox routing values strictly through FastAPI AI inference, anomaly detection, health, and risk pipelines.",
    )

    st.info(
        "**Synthetic Sandbox Notice:** All values adjusted below are **simulated inputs** (`source=SIMULATED`). "
        "Scenario presets reflect Step 3 synthetic bench distributions and are **not** calibrated industrial thresholds."
    )

    # Load registered motors over HTTP without blocking custom ID entry if empty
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

    st.markdown("### 1. Motor Configuration & Scenario Preset")
    cfg_col1, cfg_col2, cfg_col3 = st.columns(3)

    custom_option = "+ Enter custom Motor ID"
    selector_options = existing_ids + [custom_option] if existing_ids else [custom_option]
    with cfg_col1:
        id_choice = st.selectbox(
            "Target Motor ID",
            options=selector_options,
            key="sim_lab_motor_choice",
        )
        if id_choice == custom_option:
            target_motor_id = st.text_input(
                "Custom Motor ID *",
                value=st.session_state.get("sim_lab_custom_motor_id", "sim_lab_motor_1"),
                key="sim_lab_custom_motor_id",
                help="New Motor IDs will be registered via POST /api/v1/motors when Run AI Prediction is clicked.",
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
            help="Used when registering a new custom Motor ID.",
        ).strip()
    with cfg_col3:
        preset_name = st.selectbox(
            "Operating Scenario Preset",
            options=list(SCENARIO_PRESETS.keys()),
            key="sim_lab_preset",
            on_change=_on_preset_change,
        )
        st.caption(SCENARIO_PRESETS[preset_name]["description"])

    st.markdown("### 2. Simulated Sensor Inputs (Manual Overrides Allowed)")
    st.caption(
        "Representative synthetic values populate when choosing a preset; edit any field freely to test "
        "edge cases through the actual FastAPI ML models."
    )

    s_row1_1, s_row1_2, s_row1_3, s_row1_4 = st.columns(4)
    with s_row1_1:
        vib_rms = st.number_input(
            "Vibration RMS (m/s², simulated)",
            min_value=0.0,
            max_value=50.0,
            step=0.01,
            format="%.3f",
            key="sim_vib_rms",
        )
    with s_row1_2:
        vib_mean = st.number_input(
            "Vibration Mean (m/s², simulated)",
            min_value=0.0,
            max_value=50.0,
            step=0.01,
            format="%.3f",
            key="sim_vib_mean",
        )
    with s_row1_3:
        vib_std = st.number_input(
            "Vibration Std (m/s², simulated)",
            min_value=0.0,
            max_value=25.0,
            step=0.01,
            format="%.3f",
            key="sim_vib_std",
        )
    with s_row1_4:
        rpm_val = st.number_input(
            "Rotational Speed (RPM, simulated)",
            min_value=0.0,
            max_value=3000.0,
            step=10.0,
            format="%.1f",
            key="sim_rpm",
        )

    s_row2_1, s_row2_2, s_row2_3, s_row2_4 = st.columns(4)
    with s_row2_1:
        curr_rms = st.number_input(
            "Current RMS (A, simulated)",
            min_value=0.0,
            max_value=100.0,
            step=0.005,
            format="%.3f",
            key="sim_curr_rms",
        )
    with s_row2_2:
        curr_mean = st.number_input(
            "Current Mean (A, simulated)",
            min_value=0.0,
            max_value=100.0,
            step=0.005,
            format="%.3f",
            key="sim_curr_mean",
        )
    with s_row2_3:
        curr_std = st.number_input(
            "Current Std (A, simulated)",
            min_value=0.0,
            max_value=100.0,
            step=0.005,
            format="%.3f",
            key="sim_curr_std",
        )
    with s_row2_4:
        temp_c = st.number_input(
            "Temperature (°C, simulated)",
            min_value=-55.0,
            max_value=125.0,
            step=0.5,
            format="%.1f",
            key="sim_temp_c",
        )

    run_clicked = st.button("Run AI Prediction", type="primary", width="stretch")

    if run_clicked:
        if not target_motor_id or any(ch in target_motor_id for ch in ("/", "\\", "\x00")):
            st.error("Motor ID must be a non-empty string without '/', '\\', or control characters.")
        elif temp_c == -127.0:
            st.error("Temperature -127.0 °C corresponds to a DS18B20 disconnect sentinel and is invalid.")
        elif not backend_online:
            st.error("Cannot run AI prediction while the FastAPI backend is offline.")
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
                            "scenario_label": SCENARIO_PRESETS[preset_name]["code"],
                            "preset_name": preset_name,
                        },
                    },
                )
                st.session_state["sim_lab_last_result"] = response
                st.session_state["sim_lab_last_motor_cfg"] = (
                    existing_meta.get("configuration")
                    or {"temperature_threshold_c": 60.0, "current_rms_threshold": 0.25}
                )
            except APIClientError as exc:
                render_backend_error(exc, client.base_url)

    last_result: dict[str, Any] | None = st.session_state.get("sim_lab_last_result")
    if last_result is not None:
        st.divider()
        st.markdown("### 3. Backend AI Prediction & Risk Assessment Results")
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
            f"{status_badge_html(last_result.get('final_status'))} "
            f"&nbsp; **Reading ID:** `{last_result.get('reading_id')}`",
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_metric_card(
                "Random Forest Condition",
                str(last_result.get("predicted_fault", "—")),
                f"Vote proportion: {float(last_result.get('model_confidence', 0.0)):.1%} · Confirmed: {last_result.get('final_status')}",
                tone="medium" if last_result.get("predicted_fault") != "NORMAL" else "low",
            )
        with m2:
            a_score = last_result.get("anomaly_score")
            render_metric_card(
                "Anomaly Detection",
                anom_status,
                f"Score: {a_score:.4f} (Baseline: {last_result.get('baseline_status')})"
                if a_score is not None
                else f"Baseline: {last_result.get('baseline_status')}",
                tone=anom_tone,
            )
        with m3:
            render_metric_card(
                "Health Index",
                f"{h_val:.1f} / 100",
                "Condition indicator (Not RUL)",
                tone=h_tone,
            )
        with m4:
            render_metric_card(
                "Maintenance Score",
                f"{int(last_result.get('maintenance_score', -1))} pts",
                str(last_result.get("maintenance_advice", "—")),
                tone=h_tone,
            )
        with m5:
            render_metric_card(
                "Risk Score",
                f"{float(last_result.get('risk_score', 0.0)):.1f} / 100",
                f"Category: {rcat} · Operational triage",
                tone=risk_tone,
            )

        rec_text = (
            last_result.get("recommended_action")
            or last_result.get("maintenance_recommendation")
            or "None"
        )
        rec_fn = st.error if rcat == "HIGH" else (st.warning if rcat == "MEDIUM" else st.success)
        rec_fn(f"**Maintenance Recommendation:** {rec_text}")

        for note in _build_disagreement_notes(last_result):
            st.warning(note)

        reasons = last_result.get("contributing_reasons") or []
        if reasons:
            st.markdown("**Risk Contributing Reasons:**")
            for reason in reasons:
                st.markdown(f"- {reason}")

        render_ai_vs_confirmed_notice()

        submitted_feats = dict(last_result.get("extracted_features") or {})
        motor_cfg = st.session_state.get("sim_lab_last_motor_cfg") or {}

        st.markdown("### 4. Interactive Plotly Telemetry & Result Charts")
        st.plotly_chart(
            build_simulation_gauges_chart(
                submitted_feats,
                risk_score=float(last_result.get("risk_score", 0.0)),
                temp_threshold_c=float(motor_cfg.get("temperature_threshold_c", 60.0)),
                current_threshold_a=float(motor_cfg.get("current_rms_threshold", 0.25)),
            ),
            width="stretch",
        )

        c_left, c_right = st.columns([1.3, 1.0])
        with c_left:
            st.plotly_chart(
                build_sensor_comparison_chart(
                    submitted_feats,
                    SCENARIO_PRESETS["Normal operation"]["features"],
                ),
                width="stretch",
            )
        with c_right:
            probs = last_result.get("class_probabilities") or {}
            if probs:
                st.plotly_chart(build_class_probabilities_chart(probs), width="stretch")

        st.markdown("**Submitted 8-Feature Input Vector (`extracted_features` returned by backend):**")
        st.dataframe(pd.DataFrame([submitted_feats]), width="stretch", hide_index=True)

    st.divider()
    st.markdown("### 5. Recent Simulation History (Simulated vs Hardware Clearly Separated)")
    if backend_online and target_motor_id:
        try:
            sim_hist = client.get_motor_history(
                target_motor_id,
                limit=25,
                offset=0,
                source="SIMULATED",
            )
            hw_hist = client.get_motor_history(
                target_motor_id,
                limit=1,
                offset=0,
                source="HARDWARE",
            )
            sim_items = list(sim_hist.get("items") or [])
            hw_total = int(hw_hist.get("total", 0))
            st.caption(
                f"Motor `{target_motor_id}` · Stored `SIMULATED` records: **{sim_hist.get('total', 0)}** · "
                f"Stored `HARDWARE` records: **{hw_total}** (excluded from this simulation log)"
            )
            if sim_items:
                hist_df = pd.DataFrame(
                    [
                        {
                            "Timestamp": it.get("timestamp"),
                            "Origin": ((it.get("diagnostic_features") or {}).get("simulation_metadata") or {}).get(
                                "origin", "BATCH_SIMULATOR"
                            ),
                            "Scenario Metadata": ((it.get("diagnostic_features") or {}).get("simulation_metadata") or {}).get(
                                "scenario_label", "—"
                            ),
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
                st.info(
                    f"No simulated readings stored for `{target_motor_id}` yet. "
                    "Click **Run AI Prediction** above to evaluate and store a Simulation Lab run."
                )
        except APIClientError as exc:
            if getattr(exc, "status_code", None) == 404:
                st.info(
                    f"`{target_motor_id}` is not registered yet. Submitting **Run AI Prediction** "
                    "will register it and store its first Simulation Lab run."
                )
            else:
                render_backend_error(exc, client.base_url)


if __name__ == "__main__":
    main()
