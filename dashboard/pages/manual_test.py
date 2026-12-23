"""Screen 3: Manual Test — Independent 8-feature AI analysis against FastAPI."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from dashboard.api_client import APIClientError, HealthCheckResult
from dashboard.components.charts import build_class_probabilities_chart
from dashboard.components.explain_quality import (
    render_ai_fault_explanation_section,
    render_sensor_quality_section,
)
from dashboard.components.live_simulation import format_live_condition_label, normalize_analysis_payload
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    format_baseline_status_panel,
    render_backend_error,
    render_empty_state,
    render_metric_card,
    render_page_header,
    risk_badge_html,
    source_badge_html,
    status_badge_html,
)
from dashboard.config import APP_TITLE

MANUAL_TEST_PRESETS: dict[str, dict[str, float] | None] = {
    "Normal reference": {
        "vib_rms": 9.028,
        "vib_mean": 9.026,
        "vib_std": 0.178,
        "current_rms": 0.214,
        "current_mean": 0.167,
        "current_std": 0.133,
        "rpm": 1334.0,
        "temp_C": 38.0,
    },
    "Unbalance": {
        "vib_rms": 9.085,
        "vib_mean": 9.066,
        "vib_std": 0.585,
        "current_rms": 0.231,
        "current_mean": 0.182,
        "current_std": 0.143,
        "rpm": 1328.0,
        "temp_C": 42.5,
    },
    "Overcurrent": {
        "vib_rms": 9.029,
        "vib_mean": 9.027,
        "vib_std": 0.185,
        "current_rms": 0.272,
        "current_mean": 0.214,
        "current_std": 0.168,
        "rpm": 1314.0,
        "temp_C": 41.0,
    },
    "Overheating": {
        "vib_rms": 9.033,
        "vib_mean": 9.030,
        "vib_std": 0.218,
        "current_rms": 0.220,
        "current_mean": 0.172,
        "current_std": 0.137,
        "rpm": 1333.0,
        "temp_C": 62.5,
    },
    "Stopped motor": {
        "vib_rms": 9.022,
        "vib_mean": 9.021,
        "vib_std": 0.054,
        "current_rms": 0.042,
        "current_mean": 0.022,
        "current_std": 0.036,
        "rpm": 0.0,
        "temp_C": 31.0,
    },
    "Custom": None,
}

_MANUAL_FIELD_MAP: dict[str, str] = {
    "mt_vib_rms": "vib_rms",
    "mt_vib_mean": "vib_mean",
    "mt_vib_std": "vib_std",
    "mt_curr_rms": "current_rms",
    "mt_curr_mean": "current_mean",
    "mt_curr_std": "current_std",
    "mt_rpm": "rpm",
    "mt_temp_c": "temp_C",
}


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Manual Test | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def _init_manual_defaults() -> None:
    if "manual_test_preset" not in st.session_state:
        st.session_state["manual_test_preset"] = "Normal reference"
    base = MANUAL_TEST_PRESETS["Normal reference"] or {}
    for w_key, f_key in _MANUAL_FIELD_MAP.items():
        if w_key not in st.session_state:
            st.session_state[w_key] = float(base[f_key])


def _on_manual_preset_change() -> None:
    preset_name = st.session_state.get("manual_test_preset", "Custom")
    values = MANUAL_TEST_PRESETS.get(preset_name)
    if not values:
        return
    for w_key, f_key in _MANUAL_FIELD_MAP.items():
        st.session_state[w_key] = float(values[f_key])


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    _init_manual_defaults()

    client, _, _ = render_sidebar(compact=True)
    health: HealthCheckResult | None = st.session_state.get("last_health_check")

    render_page_header(
        "Manual Test",
        "Submit custom 8-feature motor inputs directly to FastAPI for real Random Forest, Isolation Forest, and safety analysis.",
    )

    if health is not None and not health.reachable:
        st.error(
            f"**Backend Offline (`{client.base_url}`)** — Start the FastAPI backend to analyse manual readings.\n\n"
            "`python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`"
        )
        return

    try:
        listing = client.list_motors(limit=500)
    except APIClientError as exc:
        render_backend_error(exc, client.base_url)
        return

    motors = list(listing.get("motors") or [])
    if not motors:
        render_empty_state(
            "No Motors Registered",
            "Add a motor first before submitting manual feature test readings.",
            action_label="Add Motor",
            target_page="pages/add_motor.py",
            button_key="manual_empty_add_motor",
        )
        return

    motor_by_id = {str(m["motor_id"]): m for m in motors}
    motor_ids = list(motor_by_id.keys())
    pref = st.session_state.get("selected_motor_id")
    default_idx = motor_ids.index(pref) if pref in motor_ids else 0

    top_l, top_r = st.columns(2)
    with top_l:
        target_motor_id = st.selectbox(
            "Target Motor",
            options=motor_ids,
            index=default_idx,
            format_func=lambda mid: f"{mid} — {motor_by_id[mid].get('name', mid)}",
            key="manual_motor_select",
        )
    with top_r:
        preset_name = st.selectbox(
            "Quick Fill Preset (Optional)",
            options=list(MANUAL_TEST_PRESETS.keys()),
            key="manual_test_preset",
            on_change=_on_manual_preset_change,
            help="Representative synthetic values — not calibrated industrial limits.",
        )

    st.markdown("#### Enter the 8 Model Features")
    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    with r1c1:
        vib_rms = st.number_input("1. vib_rms (m/s²)", min_value=0.0, max_value=200.0, step=0.01, format="%.3f", key="mt_vib_rms")
    with r1c2:
        vib_mean = st.number_input("2. vib_mean (m/s²)", min_value=0.0, max_value=200.0, step=0.01, format="%.3f", key="mt_vib_mean")
    with r1c3:
        vib_std = st.number_input("3. vib_std (m/s²)", min_value=0.0, max_value=100.0, step=0.01, format="%.3f", key="mt_vib_std")
    with r1c4:
        current_rms = st.number_input("4. current_rms (A)", min_value=0.0, max_value=500.0, step=0.005, format="%.3f", key="mt_curr_rms")

    r2c1, r2c2, r2c3, r2c4 = st.columns(4)
    with r2c1:
        current_mean = st.number_input("5. current_mean (A)", min_value=0.0, max_value=500.0, step=0.005, format="%.3f", key="mt_curr_mean")
    with r2c2:
        current_std = st.number_input("6. current_std (A)", min_value=0.0, max_value=500.0, step=0.005, format="%.3f", key="mt_curr_std")
    with r2c3:
        rpm_val = st.number_input("7. rpm (RPM)", min_value=0.0, max_value=3000.0, step=10.0, format="%.1f", key="mt_rpm")
    with r2c4:
        temp_c = st.number_input("8. temp_C (°C)", min_value=-55.0, max_value=125.0, step=0.5, format="%.1f", key="mt_temp_c")

    confirm_bl = st.checkbox(
        "Eligible healthy sample: include in baseline calibration (if calibrating)",
        value=False,
        key="mt_confirm_cal_chk",
    )
    analyse_clicked = st.button("Analyse Motor", type="primary", width="stretch", key="manual_analyse_btn")

    if analyse_clicked:
        if temp_c == -127.0:
            st.error("Temperature -127.0 °C is a DS18B20 disconnect sentinel and is rejected by the backend.")
        else:
            payload = {
                "vib_rms": float(vib_rms),
                "vib_mean": float(vib_mean),
                "vib_std": float(vib_std),
                "current_rms": float(current_rms),
                "current_mean": float(current_mean),
                "current_std": float(current_std),
                "rpm": float(rpm_val),
                "temp_c": float(temp_c),
                "source": "SIMULATED",
                "confirm_healthy_baseline": bool(confirm_bl),
                "simulation_metadata": {
                    "origin": "MANUAL_TEST",
                    "preset_name": preset_name,
                },
            }
            try:
                resp = client.submit_feature_reading(target_motor_id, payload)
                b_resp = client.get_baseline(target_motor_id)
                st.session_state["manual_test_last_result"] = resp
                st.session_state["manual_test_last_baseline"] = b_resp
            except APIClientError as exc:
                render_backend_error(exc, client.base_url)

    last_raw = st.session_state.get("manual_test_last_result")
    if last_raw:
        b_resp = st.session_state.get("manual_test_last_baseline")
        analysis = normalize_analysis_payload(last_raw, baseline_resp=b_resp)
        assert analysis is not None
        cond = format_live_condition_label(analysis)
        rc = analysis["risk_category"]
        hv = analysis["health_index"]
        rv = analysis["risk_score"]

        st.divider()
        st.markdown(
            f"**Motor:** `{analysis['motor_id']}` &nbsp; "
            f"{source_badge_html('SIMULATED')} "
            f"{risk_badge_html(rc)} "
            f"{status_badge_html(analysis['final_status'])}",
            unsafe_allow_html=True,
        )
        st.markdown(f"### Diagnosis: {cond['label']}")
        st.caption(cond["detail"])

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card(
                "Random Forest AI",
                analysis["predicted_fault"],
                f"Class prob. share: {analysis['model_confidence']:.1%}",
                tone="medium" if analysis["predicted_fault"] not in ("NORMAL", "STOPPED") else "low",
            )
        with m2:
            a_st = analysis["anomaly_status"]
            a_sc = analysis.get("anomaly_score")
            render_metric_card(
                "Anomaly Detection",
                a_st,
                f"IF score: {float(a_sc):.3f}" if a_sc is not None else "Baseline calibrating",
                tone="high" if a_st == "ANOMALY" else ("medium" if a_st == "CALIBRATING" else "low"),
            )
        with m3:
            ov = analysis["safety_override_triggered"]
            render_metric_card(
                "Safety Override",
                f"TRIGGERED ({analysis['final_status']})" if ov else "Not Triggered",
                "Hard threshold exceeded" if ov else "Within configured thresholds",
                tone="high" if ov else "low",
            )
        with m4:
            render_metric_card(
                "Health / Risk",
                f"{hv:.1f} / {rv:.1f}",
                f"Health (not RUL) · Risk {rc} (not prob.)",
                tone="high" if rc == "HIGH" else ("medium" if rc == "MEDIUM" else "low"),
            )

        rec_fn = st.error if rc == "HIGH" else (st.warning if rc == "MEDIUM" else st.success)
        rec_fn(f"**Maintenance Recommendation:** {analysis['recommended_action']}")

        bl_panel = format_baseline_status_panel(b_resp, anomaly_status=a_st)
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            render_metric_card("Calibration", bl_panel["calibration_text"], "Eligible samples", tone=bl_panel["baseline_tone"])
        with b2:
            render_metric_card("Baseline", bl_panel["baseline_label"], "Statistical reference", tone=bl_panel["baseline_tone"])
        with b3:
            render_metric_card("Health Verification", bl_panel["health_verification"], "Engineer approval", tone=bl_panel["verification_tone"])
        with b4:
            render_metric_card("Anomaly Detection", bl_panel["anomaly_readiness"], "Isolation Forest readiness", tone=bl_panel["anomaly_tone"])

        if analysis.get("baseline_rejection_reason"):
            st.warning(f"**Baseline Sample Rejected:** {analysis['baseline_rejection_reason']}")

        probs = analysis.get("class_probabilities") or {}
        if probs:
            st.plotly_chart(build_class_probabilities_chart(probs), width="stretch")

        st.divider()
        st.markdown("### A. AI Fault Explanation")
        render_ai_fault_explanation_section(
            analysis.get("fault_explanation"),
            key_prefix="mt_exp",
        )

        st.divider()
        st.markdown("### B. Sensor Data Quality")
        render_sensor_quality_section(
            analysis.get("sensor_quality"),
            key_prefix="mt_qual",
        )


if __name__ == "__main__":
    main()
