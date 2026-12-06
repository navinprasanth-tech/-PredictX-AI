"""Page 3: Health & Baseline — What is normal for this motor, and how current readings compare."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.api_client import APIClientError
from dashboard.components.charts import (
    build_baseline_comparison_chart,
    history_records_to_dataframe,
)
from dashboard.components.passport import render_calibration_progress
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_backend_error,
    render_empty_state,
    render_metric_card,
    render_page_header,
)
from dashboard.config import APP_TITLE, VIEW_MODE_TECHNICAL


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Health & Baseline | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


def _deviation_sentence(
    *,
    label: str,
    unit: str,
    latest_val: float | None,
    med_val: float | None,
    scale_val: float | None,
) -> str:
    if latest_val is None or med_val is None:
        return f"Current {label.lower()} comparison is unavailable."
    diff = float(latest_val) - float(med_val)
    if scale_val is not None and float(scale_val) > 0:
        z = diff / float(scale_val)
        if abs(z) < 1.5:
            return f"Current {label.lower()} (`{latest_val:.3f} {unit}`) is close to this motor's normal reference (`{med_val:.3f} {unit}`; `{z:+.2f}×scale`)."
        direction = "higher" if diff > 0 else "lower"
        return f"Current {label.lower()} (`{latest_val:.3f} {unit}`) is **{direction}** than this motor's normal reference (`{med_val:.3f} {unit}`; `{z:+.2f}×scale` deviation)."
    return f"Current {label.lower()} differs from median by `{diff:+.3f} {unit}`."


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    client, refresh_seconds, _ = render_sidebar()
    view_mode = st.session_state.get("view_mode", "Engineer View")

    render_page_header(
        "Health & Baseline Reference",
        "What is normal for this motor, how current readings deviate, and healthy-baseline inspection verification.",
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
            "No Motors Registered",
            "Register a motor first before inspecting or calibrating its healthy baseline.",
            action_label="Register Motor",
            target_page="pages/7_Motor_Management_Passport.py",
            button_key="baseline_empty_reg_btn",
        )
        return

    motor_ids = [str(m["motor_id"]) for m in motors]
    default_id = st.session_state.get("selected_motor_id")
    default_idx = motor_ids.index(default_id) if default_id in motor_ids else 0
    selected_id = st.selectbox("Select Motor", options=motor_ids, index=default_idx, key="hb_motor_select")
    st.session_state["selected_motor_id"] = selected_id

    @st.fragment(run_every=refresh_seconds)
    def _render_baseline_body() -> None:
        try:
            baseline = client.get_baseline(selected_id)
            latest_resp = client.get_latest_reading(selected_id)
            items, _ = client.fetch_history_records(selected_id, page_size=150, max_records=300)
        except APIClientError as exc:
            render_backend_error(exc, client.base_url)
            return

        cal_status = str(baseline.get("calibration_status", "CALIBRATING"))
        v_status = str(baseline.get("verification_status", "NOT_CALIBRATED"))
        collected = int(baseline.get("sample_count", 0))
        required = int(baseline.get("min_samples", 20))
        stats = (baseline.get("baseline_statistics") or {}).get("stats")
        has_latest = bool(latest_resp.get("has_readings")) and bool(latest_resp.get("latest"))
        latest_feats = (latest_resp.get("latest") or {}).get("extracted_features", {}) if has_latest else {}

        render_calibration_progress(baseline)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_metric_card("Verification State", v_status.replace("_", " "), f"Samples: {collected}/{required}", tone="low" if v_status == "VERIFIED_HEALTHY_BASELINE" else "medium")
        with k2:
            render_metric_card("Statistical Readiness", cal_status, "READY requires >= min samples", tone="low" if cal_status == "READY" else "medium")
        with k3:
            render_metric_card("Last Calibration Update", str(baseline.get("updated_at") or "Never")[:19], "UTC timestamp", tone="accent")
        with k4:
            anom_val = (latest_resp.get("latest") or {}).get("anomaly_status", "—") if has_latest else "—"
            render_metric_card("Latest Anomaly Check", str(anom_val), "Isolation Forest vs baseline", tone="high" if anom_val == "ANOMALY" else "accent")

        with st.expander("How PredictX AI Calculates Motor-Specific Baselines", expanded=False):
            st.markdown(
                "1. **Healthy Sample Collection:** Verified healthy windows (`>= 20` default) are collected per motor—never mixing motors.\n"
                "2. **Median Center:** `median` represents typical healthy behaviour robustly against occasional spikes.\n"
                "3. **MAD Robust Variation:** Median Absolute Deviation (`scale = 1.4826 × MAD`, with IQR/std/floor fallback) captures normal operating spread.\n"
                "4. **Deviation Normalization:** Each reading is normalized via `(x - median) / scale` before passing to the shared Isolation Forest.\n"
                "5. **Safety Separation:** Reaching 20 samples marks statistical calibration complete (`CALIBRATION_READY` / `PENDING_HEALTH_VERIFICATION`), **not** automatic proof of physical health; baseline verification requires explicit engineer approval, and baseline deviation is **not** a confirmed physical fault."
            )

        # Explicit calibration readiness guard before rendering comparison charts
        if cal_status != "READY" or not stats:
            st.warning(
                f"Baseline comparison is not valid yet because `{selected_id}` has collected `{collected}/{required}` calibration samples (`{v_status}`). "
                "Complete baseline calibration and inspection approval before interpreting baseline deviations."
            )
        else:
            if v_status == "CALIBRATION_READY":
                st.info(
                    "**Calibration Ready (Unverified):** Statistical reference metrics are ready, but explicit engineer healthy-condition verification has not been completed yet."
                )
            elif v_status in ("PENDING_HEALTH_VERIFICATION", "PROVISIONAL_BASELINE"):
                st.warning(
                    "**Pending Health Verification:** Statistical baseline is computed, but healthy-condition inspection approval is still required before marking this baseline verified healthy."
                )
            elif v_status == "BASELINE_NEEDS_REVIEW":
                st.error(
                    "**Baseline Needs Review:** An engineer flagged or rejected this baseline. Review condition before relying on deviation alerts."
                )

            med = stats.get("median") or {}
            mad = stats.get("mad") or {}
            scale = stats.get("scale") or {}
            df = history_records_to_dataframe(items) if items else pd.DataFrame()

            if view_mode == VIEW_MODE_TECHNICAL:
                st.markdown("#### Baseline Reference Table (Median, MAD, Scale & Deviation)")
                tbl_rows = []
                for fkey in ("vib_rms", "vib_std", "current_rms", "rpm", "temp_C"):
                    cur_v = latest_feats.get(fkey)
                    med_v = med.get(fkey)
                    sc_v = scale.get(fkey)
                    z_v = ((float(cur_v) - float(med_v)) / float(sc_v)) if (cur_v is not None and med_v is not None and sc_v) else None
                    tbl_rows.append(
                        {
                            "Feature": fkey,
                            "Baseline Median": med_v,
                            "MAD": mad.get(fkey),
                            "Robust Scale": sc_v,
                            "Latest Value": cur_v,
                            "Deviation (×Scale)": round(z_v, 3) if z_v is not None else None,
                        }
                    )
                st.dataframe(pd.DataFrame(tbl_rows), width="stretch", hide_index=True)

            st.markdown("### Baseline Comparison Charts (Vibration, Current, Temperature, RPM)")
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    build_baseline_comparison_chart(
                        df,
                        feature_key="vib_rms",
                        title="Vibration RMS vs Healthy Reference (m/s²)",
                        yaxis_title="m/s²",
                        baseline_stats=stats,
                        calibration_ready=True,
                    ),
                    width="stretch",
                )
                st.caption(_deviation_sentence(label="Vibration RMS", unit="m/s²", latest_val=latest_feats.get("vib_rms"), med_val=med.get("vib_rms"), scale_val=scale.get("vib_rms")))
            with c2:
                st.plotly_chart(
                    build_baseline_comparison_chart(
                        df,
                        feature_key="current_rms",
                        title="Electrical Current RMS vs Healthy Reference (A)",
                        yaxis_title="Amps (A)",
                        baseline_stats=stats,
                        calibration_ready=True,
                    ),
                    width="stretch",
                )
                st.caption(_deviation_sentence(label="Current RMS", unit="A", latest_val=latest_feats.get("current_rms"), med_val=med.get("current_rms"), scale_val=scale.get("current_rms")))

            c3, c4 = st.columns(2)
            with c3:
                st.plotly_chart(
                    build_baseline_comparison_chart(
                        df,
                        feature_key="temp_C",
                        title="Surface Temperature vs Healthy Reference (°C)",
                        yaxis_title="°C",
                        baseline_stats=stats,
                        calibration_ready=True,
                    ),
                    width="stretch",
                )
                st.caption(_deviation_sentence(label="Temperature", unit="°C", latest_val=latest_feats.get("temp_C"), med_val=med.get("temp_C"), scale_val=scale.get("temp_C")))
            with c4:
                st.plotly_chart(
                    build_baseline_comparison_chart(
                        df,
                        feature_key="rpm",
                        title="Rotational Speed vs Healthy Reference (RPM)",
                        yaxis_title="RPM",
                        baseline_stats=stats,
                        calibration_ready=True,
                    ),
                    width="stretch",
                )
                st.caption(_deviation_sentence(label="RPM", unit="RPM", latest_val=latest_feats.get("rpm"), med_val=med.get("rpm"), scale_val=scale.get("rpm")))

        # Engineer Baseline Verification Workflow (only when stats are ready)
        st.divider()
        st.markdown("### Baseline Approval & Review Workflow")
        with st.form(f"baseline_verify_form_{selected_id}"):
            v_col1, v_col2 = st.columns(2)
            with v_col1:
                decision = st.selectbox(
                    "Engineer Verification Decision",
                    options=["APPROVE", "REVIEW_REQUIRED", "REJECT"],
                    key=f"bv_dec_{selected_id}",
                )
                reviewer = st.text_input("Reviewer / Engineer", value="engineer", key=f"bv_rev_{selected_id}")
            with v_col2:
                notes = st.text_input("Inspection Notes", placeholder="Physical vibration & temperature inspection confirmed.", key=f"bv_notes_{selected_id}")
                healthy_confirmed = st.checkbox(
                    "I confirm physical inspection verifies this motor's baseline represents healthy operation",
                    value=False,
                    key=f"bv_confirm_{selected_id}",
                )
            sub_verify = st.form_submit_button("Submit Verification Decision", width="stretch")
            if sub_verify:
                try:
                    ver_resp = client.verify_baseline(
                        selected_id,
                        {
                            "decision": decision,
                            "healthy_condition_confirmed": bool(healthy_confirmed),
                            "reviewer": reviewer.strip() or "engineer",
                            "inspection_notes": notes.strip(),
                        },
                    )
                    st.success(f"Updated baseline verification state to `{ver_resp.get('verification_status')}`.")
                    st.rerun()
                except APIClientError as exc:
                    render_backend_error(exc, client.base_url)

    _render_baseline_body()


if __name__ == "__main__":
    main()
