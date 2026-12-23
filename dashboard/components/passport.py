"""Reusable MotorPassportCard, CalibrationProgress, and plain-English Abnormality Explanation."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from dashboard.components.status_indicators import (
    format_baseline_status_panel,
    render_metric_card,
    risk_badge_html,
    source_badge_html,
    status_badge_html,
    verification_badge_html,
)
from dashboard.config import THEME_COLORS


def render_calibration_progress(baseline: dict[str, Any]) -> None:
    """Render CalibrationProgress separating samples, stats readiness, and healthy approval."""
    cal_status = str(baseline.get("calibration_status", "CALIBRATING"))
    v_status = str(baseline.get("verification_status", "NOT_CALIBRATED"))
    collected = int(baseline.get("sample_count", 0))
    required = max(1, int(baseline.get("min_samples", 20)))
    pct = min(1.0, float(collected) / float(required))
    details = baseline.get("verification_details") or {}

    st.markdown(
        f"{verification_badge_html(v_status)} {status_badge_html(cal_status)}",
        unsafe_allow_html=True,
    )
    st.progress(pct, text=f"Sample Collection Progress: {collected} / {required} confirmed healthy samples")

    c1, c2, c3, c4 = st.columns(4)
    panel = format_baseline_status_panel(baseline)
    with c1:
        render_metric_card("Calibration", panel["calibration_text"], "Eligible healthy samples", tone=panel["baseline_tone"])
    with c2:
        render_metric_card("Baseline", panel["baseline_label"], "Statistical readiness", tone=panel["baseline_tone"])
    with c3:
        render_metric_card("Health Verification", panel["health_verification"], "Engineer physical approval", tone=panel["verification_tone"])
    with c4:
        render_metric_card("Anomaly Detection", panel["anomaly_readiness"], "Shared Isolation Forest", tone=panel["anomaly_tone"])

    if panel["rejected_sample_count"] > 0 or panel["last_rejection_reason"]:
        st.caption(
            f"Rejected calibration candidates: `{panel['rejected_sample_count']}`"
            + (f" · Last reason: {panel['last_rejection_reason']}" if panel["last_rejection_reason"] else "")
        )

    if details.get("verified_at"):
        st.caption(
            f"Last Verification: `{details.get('verified_at')}` by `{details.get('verified_by', 'engineer')}`"
            + (f" — {details['inspection_notes']}" if details.get("inspection_notes") else "")
        )


def render_motor_passport(
    motor: dict[str, Any],
    *,
    latest_record: dict[str, Any] | None = None,
    health_payload: dict[str, Any] | None = None,
) -> None:
    """Render MotorPassportCard with identity, onboarding details, thresholds, and unknowns."""
    cfg = motor.get("configuration") or {}
    passport = cfg.get("passport") or {}

    def _known(val: Any, suffix: str = "") -> str:
        if val is None or (isinstance(val, str) and not val.strip()):
            return "Unknown / Not provided"
        return f"{val}{suffix}"

    src = (latest_record or {}).get("source")
    v_status = motor.get("verification_status", "NOT_CALIBRATED")

    st.markdown(
        f"""
        <div class="px-panel">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                    <span class="px-mono" style="font-size:1.15rem; font-weight:700;">{html.escape(str(motor.get('motor_id')))}</span>
                    <span style="color:{THEME_COLORS['text_muted']}; margin-left:0.5rem;">{html.escape(str(motor.get('name')))}</span>
                </div>
                <div>
                    {status_badge_html('ACTIVE' if motor.get('is_active') else 'INACTIVE')}
                    {verification_badge_html(v_status)}
                    {source_badge_html(src)}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Identity & Asset Metadata**")
        st.markdown(f"- **Motor Type:** `{_known(passport.get('motor_type'))}`")
        st.markdown(f"- **Manufacturer:** `{_known(passport.get('manufacturer'))}`")
        st.markdown(f"- **Power Rating:** `{_known(passport.get('power_rating_kw'), ' kW')}`")
        st.markdown(f"- **Location:** `{_known(passport.get('location'))}`")
        st.markdown(f"- **Description:** `{_known(motor.get('description'))}`")
    with col2:
        st.markdown("**Lifecycle & Onboarding History**")
        st.markdown(f"- **Onboarding Mode:** `{passport.get('onboarding_mode', 'NEW_MOTOR')}`")
        st.markdown(f"- **Installation Date:** `{_known(passport.get('installation_date'))}`")
        st.markdown(f"- **Approximate Age:** `{_known(passport.get('approximate_age_years'), ' yrs')}`")
        st.markdown(f"- **Operating Hours:** `{_known(passport.get('operating_hours'), ' hrs')}`")
        st.markdown(f"- **Initial Condition:** `{passport.get('initial_condition', 'UNKNOWN')}`")
    with col3:
        st.markdown("**Monitoring & Model Contract**")
        st.markdown(
            f"- **Provisional Thresholds:** Vib Std `{cfg.get('vib_std_threshold', 0.35)} m/s²` · "
            f"Current `{cfg.get('current_rms_threshold', 0.25)} A` · Temp `{cfg.get('temperature_threshold_c', 60.0)} °C`"
        )
        st.markdown(f"- **Baseline Status:** `{v_status}` ({motor.get('sample_count', 0)}/{cfg.get('baseline_min_samples', 20)})")
        sha_short = (health_payload or {}).get("model_sha256", "")[:12] or "Verified at backend"
        st.markdown(f"- **Shared Classifier:** `motor_fault_model.pkl` (`{sha_short}`)")
        st.markdown(f"- **Maintenance Notes:** `{_known(passport.get('maintenance_history'))}`")
        st.markdown(f"- **Bearing History:** `{_known(passport.get('bearing_replacement_history'))}`")


def render_abnormality_explanation(
    latest_record: dict[str, Any],
    *,
    baseline_resp: dict[str, Any] | None = None,
    motor_cfg: dict[str, Any] | None = None,
) -> None:
    """Plain-English evidence summary grounded in actual backend readings, baseline MAD, RF, and IF."""
    feats = latest_record.get("extracted_features") or {}
    cfg = motor_cfg or {}
    rf_cls = str(latest_record.get("predicted_class", "NORMAL"))
    rf_conf = latest_record.get("confidence")
    final_st = str(latest_record.get("final_status", "NORMAL"))
    anom_st = str(latest_record.get("anomaly_status", "CALIBRATING"))
    anom_score = latest_record.get("anomaly_score")
    risk_cat = str(latest_record.get("risk_category", "LOW"))
    conf_count = int(latest_record.get("confirmation_count", 0))
    override = bool(latest_record.get("safety_override_triggered", False))

    stats = ((baseline_resp or {}).get("baseline_statistics") or {}).get("stats")
    v_status = (baseline_resp or {}).get("verification_status", "NOT_CALIBRATED")

    evidence_lines: list[str] = []

    vib_rms = feats.get("vib_rms")
    vib_mean = feats.get("vib_mean")
    temp_c = feats.get("temp_C")
    curr_rms = feats.get("current_rms")
    vib_std = feats.get("vib_std")
    rpm = feats.get("rpm")

    if temp_c is not None and float(temp_c) >= float(cfg.get("temperature_threshold_c", 60.0)):
        evidence_lines.append(
            f"**Temperature:** Measured `{float(temp_c):.1f} °C`, exceeding the motor's configured thermal threshold (`{float(cfg.get('temperature_threshold_c', 60.0)):.1f} °C`)."
        )
    if curr_rms is not None and float(curr_rms) >= float(cfg.get("current_rms_threshold", 0.25)):
        evidence_lines.append(
            f"**Electrical Current:** RMS current `{float(curr_rms):.3f} A` exceeds threshold `{float(cfg.get('current_rms_threshold', 0.25)):.3f} A`."
        )
    if vib_std is not None and float(vib_std) >= float(cfg.get("vib_std_threshold", 0.35)):
        evidence_lines.append(
            f"**Vibration Variation:** Dynamic vibration std `{float(vib_std):.3f} m/s²` exceeds `{float(cfg.get('vib_std_threshold', 0.35)):.3f} m/s²`."
        )
    if vib_mean is not None and vib_rms is not None and float(vib_mean) < 5.0:
        evidence_lines.append(
            f"**Input Domain Note:** `vib_rms={float(vib_rms):.2f} m/s²` / `vib_mean={float(vib_mean):.2f} m/s²` is below the gravity-retained accelerometer training floor (~`9.0–9.4 m/s²`); if gravity (~`9.81 m/s²`) was omitted in manual input, the Random Forest and Isolation Forest treat this as an abnormal distribution shift."
        )

    if stats and (baseline_resp or {}).get("calibration_status") == "READY":
        med = stats.get("median") or {}
        scale = stats.get("scale") or {}
        deviations: list[str] = []
        for fkey, flabel, unit in (
            ("vib_rms", "Vibration RMS", "m/s²"),
            ("current_rms", "Current RMS", "A"),
            ("temp_C", "Temperature", "°C"),
            ("rpm", "RPM", "RPM"),
        ):
            if fkey in feats and fkey in med and fkey in scale and float(scale[fkey]) > 0:
                z = (float(feats[fkey]) - float(med[fkey])) / float(scale[fkey])
                if abs(z) >= 2.0:
                    direction = "higher" if z > 0 else "lower"
                    deviations.append(
                        f"{flabel} (`{float(feats[fkey]):.2f} {unit}`) is **{abs(z):.1f}× robust scale {direction}** than this motor's baseline median (`{float(med[fkey]):.2f} {unit}`)"
                    )
        if deviations:
            prefix_map = {
                "VERIFIED_HEALTHY_BASELINE": "Verified Healthy Baseline",
                "CALIBRATION_READY": "Calibration-Ready Baseline (Unverified)",
                "PENDING_HEALTH_VERIFICATION": "Pending-Verification Baseline",
                "PROVISIONAL_BASELINE": "Provisional Baseline",
                "BASELINE_NEEDS_REVIEW": "Flagged Baseline (Needs Review)",
            }
            prefix = prefix_map.get(v_status, "Reference Baseline")
            evidence_lines.append(f"**Baseline Comparison ({prefix}):** " + "; ".join(deviations) + ".")
    else:
        evidence_lines.append(
            "**Baseline Comparison:** Healthy baseline calibration is not yet complete, so statistical deviation from normal reference is unavailable."
        )

    vote_txt = f" ({float(rf_conf):.1%} RF tree vote share; not calibrated failure probability)" if rf_conf is not None else ""
    evidence_lines.append(
        f"**1. Random Forest Prediction:** Pattern classified as `{rf_cls}`{vote_txt}."
    )
    if anom_st == "ANOMALY" and anom_score is not None:
        evidence_lines.append(
            f"**2. Anomaly Detection Result:** Isolation Forest flagged `{anom_st}` (`anomaly_score={float(anom_score):.4f}`); indicates deviation from this motor's baseline, not automatically a physical fault class."
        )
    elif anom_st == "NORMAL" and anom_score is not None:
        evidence_lines.append(
            f"**2. Anomaly Detection Result:** `NORMAL` within baseline envelope (`anomaly_score={float(anom_score):.4f}`)."
        )
    else:
        evidence_lines.append(f"**2. Anomaly Detection Result:** `{anom_st}`.")

    if override:
        evidence_lines.append(
            f"**3. Safety Override:** **TRIGGERED** -> Deterministic threshold rule forced `{final_st}` regardless of Random Forest vote."
        )
    else:
        evidence_lines.append("**3. Safety Override:** Not triggered (current and temperature within hard safety limits).")

    if override:
        status_note = "determined by safety threshold override"
    elif rf_cls not in ("NORMAL", "STOPPED") and final_st == "NORMAL":
        status_note = f"classifier candidate `{rf_cls}` pending 3-window confirmation ({conf_count}/3)"
    else:
        status_note = f"confirmation counter {conf_count}/3"
    evidence_lines.append(
        f"**4. Final Runtime Status:** `{final_st}` ({status_note})."
    )

    st.markdown(
        f"**Why This Assessment Was Produced** &nbsp; {risk_badge_html(risk_cat)}",
        unsafe_allow_html=True,
    )
    for line in evidence_lines:
        st.markdown(f"- {line}")
    if rpm is not None and float(rpm) < 100.0 and final_st == "STOPPED":
        st.caption("Motor speed is near 0 RPM (`STOPPED`). Verify expected operating schedule.")
    st.caption("Evidence is computed directly from backend sensor readings, robust median/MAD baseline stats, Random Forest outputs, and Isolation Forest scores.")
