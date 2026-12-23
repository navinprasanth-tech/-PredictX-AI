"""Reusable Streamlit UI & Plotly charts for AI Fault Explanation and Sensor Data Quality."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.status_indicators import render_metric_card, status_badge_html
from dashboard.config import THEME_COLORS


def quality_status_badge_html(status: str | None) -> str:
    st_val = (status or "UNKNOWN").upper()
    if st_val == "VALID":
        return status_badge_html("READY").replace(">READY<", ">VALID<")
    if st_val in ("WARNING", "STALE"):
        return status_badge_html("WARNING").replace(">WARNING<", f">{st_val}<")
    if st_val == "INVALID":
        return status_badge_html("SENSOR_ERROR").replace(">SENSOR ERROR<", ">INVALID<")
    return status_badge_html(st_val)


def build_feature_contribution_chart(explanation: dict[str, Any]) -> go.Figure:
    """Diverging horizontal bar chart of positive & negative RF tree-path feature contributions."""
    top_features = list(explanation.get("top_features") or [])
    ordered = list(reversed(top_features)) if top_features else []

    if not ordered:
        contribs = dict(explanation.get("feature_contributions") or {})
        ordered = [
            {"feature": k, "label": k, "contribution": float(v), "value": None, "unit": ""}
            for k, v in sorted(contribs.items(), key=lambda kv: abs(float(kv[1])))
        ]

    y_labels = [
        f"{item.get('label', item.get('feature'))}"
        + (f" ({float(item['value']):.3f})" if item.get("value") is not None else "")
        for item in ordered
    ]
    x_vals = [float(item.get("contribution", 0.0)) for item in ordered]
    colors = [THEME_COLORS["low"] if v >= 0.0 else THEME_COLORS["high"] for v in x_vals]
    texts = [f"{v:+.4f}" for v in x_vals]

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker_color=colors,
            text=texts,
            textposition="auto",
            hovertemplate="<b>%{y}</b><br>Contribution to class prob: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0.0, line_width=1.5, line_color=THEME_COLORS["text_muted"])

    pred_cls = str(explanation.get("predicted_class", "MODEL"))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_COLORS["bg_surface"],
        plot_bgcolor=THEME_COLORS["bg_surface"],
        font=dict(color=THEME_COLORS["text_primary"], size=12),
        title=dict(
            text=f"Feature Contributions for '{pred_cls}' (+ pushes toward, - pushes away)",
            x=0.01,
        ),
        xaxis=dict(title="Signed Probability Contribution", gridcolor=THEME_COLORS["border"], zeroline=True),
        yaxis=dict(gridcolor=THEME_COLORS["border"]),
        margin=dict(l=20, r=25, t=46, b=36),
        height=310,
    )
    return fig


def render_ai_fault_explanation_section(
    explanation: dict[str, Any] | None,
    *,
    key_prefix: str = "exp",
) -> None:
    """Render Section A: AI Fault Explanation cleanly without duplicating raw JSON."""
    if not explanation:
        st.info("No AI Fault Explanation available yet. Submit or stream at least one valid reading.")
        return

    pred_cls = str(explanation.get("predicted_class", "UNKNOWN"))
    conf = float(explanation.get("confidence", 0.0))
    base_val = float(explanation.get("base_value", 0.0))
    method = str(explanation.get("method", "rf_tree_path_decomposition"))
    shap_ok = bool(explanation.get("shap_available", False))

    k1, k2, k3 = st.columns(3)
    with k1:
        render_metric_card(
            "Predicted Fault",
            pred_cls,
            "Random Forest 5-class output",
            tone="medium" if pred_cls not in ("NORMAL", "STOPPED") else "low",
        )
    with k2:
        render_metric_card(
            "Model Confidence",
            f"{conf:.1%}",
            "RF probability share (not failure prob.)",
            tone="accent",
        )
    with k3:
        render_metric_card(
            "Explanation Method",
            "RF Tree-Path" if not shap_ok else "SHAP",
            f"Base prior: {base_val:.3f} · SHAP pkg: {'Yes' if shap_ok else 'Not installed'}",
            tone="cyan",
        )

    st.info(f"**Explanation Summary:** {explanation.get('explanation_summary', '')}")

    chart_col, obs_col = st.columns([1.25, 1.0])
    with chart_col:
        st.plotly_chart(
            build_feature_contribution_chart(explanation),
            width="stretch",
            key=f"{key_prefix}_contrib_chart",
        )
        top_items = list(explanation.get("top_features") or [])[:4]
        if top_items:
            top_line = " · ".join(
                f"`{it['feature']}` ({float(it['contribution']):+.3f})"
                for it in top_items
            )
            st.caption(f"**Top Contributing Features (per-instance):** {top_line}")

    with obs_col:
        st.markdown("**Rule & Threshold Sensor Observations** *(separate from ML weights)*")
        for obs in explanation.get("sensor_observations") or []:
            st.markdown(f"- {obs}")
        st.markdown(f"**Recommended Next Action:** {explanation.get('recommended_next_action', 'Continue monitoring.')}")

    st.caption(
        f"Attribution method: `{method}` (exact signed tree-path decomposition across 100 RF trees; "
        "kept distinct from global feature importance and physical threshold rules)."
    )


def render_sensor_quality_section(
    latest_quality: dict[str, Any] | None,
    *,
    quality_history: dict[str, Any] | None = None,
    key_prefix: str = "qual",
) -> None:
    """Render Section B: Intelligent Sensor Data Quality Monitoring."""
    if not latest_quality and not (quality_history and quality_history.get("events")):
        st.info("No sensor data quality evaluations recorded for this motor yet.")
        return

    q = latest_quality
    if not q and quality_history and quality_history.get("events"):
        q = quality_history["events"][0]

    assert q is not None
    q_status = str(q.get("overall_status", "UNKNOWN"))
    q_score = float(q.get("quality_score", 0.0))
    suitable = bool(q.get("suitable_for_inference", False))
    issues = list(q.get("detected_issues") or [])

    q_tone = "low" if q_status == "VALID" else ("medium" if q_status in ("WARNING", "STALE") else "high")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Quality Status", q_status, "Data check (distinct from motor fault)", tone=q_tone)
    with c2:
        render_metric_card("Quality Score", f"{q_score:.1f} / 100", "Weighted check score", tone=q_tone)
    with c3:
        render_metric_card("Suitable for Inference", "Yes" if suitable else "No", "Pipeline gate", tone="low" if suitable else "high")
    with c4:
        issue_text = ", ".join(issues) if issues else "None"
        render_metric_card("Detected Issues", str(len(issues)), issue_text[:36], tone=q_tone)

    st.caption(f"**Timestamp:** `{q.get('timestamp')}` · **Quality Assessment:** {q.get('explanation', '')}")

    sensor_results = q.get("sensor_results") or {}
    if sensor_results:
        rows = [
            {
                "Feature": fname,
                "Value": (
                    round(float(res["value"]), 4)
                    if res.get("value") is not None
                    else "MISSING / INVALID"
                ),
                "Status": res.get("status"),
                "Issues": ", ".join(res.get("issues") or []) or "None",
                "Check Note": res.get("message", ""),
            }
            for fname, res in sensor_results.items()
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, key=f"{key_prefix}_sensor_tbl")

    if quality_history and quality_history.get("events"):
        counts = quality_history.get("status_counts") or {}
        st.caption(
            f"Recorded Quality Events — VALID: **{counts.get('VALID', 0)}** · "
            f"WARNING: **{counts.get('WARNING', 0)}** · "
            f"STALE: **{counts.get('STALE', 0)}** · "
            f"INVALID (Rejected): **{counts.get('INVALID', 0)}**"
        )
        ev_rows = [
            {
                "Timestamp (UTC)": str(ev.get("timestamp", ""))[:19].replace("T", " "),
                "Source": ev.get("source"),
                "Status": ev.get("overall_status"),
                "Score": ev.get("quality_score"),
                "Inference Allowed": "Yes" if ev.get("suitable_for_inference") else "Rejected",
                "Issues": ", ".join(ev.get("detected_issues") or []) or "None",
                "Explanation": str(ev.get("explanation", ""))[:120],
            }
            for ev in quality_history["events"][:10]
        ]
        st.dataframe(pd.DataFrame(ev_rows), width="stretch", hide_index=True, key=f"{key_prefix}_hist_tbl")

    if q.get("score_formula"):
        st.caption(f"**Quality Score Calculation:** {q['score_formula']}")
