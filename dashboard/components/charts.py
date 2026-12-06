"""Interactive Plotly charts for PredictX AI dark industrial monitoring views."""

from __future__ import annotations

from typing import Any, Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.config import THEME_COLORS

_BASE_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor=THEME_COLORS["bg_surface"],
    plot_bgcolor=THEME_COLORS["bg_surface"],
    font=dict(color=THEME_COLORS["text_primary"], size=12),
    hovermode="x unified",
    margin=dict(l=45, r=25, t=48, b=40),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
)


def _apply_grid_style(fig: go.Figure, *, title: str, yaxis_title: str) -> go.Figure:
    fig.update_layout(**_BASE_LAYOUT, title=dict(text=title, x=0.01))
    fig.update_xaxes(showgrid=True, gridcolor=THEME_COLORS["border"], zeroline=False)
    fig.update_yaxes(
        title=yaxis_title,
        showgrid=True,
        gridcolor=THEME_COLORS["border"],
        zeroline=False,
    )
    return fig


def history_records_to_dataframe(items: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Flatten backend history API JSON records into a chronological DataFrame."""
    rows: list[dict[str, Any]] = []
    for item in items:
        feats = item.get("extracted_features") or {}
        rows.append(
            {
                "reading_id": item.get("reading_id"),
                "timestamp": item.get("timestamp"),
                "source": item.get("source"),
                "temp_C": feats.get("temp_C"),
                "current_rms": feats.get("current_rms"),
                "current_mean": feats.get("current_mean"),
                "current_std": feats.get("current_std"),
                "vib_rms": feats.get("vib_rms"),
                "vib_mean": feats.get("vib_mean"),
                "vib_std": feats.get("vib_std"),
                "rpm": feats.get("rpm"),
                "predicted_class": item.get("predicted_class"),
                "final_status": item.get("final_status"),
                "confidence": item.get("confidence"),
                "anomaly_status": item.get("anomaly_status"),
                "anomaly_score": item.get("anomaly_score"),
                "health_index": item.get("health_index"),
                "maintenance_score": item.get("maintenance_score"),
                "risk_score": item.get("risk_score"),
                "risk_category": item.get("risk_category"),
                "safety_override_triggered": item.get("safety_override_triggered"),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty and "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            format="ISO8601",
            utc=True,
            errors="coerce",
        )
        df = df.sort_values("timestamp", ascending=True).reset_index(drop=True)
    return df


def build_fleet_risk_chart(overview: dict[str, Any]) -> go.Figure:
    """Bar chart summarizing fleet motor counts across risk categories and status."""
    categories = ["Low Risk", "Medium Risk", "High Risk", "No Readings"]
    motors = overview.get("motors") or []
    no_readings = sum(1 for m in motors if m.get("latest_risk_category") is None)
    counts = [
        int(overview.get("low_risk_motor_count", 0)),
        int(overview.get("medium_risk_motor_count", 0)),
        int(overview.get("high_risk_motor_count", 0)),
        no_readings,
    ]
    colors = [
        THEME_COLORS["low"],
        THEME_COLORS["medium"],
        THEME_COLORS["high"],
        THEME_COLORS["neutral"],
    ]
    fig = go.Figure(
        go.Bar(
            x=categories,
            y=counts,
            marker_color=colors,
            text=counts,
            textposition="auto",
        )
    )
    _apply_grid_style(fig, title="Fleet Risk Distribution", yaxis_title="Motor Count")
    fig.update_layout(hovermode="closest")
    return fig


def build_temperature_chart(df: pd.DataFrame, *, temp_threshold_c: float = 60.0) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["temp_C"],
            mode="lines+markers",
            name="Surface Temp (°C)",
            line=dict(color="#FB923C", width=2),
            marker=dict(size=5),
        )
    )
    fig.add_hline(
        y=float(temp_threshold_c),
        line_dash="dash",
        line_color=THEME_COLORS["high"],
        annotation_text=f"Thermal Threshold ({temp_threshold_c:.1f} °C)",
        annotation_position="top left",
    )
    return _apply_grid_style(fig, title="Temperature History (°C)", yaxis_title="°C")


def build_current_chart(df: pd.DataFrame, *, current_threshold_a: float = 0.25) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["current_rms"],
            mode="lines+markers",
            name="Current RMS (A)",
            line=dict(color=THEME_COLORS["accent"], width=2),
            marker=dict(size=5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["current_mean"],
            mode="lines",
            name="Current Mean (A)",
            line=dict(color="#93C5FD", width=1.5, dash="dot"),
        )
    )
    fig.add_hline(
        y=float(current_threshold_a),
        line_dash="dash",
        line_color=THEME_COLORS["high"],
        annotation_text=f"Current Threshold ({current_threshold_a:.2f} A)",
        annotation_position="top left",
    )
    return _apply_grid_style(fig, title="Electrical Current History (A)", yaxis_title="Amps (A)")


def build_vibration_chart(df: pd.DataFrame, *, vib_std_threshold: float = 0.35) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=("Vibration RMS (m/s², gravity retained)", "Vibration Dynamic Std (m/s²)"),
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["vib_rms"],
            mode="lines+markers",
            name="vib_rms (m/s²)",
            line=dict(color="#38BDF8", width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"],
            y=df["vib_std"],
            mode="lines+markers",
            name="vib_std (m/s²)",
            line=dict(color="#A78BFA", width=2),
        ),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=float(vib_std_threshold),
        line_dash="dash",
        line_color=THEME_COLORS["medium"],
        row=2,
        col=1,
    )
    fig.update_layout(**_BASE_LAYOUT, title=dict(text="Vibration History", x=0.01), height=440)
    fig.update_xaxes(showgrid=True, gridcolor=THEME_COLORS["border"])
    fig.update_yaxes(showgrid=True, gridcolor=THEME_COLORS["border"])
    return fig


def build_rpm_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=df["timestamp"],
            y=df["rpm"],
            mode="lines+markers",
            name="EMA-Filtered RPM",
            line=dict(color="#2DD4BF", width=2),
            marker=dict(size=5),
        )
    )
    return _apply_grid_style(fig, title="Rotational Speed (RPM) History", yaxis_title="RPM")


def build_health_trend_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=df["timestamp"],
            y=df["health_index"],
            mode="lines+markers",
            name="Health Index (Condition, not RUL)",
            line=dict(color=THEME_COLORS["low"], width=2.2),
            marker=dict(size=5),
        )
    )
    fig.add_hline(
        y=75.0,
        line_dash="dash",
        line_color=THEME_COLORS["medium"],
        annotation_text="Warning (75)",
        annotation_position="bottom left",
    )
    fig.add_hline(
        y=30.0,
        line_dash="dash",
        line_color=THEME_COLORS["high"],
        annotation_text="Critical (30)",
        annotation_position="top left",
    )
    fig.update_yaxes(range=[-5, 105])
    return _apply_grid_style(fig, title="Health Index Trend (0–100)", yaxis_title="Health Index")


def build_risk_trend_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=df["timestamp"],
            y=df["risk_score"],
            mode="lines+markers",
            name="Operational Risk Score",
            line=dict(color=THEME_COLORS["high"], width=2.2),
            marker=dict(size=5),
        )
    )
    fig.add_hline(
        y=30.0,
        line_dash="dash",
        line_color=THEME_COLORS["medium"],
        annotation_text="Medium (30)",
        annotation_position="top left",
    )
    fig.add_hline(
        y=65.0,
        line_dash="dash",
        line_color=THEME_COLORS["high"],
        annotation_text="High (65)",
        annotation_position="top left",
    )
    fig.update_yaxes(range=[-2, 105])
    return _apply_grid_style(fig, title="Risk Score Trend (0–100)", yaxis_title="Risk Score")


def build_fault_occurrence_chart(df: pd.DataFrame) -> go.Figure:
    rf_counts = df["predicted_class"].value_counts().rename_axis("status").reset_index(name="count")
    rf_counts["series"] = "RF Candidate Prediction"
    final_counts = df["final_status"].value_counts().rename_axis("status").reset_index(name="count")
    final_counts["series"] = "Confirmed / Health Status"
    combined = pd.concat([rf_counts, final_counts], ignore_index=True)

    fig = px.bar(
        combined,
        x="status",
        y="count",
        color="series",
        barmode="group",
        color_discrete_map={
            "RF Candidate Prediction": THEME_COLORS["accent"],
            "Confirmed / Health Status": THEME_COLORS["medium"],
        },
        text="count",
    )
    _apply_grid_style(
        fig,
        title="Fault Occurrence History (Candidate RF vs Confirmed Health State)",
        yaxis_title="Window Count",
    )
    fig.update_layout(hovermode="closest")
    return fig


def build_class_probabilities_chart(probabilities: dict[str, float]) -> go.Figure:
    items = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    labels = [k for k, _ in items]
    vals = [float(v) for _, v in items]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=THEME_COLORS["accent"],
            text=[f"{v:.2%}" for v in vals],
            textposition="auto",
        )
    )
    _apply_grid_style(
        fig,
        title="Random Forest Class Vote Proportions (Not Calibrated Probabilities)",
        yaxis_title="Class",
    )
    fig.update_xaxes(range=[0.0, 1.05], title="Vote Proportion")
    fig.update_layout(hovermode="closest", height=280)
    return fig


def build_sensor_comparison_chart(
    submitted: dict[str, float],
    reference: dict[str, float],
) -> go.Figure:
    """Compare submitted 8 sensor features against Normal-operation synthetic reference."""
    specs = [
        ("vib_rms", "Vib RMS (m/s²)", ".3f"),
        ("vib_mean", "Vib Mean (m/s²)", ".3f"),
        ("vib_std", "Vib Std (m/s²)", ".3f"),
        ("current_rms", "Current RMS (A)", ".3f"),
        ("current_mean", "Current Mean (A)", ".3f"),
        ("current_std", "Current Std (A)", ".3f"),
        ("temp_C", "Temperature (°C)", ".1f"),
        ("rpm", "Speed (RPM)", ".1f"),
    ]
    labels: list[str] = []
    ratios_pct: list[float] = []
    text_labels: list[str] = []
    bar_colors: list[str] = []

    for key, label, fmt in specs:
        val = float(submitted.get(key, 0.0))
        ref = float(reference.get(key, 1.0))
        pct = (val / ref * 100.0) if abs(ref) > 1e-9 else (100.0 if abs(val) < 1e-9 else 200.0)
        labels.append(label)
        ratios_pct.append(pct)
        text_labels.append(f"{val:{fmt}} (Normal ref: {ref:{fmt}})")
        if pct >= 145.0 or (key == "rpm" and val < 100.0):
            bar_colors.append(THEME_COLORS["high"])
        elif pct >= 115.0:
            bar_colors.append(THEME_COLORS["medium"])
        else:
            bar_colors.append(THEME_COLORS["accent"])

    fig = go.Figure(
        go.Bar(
            x=ratios_pct,
            y=labels,
            orientation="h",
            marker_color=bar_colors,
            text=text_labels,
            textposition="auto",
        )
    )
    fig.add_vline(
        x=100.0,
        line_dash="dash",
        line_color=THEME_COLORS["low"],
        annotation_text="100% = Normal Synthetic Ref",
        annotation_position="top right",
    )
    _apply_grid_style(
        fig,
        title="Submitted Sensor Values vs Representative Normal Reference (%)",
        yaxis_title="Sensor Feature",
    )
    fig.update_xaxes(title="% of Representative Normal Value")
    fig.update_layout(hovermode="closest", height=360)
    return fig


def build_simulation_gauges_chart(
    submitted: dict[str, float],
    *,
    risk_score: float,
    temp_threshold_c: float = 60.0,
    current_threshold_a: float = 0.25,
) -> go.Figure:
    """5-panel Plotly indicator figure for Vib RMS, Current RMS, Temp, RPM, and Risk Score."""
    fig = make_subplots(
        rows=1,
        cols=5,
        specs=[[{"type": "indicator"}] * 5],
        horizontal_spacing=0.04,
    )

    vib_rms = float(submitted.get("vib_rms", 0.0))
    curr_rms = float(submitted.get("current_rms", 0.0))
    temp_c = float(submitted.get("temp_C", 0.0))
    rpm_val = float(submitted.get("rpm", 0.0))
    r_score = float(risk_score)

    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=vib_rms,
            title={"text": "Vib RMS (m/s²)", "font": {"size": 12}},
            number={"valueformat": ".3f", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 15]},
                "bar": {"color": THEME_COLORS["accent"]},
                "bgcolor": THEME_COLORS["bg_canvas"],
            },
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=curr_rms,
            title={"text": "Current RMS (A)", "font": {"size": 12}},
            number={"valueformat": ".3f", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, max(0.5, current_threshold_a * 2.0)]},
                "bar": {"color": THEME_COLORS["high"] if curr_rms >= current_threshold_a else THEME_COLORS["accent"]},
                "threshold": {"line": {"color": THEME_COLORS["high"], "width": 3}, "value": current_threshold_a},
                "bgcolor": THEME_COLORS["bg_canvas"],
            },
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=temp_c,
            title={"text": "Temp (°C)", "font": {"size": 12}},
            number={"valueformat": ".1f", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 125]},
                "bar": {"color": THEME_COLORS["high"] if temp_c >= temp_threshold_c else "#FB923C"},
                "threshold": {"line": {"color": THEME_COLORS["high"], "width": 3}, "value": temp_threshold_c},
                "bgcolor": THEME_COLORS["bg_canvas"],
            },
        ),
        row=1,
        col=3,
    )
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=rpm_val,
            title={"text": "Speed (RPM)", "font": {"size": 12}},
            number={"valueformat": ".0f", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 3000]},
                "bar": {"color": "#2DD4BF"},
                "bgcolor": THEME_COLORS["bg_canvas"],
            },
        ),
        row=1,
        col=4,
    )
    risk_color = (
        THEME_COLORS["high"]
        if r_score >= 65.0
        else (THEME_COLORS["medium"] if r_score >= 30.0 else THEME_COLORS["low"])
    )
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=r_score,
            title={"text": "Risk Score (0–100)", "font": {"size": 12}},
            number={"valueformat": ".1f", "font": {"size": 20}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": risk_color},
                "steps": [
                    {"range": [0, 30], "color": "#14532D55"},
                    {"range": [30, 65], "color": "#78350F55"},
                    {"range": [65, 100], "color": "#7F1D1D55"},
                ],
                "bgcolor": THEME_COLORS["bg_canvas"],
            },
        ),
        row=1,
        col=5,
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_COLORS["bg_surface"],
        font=dict(color=THEME_COLORS["text_primary"]),
        margin=dict(l=20, r=20, t=40, b=20),
        height=240,
    )
    return fig


def build_condition_distribution_chart(motors: Sequence[dict[str, Any]]) -> go.Figure:
    """Bar chart summarizing current runtime condition statuses across fleet motors."""
    counts: dict[str, int] = {}
    for m in motors:
        st_label = str(m.get("latest_final_status") or "NO_DATA")
        counts[st_label] = counts.get(st_label, 0) + 1
    labels = list(counts.keys())
    values = [counts[k] for k in labels]
    color_map = {
        "NORMAL": THEME_COLORS["low"],
        "STOPPED": THEME_COLORS["neutral"],
        "OVERHEAT": THEME_COLORS["high"],
        "OVERCURRENT": THEME_COLORS["high"],
        "UNBALANCE": THEME_COLORS["medium"],
        "LOW_HEALTH": THEME_COLORS["high"],
        "SENSOR_ERROR": THEME_COLORS["high"],
        "NO_DATA": THEME_COLORS["neutral"],
    }
    colors = [color_map.get(lbl, THEME_COLORS["accent"]) for lbl in labels]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=values,
            textposition="auto",
        )
    )
    _apply_grid_style(fig, title="Motor Condition Distribution", yaxis_title="Motor Count")
    fig.update_layout(hovermode="closest")
    return fig


def build_baseline_comparison_chart(
    df: pd.DataFrame,
    *,
    feature_key: str,
    title: str,
    yaxis_title: str,
    baseline_stats: dict[str, Any] | None,
    calibration_ready: bool,
) -> go.Figure:
    """Plot current/historical trend alongside verified healthy median & ±2×MAD/scale band."""
    fig = go.Figure()

    if not df.empty and feature_key in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df[feature_key],
                mode="lines+markers",
                name=f"Observed {feature_key}",
                line=dict(color=THEME_COLORS["accent"], width=2),
                marker=dict(size=5),
            )
        )
        latest_ts = df["timestamp"].iloc[-1]
        latest_val = df[feature_key].iloc[-1]
        if pd.notna(latest_val):
            fig.add_trace(
                go.Scatter(
                    x=[latest_ts],
                    y=[latest_val],
                    mode="markers",
                    name="Latest Reading",
                    marker=dict(color=THEME_COLORS["cyan"], size=11, symbol="diamond"),
                )
            )

    if calibration_ready and baseline_stats:
        med_val = (baseline_stats.get("median") or {}).get(feature_key)
        scale_val = (baseline_stats.get("scale") or {}).get(feature_key)
        if med_val is not None:
            med_f = float(med_val)
            fig.add_hline(
                y=med_f,
                line_dash="solid",
                line_color=THEME_COLORS["low"],
                annotation_text=f"Healthy Median ({med_f:.3f})",
                annotation_position="top left",
            )
            if scale_val is not None and not df.empty:
                band = 2.0 * float(scale_val)
                x_vals = df["timestamp"].tolist()
                fig.add_trace(
                    go.Scatter(
                        x=x_vals + x_vals[::-1],
                        y=[med_f + band] * len(x_vals) + [med_f - band] * len(x_vals),
                        fill="toself",
                        fillcolor="rgba(16, 185, 129, 0.14)",
                        line=dict(color="rgba(0,0,0,0)"),
                        name="Healthy ±2×Scale Envelope",
                        hoverinfo="skip",
                    )
                )

    return _apply_grid_style(fig, title=title, yaxis_title=yaxis_title)


def build_benchmark_metrics_chart(
    models: Sequence[dict[str, Any]],
    *,
    metric: str,
    title: str,
) -> go.Figure:
    names = [str(m["model"]) for m in models]
    vals = [float(m[metric]) * 100.0 for m in models]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=vals,
            marker_color=[THEME_COLORS["accent"], THEME_COLORS["cyan"]][: len(names)],
            text=[f"{v:.2f}%" for v in vals],
            textposition="auto",
        )
    )
    _apply_grid_style(fig, title=title, yaxis_title="Score (%)")
    fig.update_yaxes(range=[0, 108])
    fig.update_layout(hovermode="closest", height=300)
    return fig


def build_confusion_matrix_chart(
    matrix: Sequence[Sequence[int]],
    class_labels: Sequence[str],
    *,
    title: str,
) -> go.Figure:
    z = [list(row) for row in matrix]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(class_labels),
            y=list(class_labels),
            colorscale="Blues",
            text=z,
            texttemplate="%{text}",
            showscale=False,
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_COLORS["bg_surface"],
        plot_bgcolor=THEME_COLORS["bg_surface"],
        font=dict(color=THEME_COLORS["text_primary"], size=12),
        title=dict(text=title, x=0.01),
        xaxis_title="Predicted Class",
        yaxis_title="True Class",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=60, r=20, t=45, b=50),
        height=320,
    )
    return fig


def build_fault_replay_trend_chart(replay_df: pd.DataFrame) -> go.Figure:
    """Plot backend Health Index & Risk Score progression across Simulation Replay steps."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=replay_df["step"],
            y=replay_df["risk_score"],
            mode="lines+markers",
            name="Risk Score (0–100)",
            line=dict(color=THEME_COLORS["high"], width=2.5),
            marker=dict(size=7),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=replay_df["step"],
            y=replay_df["health_index"],
            mode="lines+markers",
            name="Health Index (0–100)",
            line=dict(color=THEME_COLORS["low"], width=2.2),
            marker=dict(size=6),
        )
    )
    fig.add_hline(y=65.0, line_dash="dash", line_color=THEME_COLORS["high"], annotation_text="High Risk (65)")
    fig.add_hline(y=30.0, line_dash="dot", line_color=THEME_COLORS["medium"], annotation_text="Medium Risk (30)")
    fig.update_yaxes(range=[-5, 105])
    return _apply_grid_style(fig, title="Fault Scenario Replay — Backend Risk & Health Progression", yaxis_title="Score (0–100)")

