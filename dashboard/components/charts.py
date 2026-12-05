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

