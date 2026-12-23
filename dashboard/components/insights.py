"""Verified dataset provenance constants and Plotly visualizations for Dataset & Model Insights."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

from dashboard.config import THEME_COLORS

MAIN_RAW_RECORDS_COUNT = 919
MAIN_PROCESSED_VECTORS_COUNT = 833

# Verified class distribution across the 833 distinct vectors in MODEL_AUDIT.md
MAIN_DATASET_CLASS_COUNTS: tuple[dict[str, Any], ...] = (
    {
        "class": "NORMAL",
        "count": 532,
        "pct": 532 / 833 * 100.0,
        "color": THEME_COLORS["low"],
        "icon": "✅",
        "meaning": "Healthy steady operation",
        "behavior": "Balanced vibration, nominal current draw, normal speed and surface temperature.",
        "explanation": "Represents baseline running operation where no fault pattern is present.",
    },
    {
        "class": "OVERCURRENT",
        "count": 110,
        "pct": 110 / 833 * 100.0,
        "color": "#EF4444",
        "icon": "⚡",
        "meaning": "Excess electrical load",
        "behavior": "Elevated rectified current draw beyond healthy operating range.",
        "explanation": "Indicates mechanical binding, excessive shaft load, or electrical overdraw.",
    },
    {
        "class": "STOPPED",
        "count": 77,
        "pct": 77 / 833 * 100.0,
        "color": THEME_COLORS["neutral"],
        "icon": "⏹️",
        "meaning": "Motor stationary / idle",
        "behavior": "Zero or near-zero RPM with sub-deadband residual current and ambient noise.",
        "explanation": "Identifies an idle or shut-down motor rather than a running fault.",
    },
    {
        "class": "UNBALANCE",
        "count": 68,
        "pct": 68 / 833 * 100.0,
        "color": THEME_COLORS["medium"],
        "icon": "〰️",
        "meaning": "Rotational vibration asymmetry",
        "behavior": "Elevated dynamic vibration standard deviation during rotation.",
        "explanation": "Indicates uneven rotor mass distribution, loose mounting, or mechanical shake.",
    },
    {
        "class": "OVERHEAT",
        "count": 46,
        "pct": 46 / 833 * 100.0,
        "color": "#FB923C",
        "icon": "🌡️",
        "meaning": "Thermal buildup warning",
        "behavior": "Surface temperature rising sharply (crossing the 60 °C safety threshold).",
        "explanation": "Signals cooling obstruction, high friction, or sustained electrical stress.",
    },
)

EIGHT_FEATURE_GROUPS: tuple[dict[str, Any], ...] = (
    {
        "group": "Vibration",
        "count": 3,
        "icon": "📳",
        "accent": "#38BDF8",
        "features": [
            ("vib_rms", "Overall vibration strength (m/s², gravity-retained)"),
            ("vib_mean", "Average vibration magnitude (m/s²)"),
            ("vib_std", "Variation in vibration across the 150-sample window (m/s²)"),
        ],
    },
    {
        "group": "Electrical Current",
        "count": 3,
        "icon": "⚡",
        "accent": "#A78BFA",
        "features": [
            ("current_rms", "Electrical current strength (A)"),
            ("current_mean", "Average rectified current (A)"),
            ("current_std", "Variation in current across the 500-sample window (A)"),
        ],
    },
    {
        "group": "Rotational Speed",
        "count": 1,
        "icon": "🔄",
        "accent": "#2DD4BF",
        "features": [
            ("rpm", "Motor rotational speed (EMA-filtered RPM)"),
        ],
    },
    {
        "group": "Temperature",
        "count": 1,
        "icon": "🌡️",
        "accent": "#FB923C",
        "features": [
            ("temp_C", "Motor surface temperature (°C)"),
        ],
    },
)

# Verified Random Forest evaluation metrics from MODEL_AUDIT.md
MAIN_MODEL_EVALUATION: tuple[dict[str, Any], ...] = (
    {
        "protocol": "Stratified 5-Fold CV",
        "accuracy": 93.52,
        "balanced_accuracy": 94.66,
        "macro_f1": 93.14,  # 0.9314 * 100
        "macro_f1_raw": 0.9314,
    },
    {
        "protocol": "Grouped Time-Block 5-Fold CV",
        "accuracy": 87.64,
        "balanced_accuracy": 74.14,
        "macro_f1": 71.65,  # 0.7165 * 100
        "macro_f1_raw": 0.7165,
    },
)


def build_main_dataset_donut_chart() -> go.Figure:
    """Donut chart showing exact 833-vector class share across 5 conditions."""
    labels = [item["class"] for item in MAIN_DATASET_CLASS_COUNTS]
    values = [int(item["count"]) for item in MAIN_DATASET_CLASS_COUNTS]
    colors = [item["color"] for item in MAIN_DATASET_CLASS_COUNTS]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker=dict(colors=colors, line=dict(color=THEME_COLORS["bg_canvas"], width=2)),
                textinfo="label+percent",
                textposition="outside",
                hovertemplate="<b>%{label}</b><br>Vectors: %{value} / 833<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{MAIN_PROCESSED_VECTORS_COUNT}</b><br><span style='font-size:11px;'>Vectors</span>",
        x=0.5,
        y=0.5,
        font=dict(size=18, color=THEME_COLORS["text_primary"]),
        showarrow=False,
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_COLORS["bg_surface"],
        plot_bgcolor=THEME_COLORS["bg_surface"],
        font=dict(color=THEME_COLORS["text_primary"], size=12),
        title=dict(text="Class Distribution (Share of 833 Processed Vectors)", x=0.01),
        margin=dict(l=20, r=20, t=48, b=20),
        height=340,
        showlegend=False,
    )
    return fig


def build_main_dataset_bar_chart() -> go.Figure:
    """Horizontal bar chart comparing exact counts across the 5 fault conditions."""
    ordered = list(reversed(MAIN_DATASET_CLASS_COUNTS))
    labels = [item["class"] for item in ordered]
    counts = [int(item["count"]) for item in ordered]
    colors = [item["color"] for item in ordered]
    texts = [f"{item['count']} ({item['pct']:.1f}%)" for item in ordered]

    fig = go.Figure(
        go.Bar(
            x=counts,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=texts,
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Processed vectors: %{x}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_COLORS["bg_surface"],
        plot_bgcolor=THEME_COLORS["bg_surface"],
        font=dict(color=THEME_COLORS["text_primary"], size=12),
        title=dict(text="Record Count by Condition (Total = 833)", x=0.01),
        xaxis=dict(title="Processed Distinct Vectors", range=[0, 640], gridcolor=THEME_COLORS["border"]),
        yaxis=dict(gridcolor=THEME_COLORS["border"]),
        margin=dict(l=20, r=30, t=48, b=36),
        height=340,
    )
    return fig


def build_evaluation_comparison_chart() -> go.Figure:
    """Grouped bar chart comparing Stratified 5-Fold vs Grouped Time-Block 5-Fold metrics."""
    metrics = ["Accuracy", "Balanced Accuracy", "Macro F1 (×100)"]
    strat = MAIN_MODEL_EVALUATION[0]
    grouped = MAIN_MODEL_EVALUATION[1]

    strat_vals = [strat["accuracy"], strat["balanced_accuracy"], strat["macro_f1"]]
    grouped_vals = [grouped["accuracy"], grouped["balanced_accuracy"], grouped["macro_f1"]]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Stratified 5-Fold CV",
                x=metrics,
                y=strat_vals,
                marker_color=THEME_COLORS["accent"],
                text=[f"{v:.2f}%" for v in strat_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Grouped Time-Block 5-Fold CV (Stricter)",
                x=metrics,
                y=grouped_vals,
                marker_color=THEME_COLORS["medium"],
                text=[f"{v:.2f}%" for v in grouped_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor=THEME_COLORS["bg_surface"],
        plot_bgcolor=THEME_COLORS["bg_surface"],
        font=dict(color=THEME_COLORS["text_primary"], size=12),
        title=dict(text="Random Forest Evaluation: Random Stratified vs Time-Block Grouped CV", x=0.01),
        yaxis=dict(title="Score (%)", range=[0, 112], gridcolor=THEME_COLORS["border"]),
        xaxis=dict(gridcolor=THEME_COLORS["border"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=40, r=20, t=60, b=36),
        height=350,
    )
    return fig


def build_feature_group_chart() -> go.Figure:
    """Visual breakdown of the 8 model inputs across the 4 physical sensor streams."""
    groups = [g["group"] for g in EIGHT_FEATURE_GROUPS]
    counts = [int(g["count"]) for g in EIGHT_FEATURE_GROUPS]
    colors = [g["accent"] for g in EIGHT_FEATURE_GROUPS]

    fig = go.Figure(
        go.Bar(
            x=groups,
            y=counts,
            marker_color=colors,
            text=[f"{c} feature{'s' if c > 1 else ''}" for c in counts],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=THEME_COLORS["bg_surface"],
        plot_bgcolor=THEME_COLORS["bg_surface"],
        font=dict(color=THEME_COLORS["text_primary"], size=12),
        title=dict(text="Eight Sensor Inputs Grouped by Physical Stream", x=0.01),
        yaxis=dict(title="Feature Count", range=[0, 4], dtick=1, gridcolor=THEME_COLORS["border"]),
        xaxis=dict(gridcolor=THEME_COLORS["border"]),
        margin=dict(l=40, r=20, t=48, b=32),
        height=270,
    )
    return fig
