"""Reusable UI components for the PredictX AI Streamlit dashboard."""

from dashboard.components.charts import (
    build_class_probabilities_chart,
    build_current_chart,
    build_fault_occurrence_chart,
    build_fleet_risk_chart,
    build_health_trend_chart,
    build_risk_trend_chart,
    build_rpm_chart,
    build_sensor_comparison_chart,
    build_simulation_gauges_chart,
    build_temperature_chart,
    build_vibration_chart,
    history_records_to_dataframe,
)
from dashboard.components.motor_cards import render_motor_cards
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

__all__ = [
    "apply_industrial_theme",
    "build_class_probabilities_chart",
    "build_current_chart",
    "build_fault_occurrence_chart",
    "build_fleet_risk_chart",
    "build_health_trend_chart",
    "build_risk_trend_chart",
    "build_rpm_chart",
    "build_sensor_comparison_chart",
    "build_simulation_gauges_chart",
    "build_temperature_chart",
    "build_vibration_chart",
    "history_records_to_dataframe",
    "render_ai_vs_confirmed_notice",
    "render_backend_error",
    "render_metric_card",
    "render_motor_cards",
    "render_page_header",
    "render_sidebar",
    "risk_badge_html",
    "source_badge_html",
    "status_badge_html",
]
