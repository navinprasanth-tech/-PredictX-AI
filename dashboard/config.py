"""Configuration constants, design tokens, and view-mode defaults for PredictX AI."""

from __future__ import annotations

import os
from dataclasses import dataclass

APP_TITLE = "PredictX AI"
APP_SUBTITLE = "Intelligent Motor Health Monitoring & Predictive Maintenance"

DEFAULT_BACKEND_URL = os.getenv("PREDICTX_BACKEND_URL", "http://127.0.0.1:8000")
DEFAULT_API_PREFIX = "/api/v1"
DEFAULT_TIMEOUT_SECONDS = 5.0
DEFAULT_STALE_THRESHOLD_SECONDS = 120

VIEW_MODE_ENGINEER = "Engineer View"
VIEW_MODE_TECHNICAL = "Technical View"

REFRESH_OPTIONS_SECONDS: dict[str, int | None] = {
    "Manual only": None,
    "Every 5s": 5,
    "Every 10s": 10,
    "Every 30s": 30,
    "Every 60s": 60,
}

# Dark navy & charcoal industrial SCADA palette
THEME_COLORS: dict[str, str] = {
    "bg_canvas": "#080E17",
    "bg_surface": "#0F1724",
    "bg_elevated": "#141F30",
    "border": "#1E2E45",
    "text_primary": "#E6EDF6",
    "text_muted": "#8FA4BF",
    "accent": "#38BDF8",
    "cyan": "#06B6D4",
    "low": "#10B981",
    "medium": "#F59E0B",
    "high": "#EF4444",
    "neutral": "#94A3B8",
    "simulated": "#A78BFA",
    "hardware": "#14B8A6",
}

RISK_ORDER: dict[str, int] = {
    "HIGH": 0,
    "MEDIUM": 1,
    "LOW": 2,
}

PLANNED_ESP32_SENSOR_STACK: tuple[dict[str, str], ...] = (
    {
        "subsystem": "Vibration",
        "sensor": "MPU6050 (3-Axis Accelerometer)",
        "sampling_plan": "100 Hz window (~150 samples)",
        "status": "Planned (Not Connected)",
    },
    {
        "subsystem": "Surface Temperature",
        "sensor": "MLX90614 (IR Temperature)",
        "sampling_plan": "1 scalar reading per window (°C)",
        "status": "Planned (Not Connected)",
    },
    {
        "subsystem": "Electrical Current",
        "sensor": "ACS37800 (Current / Power)",
        "sampling_plan": "500-sample rectified window (0.05 A deadband)",
        "status": "Planned (Not Connected)",
    },
    {
        "subsystem": "Rotational Speed",
        "sensor": "Hall-Effect RPM Sensor",
        "sampling_plan": "Raw RPM -> backend EMA (0.7*prev + 0.3*raw)",
        "status": "Planned (Not Connected)",
    },
    {
        "subsystem": "Edge Controller",
        "sensor": "ESP32-S3 Wi-Fi Gateway",
        "sampling_plan": "Configurable batch HTTP POST (~2 s target, unverified)",
        "status": "Planned (Not Connected)",
    },
)


@dataclass(frozen=True)
class DashboardConfig:
    """Runtime settings for Streamlit -> FastAPI HTTP communication."""

    backend_url: str = DEFAULT_BACKEND_URL
    api_prefix: str = DEFAULT_API_PREFIX
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def normalized_base_url(self) -> str:
        return self.backend_url.strip().rstrip("/")
