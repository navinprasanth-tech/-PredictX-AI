"""Configuration constants and styling tokens for the PredictX AI Streamlit dashboard."""

from __future__ import annotations

import os
from dataclasses import dataclass

APP_TITLE = "PredictX AI"
APP_SUBTITLE = "Intelligent Motor Health Monitoring"

DEFAULT_BACKEND_URL = os.getenv("PREDICTX_BACKEND_URL", "http://127.0.0.1:8000")
DEFAULT_API_PREFIX = "/api/v1"
DEFAULT_TIMEOUT_SECONDS = 5.0

# Controlled refresh intervals (minimum 5s to avoid flooding FastAPI)
REFRESH_OPTIONS_SECONDS: dict[str, int | None] = {
    "Manual only": None,
    "Every 5s": 5,
    "Every 10s": 10,
    "Every 30s": 30,
    "Every 60s": 60,
}

# Industrial dark color palette
THEME_COLORS: dict[str, str] = {
    "bg_canvas": "#0B111A",
    "bg_surface": "#121B28",
    "bg_elevated": "#172233",
    "border": "#223247",
    "text_primary": "#E6EDF5",
    "text_muted": "#8FA3BA",
    "accent": "#38BDF8",
    "low": "#22C55E",
    "medium": "#F59E0B",
    "high": "#EF4444",
    "neutral": "#94A3B8",
    "simulated": "#A78BFA",
    "hardware": "#2DD4BF",
}

RISK_ORDER: dict[str, int] = {
    "HIGH": 0,
    "MEDIUM": 1,
    "LOW": 2,
}


@dataclass(frozen=True)
class DashboardConfig:
    """Runtime settings for Streamlit -> FastAPI HTTP communication."""

    backend_url: str = DEFAULT_BACKEND_URL
    api_prefix: str = DEFAULT_API_PREFIX
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def normalized_base_url(self) -> str:
        return self.backend_url.strip().rstrip("/")
