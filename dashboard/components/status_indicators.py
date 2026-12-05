"""Industrial dark theme styling, KPI metric cards, badges, and status alerts."""

from __future__ import annotations

import html

import streamlit as st

from dashboard.api_client import APIClientError, BackendConnectionError, BackendHTTPError
from dashboard.config import APP_SUBTITLE, APP_TITLE, THEME_COLORS


def apply_industrial_theme() -> None:
    """Inject industrial dark-theme CSS variables and surface card styling."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {THEME_COLORS["bg_canvas"]};
            color: {THEME_COLORS["text_primary"]};
        }}
        .px-header {{
            padding: 0.9rem 1.2rem;
            border: 1px solid {THEME_COLORS["border"]};
            border-radius: 10px;
            background: linear-gradient(135deg, #101926 0%, #152336 100%);
            margin-bottom: 1rem;
        }}
        .px-brand {{
            font-size: 0.78rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: {THEME_COLORS["accent"]};
            font-weight: 700;
        }}
        .px-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {THEME_COLORS["text_primary"]};
            margin: 0.15rem 0 0.2rem 0;
        }}
        .px-subtitle {{
            font-size: 0.92rem;
            color: {THEME_COLORS["text_muted"]};
            margin: 0;
        }}
        .px-kpi {{
            background-color: {THEME_COLORS["bg_surface"]};
            border: 1px solid {THEME_COLORS["border"]};
            border-radius: 10px;
            padding: 0.85rem 1rem;
            height: 100%;
        }}
        .px-kpi-label {{
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {THEME_COLORS["text_muted"]};
            margin-bottom: 0.25rem;
        }}
        .px-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            line-height: 1.2;
        }}
        .px-kpi-sub {{
            font-size: 0.78rem;
            color: {THEME_COLORS["text_muted"]};
            margin-top: 0.25rem;
        }}
        .px-motor-card {{
            background-color: {THEME_COLORS["bg_surface"]};
            border: 1px solid {THEME_COLORS["border"]};
            border-radius: 10px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.75rem;
        }}
        .px-badge {{
            display: inline-block;
            padding: 0.16rem 0.55rem;
            border-radius: 999px;
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-right: 0.3rem;
        }}
        .px-mono {{
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(page_title: str, description: str | None = None) -> None:
    """Render top industrial branding header for the current page."""
    sub = description or APP_SUBTITLE
    st.markdown(
        f"""
        <div class="px-header">
            <div class="px-brand">{html.escape(APP_TITLE)} &middot; {html.escape(APP_SUBTITLE)}</div>
            <div class="px-title">{html.escape(page_title)}</div>
            <p class="px-subtitle">{html.escape(sub)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _badge(text: str, fg: str, bg: str) -> str:
    return (
        f'<span class="px-badge" style="color:{fg}; background-color:{bg}; border:1px solid {fg}44;">'
        f"{html.escape(text)}</span>"
    )


def risk_badge_html(category: str | None) -> str:
    cat = (category or "NO_DATA").upper()
    if cat == "HIGH":
        return _badge("HIGH RISK", "#FCA5A5", "#7F1D1D66")
    if cat == "MEDIUM":
        return _badge("MEDIUM RISK", "#FCD34D", "#78350F66")
    if cat == "LOW":
        return _badge("LOW RISK", "#86EFAC", "#14532D66")
    return _badge("NO TELEMETRY", THEME_COLORS["neutral"], "#1E293B")


def status_badge_html(status: str | None) -> str:
    st_val = (status or "UNKNOWN").upper()
    if st_val in ("NORMAL", "READY", "ACTIVE", "HEALTHY"):
        return _badge(st_val, "#86EFAC", "#14532D55")
    if st_val in ("CALIBRATING", "MEDIUM", "WARNING"):
        return _badge(st_val, "#FCD34D", "#78350F55")
    if st_val in ("OVERHEAT", "OVERCURRENT", "UNBALANCE", "ANOMALY", "LOW_HEALTH", "SENSOR_ERROR", "UNAVAILABLE"):
        return _badge(st_val, "#FCA5A5", "#7F1D1D55")
    return _badge(st_val, "#CBD5E1", "#33415588")


def source_badge_html(source: str | None) -> str:
    src = (source or "UNKNOWN").upper()
    if src == "HARDWARE":
        return _badge("HARDWARE", "#5EEAD4", "#134E4A66")
    if src == "SIMULATED":
        return _badge("SIMULATED", "#DDD6FE", "#4C1D9566")
    return _badge("NO SOURCE", THEME_COLORS["neutral"], "#1E293B")


def render_metric_card(
    label: str,
    value: str,
    sublabel: str | None = None,
    *,
    tone: str = "accent",
) -> None:
    """Render an industrial KPI metric card with controlled tone color."""
    color_map = {
        "accent": THEME_COLORS["accent"],
        "low": THEME_COLORS["low"],
        "medium": THEME_COLORS["medium"],
        "high": THEME_COLORS["high"],
        "neutral": THEME_COLORS["neutral"],
    }
    val_color = color_map.get(tone, THEME_COLORS["text_primary"])
    sub_html = f'<div class="px-kpi-sub">{html.escape(sublabel)}</div>' if sublabel else ""
    st.markdown(
        f"""
        <div class="px-kpi">
            <div class="px-kpi-label">{html.escape(label)}</div>
            <div class="px-kpi-value" style="color:{val_color};">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ai_vs_confirmed_notice() -> None:
    """Clarify AI model output semantics vs physical fault confirmation and RUL limits."""
    st.info(
        "**Decision Interpretation:** An unconfirmed Random Forest class or Isolation Forest `ANOMALY` "
        "flags statistical deviation or an unconfirmed pattern candidate (1–2/3 windows)—it is **not** "
        "automatically a confirmed physical fault. Confirmed conditions require either 3 consecutive "
        "abnormal classifier windows or a deterministic safety threshold override (`temp >= threshold` or "
        "`current_rms >= threshold`). Health Index, Maintenance Score, and Risk Score are operational "
        "triage indicators, **not** calibrated failure probabilities or Remaining Useful Life (RUL)."
    )


def render_backend_error(exc: Exception, backend_url: str) -> None:
    """Display an explicit backend offline or HTTP error without fabricating fallback data."""
    if isinstance(exc, BackendConnectionError):
        st.error(
            f"**Backend Offline / Unreachable** (`{backend_url}`)\n\n"
            f"{exc}\n\n"
            "Start the FastAPI backend with:\n"
            "```\npython -m uvicorn backend.main:app --host 127.0.0.1 --port 8000\n```"
        )
    elif isinstance(exc, BackendHTTPError):
        if exc.status_code == 503:
            st.warning(
                f"**Backend Model Not Ready (HTTP 503 · {exc.error_code})**\n\n{exc.detail}"
            )
        else:
            st.error(f"**Backend API Error (HTTP {exc.status_code} · {exc.error_code})**\n\n{exc.detail}")
    elif isinstance(exc, APIClientError):
        st.error(f"**API Client Error:** {exc}")
    else:
        st.error(f"**Unexpected Error:** {exc}")
