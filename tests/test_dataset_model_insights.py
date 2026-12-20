"""Tests for Dataset & Model Insights page, verified metrics, charts, and navigation."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.api_client import PredictXAPIClient
from dashboard.components.insights import (
    EIGHT_FEATURE_GROUPS,
    MAIN_DATASET_CLASS_COUNTS,
    MAIN_MODEL_EVALUATION,
    MAIN_PROCESSED_VECTORS_COUNT,
    MAIN_RAW_RECORDS_COUNT,
    build_evaluation_comparison_chart,
    build_feature_group_chart,
    build_main_dataset_bar_chart,
    build_main_dataset_donut_chart,
)

DASHBOARD_DIR = Path(__file__).resolve().parents[1] / "dashboard"
INSIGHTS_PATH = DASHBOARD_DIR / "pages" / "dataset_model_insights.py"
APP_PATH = DASHBOARD_DIR / "app.py"


def _patch_offline_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def _offline_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Offline backend for static insights page test")

    transport = httpx.MockTransport(_offline_handler)

    def _factory(base_url: str = "http://127.0.0.1:8000", **kwargs) -> PredictXAPIClient:
        kwargs["transport"] = transport
        return PredictXAPIClient(base_url=base_url, **kwargs)

    monkeypatch.setattr("dashboard.components.sidebar.PredictXAPIClient", _factory)


def test_verified_dataset_counts_features_and_charts() -> None:
    counts_by_class = {row["class"]: row["count"] for row in MAIN_DATASET_CLASS_COUNTS}
    assert counts_by_class == {
        "NORMAL": 532,
        "OVERCURRENT": 110,
        "STOPPED": 77,
        "UNBALANCE": 68,
        "OVERHEAT": 46,
    }
    assert sum(counts_by_class.values()) == MAIN_PROCESSED_VECTORS_COUNT == 833
    assert MAIN_RAW_RECORDS_COUNT == 919

    # 8 features across 4 sensor streams
    all_features = [feat for grp in EIGHT_FEATURE_GROUPS for feat, _ in grp["features"]]
    assert len(all_features) == 8
    assert all_features == [
        "vib_rms",
        "vib_mean",
        "vib_std",
        "current_rms",
        "current_mean",
        "current_std",
        "rpm",
        "temp_C",
    ]
    assert sum(grp["count"] for grp in EIGHT_FEATURE_GROUPS) == 8

    # Evaluation metrics from MODEL_AUDIT.md
    strat, grouped = MAIN_MODEL_EVALUATION
    assert strat["accuracy"] == pytest.approx(93.52)
    assert strat["balanced_accuracy"] == pytest.approx(94.66)
    assert strat["macro_f1_raw"] == pytest.approx(0.9314)
    assert grouped["accuracy"] == pytest.approx(87.64)
    assert grouped["balanced_accuracy"] == pytest.approx(74.14)
    assert grouped["macro_f1_raw"] == pytest.approx(0.7165)

    # Plotly builders
    donut = build_main_dataset_donut_chart()
    assert list(donut.data[0].values) == [532, 110, 77, 68, 46]

    bar = build_main_dataset_bar_chart()
    assert sum(bar.data[0].x) == 833

    eval_fig = build_evaluation_comparison_chart()
    assert len(eval_fig.data) == 2

    feat_fig = build_feature_group_chart()
    assert sum(feat_fig.data[0].y) == 8


def test_dataset_model_insights_renders_without_hardware_and_shows_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_offline_client(monkeypatch)

    at = AppTest.from_file(str(INSIGHTS_PATH), default_timeout=20)
    at.run()
    assert len(at.exception) == 0

    all_text = "\n".join(
        [m.value for m in at.markdown]
        + [i.value for i in at.info]
        + [w.value for w in at.warning]
        + [c.value for c in at.caption]
    )

    # Provenance & MIT attribution
    assert "Aishik Tokdar" in all_text
    assert "MIT License" in all_text
    assert "833" in all_text
    assert "919" in all_text
    assert "False" in all_text  # synthetic_augmentation_used

    # Limitations disclosed honestly
    assert "OVERHEAT recall was 0%" in all_text
    assert "three physical bearing specimens" in all_text
    assert "planned" in all_text.lower()

    # CWRU and Paderborn kept separate
    assert "CWRU Bearing Dataset" in all_text
    assert "Paderborn University Dataset" in all_text

    # App entrypoint includes the new page under Research & Benchmarks
    app_src = APP_PATH.read_text(encoding="utf-8")
    assert '"Research & Benchmarks"' in app_src
    assert '"pages/dataset_model_insights.py"' in app_src
    assert '"Dataset & Model Insights"' in app_src
