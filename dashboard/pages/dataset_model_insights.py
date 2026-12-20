"""Dataset & Model Insights — Clear overview for judges on data provenance, 8-feature RF, and benchmarks."""

from __future__ import annotations

import html
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from dashboard.components.benchmarks import (
    get_reported_cwru_benchmark,
    get_reported_paderborn_benchmark,
    load_deployed_model_manifest,
)
from dashboard.components.charts import build_benchmark_metrics_chart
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
from dashboard.components.sidebar import render_sidebar
from dashboard.components.status_indicators import (
    apply_industrial_theme,
    render_metric_card,
    render_page_header,
)
from dashboard.config import APP_TITLE, THEME_COLORS


def _safe_page_config() -> None:
    try:
        st.set_page_config(page_title=f"Dataset & Model Insights | {APP_TITLE}", layout="wide")
    except st.errors.StreamlitAPIException:
        pass


@st.cache_data(show_spinner=False)
def _load_attribution_files() -> tuple[str, str]:
    attr_path = PROJECT_ROOT / "models" / "pretrained" / "ATTRIBUTION.md"
    lic_path = PROJECT_ROOT / "models" / "pretrained" / "LICENSE"
    attr_text = attr_path.read_text(encoding="utf-8") if attr_path.is_file() else ""
    lic_text = lic_path.read_text(encoding="utf-8") if lic_path.is_file() else ""
    return attr_text, lic_text


def _render_flow_pipeline(title: str, steps: list[str], *, accent: str, note: str) -> None:
    box_style = (
        f"background:{THEME_COLORS['bg_elevated']}; border:1px solid {accent}55; "
        f"border-top:3px solid {accent}; border-radius:8px; padding:0.55rem 0.75rem; "
        "font-size:0.82rem; font-weight:600; text-align:center; min-width:110px; flex:1;"
    )
    arrow_html = f'<div style="color:{accent}; font-weight:700; font-size:1.1rem; padding:0 0.15rem; align-self:center;">&rarr;</div>'
    step_blocks = arrow_html.join(
        f'<div style="{box_style}">{html.escape(step)}</div>' for step in steps
    )
    st.markdown(
        f"""
        <div class="px-panel" style="border-left:4px solid {accent}; margin-bottom:0.75rem;">
            <div style="font-size:0.9rem; font-weight:700; color:{THEME_COLORS['text_primary']}; margin-bottom:0.55rem;">
                {html.escape(title)}
            </div>
            <div style="display:flex; flex-wrap:wrap; align-items:stretch; gap:0.35rem;">
                {step_blocks}
            </div>
            <div style="font-size:0.8rem; color:{THEME_COLORS['text_muted']}; margin-top:0.55rem;">
                {html.escape(note)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    _safe_page_config()
    apply_industrial_theme()
    render_sidebar(compact=True)

    render_page_header(
        "Dataset & Model Insights",
        "Complete, transparent view of the deployed AI model, real training records, evaluation limits, and public bearing benchmarks.",
    )

    manifest = load_deployed_model_manifest()
    attr_text, lic_text = _load_attribution_files()

    # =========================================================================
    # SECTION A — The AI Behind PredictX
    # =========================================================================
    st.markdown("## The AI Behind PredictX")
    st.info(
        "**Our platform integrates a pretrained Random Forest motor fault classifier and builds additional "
        "monitoring, anomaly detection, baseline verification, safety and maintenance intelligence around it.**"
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Algorithm", "Random Forest", "100 decision trees (sklearn 1.8.0)", tone="accent")
    with k2:
        render_metric_card(
            "Processed Real Vectors",
            str(MAIN_PROCESSED_VECTORS_COUNT),
            f"From {MAIN_RAW_RECORDS_COUNT} original raw records",
            tone="cyan",
        )
    with k3:
        render_metric_card("Input Features", "8", "4 sensor streams (Vib, Current, RPM, Temp)", tone="low")
    with k4:
        render_metric_card("Output Conditions", "5", "NORMAL · OVERCURRENT · OVERHEAT · STOPPED · UNBALANCE", tone="low")

    st.markdown("")
    p_left, p_right = st.columns([1.4, 1.0])
    with p_left:
        st.markdown(
            f"""
            <div class="px-panel">
                <div class="px-kpi-label">Model Provenance &amp; Licensing</div>
                <p style="margin:0.3rem 0; font-size:0.9rem;">
                    The deployed fault classifier (<code>{html.escape(str(manifest.get('artifact_path', 'models/pretrained/motor_fault_model.pkl')))}</code>)
                    was <strong>imported</strong> from the externally developed MIT-licensed project
                    <em>"Real-Time-Motor-Health-Monitoring-and-Predictive-Fault-Detection"</em> by
                    <strong>{html.escape(str(manifest.get('source_author', 'Aishik Tokdar')))}</strong>.
                    It is <strong>not</strong> a model independently trained from scratch by our team.
                </p>
                <p style="margin:0.3rem 0; font-size:0.84rem; color:{THEME_COLORS['text_muted']};">
                    License: {html.escape(str(manifest.get('source_license', 'MIT License (Copyright (c) 2026 Aishik Tokdar)')))} &middot;
                    SHA-256: <code>{html.escape(str(manifest.get('sha256', ''))[:16])}...</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p_right:
        with st.expander("View MIT License & Attribution Notice", expanded=False):
            if attr_text:
                st.markdown(attr_text)
            if lic_text:
                st.code(lic_text, language="text")

    st.divider()

    # =========================================================================
    # SECTION B — Visualize the Main Model Dataset
    # =========================================================================
    st.markdown("## Main Model Dataset Composition (833 Distinct Vectors)")
    st.caption(
        f"**Raw vs Processed Distinction:** The original upstream benchtop capture contains **{MAIN_RAW_RECORDS_COUNT} raw rows**, "
        f"yielding **{MAIN_PROCESSED_VECTORS_COUNT} distinct processed feature vectors** (`{manifest.get('source_training_dataset', 'Machine_Learning/dataset.txt')}`). "
        "The raw dataset file is an external reference artifact and is not distributed for download through this dashboard."
    )

    ch_l, ch_r = st.columns(2)
    with ch_l:
        st.plotly_chart(build_main_dataset_donut_chart(), width="stretch")
    with ch_r:
        st.plotly_chart(build_main_dataset_bar_chart(), width="stretch")

    sum_cols = st.columns(5)
    for col, cls_item in zip(sum_cols, MAIN_DATASET_CLASS_COUNTS):
        with col:
            st.markdown(
                f"""
                <div class="px-panel" style="border-top:3px solid {cls_item['color']}; padding:0.7rem 0.8rem;">
                    <div style="font-size:0.8rem; font-weight:700; color:{cls_item['color']};">{cls_item['icon']} {cls_item['class']}</div>
                    <div class="px-mono" style="font-size:1.25rem; font-weight:700;">{cls_item['count']} <span style="font-size:0.8rem; color:{THEME_COLORS['text_muted']};">({cls_item['pct']:.1f}%)</span></div>
                    <div style="font-size:0.76rem; color:{THEME_COLORS['text_muted']};">{html.escape(cls_item['meaning'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    # =========================================================================
    # SECTION C — Eight Sensor Inputs
    # =========================================================================
    st.markdown("## Eight Sensor Inputs")
    st.caption(
        "The model receives eight calculated sensor values and predicts one of five known motor operating conditions. "
        "All eight features are evaluated jointly — fault conditions are inferred from multi-sensor patterns, not isolated single-sensor rules."
    )

    f_cols = st.columns(4)
    for col, grp in zip(f_cols, EIGHT_FEATURE_GROUPS):
        feat_html = "".join(
            f'<div style="margin-top:0.45rem; font-size:0.83rem;"><code>{html.escape(fn)}</code><br>'
            f'<span style="color:{THEME_COLORS["text_muted"]}; font-size:0.78rem;">{html.escape(desc)}</span></div>'
            for fn, desc in grp["features"]
        )
        with col:
            st.markdown(
                f"""
                <div class="px-panel" style="border-top:3px solid {grp['accent']}; height:100%;">
                    <div style="font-size:0.95rem; font-weight:700; color:{grp['accent']};">
                        {grp['icon']} {html.escape(grp['group'])} ({grp['count']} {'feature' if grp['count'] == 1 else 'features'})
                    </div>
                    {feat_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.plotly_chart(build_feature_group_chart(), width="stretch")
    st.divider()

    # =========================================================================
    # SECTION D — What Does the Model Predict?
    # =========================================================================
    st.markdown("## What Does the Model Predict?")
    pred_cols = st.columns(5)
    for col, cls_item in zip(pred_cols, MAIN_DATASET_CLASS_COUNTS):
        with col:
            st.markdown(
                f"""
                <div class="px-panel" style="border-left:4px solid {cls_item['color']}; height:100%;">
                    <div style="font-size:0.95rem; font-weight:700; color:{cls_item['color']};">
                        {cls_item['icon']} {cls_item['class']}
                    </div>
                    <div style="font-size:0.82rem; font-weight:600; margin:0.35rem 0;">
                        {html.escape(cls_item['meaning'])}
                    </div>
                    <div style="font-size:0.78rem; color:{THEME_COLORS['text_muted']}; margin-bottom:0.35rem;">
                        <strong>Behaviour:</strong> {html.escape(cls_item['behavior'])}
                    </div>
                    <div style="font-size:0.78rem; color:{THEME_COLORS['text_primary']};">
                        {html.escape(cls_item['explanation'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    # =========================================================================
    # SECTION E — Main Model Evaluation
    # =========================================================================
    st.markdown("## Main Model Evaluation (`MODEL_AUDIT.md`)")
    ev_chart_col, ev_info_col = st.columns([1.35, 1.0])

    with ev_chart_col:
        st.plotly_chart(build_evaluation_comparison_chart(), width="stretch")

    with ev_info_col:
        s_row, g_row = MAIN_MODEL_EVALUATION
        e1, e2 = st.columns(2)
        with e1:
            render_metric_card(
                "Stratified 5-Fold",
                f"{s_row['accuracy']:.2f}%",
                f"Bal Acc: {s_row['balanced_accuracy']:.2f}% · Macro F1: {s_row['macro_f1_raw']:.4f}",
                tone="accent",
            )
        with e2:
            render_metric_card(
                "Grouped Time-Block",
                f"{g_row['accuracy']:.2f}%",
                f"Bal Acc: {g_row['balanced_accuracy']:.2f}% · Macro F1: {g_row['macro_f1_raw']:.4f}",
                tone="medium",
            )
        st.markdown("")
        st.info(
            "**Why Two Evaluation Protocols Matter:** Randomly splitting records can give optimistic results "
            "when similar readings from nearby time periods appear in both training and testing. "
            "**Grouped time-block evaluation** is a stricter test of how the model performs on separate time blocks."
        )

    st.warning(
        "**Verified Dataset Limitation (`OVERHEAT`):** **OVERHEAT recall was 0% in grouped time-block evaluation** "
        "because all 46 overheat examples were concentrated in one 30-second block. To address this safely at runtime, "
        "PredictX AI pairs the Random Forest with deterministic safety overrides (`temp_C >= 60 °C` and `current_rms >= 0.25 A`)."
    )

    st.divider()

    # =========================================================================
    # SECTION F — Additional Bearing Dataset Benchmarks
    # =========================================================================
    st.markdown("## Additional Bearing Dataset Benchmarks")
    st.caption(
        "These public bearing benchmarks are **separate offline research experiments** and were **NOT** used to train the deployed 8-feature Random Forest model."
    )

    cwru = get_reported_cwru_benchmark()
    pb = get_reported_paderborn_benchmark()

    b_left, b_right = st.columns(2)
    with b_left:
        st.markdown(
            f"""
            <div class="px-panel" style="border-top:3px solid {THEME_COLORS['accent']};">
                <div style="font-size:1.05rem; font-weight:700;">CWRU Bearing Dataset (Vibration Focus)</div>
                <p style="font-size:0.84rem; color:{THEME_COLORS['text_muted']}; margin:0.3rem 0 0.6rem 0;">
                    Mainly high-frequency (12 kHz) Drive-End vibration bearing fault classification across
                    <strong>{cwru['source_recordings']} selected recordings</strong>,
                    <strong>{cwru['extracted_windows']} non-overlapping windows</strong>, and
                    <strong>{cwru['feature_count']} extracted features</strong> across 4 classes:
                    <code>NORMAL</code>, <code>BALL</code>, <code>INNER_RACE</code>, <code>OUTER_RACE</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        cwru_rows = [
            {
                "Model": m["model"],
                "Accuracy": f"{m['accuracy']:.2%}",
                "Balanced Acc": f"{m['balanced_accuracy']:.2%}",
                "Macro F1": f"{m['macro_f1']:.4f}",
            }
            for m in cwru["models"]
        ]
        st.dataframe(pd.DataFrame(cwru_rows), width="stretch", hide_index=True)
        st.plotly_chart(
            build_benchmark_metrics_chart(cwru["models"], metric="accuracy", title="CWRU Offline Benchmark Accuracy (4-Fold Recording CV)"),
            width="stretch",
        )

    with b_right:
        st.markdown(
            f"""
            <div class="px-panel" style="border-top:3px solid {THEME_COLORS['cyan']};">
                <div style="font-size:1.05rem; font-weight:700;">Paderborn University Dataset (Multi-Sensor Rig)</div>
                <p style="font-size:0.84rem; color:{THEME_COLORS['text_muted']}; margin:0.3rem 0 0.6rem 0;">
                    Multi-rate recordings (<strong>{pb['source_recordings']} recordings</strong>,
                    <strong>{pb['extracted_windows']} windows</strong>, <strong>{pb['feature_count']} features</strong>)
                    across vibration, dual phase currents, speed, torque, force, and temperature for 3 bearing specimens:
                    <code>K001</code> (healthy), <code>KA01</code> (artificial outer-race damage), <code>KI01</code> (artificial inner-race damage).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        pb_rows = [
            {
                "Model": m["model"],
                "Accuracy": f"{m['accuracy']:.2%}",
                "Balanced Acc": f"{m['balanced_accuracy']:.2%}",
                "Macro F1": f"{m['macro_f1']:.4f}",
            }
            for m in pb["models"]
        ]
        st.dataframe(pd.DataFrame(pb_rows), width="stretch", hide_index=True)
        st.plotly_chart(
            build_benchmark_metrics_chart(pb["models"], metric="accuracy", title="Paderborn Offline Benchmark Accuracy (5-Fold Recording CV)"),
            width="stretch",
        )

    st.warning(
        "**Paderborn Generalization Limitation:** These recordings represent **only three physical bearing specimens** "
        "(`K001`, `KA01`, `KI01`), with different recordings from those specimens appearing across training and test folds. "
        "Therefore, **perfect reported test accuracy does not prove generalization to unseen physical bearings or naturally developing faults.**"
    )

    st.divider()

    # =========================================================================
    # SECTION G — How Everything Connects
    # =========================================================================
    st.markdown("## How Everything Connects")
    _render_flow_pipeline(
        "Live Deployed Runtime Engine (FastAPI + SQLite + 8-Feature Random Forest)",
        [
            "Motor Sensor Readings",
            "Eight Feature Values",
            "Pretrained Random Forest",
            "Five-Class Fault Prediction",
            "Safety & Anomaly Checks",
            "Health & Risk Assessment",
            "Maintenance Recommendation",
        ],
        accent=THEME_COLORS["low"],
        note="Active during Live Monitor simulations, Add Motor monitoring, and Manual Test evaluations.",
    )
    _render_flow_pipeline(
        "Offline Research Track 1 — CWRU Benchmark (Independent)",
        [
            "CWRU Dataset (16 files)",
            "Separate Bearing Feature Extraction (23 features)",
            "Offline Model Benchmark (RF / SVM)",
            "Evaluation Results",
        ],
        accent=THEME_COLORS["accent"],
        note="Offline vibration benchmark only — never feeds runtime inputs into the deployed Random Forest.",
    )
    _render_flow_pipeline(
        "Offline Research Track 2 — Paderborn Benchmark (Independent)",
        [
            "Paderborn Dataset (240 files)",
            "Separate Multi-Sensor Extraction (77 features)",
            "Offline Model Benchmark (RF / SVM)",
            "Evaluation Results",
        ],
        accent=THEME_COLORS["cyan"],
        note="Offline multi-sensor benchmark only — never feeds runtime inputs into the deployed Random Forest.",
    )

    st.divider()

    # =========================================================================
    # SECTION H — Model and Dataset Transparency
    # =========================================================================
    st.markdown("## Model and Dataset Transparency")
    synth_flag = bool(manifest.get("synthetic_augmentation_used", False))
    st.markdown(
        f"""
        <div class="px-panel" style="border-left:4px solid {THEME_COLORS['cyan']};">
            <ul style="margin:0.2rem 0; padding-left:1.2rem; font-size:0.88rem; line-height:1.65;">
                <li><strong>Main Model:</strong> Externally sourced pretrained Random Forest (<code>motor_fault_model.pkl</code>, by Aishik Tokdar, MIT License).</li>
                <li><strong>Main Dataset Provenance:</strong> {MAIN_RAW_RECORDS_COUNT} raw rows, {MAIN_PROCESSED_VECTORS_COUNT} distinct processed vectors (<code>Machine_Learning/dataset.txt</code>).</li>
                <li><strong>Synthetic Augmentation Used to Train Imported Model:</strong> <code>{synth_flag}</code> (verified from <code>model_manifest.json</code>).</li>
                <li><strong>CWRU Dataset:</strong> Separate offline vibration benchmark ({cwru['source_recordings']} recordings, {cwru['extracted_windows']} windows, {cwru['feature_count']} features).</li>
                <li><strong>Paderborn Dataset:</strong> Separate offline multi-sensor benchmark ({pb['source_recordings']} recordings, {pb['extracted_windows']} windows, {pb['feature_count']} features, 3 specimens).</li>
                <li><strong>Live Simulation:</strong> Generated synthetic readings (<code>source="SIMULATED"</code>) for software integration testing and interactive demonstration.</li>
                <li><strong>Physical Motor Sensors:</strong> Planned (ESP32-S3, MPU6050, MLX90614, ACS37800, Hall-effect RPM), <strong>not currently connected</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
