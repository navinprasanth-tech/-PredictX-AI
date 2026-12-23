# PredictX AI – Intelligent Motor Health Monitoring and Predictive Maintenance Platform

## Problem Statement

Electric motors operate continuously across factories, pumping stations, HVAC blowers, and industrial production lines. Over time, mechanical wear, rotor unbalance, electrical overload, cooling degradation, and speed instability develop gradually before reaching failure.

Traditional reactive maintenance responds only after equipment breaks down, resulting in unexpected production downtime, secondary component damage, and costly emergency repairs. Fixed calendar-based maintenance schedules also fall short because they ignore the actual operating condition of individual machines—servicing healthy equipment unnecessarily while missing emerging faults between scheduled inspections.

Engineers need a unified condition-monitoring software platform that tracks vibration, electrical current, surface temperature, and rotational speed per motor, compares live behaviour against each motor's own healthy baseline, and surfaces early anomalies, safety threshold breaches, and actionable triage guidance. PredictX AI helps detect abnormal behaviour and emerging fault signatures earlier, while recognizing that monitoring aids maintenance decisions rather than guaranteeing prevention of every failure.

---

## Description

PredictX AI is a multi-motor condition monitoring and predictive maintenance software platform built around a strict separation between presentation, API orchestration, machine-learning inference, and persistent storage.

Every motor telemetry window follows a validated end-to-end data pipeline:

`Motor measurements / simulation -> Streamlit UI or external HTTP client -> FastAPI -> AI and safety processing -> SQLite -> Dashboard results`

- **Multi-Sensor 8-Feature Pipeline:** Processes 150-sample vibration windows (`100 Hz`, retaining gravity), 500-sample rectified current windows (`0.05 A` deadband), EMA-filtered RPM, and surface temperature into eight ordered features (`vib_rms`, `vib_mean`, `vib_std`, `current_rms`, `current_mean`, `current_std`, `rpm`, `temp_C`).
- **Random Forest Fault Classification:** A shared, SHA-256 verified pretrained `RandomForestClassifier` classifies readings across five states (`NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`) alongside maximum ensemble class probability from `predict_proba()`.
- **Per-Motor Baseline Comparison & Isolation Forest:** Each motor maintains an independent healthy baseline (`Median`, `MAD`, and floored scale) separated cleanly into calibration readiness (`CALIBRATION_READY` / `PENDING_HEALTH_VERIFICATION`) and engineer-approved verification (`VERIFIED_HEALTHY_BASELINE`). Once ready, a shared `IsolationForest` scores baseline-normalized deviations to detect unfamiliar operating shifts.
- **Safety Engine, Health Index & Risk Assessment:** Hard deterministic Safety Overrides immediately escalate overcurrent and overheat threshold breaches, while non-override classifier faults require three consecutive windows (`3/3`) to avoid chatter. An EMA-smoothed Health Index (`0–100`) and rule-based Risk Score (`LOW`, `MEDIUM`, `HIGH`) generate concrete maintenance recommendations.
- **FastAPI Backend, SQLite Persistence & Streamlit UI:** FastAPI (`backend/`) handles validation, inference, and SQLite persistence (`data/predictx.db`), while Streamlit (`dashboard/`) renders an eight-page dark industrial command centre over HTTP (`Operations Overview`, `Motor Explorer`, `Health & Baseline`, `Alerts & Maintenance`, `Simulation Lab`, `Model Benchmark Lab`, `Motor Management & Passport`, and `System & Sensor Monitoring`).
- - **Random Forest Fault Classification:** A shared, SHA-256 verified pretrained `RandomForestClassifier` (MIT-licensed model by Aishik Tokdar, trained upstream on 833 distinct benchtop motor vectors) classifies readings across five states (`NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`) alongside maximum ensemble class probability from `predict_proba()` and exact tree-path fault explanations (`rf_tree_path_decomposition`).
- **FastAPI Backend, SQLite Persistence & Streamlit UI:** FastAPI (`backend/`, 18 `/api/v1` endpoints) handles Pydantic validation, inference, and SQLite persistence (`data/predictx.db`, 8 tables, 12 indexes, WAL mode), while Streamlit (`dashboard/`) renders a **12-page** dark industrial dashboard over HTTP across three navigation sections: *PredictX AI* (Live Monitor, Add Motor, Manual Test), *Research & Benchmarks* (Dataset & Model Insights, Model Benchmark Lab), and *Advanced Tools* (Operations Overview, Motor Explorer, Health & Baseline, Alerts & Maintenance, Motor Management & Passport, System & Sensor Monitoring, and Classic Simulation Lab).

> **Scope Disclosure:** The current platform supports full synthetic multi-motor simulation (1,298 `SIMULATED` readings currently stored in `data/predictx.db`), manual testing, backend API processing, SQLite persistence, 99 automated `pytest` tests (22 modules), and strictly separate offline bearing benchmarks—CWRU (16 `.mat`, 23 features) and Paderborn (240 `.mat`, 77 features, 3 bearing specimens, CC BY-NC 4.0 non-commercial)—via `ml/benchmarks.py`, which never feed the live API. The planned Phase 3 physical test rig (4 motors, ESP32-S3, MPU6050, MLX90614, ACS37800, and Hall-effect RPM sensors) and API auth/TLS hardening have not yet been connected.  

For detailed walkthroughs and complete technical documentation, see:
- [Step-by-Step Project Guide](docs/guides/STEP_BY_STEP_GUIDE.md)
- [Complete Frontend Documentation](docs/frontend/FRONTEND_COMPLETE_DOCUMENTATION.md)

---

## Key Features

1. **Multi-Motor Fleet Monitoring:** Dynamic `Operations Overview` displaying eight separated operational KPI cards (Registered Motors, Healthy Motors, Low-Risk Motors, Needing Attention, Verified Baselines, Undergoing Calibration, Stale Readings, and Active Alerts), clickable motor cards, and stored health trend lines.
2. **Pretrained Random Forest Classification:** SHA-256 verified eight-feature Random Forest model classifying five operating conditions (`NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`) across arbitrary numbers of registered motors.
3. **Motor-Specific Baseline Calibration & Verification:** Per-motor robust statistics (`Median`, `MAD`, floored scale) separating 20-sample statistical readiness from explicit human-engineer healthy verification (`VERIFIED_HEALTHY_BASELINE`).
4. **Unsupervised Anomaly Detection:** Single shared `IsolationForest` scoring baseline-normalized deviations per motor to flag unusual operating regimes not limited to trained fault classes.
5. **Deterministic Safety Overrides & Confirmation:** Immediate threshold enforcement (`OVERCURRENT`, `OVERHEAT`), three-window fault confirmation (`3/3`), and DS18B20-style `-127.0 °C` sentinel / sensor validity checks.
6. **Health Monitoring, Risk Triage & Explainability:** Transparent EMA Health Index (`0–100` condition indicator—not Remaining Useful Life), Maintenance Score, rule-based Risk Score (`0–100` operational triage—not failure probability), and plain-English evidence panels.
7. **Interactive Simulation Lab:** Single-window 8-feature testing (with scenario presets and `CUSTOM_MANUAL` detection) plus multi-window **Fault Scenario Replay** (`Current UTC` and explicitly tagged `Historical Replay` modes) without overwriting existing motor baselines.
8. **Alert Workflows, Motor Passports & System Audits:** SQLite-persisted maintenance triage (`NEW` -> `ACKNOWLEDGED` -> `UNDER_INSPECTION` -> `RESOLVED`), three-mode Smart Motor Onboarding (`NEW_MOTOR`, `EXISTING_USED_MOTOR`, `UNKNOWN_CONDITION`), `SIMULATED` vs `HARDWARE` provenance tracking, and stale-data detection.
9. 5. **Sensor Data Quality Gate, Safety Overrides & Confirmation:** Eight-check `SensorDataQualityMonitor` (missing, `NaN/Inf`, range/`-127.0 °C` sentinel, RMS consistency, spike, stuck, rate-of-change, duplicate, and stale/clock skew; 0–100 score; HTTP `422` rejections logged to `sensor_quality_events`), deterministic Safety Overrides (`OVERCURRENT >= 0.25 A`, `OVERHEAT >= 60.0 °C`—mitigating 0% grouped `OVERHEAT` recall in the RF audit), and three-window fault confirmation (3/3).
10. **Health Monitoring, Risk Triage & Exact Explainability:** Transparent EMA Health Index (0–100 condition indicator—not Remaining Useful Life), Maintenance Score, rule-based Risk Score (0–100 operational triage—not failure probability), and exact RF tree-path decomposition across all 100 trees (kept separate from rule-based sensor observations; `shap` not installed).
11. **Live Monitor, Manual Test & Classic Simulation Lab:** Tick-by-tick **Live Monitor** streaming (`@st.fragment(run_every=1.5)`), standalone **Manual Test** 8-feature form, and **Classic Simulation Lab** presets (`CUSTOM_MANUAL` detection + Current UTC / Historical Replay modes) without overwriting existing motor baselines.

---

## Technologies Used

- **Language:** Python `3.12` (`scikit-learn==1.8.0` environment pinned to match the pretrained model artifact)
- **Frontend:** Streamlit (`1.68.0`)
- **Backend & Server:** FastAPI (`0.165.2`), Uvicorn (`0.55.0`)
- **Database:** SQLite (`sqlite3`)
- **Machine Learning & Signal Processing:** Scikit-learn (`1.8.0` — `RandomForestClassifier`, `IsolationForest`, `SVC`), SciPy (`1.18.1`), Joblib (`1.6.0`)
- **Data Processing:** NumPy (`2.5.5`), Pandas (`3.1.2`)
- **Visualization:** Plotly (`7.2.0`)
- **HTTP Communication:** HTTPX (`0.29.0`)
- **Validation & Schemas:** Pydantic (`2.14.4`)
- **Automated Testing:** pytest (`9.2.0`)

---

## Tools Used

- **Visual Studio Code:** Primary source-code editor and workspace IDE.
- **Git:** Version control, branching (`feature/predictx-ai-professional-dashboard`), and change tracking.
- **GitHub:** Remote repository hosting (`https://github.com/navinprasanth-tech/-PredictX-AI`).
- **Windows PowerShell:** Command-line environment for virtual environment setup, running FastAPI/Streamlit, running simulations, and executing `pytest`.
- **Antigravity:** AI-assisted development and documentation environment used during engineering iterations.
- **FastAPI Swagger UI (`/docs`) & Streamlit AppTest:** API schema exploration and automated multi-page UI verification.

---

## Team Members

| Name | Roll Number | Role |
| :--- | :--- | :--- |
| `NAVIN PRASANTH M` | `7376252AD249` | `AI INTERGRATION AND ARCHITECTURE` |
---

## How to Run

Both the **FastAPI backend** and the **Streamlit frontend** must run at the same time in separate PowerShell terminals. No `.env` file or API secrets are required for local execution.

**Step 1 — Clone the repository**

```powershell
git clone https://github.com/navinprasanth-tech/-PredictX-AI.git
cd -PredictX-AI
```

**Step 2 — Create a Python 3.12 virtual environment**

```powershell
py -3.12 -m venv .venv
```

**Step 3 — Install pinned dependencies**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Step 4 — Start the FastAPI backend (Terminal 1)**

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**Step 5 — Start the Streamlit frontend (Terminal 2)**

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```

*(Optionally generate synthetic simulation data in a third terminal without resetting existing baselines: `.\.venv\Scripts\python.exe scripts/run_simulation.py`.)*

**Step 6 — Open the Streamlit dashboard**

Open the local URL shown in Terminal 2 in your browser (configured in `.streamlit/config.toml` as port `8501`):

`http://localhost:8501`

**Step 7 — Backend API interactive documentation**

Verify backend readiness and explore endpoints at:

`http://127.0.0.1:8000/docs`

**Step 8 — Health check & automated tests (optional)**
Verify backend readiness at:
http://127.0.0.1:8000/api/v1/health

Run the full automated test suite (22 modules, 99 collected tests):
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
