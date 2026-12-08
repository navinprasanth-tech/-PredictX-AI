# PredictX AI — Beginner-Friendly Step-by-Step Guide

Welcome to **PredictX AI – Intelligent Motor Health Monitoring and Predictive Maintenance Platform**.  
This guide explains the whole system in plain English so a complete beginner, new teammate, or reviewer can install dependencies, launch both servers, understand every page, run simulations, calibrate and verify baselines, and demonstrate the platform step by step.

---

## 1. Project Introduction

### What PredictX AI Does
PredictX AI monitors rotating electric motors across four physical telemetry signals—**Vibration**, **Electrical Current**, **Surface Temperature**, and **Rotational Speed (RPM)**—and combines machine learning with deterministic safety checks to warn engineers early when a motor behaves abnormally.

### What Problem It Solves
1. **Reactive Maintenance Problem:** Waiting for a motor to break down causes unplanned factory downtime and expensive damage.
2. **Calendar Maintenance Problem:** Servicing motors every fixed 6 months wastes labor on healthy machines while missing sudden faults between service dates.
3. **Opaque AI Problem:** Black-box scores without context confuse operators. PredictX AI separates classifier predictions, anomaly scores, hard safety overrides, motor-specific baselines, and maintenance workflows into understandable outputs.

### What Predictive Maintenance Means
Predictive maintenance tracks continuous condition measurements (`Vibration`, `Current`, `Temperature`, `RPM`) so engineers inspect equipment when evidence shows abnormal stress or emerging degradation rather than guessing by calendar alone.

### Who Uses the Platform
- **Maintenance & Plant Engineers:** Monitor fleet status, inspect alerts, verify healthy baselines, and record maintenance actions.
- **QA & ML Engineers:** Test fault scenarios, inspect probabilities/deviations, and review dataset benchmarks.
- **Asset Managers:** Onboard new, used, or unknown-condition motors and track calibration readiness.

### Implemented Software vs. Planned Physical Hardware
- **Currently Working in Software:** Full FastAPI backend, SQLite database persistence, 8-feature Random Forest inference, per-motor baselines, Isolation Forest anomaly detection, Safety Engine, Risk Engine, multi-motor simulator, CWRU/Paderborn benchmark tools, and the 8-page Streamlit UI.
- **Planned (Not Connected Yet):** Physical ESP32-S3 hardware gateway and physical `MPU6050`, `MLX90614`, `ACS37800`, and `Hall-effect RPM` sensors are documented at the API boundary only and are **not physically connected** right now.

---

## 2. System Architecture

PredictX AI uses a clean layered design where every part has one job:

1. **Streamlit Frontend (`dashboard/`):** The web user interface you see in your browser (`http://localhost:8501`). It renders KPIs, charts, forms, and explanations, and talks to FastAPI over HTTP. It **never** opens SQLite directly and **never** runs ML models itself.
2. **HTTP Client (`dashboard/api_client.py`):** Uses `httpx` to send `GET`, `POST`, and `PATCH` requests to FastAPI (`http://127.0.0.1:8000/api/v1/*`) and handles offline/timeout errors cleanly without inventing data.
3. **FastAPI Backend (`backend/`):** Validates inputs using `Pydantic` schemas (`schemas.py`), orchestrates predictions (`services.py`), and reads/writes SQLite through `repositories.py`.
4. **ML & Safety Engine (`ml/`):** Extracts the 8 required features, runs the pretrained Random Forest classifier, computes per-motor Median/MAD baselines, scores deviations using one shared Isolation Forest, enforces Safety Overrides, updates EMA Health Index, and calculates Risk Score.
5. **SQLite Database (`data/predictx.db`):** Stores registered `motors`, `motor_baselines`, `readings`, `predictions`, `alert_workflows`, and `maintenance_events`.
6. **Simulator (`simulator/` & `scripts/run_simulation.py`):** Synthesizes realistic synthetic motor waveforms and scenarios (`source="SIMULATED"`) for testing and demonstrations.

```mermaid
flowchart LR
    User["Operator / Browser (http://localhost:8501)"] --> UI["Streamlit Frontend (dashboard/app.py + 8 pages)"]
    Sim["Batch / Interactive Simulator (simulator/)"] -->|"Synthetic Readings"| UI
    UI -->|"HTTP JSON (PredictXAPIClient via httpx)"| API["FastAPI REST API (backend/main.py :8000)"]
    API --> Svc["Backend Service (backend/services.py)"]
    Svc --> ML["ML & Safety Engine (ml/*)"]
    Svc --> Repo["SQLite Repositories (backend/repositories.py)"]
    Repo --> DB[("SQLite DB (data/predictx.db)")]
```

### Practical Example of Complete Data Flow
Suppose you type manual readings in **Simulation Lab** for `demo_pump_1` (`current_rms = 0.272 A`, `temp_C = 41.0 °C`) and click **Run AI Prediction**:
1. Streamlit calls `client.submit_feature_reading("demo_pump_1", {...})`.
2. `httpx` sends `POST http://127.0.0.1:8000/api/v1/motors/demo_pump_1/readings/features`.
3. FastAPI validates all 8 numeric inputs (`FeatureReadingCreateRequest`).
4. `PredictXBackendService` runs Random Forest (`OVERCURRENT`), checks safety thresholds (`0.272 A >= 0.25 A` triggers `Safety Override = True -> OVERCURRENT`), scores Isolation Forest against `demo_pump_1`'s baseline (`ANOMALY`), updates Health EMA, computes Risk Score, saves rows to SQLite `readings` and `predictions`, and returns JSON.
5. Streamlit displays separated cards for Random Forest Prediction, Anomaly Detection, Safety Override, Final Runtime Status, Health Index, Maintenance Score, Risk Score, Maintenance Recommendation, and Plotly charts.

---

## 3. Project Folder Structure

Verified repository layout (excluding local runtime `.venv/`, `.pytest_cache/`, `__pycache__/`, and gitignored `references/` / `data/raw/`):

```text
PredictX_AI/
├── .gitignore                          # Excludes .venv, references, data/raw, logs, and WAL/SHM files
├── .streamlit/
│   └── config.toml                     # Dark industrial Streamlit theme & port 8501 config
├── backend/                            # FastAPI server, Pydantic contracts, and SQLite layer
│   ├── config.py                       # Runtime settings (DB path, port 8000, min_baseline_samples=20)
│   ├── database.py                     # SQLite schema tables, UTC helpers, strict JSON serialization
│   ├── dependencies.py                 # FastAPI dependency injection for PredictXBackendService
│   ├── main.py                         # FastAPI routes (/api/v1/*) & HTTP error handlers
│   ├── repositories.py                 # SQLite CRUD queries for motors, readings, baselines, workflows
│   ├── schemas.py                      # Pydantic request/response contracts
│   └── services.py                     # Orchestration binding ML engines to SQLite persistence
├── dashboard/                          # 8-page Streamlit frontend (communicates strictly via HTTP)
│   ├── api_client.py                   # PredictXAPIClient HTTP wrapper (httpx)
│   ├── app.py                          # Entrypoint registering all 8 pages via st.navigation
│   ├── config.py                       # Color tokens, timeouts, stale default (120s), planned ESP32 specs
│   ├── components/                     # Reusable cards, sidebar, badges, benchmarks, Plotly charts
│   │   ├── alerts.py                   # AlertCard & persistent maintenance workflow controls
│   │   ├── benchmarks.py               # CWRU, Paderborn, and Main Model benchmark tabs
│   │   ├── charts.py                   # 16 dark-mode Plotly chart builders + DataFrame helpers
│   │   ├── motor_cards.py              # 3-column fleet monitoring card grid
│   │   ├── passport.py                 # MotorPassportCard, CalibrationProgress, plain-English explainer
│   │   ├── sidebar.py                  # Global Engineer/Technical toggle, URL config, /health status
│   │   └── status_indicators.py        # Theme CSS, badges, evaluate_data_freshness(), error banners
│   └── pages/                          # The 8 Streamlit UI pages
│       ├── 1_Operations_Overview.py
│       ├── 2_Motor_Explorer.py
│       ├── 3_Health_and_Baseline.py
│       ├── 4_Alerts_and_Maintenance.py
│       ├── 5_Simulation_Lab.py
│       ├── 6_Model_Benchmark_Lab.py
│       ├── 7_Motor_Management_Passport.py
│       └── 8_System_and_Sensor_Monitoring.py
├── data/
│   └── predictx.db                     # Local SQLite database (runtime telemetry & baselines)
├── docs/
│   ├── guides/
│   │   └── STEP_BY_STEP_GUIDE.md       # This beginner-friendly complete guide
│   ├── frontend/
│   │   ├── FRONTEND_COMPLETE_DOCUMENTATION.md # Complete 20-section frontend technical reference
│   │   └── FRONTEND_REDESIGN_REPORT.md        # Architectural redesign summary
│   ├── hardware/
│   │   └── HARDWARE_INTEGRATION_GUIDE.md      # Planned ESP32-S3 HTTP payload contract specification
│   ├── reports/                        # Audit, validation, GitHub readiness & dataset verifications
│   └── benchmark-reports/              # Historical Step 2–5 & CWRU/Paderborn reports
├── ml/                                 # Machine learning, signal processing, baseline, safety & risk engine
│   ├── anomaly_detection.py            # SharedIsolationForestDetector
│   ├── baseline.py                     # Per-motor Median + MAD baseline manager
│   ├── benchmarks.py                   # Offline CWRU / Paderborn grouped-CV benchmark runner
│   ├── datasets/                       # cwru_loader.py & paderborn_loader.py
│   ├── feature_extraction/             # 8-feature extractors + offline 23/77-feature extractors
│   ├── health.py                       # Safety overrides, 3-window confirmation, EMA Health Index
│   ├── inference.py                    # MotorFaultPredictor & SharedMotorInferenceEngine
│   ├── model_loader.py                 # SHA-256 verified Random Forest artifact loader
│   └── risk.py                         # Rule-based 0-100 RiskAssessmentEngine & recommendations
├── models/pretrained/
│   ├── ATTRIBUTION.md                  # Upstream model author, license & 833-vector provenance
│   ├── LICENSE                         # MIT License notice
│   └── motor_fault_model.pkl           # Pretrained 8-feature RandomForestClassifier artifact
├── scripts/
│   └── run_simulation.py               # CLI simulator streaming multi-motor runs to backend
├── simulator/                          # Synthetic motor telemetry engine (Scenarios, Waveforms, Fleet)
├── tests/                              # Automated pytest test suites (unit, API, UI, reliability)
├── model_manifest.json                 # SHA-256 checksum & schema contract for pretrained model
├── README.md                           # Concise project overview & quick-start guide
└── requirements.txt                    # Pinned Python 3.12 dependencies
```

---

## 4. Software Requirements

- **Operating System:** Windows 10 / 11 with **Windows PowerShell** (tested workflows and virtual environment commands target Windows).
- **Python Version:** **Python 3.12** (`scikit-learn==1.8.0` is pinned specifically to match the serialized `motor_fault_model.pkl` artifact).
- **Key Dependencies (`requirements.txt`):** `streamlit==1.68.0`, `fastapi==0.165.2`, `uvicorn==0.55.0`, `pydantic==2.14.4`, `httpx==0.29.0`, `scikit-learn==1.8.0`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `joblib==1.6.0`, `plotly==7.2.0`, `pytest==9.2.0`.
- **Development Tools:** Git, Visual Studio Code (or another editor), and a modern browser (`Edge` / `Chrome` / `Firefox`).
- **Hardware Prerequisites (Planned Only):** ESP32-S3 controller, MPU6050, MLX90614, ACS37800, and Hall-effect RPM sensor are **planned for future work** and are **not required** to run the software platform.

---

## 5. Installation — Step by Step

1. **Install Python 3.12:** Download Python 3.12.x (64-bit Windows) from python.org. Check **"Add python.exe to PATH"** and install the `py` launcher. Verify in PowerShell:
   ```powershell
   py -3.12 --version
   ```
2. **Install Git:** Install Git for Windows from git-scm.com. Verify:
   ```powershell
   git --version
   ```
3. **Clone the Repository:**
   ```powershell
   git clone https://github.com/navinprasanth-tech/-PredictX-AI.git
   cd -PredictX-AI
   ```
4. **Open in VS Code (Optional):**
   ```powershell
   code .
   ```
5. **Open PowerShell in Project Directory:** Ensure the prompt path ends with `-PredictX-AI` or `PredictX_AI`.
6. **Understand `.venv` and Create It:**  
   Why `.venv`? A virtual environment keeps PredictX AI's pinned packages (`scikit-learn==1.8.0`, `streamlit==1.68.0`, `fastapi==0.165.2`) isolated so other Python projects or system Python versions never cause version conflicts.
   ```powershell
   py -3.12 -m venv .venv
   ```
7. **Install Project Dependencies:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
   *(Running via `.\.venv\Scripts\python.exe -m ...` works reliably even when Windows PowerShell script-execution policies block `Activate.ps1`.)*
8. **Verify Installation:**
   ```powershell
   .\.venv\Scripts\python.exe -c "import fastapi, streamlit, sklearn, plotly, httpx; print('OK:', sklearn.__version__, streamlit.__version__)"
   ```
9. **Run Tests (Optional Verification):**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```
10. **Common Installation Errors:**
    - *`py -3.12` not found:* Ensure Python 3.12 (not only 3.13/3.15) is installed so `scikit-learn==1.8.0` matches cleanly.
    - *`Activate.ps1 cannot be loaded because running scripts is disabled`:* Skip activation and run commands directly with `.\.venv\Scripts\python.exe -m ...` as shown above.

---

## 6. Starting the Application

You need **two open PowerShell terminals** because the backend API server and the frontend web UI run as separate processes:
- **Uvicorn** runs the **FastAPI** backend web server (`http://127.0.0.1:8000`) in Terminal 1.
- **Streamlit** runs the web dashboard UI (`http://localhost:8501`) in Terminal 2 and fetches everything over HTTP from Terminal 1.

1. **Terminal 1 — Start FastAPI Backend:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
   Expected terminal output includes: `Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)`.
2. **Verify Backend Health (Optional):** Open `http://127.0.0.1:8000/api/v1/health` or Swagger UI at `http://127.0.0.1:8000/docs`. `"status": "READY"` and `"model_ready": true` confirm SQLite and the Random Forest model loaded properly.
3. **Terminal 2 — Start Streamlit Frontend:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
   ```
   Expected terminal output displays `Local URL: http://localhost:8501` (or `http://127.0.0.1:8501`).
4. **Optional Batch Simulation (Terminal 3):**
   ```powershell
   .\.venv\Scripts\python.exe scripts/run_simulation.py
   ```
   Generates synthetic multi-motor telemetry and sends it through the backend without resetting any existing baselines.
5. **Stopping Safely:** Press **`Ctrl + C`** in Terminal 2 (Streamlit) and Terminal 1 (Uvicorn). Wait for prompts to return so SQLite commits cleanly.

### Startup Checklist
- [ ] Terminal 1 shows Uvicorn running on `127.0.0.1:8000`.
- [ ] Terminal 2 shows Streamlit running on `localhost:8501` (`127.0.0.1:8501`).
- [ ] Left sidebar inside the dashboard shows `Backend Status: READY` and `Model: READY`.

---

## 7. Complete Frontend Navigation Guide

The persistent left sidebar (`render_sidebar()`) controls **Operator Perspective** (`Engineer View` default vs `Technical View`), **FastAPI Base URL**, **Timeout**, **Refresh Now**, and **Auto-Refresh Cadence** (`Manual only` or `5s`–`60s`), plus live `/health` status.

1. **Operations Overview (`1_Operations_Overview.py`):**
   - *Purpose:* Fleet command center showing overall health across every motor.
   - *What Users See:* 8 separated KPI cards (Registered Motors, Healthy Motors, Low-Risk Motors, Needing Attention, Verified Baselines, Undergoing Calibration, Stale Readings, Active Alerts), Active/Risk filter controls, 3-column Fleet Monitoring Cards, Fleet Risk/Condition charts, Fleet Health Trend chart, Recent Alerts table, and Technical Fleet Summary table (`Technical View`).
   - *Key Buttons:* **View Motor** on any card jumps directly to **Motor Explorer** for that motor.
   - *Example:* Checking which of 4 fleet motors needs attention right after startup.
2. **Motor Explorer (`2_Motor_Explorer.py`):**
   - *Purpose:* Detailed diagnostic inspector for one motor.
   - *What Users See:* Motor selector, identity/passport summary, 4 live sensor cards (`vib_rms`, `current_rms`, `temp_C`, `rpm`), 7 separated diagnostic cards (RF Prediction + `predict_proba()` confidence, Isolation Forest Anomaly, Safety Override, Final Runtime Status, Health Index, Maintenance Score, Risk Score), Maintenance Recommendation banner, plain-English evidence list, RF class probability chart (`Technical View`), and 6 time-filtered (`All`, `1h`, `24h`, `7d`) Plotly trend charts.
   - *Example:* Explaining why a pump flagged `HIGH RISK` and seeing exact timestamp when current exceeded `0.25 A`.
3. **Health & Baseline (`3_Health_and_Baseline.py`):**
   - *Purpose:* View each motor's normal reference envelope and perform engineer baseline verification.
   - *What Users See:* Motor selector, `CalibrationProgress` bar, 4 calibration/verification KPIs, Median/MAD explainer, Technical Reference Table, 4 healthy reference band charts (`median ± 2×scale`), and the **Baseline Approval & Review Workflow** form (`APPROVE`, `REVIEW_REQUIRED`, `REJECT`).
   - *Example:* Inspecting a used pump's `20/20` calibration stats before signing `APPROVE`.
4. **Alerts & Maintenance (`4_Alerts_and_Maintenance.py`):**
   - *Purpose:* Triage high/medium/anomaly alerts and store engineer maintenance actions.
   - *What Users See:* Severity KPIs (`High`, `Medium`, `Open Workflow Items`), filters by Motor/Severity/Workflow Status, prioritized Alert Cards with supporting evidence and workflow form (`Save Action State`), and persisted Maintenance Audit History.
   - *Example:* Assigning an overcurrent alert to `Engineer: Alice` as `UNDER_INSPECTION`.
5. **Simulation Lab (`5_Simulation_Lab.py`):**
   - *Purpose:* Interactive synthetic sandbox (`source=SIMULATED`).
   - *What Users See:* Motor selector (`+ Enter custom Motor ID`), preset dropdown, Tab 1 (**Single-Window Manual Simulation** with 8 numeric inputs, **Run AI Prediction**, separated 7-card outputs, domain guide expander, gauges, comparison/probability charts), Tab 2 (**Fault Scenario Replay** with scenario, UTC/Historical mode, seed, **Run Fault Scenario Replay**, trend chart), and Simulation History table.
   - *Example:* Testing how `temp_C = 62.5` triggers `OVERHEAT` Safety Override.
6. **Model Benchmark Lab (`6_Model_Benchmark_Lab.py`):**
   - *Purpose:* Compare isolated public dataset benchmarks against the deployed production classifier.
   - *What Users See:* Disclosure warning banner plus 3 tabs: **Tab A · CWRU Dataset** (23 features), **Tab B · Paderborn Dataset** (77 features), **Tab C · Main PredictX AI Model** (live `/health`, 8 features, `model_manifest.json` provenance).
   - *Example:* Answering technical reviewers about CWRU/Paderborn metrics vs deployed model scope.
7. **Motor Management & Passport (`7_Motor_Management_Passport.py`):**
   - *Purpose:* Register motors (`Smart Motor Onboarding`), view asset passports, toggle active state, and start/reset calibration.
   - *What Users See:* **Motor Passport & Lifecycle** tab (Directory DataFrame, 3-column `MotorPassportCard`, Calibration progress, **Deactivate/Activate Motor**, **Start / Update Calibration** form with explicit reset checkbox, audit events) and **Smart Motor Onboarding** tab.
   - *Example:* Onboarding a legacy pump under Mode 2 (`EXISTING_USED_MOTOR`).
8. **System & Sensor Monitoring (`8_System_and_Sensor_Monitoring.py`):**
   - *Purpose:* Audit backend/ML readiness, data source (`SIMULATED` vs `HARDWARE`), freshness/stale age, and planned hardware interface.
   - *What Users See:* Hardware disclaimer banner, configurable stale threshold (`10..86400s`), 4 System KPI cards, Fleet Sensor Connectivity & Freshness table, `PLANNED_ESP32_SENSOR_STACK` table, and Hardware HTTP Payload Contract expanders.
   - *Example:* Checking why old simulation runs appear `Stale` vs `Historical replay` and confirming `Hardware Sources = 0`.

---

## 8. First-Time Motor Registration

1. Open **Motor Management & Passport** from the sidebar and select the **Smart Motor Onboarding** tab.
2. Select one of the three **Onboarding Modes**:
   - **Mode 1 · `NEW_MOTOR`:** Newly installed/commissioned motor; allows checking commissioning inspection passed. Completing 20 calibration samples enters `CALIBRATION_READY` (still requires final verification in Page 3 to become `VERIFIED_HEALTHY_BASELINE`).
   - **Mode 2 · `EXISTING_USED_MOTOR`:** Existing equipment entering service with prior runtime/wear; enforces `PENDING_HEALTH_VERIFICATION` until physical engineer inspection passes.
   - **Mode 3 · `UNKNOWN_CONDITION`:** History and physical state are unknown; enforces `initial_condition = "UNKNOWN"`, `inspection_approved = False`, and `PENDING_HEALTH_VERIFICATION` until inspected.
3. Fill required **Motor ID** (unique string without `/`, `\`, or whitespace edges, e.g., `demo_pump_01`), optional Name, Motor Type, Manufacturer, Power Rating (kW), Plant Location, Installation Date, Age/Operating Hours, Maintenance/Bearing History, and optional Thresholds.
4. Click **Register Motor** (`POST /api/v1/motors`).
5. Switch to **Motor Passport & Lifecycle** tab and verify `demo_pump_01` appears in the Registered Motors directory with status `NOT_CALIBRATED`.

---

## 9. Baseline Calibration and Verification

### What a Baseline Is & Why Each Motor Has Its Own
A baseline is each motor's personal healthy operating signature across all 8 features. Because a small `1150 RPM` pump vibrates and warms differently from a `1480 RPM` blower, baselines are **strictly isolated per `motor_id`** (`ml/baseline.py`).

### Calibration Math (`Median`, `MAD`, `Robust Scale`)
- By default, **`20` confirmed healthy calibration windows** (`baseline_min_samples = 20`, configurable `3..500`) are collected before baseline statistics activate (`calibration_status = "READY"`).
- **Median:** Middle healthy value per feature (ignores occasional calibration glitches).
- **MAD (`Median Absolute Deviation`):** `median(|x - median|)` measuring normal healthy fluctuation.
- **Robust Scale:** `scale = max(1.4826 * MAD, floor)` (using IQR/std/minimum floor fallback so nearly constant sensors never cause division-by-zero errors).

### Lifecycle States (Why 20 Samples Alone Do Not Prove Physical Health!)
Completing 20 samples only proves statistical sample count—it **never** proves the physical motor wasn't already worn or damaged during those 20 windows. Therefore:

```mermaid
stateDiagram-v2
    [*] --> NOT_CALIBRATED: Registered (0 samples)
    NOT_CALIBRATED --> COLLECTING_SAMPLES: Samples added (< min_samples)
    COLLECTING_SAMPLES --> CALIBRATION_READY: min_samples reached (Mode 1 inspected)
    COLLECTING_SAMPLES --> PENDING_HEALTH_VERIFICATION: min_samples reached (Used / Unknown / Legacy)
    CALIBRATION_READY --> VERIFIED_HEALTHY_BASELINE: Engineer APPROVE + confirmed
    PENDING_HEALTH_VERIFICATION --> VERIFIED_HEALTHY_BASELINE: Engineer APPROVE + confirmed
    CALIBRATION_READY --> BASELINE_NEEDS_REVIEW: Engineer REJECT or REVIEW_REQUIRED
    PENDING_HEALTH_VERIFICATION --> BASELINE_NEEDS_REVIEW: Engineer REJECT or REVIEW_REQUIRED
```

1. Open **Health & Baseline** -> select the motor.
2. Review **Calibration Progress** (`CALIBRATION_READY` or `PENDING_HEALTH_VERIFICATION`) and the 4 baseline comparison charts (`median ± 2×scale`).
3. Under **Baseline Approval & Review Workflow**:
   - Choose **`APPROVE`** after physical inspection passes, check **"I confirm physical inspection verifies this motor's baseline represents healthy operation"**, enter Reviewer & Notes, and submit (`POST /baseline/verify`) -> becomes **`VERIFIED_HEALTHY_BASELINE`**.
   - Choose **`REVIEW_REQUIRED`** or **`REJECT`** if measurements look suspicious -> moves to **`BASELINE_NEEDS_REVIEW`**.
4. **Reset Protection:** Ordinary simulation runs and default API requests (`reset_existing=False`) preserve existing calibrated/verified baselines. Resetting requires explicitly checking the reset confirmation checkbox in Page 7 or passing `--reset-baselines` to the CLI.

---

## 10. Running a Manual Simulation

> [!WARNING]
> Simulation Lab sends **synthetic** readings (`source="SIMULATED"`) through the real backend and **appends rows to SQLite**, updating that motor's live Health EMA and history. Use a **dedicated simulation ID** (such as `sim_lab_motor_1`) for practice demos instead of polluting an important fleet motor.

1. Open **Simulation Lab** in the sidebar.
2. In **Target Motor ID**, select `+ Enter custom Motor ID` (or pick a dedicated sandbox motor) and set Name.
3. Choose an **Operating Scenario Preset** (`Normal operation`, `Overcurrent`, `Overheating`, `Stopped motor`, `Unbalance`, or `Custom input`).
4. Review the **8 input fields**:
   - `vib_rms`, `vib_mean` (`m/s²` — bench training expects `~9.0–9.4 m/s²` gravity-retained magnitude)
   - `vib_std` (`m/s²` — dynamic vibration spread; default health limit `0.35 m/s²`)
   - `current_rms`, `current_mean`, `current_std` (`A` — bench ACS37800 domain `~0.21–0.23 A` normal; Safety Override `>= 0.25 A`)
   - `rpm` (`0..3000 RPM`; `< 100 RPM` classifies as `STOPPED`)
   - `temp_C` (`-55..125 °C`; `-127.0` rejected as DS18B20-style disconnect sentinel; Safety Override `>= 60.0 °C`)
5. Edit any fields if testing manual edge values. Whenever edited values differ from the chosen preset, the frontend automatically tags metadata as **`CUSTOM_MANUAL`**.
6. Click **Run AI Prediction** (`POST /api/v1/motors/{id}/readings/features`).
7. Read the separated cards: **Random Forest Prediction** (`max(predict_proba)`), **Anomaly Detection**, **Safety Override**, **Final Runtime Status**, **Health Index**, **Maintenance Score**, **Risk Score**, and **Maintenance Recommendation**.
8. Scroll to **Section 4 · Recent Simulation History** to verify the saved SQLite record (`Origin: SIMULATION_LAB` and scenario label).

---

## 11. Running Fault Scenario Replay

1. On **Simulation Lab**, click the **Fault Scenario Replay** tab.
2. Select **Replay Progression Scenario**:
   - `Normal -> Gradual Unbalance -> Overcurrent (9 windows)`
   - `Normal -> Thermal Overheat Ramp (8 windows)`
   - `Normal -> Unknown Compound Anomaly (8 windows)`
3. Choose **Replay Timestamp Mode**:
   - **Current UTC (Live Simulation):** Stamps the synthetic sequence ending at current UTC time (`historical_replay=False`, appears `FRESH` in monitoring tables — still **synthetic** data, never live physical sensors!).
   - **Historical Replay (Fixed Epoch):** Stamps windows at `2026-01-01` (`historical_replay=True`, `origin="HISTORICAL_REPLAY"`), clearly badged `HISTORICAL REPLAY` so it is never confused with stale live equipment or newer readings.
4. Choose a **Replay Seed** (e.g., `42`) and click **Run Fault Scenario Replay**.
5. The frontend synthesizes realistic 150-sample vibration + 500-sample current windows and submits each step chronologically to `POST /api/v1/motors/{id}/readings`.
6. Observe how `confirmation` climbs `1/3 -> 2/3 -> 3/3` before confirming a non-override RF fault like `UNBALANCE`, while threshold breaches (`OVERHEAT` / `OVERCURRENT`) trigger `safety_override=True` immediately in the step table and Plotly trend chart.

---

## 12. Understanding AI Predictions

Every submitted window runs through independent modules:

- **1. Random Forest (`ml/inference.py`):** 100-tree `RandomForestClassifier` trained offline on `833` benchtop vectors (`5` classes: `NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`).
- **2. Ensemble Confidence (`max(predict_proba)`):** Maximum average class probability across the 100 trees from `RandomForestClassifier.predict_proba()`. It is **not** a literal discrete single-tree vote count and **not** a calibrated failure probability.
- **3. Isolation Forest (`ml/anomaly_detection.py`):** Uses `(x - median) / scale` normalized against *that motor's own baseline*. Scores `> 0.0` flag `ANOMALY`, catching unfamiliar behaviour outside the 5 RF classes.
- **4. Safety Override (`ml/health.py`):** Deterministic rules (`temp_C >= temperature_threshold_c` or `current_rms >= current_rms_threshold`) immediately override `final_status` to `OVERHEAT` / `OVERCURRENT` (`safety_override_triggered = True`).
- **5. Three-Window Confirmation & Final Runtime Status:** Non-override abnormal RF classes must repeat `3` consecutive windows (`confirmation_count == 3`) before setting `final_status`; `rpm < 100` sets `STOPPED`; `health_index < 30` triggers `LOW_HEALTH`.
- **6. Health Index & EMA Recovery:** `health_index` (`0–100`) applies `0.3 * raw_health + 0.7 * previous_health`. Consecutive healthy windows gradually recover Health Index after a past fault rather than locking it at `0` permanently.
- **7. Maintenance Score (`0–100`):** `clamp(int(1.25 * (health_index - 20)), 0, 100)`. Neither Health Index nor Maintenance Score is **Remaining Useful Life (RUL)**.
- **8. Risk Score (`0–100`) & Recommendations (`ml/risk.py`):** Combines health deficit (`<=35`), confirmed fault/override (`35`) or unconfirmed RF candidate (`12–22`), IF anomaly (`15–30`), and sensor error (`50`) into `LOW` (`<30`), `MEDIUM` (`30–64.99`), or `HIGH` (`>=65`) plus fault-specific inspection guidance.

---

## 13. Managing Alerts and Maintenance

1. Open **Alerts & Maintenance** in the sidebar.
2. Alerts trigger whenever a reading has `risk_category in ("MEDIUM", "HIGH")`, `final_status not in (None, "NORMAL", "STOPPED")`, or `anomaly_status == "ANOMALY"`. Queue sorts `HIGH` -> `MEDIUM` -> `LOW`.
3. Filter by **Motor**, **Severity**, and **Workflow Status** (`NEW`, `ACKNOWLEDGED`, `UNDER_INSPECTION`, `RESOLVED`).
4. Review the alert's telemetry, RF/IF evidence, baseline deviation, and recommendation. Remember: an AI warning is **not** guaranteed proof of mechanical breakage until inspected physically.
5. On the right side of the card, update **Alert Status**, enter **Engineer** and **Inspection / Action Notes**, and click **Save Action State** (`PATCH /api/v1/alerts/{reading_id}`).
6. Verify the persistent **Persisted Maintenance & Inspection History** audit log at the bottom updates immediately and survives backend restarts in SQLite (`alert_workflows` and `maintenance_events`).

---

## 14. Model Benchmark Lab

1. Open **Model Benchmark Lab** to review public bearing experiments separately from production monitoring:
   - **Tab A · CWRU Dataset:** 16 MATLAB `.mat` recordings (`12 kHz` faults + anti-aliased `48 kHz -> 12 kHz` normal), `450` windows, `23` features (`12` time-domain + `11` Welch PSD), `4` classes (`NORMAL`, `INNER_RACE`, `BALL`, `OUTER_RACE`), 4-fold recording-grouped CV (`Random Forest` vs `SVM RBF`; `XGBoost` skipped).
   - **Tab B · Paderborn Dataset:** `240` `.mat` recordings across **only 3 physical bearing specimens** (`K001`, `KA01` outer EDM, `KI01` inner EDM — 80 recordings each), `960` non-interpolated `1.0 s` multi-rate windows (`64 kHz` host, `4 kHz` mechanical, `1 Hz` temp), `77` features, `3` classes, 5-fold CV grouped by `recording_id`.
   - **Tab C · Main PredictX AI Model:** Shows live `/health` status, `833` distinct real vectors (from `919` raw upstream rows in `dataset.txt`, `synthetic_augmentation_used: False`), exact `8` input features, `5` classes, and `model_manifest.json` SHA-256.
2. **Important Interpretation:** Tabs A and B show historical static results reported in `docs/benchmark-reports/STEP4A_CWRU_REPORT.md` / `docs/benchmark-reports/STEP4C_REPORT.md`—not live UI training runs. Because Paderborn only includes 1 physical bearing per class (`K001`, `KA01`, `KI01`), the same physical bearing specimens appear across training and validation folds (`100%` CV accuracy does **not** prove generalization to unseen physical bearings, and neither dataset trained the deployed 8-feature Random Forest).

---

## 15. System & Sensor Monitoring

Open **System & Sensor Monitoring** to check operational trustworthiness:
- **Backend & ML API KPI:** Verifies API reachability, SQLite connectivity, and RF model SHA-256 readiness (`READY` vs `503 NOT_READY`).
- **Source Provenance (`SIMULATED` vs `HARDWARE`):** Tracks how many motors last reported `HARDWARE` vs `SIMULATED` and enforces strict source transparency.
- **Stale Threshold (`10..86400s`, default `120s`):** Adjusts what counts as **Stale** across Pages 1, 2, and 8.
- **Freshness Classification Table:** Separates `Fresh`, `Stale (<age>)`, `Historical replay (<age> ago)`, `Future timestamp` (clock skew), `No readings received` (`MISSING`), and `Invalid sensor values` (`SENSOR_ERROR`) cleanly from physical motor faults.

---

## 16. Physical Hardware Architecture (Planned Integration)

```text
Planned Sensors (MPU6050, MLX90614, ACS37800, Hall RPM)
   -> ESP32-S3 Microcontroller (Buffered Windows, Wi-Fi)
      -> HTTP POST (/api/v1/motors/{id}/readings or /readings/features, source="HARDWARE")
         -> FastAPI + AI Engine -> SQLite -> Streamlit Dashboard
```

### Clear Division of Status
- **Implemented in Software:** FastAPI ingestion schemas and routes (`POST /readings` for 150-vib + 500-current arrays; `POST /readings/features` for edge 8-feature vectors), SQLite persistence, `HARDWARE` vs `SIMULATED` badges, DS18B20-style `-127.0 °C` disconnect check (`validate_temperature()`), freshness monitoring, and API specs (`docs/hardware/HARDWARE_INTEGRATION_GUIDE.md`).
- **Planned / Requires Physical Work & Testing:** Writing and flashing ESP32-S3 firmware, physical wiring (`MPU6050`, `MLX90614`, `ACS37800`, Hall RPM), mapping **MLX90614** IR I²C disconnect/error codes (not yet implemented in Python), device authentication (currently `source="HARDWARE"` is accepted as a client-declared label without cryptographic authentication), and real-motor threshold calibration.

---

## 17. Troubleshooting Guide

| Issue | Safe Diagnosis & Fix |
| :--- | :--- |
| **`python` / `py -3.12` not recognized** | Reinstall Python 3.12 with "Add to PATH" or use full path `C:\Program Files\Python312\python.exe`. |
| **Virtual environment missing** | Run `py -3.12 -m venv .venv` in project root, then install `requirements.txt`. |
| **PowerShell script policy error on `Activate.ps1`** | Do not bypass policies unnecessarily; invoke `.\.venv\Scripts\python.exe -m ...` directly without activating. |
| **Packages / `uvicorn` / `streamlit` missing** | Run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`. |
| **Port `8000` or `8501` already in use** | Check running process with `Get-NetTCPConnection -LocalPort 8000` (or `8501`) or start on another port (updating sidebar FastAPI URL if backend port changes). |
| **`Backend Status: OFFLINE` in UI** | Start Terminal 1 FastAPI server (`uvicorn backend.main:app --host 127.0.0.1 --port 8000`), verify Sidebar **FastAPI Base URL** matches, click **Refresh Now**. |
| **`HTTP 503 MODEL_NOT_READY`** | Ensure `model_manifest.json` and `models/pretrained/motor_fault_model.pkl` are intact and `scikit-learn==1.8.0` is installed in `.venv`. |
| **Historical readings appear `Stale`** | Older non-replay timestamps (`2026-01-01`) accurately trigger `STALE` alerts after `stale_threshold_s`. Run new current-UTC simulations via Simulation Lab (`Current UTC` mode) or `scripts/run_simulation.py`, or increase the threshold in Page 8. |
| **Simulation results not visible** | Verify `target_motor_id` selected in Motor Explorer matches the ID submitted in Simulation Lab, then click **Refresh Now**. |
| **Database issues** | **Never delete `data/predictx.db` first.** Close running servers cleanly with `Ctrl+C` so WAL files flush, then inspect connectivity via `GET /api/v1/health`. |

---

## 18. Git and GitHub Workflow

1. Check branch and working changes:
   ```powershell
   git branch --show-current
   git status
   ```
   *(Current development branch: `feature/predictx-ai-professional-dashboard`.)*
2. Pull latest upstream changes cleanly before branching/editing:
   ```powershell
   git fetch origin
   ```
3. Create a feature branch when starting new work:
   ```powershell
   git checkout -b feature/your-task-name
   ```
4. Verify no runtime SQLite DB (`data/predictx.db`) or raw datasets (`data/raw/`, `references/`) are staged accidentally (`git rm --cached data/predictx.db` untracks the runtime DB without deleting your local file).
5. Run all tests (`.\.venv\Scripts\python.exe -m pytest -v`) -> `git add <files>` -> `git commit -m "Clear message"` -> `git push -u origin <branch>` -> Open a Pull Request on GitHub and merge only after team review.

---

## 19. Demonstration Procedure (5–10 Minutes)

1. Launch Backend (Terminal 1) and Frontend (Terminal 2); open `http://localhost:8501`.
2. Show **Operations Overview**: confirm green `Backend Status: READY` in sidebar and explain all 8 separated KPI cards.
3. Open **Motor Management & Passport** -> *Smart Motor Onboarding* -> register `demo_motor_01` under `Mode 2 · Existing / Used Motor`.
4. Explain baseline safety (`NOT_CALIBRATED -> COLLECTING_SAMPLES -> PENDING_HEALTH_VERIFICATION -> VERIFIED_HEALTHY_BASELINE`) on **Health & Baseline**.
5. Open **Simulation Lab** -> pick `demo_motor_01` -> run a `Normal operation` prediction, then switch to **Fault Scenario Replay** (`Normal -> Thermal Overheat Ramp`, `Current UTC`) and run it.
6. Open **Motor Explorer** -> select `demo_motor_01` -> highlight the separated 7 AI outputs (`Random Forest Prediction` vs `Safety Override` vs `Anomaly Detection` vs `Final Runtime Status`), plain-English explanation, and Plotly trend charts.
7. Open **Alerts & Maintenance** -> update `demo_motor_01`'s alert to `UNDER_INSPECTION` with notes and click **Save Action State** -> refresh to show SQLite persistence.
8. Open **Model Benchmark Lab** (`Tab A`, `Tab B`, `Tab C`) -> explain dataset separation cleanly.
9. Open **System & Sensor Monitoring** -> show `SIMULATED` provenance, freshness tracking, and planned ESP32-S3 architecture honestly.

---

## 20. FAQ and Glossary

### Quick Beginner FAQ
- **Does `predictx.db` get wiped when I restart the backend?** No. FastAPI restores motor baselines, health histories, and recent states from SQLite on startup.
- **Why did entering `current_rms = 2.5 A` immediately trigger `OVERCURRENT`?** Because the pretrained bench model uses ACS37800 bench currents (`~0.22 A` normal, `>= 0.25 A` Safety Override).
- **Can I view raw JSON API endpoints directly?** Yes—visit `http://127.0.0.1:8000/docs` while FastAPI is running.

### Glossary
- **Predictive Maintenance:** Tracking real equipment condition to plan maintenance before breakdown.
- **Telemetry:** Time-stamped sensor measurements transmitted from machines or simulators.
- **API & HTTP (`GET`, `POST`, `PATCH`):** Web interface contracts (`GET` reads data, `POST` creates/runs computations, `PATCH` updates partial state like active status or alert triage).
- **JSON:** Structured text format (`{"key": value}`) exchanged between Streamlit and FastAPI.
- **Random Forest:** Supervised ensemble of 100 decision trees (`motor_fault_model.pkl`) predicting 5 motor classes.
- **Isolation Forest:** Unsupervised model flagging out-of-distribution deviations (`ANOMALY`) relative to a motor's healthy baseline.
- **Anomaly vs. Fault:** An `ANOMALY` means measurements look unusual compared to baseline—it does not guarantee physical breakage.
- **Baseline:** A motor's own healthy statistical profile computed from `>= 20` confirmed healthy calibration windows.
- **Median & MAD:** Median center and Median Absolute Deviation (`scale = 1.4826 × MAD`), chosen because single outlier spikes do not distort them easily.
- **Threshold & Safety Override:** Hard physical safety limits (`0.25 A`, `60.0 °C`) that force immediate warning states regardless of ML predictions.
- **Calibration vs. Verification:** Calibration computes statistics (`20` samples); verification is human engineer sign-off (`VERIFIED_HEALTHY_BASELINE`) confirming the physical machine is healthy.
- **EMA (Exponential Moving Average):** Weighted smoothing (`0.3 * current + 0.7 * previous`) used on RPM and Health Index (`0–100`).
- **Health Index & Risk Score:** Condition and operational priority indicators (`0–100`)—strictly **not** failure probability and **not** Remaining Useful Life (**RUL**).
- **RUL (Remaining Useful Life):** Estimated remaining operating time until failure; **not** computed in PredictX AI.
