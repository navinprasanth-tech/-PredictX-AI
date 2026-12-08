# PredictX AI – Complete Frontend Documentation

**Platform:** PredictX AI – Intelligent Motor Health Monitoring and Predictive Maintenance  
**Frontend Entrypoint:** `dashboard/app.py` (`streamlit run dashboard/app.py`)  
**Backend API Base:** `http://127.0.0.1:8000/api/v1` (configurable in sidebar or via `PREDICTX_BACKEND_URL`)  
**UI Architecture Rule:** Strict separation of concerns — Streamlit handles presentation, user input, and visualization exclusively over HTTP; FastAPI (`backend/`) owns all validation, ML inference, anomaly scoring, baseline math, safety rules, risk triage, and SQLite persistence (`data/predictx.db`).

---

## 1. Project Frontend Introduction

### What PredictX AI Is
PredictX AI is a multi-motor predictive maintenance software platform that combines:
- A pretrained 8-feature **Random Forest** classifier (`models/pretrained/motor_fault_model.pkl`) predicting 5 operating classes (`NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`).
- Independent per-motor **healthy baseline statistical models** (`median`, `MAD`, floored scale).
- A single shared **Isolation Forest** anomaly detector operating on per-motor baseline-normalized deviations.
- A firmware-ported deterministic **Health & Safety Engine** (hard threshold overrides, 3-window fault confirmation, EMA Health Index, Maintenance Score).
- A rule-based **Risk Assessment Engine** (0–100 triage index and actionable maintenance recommendations).
- Offline bearing benchmark reports (**CWRU** and **Paderborn**) isolated from the live production model.

### What the Frontend Does & Why Streamlit Is Used
The Streamlit frontend (`dashboard/`) provides an eight-page industrial monitoring console tailored for both maintenance engineers (**Engineer View**) and data/ML specialists (**Technical View**). Streamlit was chosen because it enables rapid, pure-Python interactive industrial dashboards, native integration with Plotly dark-mode charts and Pandas DataFrames, session-state persistence across pages, controlled fragment auto-refresh (`@st.fragment(run_every=...)`), and fast prototyping without maintaining a separate JavaScript build toolchain.

### Frontend vs Backend Responsibilities
| Layer | Responsibilities | Explicit Boundaries |
| :--- | :--- | :--- |
| **Streamlit Frontend (`dashboard/`)** | Multi-page industrial SCADA UI, Operator View switching, HTTP polling via `PredictXAPIClient`, input form capture, Plotly visualization, badge rendering, plain-English abnormality explanations | **Never** connects directly to SQLite; **never** executes ML inference (`RandomForestClassifier` / `IsolationForest`); **never** invents fallback predictions when backend is offline or readings are missing |
| **FastAPI Backend (`backend/`)** | Request schema validation (`Pydantic`), 8-feature extraction & domain checks, pretrained RF inference, Isolation Forest anomaly scoring, baseline calibration & verification workflows, safety overrides, health EMA, risk scoring, atomic SQLite persistence | Single source of truth for all health, baseline, alert, and motor registry state |

### How Users Interact & Overall Frontend Architecture
Users open `dashboard/app.py`, configure backend connectivity, view mode (`Engineer View` vs `Technical View`), and controlled auto-refresh cadence in the persistent left sidebar (`render_sidebar()`), then switch between 8 specialized workflow pages registered via `st.navigation()`.

```mermaid
flowchart LR
    U["Operator / Engineer"] --> ST["Streamlit Multipage App (dashboard/app.py)"]
    ST --> SB["Global Sidebar (render_sidebar)"]
    SB -->|"HTTP JSON (httpx)"| AC["PredictXAPIClient (dashboard/api_client.py)"]
    AC -->|"GET / POST / PATCH /api/v1/*"| FA["FastAPI Backend (backend/main.py)"]
    FA --> SVC["PredictXBackendService (backend/services.py)"]
    SVC --> ML["ML & Safety Engine (ml/*)"]
    SVC --> REPO["Repositories (backend/repositories.py)"]
    REPO --> DB["SQLite Database (data/predictx.db)"]
```

---

## 2. Technology Stack

Pinned versions verified from `requirements.txt` and `dashboard/`:

| Technology | Version | What It Is & Why It Is Used | Where Used |
| :--- | :--- | :--- | :--- |
| **Python** | `3.12` | Core runtime sharing types and contracts across UI, simulator, backend, and ML | Entire repository |
| **Streamlit** | `1.68.0` | Python web app framework providing multipage routing (`st.navigation`, `st.Page`), layout columns/tabs/forms, controlled fragment polling (`st.fragment`), and session state | `dashboard/app.py`, `dashboard/pages/*.py`, `dashboard/components/*.py` |
| **httpx** | `0.29.0` | Synchronous HTTP client with strict timeouts, custom transport injection for tests, and explicit connection vs HTTP error separation | `dashboard/api_client.py` (`PredictXAPIClient`) |
| **Plotly** | `7.2.0` | Interactive dark-themed charting library (`plotly.graph_objects`, `plotly.express`, `make_subplots`) for gauges, trend lines, heatmaps, and threshold bands | `dashboard/components/charts.py` |
| **Pandas** | `3.1.2` | Tabular structuring, UTC ISO-8601 timestamp parsing (`pd.to_datetime(..., format="ISO8601", utc=True)`), sorting, and `st.dataframe` rendering | `dashboard/components/charts.py`, `dashboard/pages/*.py` |
| **Simulator Module (`simulator/`)** | Local module | Synthesizes multi-window tri-axial 150-sample vibration + 500-sample current sequences when running Fault Scenario Replay | Imported only in `dashboard/pages/5_Simulation_Lab.py` (`generate_motor_series`, `HISTORICAL_REPLAY_EPOCH`, `WINDOW_STEP_SECONDS`) |
| **Custom SCADA CSS** | Inline CSS in Python | Dark navy/charcoal industrial design system (`THEME_COLORS`) styling metric KPI cards, motor cards, header banners, and pill badges | `dashboard/config.py`, `dashboard/components/status_indicators.py` (`apply_industrial_theme`) |

---

## 3. Frontend Navigation and Page Structure

Navigation is defined cleanly in `dashboard/app.py` (`main()`) using `st.navigation(pages, position="sidebar")`:

| Order | Sidebar Title | Script Path | Primary Purpose |
| :---: | :--- | :--- | :--- |
| 1 | **Operations Overview** *(default)* | `pages/1_Operations_Overview.py` | Fleet-wide command center: 8 KPI cards, active motor monitoring cards, risk/status filters, multi-motor health trends, and recent alerts |
| 2 | **Motor Explorer** | `pages/2_Motor_Explorer.py` | Deep-dive single-motor inspector: latest metrics, 7 separated diagnostic outputs, plain-English evidence, time-windowed historical telemetry charts, and maintenance events |
| 3 | **Health & Baseline** | `pages/3_Health_and_Baseline.py` | Baseline calibration & healthy verification center: sample collection progress, Median/MAD reference bands, deviation comparisons, and engineer approval/rejection workflow |
| 4 | **Alerts & Maintenance** | `pages/4_Alerts_and_Maintenance.py` | Prioritized (`HIGH` -> `MEDIUM` -> `LOW`) alert triage queue with persistent SQLite workflow transitions (`NEW` -> `ACKNOWLEDGED` -> `UNDER_INSPECTION` -> `RESOLVED`) and audit log |
| 5 | **Simulation Lab** | `pages/5_Simulation_Lab.py` | Safe synthetic sandbox supporting single-window 8-feature testing (with presets/overrides) and multi-window Fault Scenario Replay (`Current UTC` or `Historical Replay`) |
| 6 | **Model Benchmark Lab** | `pages/6_Model_Benchmark_Lab.py` | Read-only scientific comparison isolating offline CWRU (23 features) and Paderborn (77 features) benchmarks from the deployed 8-feature Random Forest model |
| 7 | **Motor Management & Passport** | `pages/7_Motor_Management_Passport.py` | Smart Motor Onboarding (Modes 1–3), Motor Passport metadata cards, activate/deactivate lifecycle controls, and explicit calibration start/reset controls |
| 8 | **System & Sensor Monitoring** | `pages/8_System_and_Sensor_Monitoring.py` | Infrastructure health, per-motor source transparency (`SIMULATED` vs `HARDWARE`), data freshness/stale/replay table, and planned ESP32-S3 payload contracts |

Users navigate via the persistent left sidebar or programmatically via contextual action buttons (such as clicking **View Motor** on a fleet card in Operations Overview, which stores `st.session_state["selected_motor_id"]` and calls `st.switch_page("pages/2_Motor_Explorer.py")`, or empty-state **Register Motor** buttons jumping to `pages/7_Motor_Management_Passport.py`).

---

## 4. Detailed Explanation of Every Page

---

### Page 1: Operations Overview (`dashboard/pages/1_Operations_Overview.py`)

#### A. Page Overview
- **What it is:** The default landing command dashboard showing fleet health, calibration readiness, telemetry freshness, and risk triage across all registered motors (`0..N`).
- **Why it was created:** To give plant operators an immediate at-a-glance status summary without clicking through individual motors.
- **Problem solved:** Eliminates blind spots across a dynamic fleet while preventing conflation between "low risk," "genuinely healthy," "statistically calibrated," and "verified healthy" baselines.
- **Target users:** Plant operators, reliability engineers, and demo reviewers.

#### B. Complete Feature Explanation
1. **Header Banner (`render_page_header`):** Displays page title, subtitle, and current view mode badge (`Engineer View` / `Technical View`).
2. **8 Summary KPI Cards (Two 4-Card Rows):**
   - Row 1: **Registered Motors**, **Healthy Motors**, **Low-Risk Motors**, **Needing Attention** (`HIGH` + `MEDIUM`).
   - Row 2: **Verified Baselines**, **Undergoing Calibration**, **Stale Readings**, **Active Alerts**.
   *(Exact calculations documented in Section 5.)*
3. **Empty Registry State (`render_empty_state`):** When zero motors exist in SQLite, renders a clean card guiding users to `Motor Management & Passport` via a **Register Motor** button instead of rendering fake sample motors.
4. **Fleet Filter Controls:**
   - Checkbox `Show inactive motors` (`key="ov_show_inactive"`): toggles visibility of deactivated motors while preserving history.
   - Multiselect `Filter by risk status` (`key="ov_risk_filter"`, options `["HIGH", "MEDIUM", "LOW", "NO_DATA"]`).
5. **Fleet Monitoring Cards Grid (`render_motor_cards`):** Responsive 3-column grid of per-motor cards showing Motor ID, Name, Risk badge, plain-English condition sentence, Active/Inactive badge, Verification badge, Source badge (`HARDWARE` / `SIMULATED`), Freshness/Replay badge, Health Index, Risk Score, Runtime Status, Statistical Calibration (`READY`/`CALIBRATING` + sample count), latest UTC timestamp, and a **View Motor** navigation button.
6. **Fleet Analytics Charts:**
   - **Fleet Risk Distribution (`build_fleet_risk_chart`):** Bar chart across `Low Risk`, `Medium Risk`, `High Risk`, and `No Readings`.
   - **Condition Distribution (`build_condition_distribution_chart`):** Bar chart grouped by `latest_final_status` (or `NO_DATA`).
7. **Fleet Health Trend & Recent Activity Panels:**
   - Multi-line Plotly trace (`Health Index (0–100)` over UTC time for up to 12 motors, with dashed warning `75` and critical `30` reference lines).
   - Recent alerts summary table (prioritizes readings matching `MEDIUM`/`HIGH` risk, abnormal status, or `ANOMALY`, capped at 8 rows).
8. **Technical Fleet Summary Table (`VIEW_MODE_TECHNICAL` only):** Expandable table revealing raw `Calibration`, `Verification`, `RF Class`, `Confidence`, `Anomaly`, `Health`, and `Risk Score` columns.
9. **Safety Boundary Notice (`render_ai_vs_confirmed_notice`):** Clarifies that Risk Score and Health Index are operational triage indicators, not failure probabilities or RUL.

#### C. Data Flow
- Auto-polls at `refresh_seconds` inside `@st.fragment(run_every=refresh_seconds)`.
- Calls `client.get_overview()` -> `GET /api/v1/overview` -> `PredictXBackendService.get_overview()` -> `ReadingPredictionRepository.get_fleet_overview_rows()` (SQLite `motors`, `motor_baselines`, `readings`, `predictions`).
- For up to 12 motors, calls `client.get_motor_history(mid, limit=20, offset=0)` -> `GET /api/v1/motors/{motor_id}/history` for trend charts and recent alerts.
- Stale counts are evaluated on the frontend from `latest_timestamp`, `latest_final_status`, `latest_is_historical_replay`, and `st.session_state["stale_threshold_s"]` via `evaluate_data_freshness()`.

#### D. UI Components
- `dashboard/components/sidebar.py`: `render_sidebar`
- `dashboard/components/status_indicators.py`: `apply_industrial_theme`, `render_page_header`, `render_metric_card`, `render_empty_state`, `evaluate_data_freshness`, `describe_motor_condition_plain_english`, `render_backend_error`, `render_ai_vs_confirmed_notice`
- `dashboard/components/motor_cards.py`: `render_motor_cards`
- `dashboard/components/charts.py`: `build_fleet_risk_chart`, `build_condition_distribution_chart`, `history_records_to_dataframe`

#### E. Practical Example
After running `scripts/run_simulation.py` for 4 motors, an engineer opens **Operations Overview**. Row 2 immediately shows `Verified Baselines: 0` with sublabel `Stats ready: 4 · Pending verification: 4`, alerting the engineer not to treat unapproved baselines as verified healthy yet, while Row 1 shows `motor_4` flagged `HIGH RISK` so the engineer clicks **View Motor** on `motor_4`'s card to investigate.

#### F. Unique Project Value
Explicitly separates statistical readiness from healthy-condition approval, separates low-risk anomaly watch motors from genuinely healthy motors, and flags stale/historical timestamps instead of silently displaying outdated simulation data as "live healthy."

#### G. Limitations
- Fleet health trend chart fetches recent history for at most the first 12 motors (`motors[:12]`) to prevent HTTP flooding on very large fleets.
- Recent alerts panel displays up to 8 rows across sampled recent windows; full triage lives in Page 4.

---

### Page 2: Motor Explorer (`dashboard/pages/2_Motor_Explorer.py`)

#### A. Page Overview
- **What it is:** Single-motor diagnostic workstation combining live telemetry, separated AI/safety outputs, plain-English abnormality explanations, time-filtered historical trends, and verification audit history.
- **Why it was created:** To explain *why* a motor was flagged without forcing operators to read raw JSON or guess whether a fault came from the ML classifier or a threshold rule.
- **Problem solved:** Prevents misinterpretation of Random Forest vote shares vs safety overrides vs anomaly scores.
- **Target users:** Maintenance engineers investigating an alert, commissioning engineers, and presenters demonstrating explainable AI.

#### B. Complete Feature Explanation
1. **Motor Selector (`explorer_motor_select`):** Synced bidirectionally with `st.session_state["selected_motor_id"]`.
2. **Motor Header Summary:** Shows ID, name, Active/Inactive badge, Verification badge, Source badge (`HARDWARE`/`SIMULATED`), Freshness/Replay badge (`sensor_reliability_badge_html`), plain-English condition summary, Motor Type, Installation Date, Age/Hours, and UTC Last Updated timestamp.
3. **Zero-Readings Guard:** If `has_readings` is `False`, renders an explicit warning (*"Values are not invented when telemetry is missing"*) and stops rendering sensor/ML cards.
4. **Live / Latest Sensor Metrics Row (4 Cards):** Vibration RMS (+ `vib_std`), Current RMS (+ `current_mean`), Surface Temperature (+ configured thermal threshold, highlighted red if exceeded), and Rotational Speed (RPM).
5. **7-Component AI Assessment & Safety Separation Grid:**
   - Row A: **Random Forest Prediction** (class + ensemble confidence computed via `max(predict_proba)` across 100 trees, rendered in the UI with sublabel `RF vote share: X% (Not failure prob.)`), **Isolation Forest Anomaly** (status + `IF Score`), **Safety Override** (`TRIGGERED (...)` vs `Not Triggered`), **Final Runtime Status** (`NORMAL` / fault / `STOPPED` / `LOW_HEALTH`, clarifying override vs `confirmation_count/3`).
   - Row B: **Health Index**, **Maintenance Score**, **Risk Score** (`LOW`/`MEDIUM`/`HIGH` triage).
6. **Recommended Action Banner (`st.error` / `st.warning` / `st.success`):** Color-coded by risk category.
7. **Plain-English Abnormality Explanation (`render_abnormality_explanation`):** Bullet list grounding threshold breaches, baseline deviations (`±N×scale`), RF ensemble class probability (`confidence`), Isolation Forest status, Safety Override decision, and Final Runtime Status.
8. **Technical View Extras (`VIEW_MODE_TECHNICAL`):** Interactive class probability bar chart (`build_class_probabilities_chart`), extracted 8-feature DataFrame row, and `reading_id`/`prediction_id`/baseline verification metadata.
9. **Time-Filtered Historical Trends:** Selectbox (`All available history`, `Last hour`, `Last 24 hours`, `Last 7 days`) feeding 6 Plotly charts: Vibration (`vib_rms` + `vib_std` vs threshold), Current RMS vs threshold, Temperature vs threshold, RPM, Health Index trend, and Risk Score trend.
10. **Maintenance & Verification Timeline Expander:** Chronological audit trail rendered with `render_maintenance_action_card()`.

#### C. Data Flow
- Motor list: `client.list_motors(limit=500)` -> `GET /api/v1/motors`.
- Selected motor details: `client.get_motor(id)` (`GET /api/v1/motors/{id}`), `client.get_baseline(id)` (`GET /api/v1/motors/{id}/baseline`), `client.get_latest_reading(id)` (`GET /api/v1/motors/{id}/latest`), `client.list_maintenance_events(id, limit=20)` (`GET /api/v1/motors/{id}/maintenance-events`).
- Time-filtered history: `client.fetch_history_records(id, page_size=200, max_records=600, start_time=start_iso)` -> paginated `GET /api/v1/motors/{id}/history`.

#### D. UI Components
- `render_sidebar`, `render_abnormality_explanation`, `render_maintenance_action_card`, `describe_motor_condition_plain_english`, `sensor_reliability_badge_html`, `verification_badge_html`, `source_badge_html`, `status_badge_html`, `render_metric_card`, `render_ai_vs_confirmed_notice`, `history_records_to_dataframe`, `build_class_probabilities_chart`, `build_vibration_chart`, `build_current_chart`, `build_temperature_chart`, `build_rpm_chart`, `build_health_trend_chart`, `build_risk_trend_chart`.

#### E. Practical Example
A motor triggers `OVERCURRENT` after an electrical load spike. Opening **Motor Explorer**, the engineer immediately sees that **Random Forest Prediction** was `OVERCURRENT` (`93.4%` maximum ensemble class probability), **Safety Override** was `TRIGGERED (OVERCURRENT)` because `0.272 A >= 0.250 A`, **Health Index** is `95.6/100` (early fault), and switches the time filter to `Last hour` to inspect when RMS current crossed the dashed `0.25 A` limit.

#### F. Unique Project Value
Clearly separates classifier votes, deterministic safety overrides, anomaly detection, and trend history in one cohesive diagnostic screen without hiding behind black-box labels.

#### G. Limitations
- Time-filtered chart pagination caps at `max_records=600` records to keep UI rendering responsive.
- Extended diagnostic FFT metrics stored in `diagnostic_features` are persisted in SQLite/API responses, while charts focus on the core 8 telemetry features and health/risk trajectories.

---

### Page 3: Health & Baseline (`dashboard/pages/3_Health_and_Baseline.py`)

#### A. Page Overview
- **What it is:** Baseline transparency, healthy-reference comparison, and engineer verification approval page.
- **Why it was created:** To make per-motor robust statistics (`median`, `MAD`, `scale`) inspectable and ensure calibration sample completion (`20/20`) stays strictly separate from healthy-condition verification.
- **Problem solved:** Prevents potentially unhealthy motors (e.g., used, unknown, or legacy motors) from being treated as verified healthy references merely because 20 data points were recorded.
- **Target users:** Reliability engineers, commissioning inspectors, and technical reviewers.

#### B. Complete Feature Explanation
1. **Motor Selector (`hb_motor_select`):** Synced with `st.session_state["selected_motor_id"]`.
2. **Calibration Progress Component (`render_calibration_progress`):** Progress bar (`collected / required`) plus 3-step breakdown (`Sample Count`, `Robust Median/MAD Calculated`, and `Healthy Verification` status) and last verification audit metadata (`verified_at`, `verified_by`, `inspection_notes`).
3. **4 KPI Cards:** `Verification State`, `Statistical Readiness` (`READY` / `CALIBRATING`), `Last Calibration Update` (UTC), and `Latest Anomaly Check`.
4. **Educational Expander (`How PredictX AI Calculates Motor-Specific Baselines`):** Explains healthy sample collection, Median center, MAD (`scale = 1.4826 × MAD`), `(x - median) / scale` normalization, and safety separation.
5. **Calibration Readiness Guard & Verification Banners:**
   - If `calibration_status != "READY"` or `stats` missing: blocks deviation charts with a warning.
   - Displays context warnings/info for `CALIBRATION_READY` (unverified), `PENDING_HEALTH_VERIFICATION` / `PROVISIONAL_BASELINE`, and error banner for `BASELINE_NEEDS_REVIEW`.
6. **Technical Reference Table (`VIEW_MODE_TECHNICAL`):** Shows `Feature`, `Baseline Median`, `MAD`, `Robust Scale`, `Latest Value`, and `Deviation (×Scale)` across `vib_rms`, `vib_std`, `current_rms`, `rpm`, and `temp_C`.
7. **4 Baseline Comparison Plotly Charts (`build_baseline_comparison_chart`):** Overlaid historical lines, healthy median line, `±2×scale` shaded band (`rgba(16,185,129,0.12)`), and plain-English deviation caption sentences (`_deviation_sentence`) for Vibration RMS, Current RMS, Surface Temperature, and RPM.
8. **Baseline Approval & Review Workflow Form (`baseline_verify_form_{selected_id}`):**
   - Decision selector (`APPROVE`, `REVIEW_REQUIRED`, `REJECT`).
   - Reviewer name input, Inspection Notes, mandatory confirmation checkbox (`healthy_condition_confirmed`), and submit button calling `POST /api/v1/motors/{id}/baseline/verify`.

#### C. Data Flow
- `client.list_motors()`, `client.get_baseline(selected_id)` (`GET /baseline`), `client.get_latest_reading(selected_id)`, `client.fetch_history_records(selected_id, page_size=150, max_records=300)`.
- Approval submission calls `client.verify_baseline(selected_id, payload)` -> `POST /api/v1/motors/{id}/baseline/verify` -> `PredictXBackendService.verify_baseline()` -> persists verification JSON in `motor_baselines` and writes an append-only audit entry to `maintenance_events`.

#### D. UI Components
- `render_calibration_progress` (`dashboard/components/passport.py`), `build_baseline_comparison_chart` and `history_records_to_dataframe` (`dashboard/components/charts.py`), `render_metric_card`, `render_sidebar`, `render_empty_state`.

#### E. Practical Example
A legacy or used pump has `calibration_status = READY` (`20/20` samples) and `verification_status = PENDING_HEALTH_VERIFICATION`. An engineer inspects the Baseline Reference Table, verifies vibration (`vib_rms = 9.02 m/s²`) and temperature (`38 °C`) during physical commissioning, checks the confirmation box, enters inspection notes, and submits `APPROVE` -> `VERIFIED_HEALTHY_BASELINE`.

#### F. Unique Project Value
Enforces human-in-the-loop engineering sign-off alongside transparent Median + `±2×MAD` visual reference bands instead of opaque black-box normality thresholds.

#### G. Limitations
- Does not support deleting or pruning individual noisy calibration samples mid-collection; recalibrating requires appending valid healthy windows or explicitly resetting calibration in Page 7.

---

### Page 4: Alerts & Maintenance (`dashboard/pages/4_Alerts_and_Maintenance.py`)

#### A. Page Overview
- **What it is:** Fleet alert triage center sorted highest-severity-first, paired with persistent maintenance action workflow controls and per-motor audit history.
- **Why it was created:** To give maintenance teams an actionable queue where alerts are triaged, assigned, tracked, and audited across backend restarts.
- **Problem solved:** Replaces ephemeral in-page warnings with persistent SQLite alert workflows (`alert_workflows` and `maintenance_events`).
- **Target users:** Reliability engineers, shift supervisors, and maintenance technicians.

#### B. Complete Feature Explanation
1. **Severity & Open Workflow KPI Cards (3 Cards):**
   - `High-Severity Alerts` (`risk_category == "HIGH"`).
   - `Medium-Severity Alerts` (`risk_category == "MEDIUM"`).
   - `Open Workflow Items` (flagged alerts whose `workflow_status != "RESOLVED"`).
2. **Filter Bar:** Filter by `Motor` (`ALL` or specific `motor_id`), `Severity` (`HIGH`, `MEDIUM`, `LOW`), and `Workflow Status` (`NEW`, `ACKNOWLEDGED`, `UNDER_INSPECTION`, `RESOLVED`).
3. **Prioritized Alert Cards (`render_alert_card`, up to 25 shown):**
   - Sorted by `(RISK_ORDER[risk_category], -risk_score, timestamp)`.
   - Displays plain-English cause summary, Risk/Status/Workflow/Source badges, UTC timestamp, numeric telemetry (`vib_rms`, `current_rms`, `temp_C`, `rpm`), RF class & vote %, Isolation Forest status/score, baseline deviation (`Vib/Curr/Temp ±Zσ` when `READY`), recommended inspection text, Technical View IDs (`reading_id`, `confirmation_count/3`, `safety_override_triggered`), and expandable `Supporting Evidence & Contributing Reasons`.
   - Embedded persistent workflow form (`Alert Status`, `Engineer`, `Inspection / Action Notes`, **Save Action State** button).
4. **Persisted Maintenance & Inspection History (`list_maintenance_events`):** Per-motor audit log displaying baseline calibrations, verifications, and alert workflow updates chronologically.

#### C. Data Flow
- Pulls `client.get_overview()`, then for each motor fetches `client.get_baseline(mid)` and `client.get_motor_history(mid, limit=40, offset=0)`, filtering readings matching `risk_category in ('MEDIUM', 'HIGH')` OR `final_status not in ('NORMAL', 'STOPPED', None)` OR `anomaly_status == 'ANOMALY'`.
- Saving workflow form sends `client.update_alert_workflow(reading_id, ...)` -> `PATCH /api/v1/alerts/{reading_id}` -> updates `alert_workflows` and appends an audit entry to `maintenance_events`.
- Audit section calls `client.list_maintenance_events(hist_motor, limit=30)` -> `GET /api/v1/motors/{id}/maintenance-events`.

#### D. UI Components
- `render_alert_card`, `render_maintenance_action_card` (`dashboard/components/alerts.py`), `render_metric_card`, `render_ai_vs_confirmed_notice`, `render_sidebar`.

#### E. Practical Example
A shift supervisor sees 2 `HIGH` alerts on `motor_4` (`UNBALANCE`), opens the alert card's supporting evidence, changes workflow status from `NEW` to `UNDER_INSPECTION`, enters `Engineer: Bob` and `Inspection Notes: Scheduling rotor balance check`, and clicks **Save Action State** — persisting the assignment in SQLite for the next shift.

#### F. Unique Project Value
Ties multi-signal AI evidence directly to persisted maintenance triage states and audit events rather than showing read-only warning banners.

#### G. Limitations
- Scans the latest `40` readings per motor (`limit=40`) and displays up to `25` filtered alert cards (`filtered[:25]`) to avoid slow queries across large histories.

---

### Page 5: Simulation Lab (`dashboard/pages/5_Simulation_Lab.py`)

#### A. Page Overview
- **What it is:** Controlled interactive simulation and fault-replay workbench generating synthetic telemetry (`source = "SIMULATED"`) and routing it through the live FastAPI ML/health/risk pipeline.
- **Why it was created:** To allow engineers and evaluators to test what-if feature vectors and multi-step fault progressions safely through the real backend without claiming fake hardware connectivity.
- **Problem solved:** Makes simulation testing interactive, transparent (`SIMULATED` source + origin tags), and cleanly separated from `HARDWARE` telemetry.
- **Target users:** QA engineers, students/presenters running demos, and ML/control engineers validating rules.

#### B. Complete Feature Explanation
1. **Synthetic Sandbox Disclosure Banner:** Explicitly labels all inputs and replays on the page as `source=SIMULATED` and notes that presets reflect Step 3 bench distributions.
2. **Motor & Preset Configuration Bar:**
   - Target `Motor ID` selector (existing registered motors or `+ Enter custom Motor ID` defaulting to `sim_lab_motor_1`, auto-registering new IDs on submit).
   - `Motor Name` (editable only for unregistered custom IDs).
   - `Operating Scenario Preset` (`Normal operation`, `Overcurrent`, `Overheating`, `Stopped motor`, `Unbalance`, `Custom input`) auto-filling the 8 input widgets via `_on_preset_change()`.
3. **Tab 1 — Single-Window Manual Simulation:**
   - 8 validated numeric inputs (`vib_rms`, `vib_mean`, `vib_std`, `rpm`, `current_rms`, `current_mean`, `current_std`, `temp_c`).
   - **Run AI Prediction** button validates `motor_id` and rejects `-127.0 °C` (the legacy DS18B20 disconnect sentinel used in `validate_temperature()`), auto-registers if new, detects preset edits (`CUSTOM_MANUAL` vs preset code), and submits to FastAPI.
   - Separated 7-output results display:
     - Row 1 (4 cards): **Random Forest Prediction** (class + `max(predict_proba)` confidence), **Anomaly Detection** (`NORMAL`/`ANOMALY`/`CALIBRATING` + score), **Safety Override** (`TRIGGERED (...)` vs `Not Triggered`), **Final Runtime Status**.
     - Row 2 (3 cards): **Health Index**, **Maintenance Score**, **Risk Score**.
   - **Maintenance Recommendation** banner, **Reference Sensor Domain & Units Guide** expander, Disagreement Warning notes (`_build_disagreement_notes`), `render_abnormality_explanation()`, 5-dial **Plotly Gauges** (`build_simulation_gauges_chart`), **Sensor Feature Comparison** bar chart vs Normal preset (`build_sensor_comparison_chart`), **RF Class Probabilities** chart (`build_class_probabilities_chart`), and Technical View feature DataFrame.
4. **Tab 2 — Fault Scenario Replay:**
   - `Replay Progression Scenario` selector (`Normal -> Gradual Unbalance -> Overcurrent (9 windows)`, `Normal -> Thermal Overheat Ramp (8 windows)`, `Normal -> Unknown Compound Anomaly (8 windows)`).
   - `Replay Timestamp Mode` (`Current UTC (Live Simulation)` ending at `now_utc`, vs `Historical Replay (Fixed Epoch)` anchored at `2026-01-01T00:00:00Z` with `historical_replay=True`).
   - `Replay Seed` input and **Run Fault Scenario Replay** button -> generates realistic 150-vib + 500-current waveform sequences (`generate_motor_series`) and submits every step chronologically to `POST /readings`.
   - Renders `build_fault_replay_trend_chart` (Risk Score & Health Index over step number) plus per-step DataFrame (`step`, `scenario_metadata`, `predicted_fault`, `final_status`, `anomaly_status`, `health_index`, `risk_score`, `risk_category`, `safety_override`, `confirmation`).
5. **Recent Simulation History Panel:** Queries `source="SIMULATED"` and `source="HARDWARE"` counts separately and displays the recent `SIMULATED` history table showing Timestamp, Origin (`SIMULATION_LAB`, `FAULT_REPLAY`, `HISTORICAL_REPLAY`, `BATCH_SIMULATOR`), Scenario Metadata, Source, RF Condition, Confirmed Status, Anomaly, Health, and Risk.

#### C. Data Flow
- Single-window manual submission: `client.submit_feature_reading(motor_id, ...)` -> `POST /api/v1/motors/{id}/readings/features` -> `PredictXBackendService.process_feature_reading()`.
- Fault scenario replay: `generate_motor_series(...)` -> loop of `client.submit_sensor_reading(motor_id, ...)` -> `POST /api/v1/motors/{id}/readings` -> `PredictXBackendService.process_sensor_reading()`.
- History verification: `client.get_motor_history(id, source="SIMULATED")` & `client.get_motor_history(id, source="HARDWARE")`.

#### D. UI Components
- `build_simulation_gauges_chart`, `build_sensor_comparison_chart`, `build_class_probabilities_chart`, `build_fault_replay_trend_chart`, `render_abnormality_explanation`, `render_metric_card`, `risk_badge_html`, `source_badge_html`, `status_badge_html`, `render_ai_vs_confirmed_notice`, `render_sidebar`.

#### E. Practical Example
See **Section 8** for complete step-by-step manual simulation and fault replay walkthroughs.

#### F. Unique Project Value
Routes synthetic waveforms and custom feature probes through the exact production FastAPI inference and persistence stack while preserving strict separation from `HARDWARE` telemetry and labeling historical replays transparently.

#### G. Limitations
- Running experiments against an existing active motor ID mutates that motor's live SQLite reading history and in-memory EMA health state; dedicated sandbox motor IDs (`sim_lab_motor_1`, etc.) should be used when experimenting without altering monitored fleet motors.

---

### Page 6: Model Benchmark Lab (`dashboard/pages/6_Model_Benchmark_Lab.py`)

#### A. Page Overview
- **What it is:** Read-only scientific evaluation viewer comparing public bearing dataset benchmarks (CWRU & Paderborn) alongside provenance and feature-schema details of the deployed 8-feature Random Forest model.
- **Why it was created:** To preserve rigorous separation between offline multi-feature bearing research benchmarks and the deployed benchtop motor classifier.
- **Problem solved:** Prevents misquoting 23-feature CWRU or 77-feature Paderborn CV metrics as accuracy numbers for live 8-feature production monitoring.
- **Target users:** Technical reviewers, thesis/project evaluators, and ML engineers.

#### B. Complete Feature Explanation
1. **3 Dedicated Tabs (`render_cwru_benchmark_tab`, `render_paderborn_benchmark_tab`, `render_main_model_tab`):**
   - **Tab A · CWRU Dataset:** Displays source recording count (`16`), extracted windows (`450`, `4,096 samples @ 12 kHz`, with 48 kHz Normal anti-aliased downsampling), `23` features, 4 fault classes (`NORMAL`, `INNER_RACE`, `BALL`, `OUTER_RACE`), comparison table (`Random Forest`, `SVM (RBF Kernel)`, and `XGBoost` marked `SKIPPED (xgboost not installed)`), metric bar charts, confusion matrices, and per-class precision/recall/F1/support tables.
   - **Tab B · Paderborn Dataset:** Displays `240` recordings across `3` physical bearing specimens (`K001`, `KA01`, `KI01` — 1 per class), `960` non-interpolated 1.0s multi-rate windows (`~64 kHz` HostService, `~4 kHz` Mech_4kHz, `~1 Hz` Temp_1Hz), `77` features, 3 fault classes (`NORMAL`, `OUTER_RACE`, `INNER_RACE`), model comparison table/charts, and confusion matrices.
   - **Tab C · Main PredictX AI Model:** Displays live `/api/v1/health` runtime readiness (`READY` / `UNAVAILABLE`), `833` distinct real benchtop vectors (derived from `919` raw rows in upstream `Machine_Learning/dataset.txt`), algorithm (`100 Trees RandomForestClassifier`, `sklearn==1.8.0`), exact 1–8 `expected_features` table, repository-root `model_manifest.json` provenance (SHA-256, MIT license, `synthetic_augmentation_used: False`), and a 5-stage `Separation of Analytical Functions` table.
2. **Benchmark Disclosure & Limitations Banner (`render_benchmark_limitations_box`):** Explicitly discloses that Tab A and Tab B display historical reported metrics from `STEP4A_CWRU_REPORT.md` & `STEP4C_REPORT.md` (no model training occurs in the UI), emphasizes that Paderborn groups by `recording_id` while sharing the same 3 physical specimens (`K001`, `KA01`, `KI01`) with artificial EDM faults across training and test folds, and states that neither dataset trained the deployed RF model.

#### C. Data Flow
- Tabs A & B read static verified benchmark dictionaries stored in `dashboard/components/benchmarks.py` (`get_reported_cwru_benchmark()`, `get_reported_paderborn_benchmark()`, cached via `@st.cache_data`).
- Tab C reads live backend readiness via `client.check_health()` (`GET /api/v1/health`) and static provenance metadata from `model_manifest.json` (`load_deployed_model_manifest()`).

#### D. UI Components
- `render_cwru_benchmark_tab`, `render_paderborn_benchmark_tab`, `render_main_model_tab`, `render_benchmark_limitations_box` (`dashboard/components/benchmarks.py`), `build_benchmark_metrics_chart`, `build_confusion_matrix_chart` (`dashboard/components/charts.py`), `render_metric_card`, `render_sidebar`.

#### E. Practical Example
During a project presentation, an evaluator asks whether the deployed dashboard model was trained on Paderborn data. Opening **Model Benchmark Lab -> Tab C**, the presenter shows `833` benchtop vectors, `synthetic_augmentation_used: False`, `model_manifest.json` SHA-256, and the explicit isolation note confirming CWRU (23 features) and Paderborn (77 features) are strictly separate offline benchmarks.

#### F. Unique Project Value
Demonstrates transparent ML scientific rigor by refusing to mix offline benchmark scores with live inference metrics or hide specimen limitations.

#### G. Limitations
- Offline benchmark numbers in Tabs A and B are static summaries synchronized with `STEP4C_REPORT.md`; live benchmark execution (`ml/benchmark.py`) runs via CLI/tests rather than inside the Streamlit web server.

---

### Page 7: Motor Management & Passport (`dashboard/pages/7_Motor_Management_Passport.py`)

#### A. Page Overview
- **What it is:** Asset lifecycle manager and Smart Motor Onboarding wizard supporting new, used/existing, and unknown-condition motors alongside Motor Passport cards and calibration reset controls.
- **Why it was created:** Because industrial plants contain motors of varying ages and maintenance histories that cannot share identical onboarding assumptions.
- **Problem solved:** Captures asset context cleanly (or marks missing fields explicitly as `Unknown / Not provided`), manages activation/deactivation without losing history, and prevents silent baseline overwrites.
- **Target users:** Asset managers, commissioning engineers, and reliability administrators.

#### B. Complete Feature Explanation
1. **Tab 1 — Motor Passport & Lifecycle:**
   - **Registered Motors Directory DataFrame:** Displays `Motor ID`, `Name`, `Onboarding Mode`, `Active`, `Verification Status`, `Samples`, `Created (UTC)`.
   - **Motor Passport Selector & Card (`render_motor_passport`):** 3-column passport profile showing Identity (`Motor Type`, `Manufacturer`, `Power Rating kW`, `Location`, `Description`), Lifecycle (`Onboarding Mode`, `Installation Date`, `Approximate Age`, `Operating Hours`, `Initial Condition`), and Monitoring Contract (thresholds, baseline status, shared model SHA-256 prefix, maintenance/bearing history), formatting absent fields as `Unknown / Not provided`.
   - **Baseline Calibration & Verification Status (`render_calibration_progress`):** Visual sample/stats/verification breakdown.
   - **Lifecycle Controls (`Deactivate Motor` / `Activate Motor`):** Sends `PATCH /api/v1/motors/{id}` toggling `is_active` without deleting readings or baselines.
   - **Start / Update Baseline Calibration Form:** Requires explicit `confirm_healthy` checkbox, separate opt-in `Explicitly reset & overwrite existing baseline samples` checkbox (defaults to `False` when samples already exist), `Required Healthy Samples` (`3..500`), inspection notes, and submits `POST /api/v1/motors/{id}/baseline/start`.
   - **Audit Event Expander:** Shows persisted maintenance/calibration/verification events (`client.list_maintenance_events`).
2. **Tab 2 — Smart Motor Onboarding:**
   - **Baseline Safety Rule Banner:** Explains that 20 samples compute `CALIBRATION_READY` / `PENDING_HEALTH_VERIFICATION` and never automatically confirm physical health.
   - **Onboarding Mode Selector (`NEW_MOTOR`, `EXISTING_USED_MOTOR`, `UNKNOWN_CONDITION`):** Adapts `Initial Condition` and `inspection_approved` options dynamically (Mode 3 enforces `initial_condition="UNKNOWN"`, `inspection_approved=False`).
   - **Registration Form (`smart_motor_onboarding_form`):** Collects Motor ID, Name, Type, Manufacturer, Power Rating, Location, Description, Installation Date, conditional Age/Hours checkboxes, Maintenance/Bearing histories, and expandable **Sensor Thresholds & Calibration Configuration** (`vib_std_threshold`, `current_rms_threshold`, `temperature_threshold_c`, `baseline_min_samples`, `Active immediately`).

#### C. Data Flow
- Registration: `client.register_motor(payload)` -> `POST /api/v1/motors` -> stores motor row (`configuration` + `passport`) and initializes uncalibrated row in `motor_baselines`.
- Directory & passport view: `client.list_motors()`, `client.get_motor(id)`, `client.get_baseline(id)`, `client.get_latest_reading(id)`, `client.list_maintenance_events(id)`.
- Activation toggle: `client.update_motor(id, {"is_active": ...})` -> `PATCH /api/v1/motors/{id}`.
- Calibration session start/reset: `client.start_baseline(id, ...)` -> `POST /api/v1/motors/{id}/baseline/start`.

#### D. UI Components
- `render_motor_passport`, `render_calibration_progress` (`dashboard/components/passport.py`), `render_maintenance_action_card` (`dashboard/components/alerts.py`), `render_sidebar`, `render_page_header`, `render_backend_error`.

#### E. Practical Example
A plant onboards a 5-year-old 15 kW pump (`used_pump_09`) under **Mode 2 · Existing / Used Motor** with `initial_condition = NEEDS_INSPECTION` and `inspection_approved = False`. Once 20 healthy calibration windows are submitted, its baseline computes median/MAD statistics (`calibration_status = READY`) while remaining at `PENDING_HEALTH_VERIFICATION` until inspected and approved in Page 3.

#### F. Unique Project Value
Gives every motor an engineering identity ("Motor Passport") that governs calibration safety rules and preserves historical accountability across maintenance events and motor retirement (`is_active = False`).

#### G. Limitations
- Editing passport identity fields after registration is currently exposed only via `PATCH /api/v1/motors/{id}` API calls rather than an inline passport-edit form in Tab 1 (Tab 1 currently provides activation toggle and baseline calibration start/reset controls).

---

### Page 8: System & Sensor Monitoring (`dashboard/pages/8_System_and_Sensor_Monitoring.py`)

#### A. Page Overview
- **What it is:** System-level health, data source auditing, reading freshness monitoring, and planned edge hardware interface documentation view.
- **Why it was created:** To ensure operators never confuse stale synthetic telemetry with live physical hardware sensors.
- **Problem solved:** Surfaces backend/ML readiness, missing or `SENSOR_ERROR` states, `SIMULATED` vs `HARDWARE` provenance, and explicit `Stale` vs `Historical Replay` indicators.
- **Target users:** DevOps/platform engineers, hardware integration engineers, and operations supervisors.

#### B. Complete Feature Explanation
1. **Explicit Hardware Connectivity Notice:** States clearly that no physical ESP32-S3 hardware is connected and simulated records are never labeled as hardware.
2. **Configurable Stale Threshold (`Stale Data Warning Threshold (seconds)`):** Numeric input (`10..86400s`, default `120s`), stored in `st.session_state["stale_threshold_s"]` and shared across Pages 1, 2, and 8.
3. **4 System KPI Cards:**
   - `Backend & ML API` (`READY` / `NOT_READY` + `DB Ready` + `RF Ready`).
   - `Hardware Sources` (count of motors whose latest reading has `source == "HARDWARE"`, sublabel `Simulated sources: N`).
   - `Stale / Missing / Replay` (live stale count / no-telemetry count / `historical_replay` count against configured threshold).
   - `Sensor Errors` (motors whose latest status is `SENSOR_ERROR`).
4. **Fleet Sensor Connectivity & Freshness Table:** Columns `Motor ID`, `Active`, `Data Source`, `Last Reading (UTC)`, `Freshness / Replay State`, `Sensor Validity`, and `Baseline Verification`.
5. **Planned ESP32-S3 Edge Sensor Architecture Table (`PLANNED_ESP32_SENSOR_STACK`):** Documents planned subsystems (`MPU6050`, `MLX90614`, `ACS37800`, `Hall-Effect RPM Sensor`, `ESP32-S3 Wi-Fi Gateway`), all explicitly marked `Planned (Not Connected)`.
6. **Expected Hardware HTTP Payload Contracts Expander:** Documents JSON contracts for `POST /api/v1/motors/{id}/readings` (Option A raw windows) and `POST /api/v1/motors/{id}/readings/features` (Option B edge-extracted 8 features) and references `docs/hardware/HARDWARE_INTEGRATION_GUIDE.md`.

#### C. Data Flow
- Probes `client.check_health()` (`GET /api/v1/health`) and `client.get_overview()` (`GET /api/v1/overview`).
- Runs `evaluate_data_freshness()` per motor on the client side against `st.session_state["stale_threshold_s"]`.

#### D. UI Components
- `render_sidebar`, `evaluate_data_freshness`, `render_metric_card`, `render_page_header`, `render_backend_error`, `PLANNED_ESP32_SENSOR_STACK` (`dashboard/config.py`).

#### E. Practical Example
An engineer notices stale badges on two batch-simulated motors (`motor_3` and `motor_4`) on Operations Overview, opens **System & Sensor Monitoring**, sees `Last Reading (UTC): 2026-01-01T00:00:43.500000+00:00` marked `Stale (339d 4h old)` under `SIMULATED`, and confirms zero `HARDWARE` sensors are connected (`Hardware Sources: 0`).

#### F. Unique Project Value
Separates software/telemetry pipeline health from physical motor health and prevents "demo sleight of hand" by explicitly distinguishing planned sensors, simulated telemetry, stale timestamps, and historical replays.

#### G. Limitations
- Does not poll or auto-discover USB/serial/MQTT hardware ports; ESP32-S3 edge gateways must actively HTTP `POST` to FastAPI once physically built and configured.

---

## 5. Operations Overview – Detailed KPI Explanation

All backend counts are computed atomically in `PredictXBackendService.get_overview()` (`backend/services.py`) and returned inside `FleetOverviewResponse`:

| KPI Card (Page 1) | Exact Source / Formula | What It Means | Increases / Decreases When | Example |
| :--- | :--- | :--- | :--- | :--- |
| **Registered Motors** | `overview["total_registered_motors"]` (sublabel: `active_motors` / `inactive_motors`) | Total motors in SQLite `motors` table | Increases on `POST /api/v1/motors`; subcounts shift on `PATCH` `is_active` | `4` registered (`Active: 4 · Inactive: 0`) |
| **Healthy Motors** | `overview["healthy_motor_count"]`: count where `latest_final_status == "NORMAL"` **AND** `latest_risk_category == "LOW"` **AND** `latest_anomaly_status != "ANOMALY"` | Motors with clean operational state, low risk, and no baseline anomaly | Increases when a motor runs normally with low risk and normal IF score; decreases on faults, `LOW_HEALTH`, or `ANOMALY` | `0` if `motor_2` has `NORMAL` + `LOW` risk + `ANOMALY` watch |
| **Low-Risk Motors** | `overview["low_risk_motor_count"]`: count where `latest_risk_category == "LOW"` (sublabel notes how many are anomaly-watch) | Motors with total triage `risk_score < 30.0` (can include `STOPPED` or mild `ANOMALY` watch) | Increases when `risk_score < 30`; decreases if score climbs `>= 30` (`MEDIUM`/`HIGH`) | `1` when `motor_2` has `risk_score = 24.61 (LOW)` despite `ANOMALY` |
| **Needing Attention** | `medium_risk_motor_count + high_risk_motor_count` (`latest_risk_category in ("MEDIUM", "HIGH")`) | Motors requiring elevated monitoring (`MEDIUM`) or priority inspection (`HIGH`) | Increases when any motor enters `MEDIUM` (`>=30`) or `HIGH` (`>=65`) risk; excludes `NO_DATA` | `3` (`High Risk: 2 · Medium Risk: 1`) |
| **Verified Baselines** | `overview["verified_baseline_motor_count"]`: `verification_status == "VERIFIED_HEALTHY_BASELINE"` (sublabel shows `ready_motor_count` and `pending_verification_motor_count`) | Motors whose baseline is both statistically ready **and** explicitly approved by an engineer (`verify_baseline`) | Increases **only** on `POST /baseline/verify` (`APPROVE`, `healthy_condition_confirmed=True`); resets if baseline is rejected or reset | `0` for 4 freshly calibrated or legacy motors; becomes `1` after verifying `motor_1` |
| **Undergoing Calibration** | `overview["calibrating_motor_count"]`: `calibration_status == "CALIBRATING"` (`sample_count < min_samples`) | Motors that do not yet have enough confirmed healthy samples to compute Median/MAD statistics | Increases on new motor registration or explicit baseline reset; decreases once `sample_count >= min_samples` | `1` when a new uncalibrated standby motor is added |
| **Stale Readings** | Frontend count via `evaluate_data_freshness()` where `status == "STALE"` (`raw_age_s > stale_threshold_s` and **not** `is_historical_replay`); sublabel also reports `Replay` (`HISTORICAL_REPLAY`) and `No data` (`MISSING`) | Active/non-replay motors whose latest telemetry timestamp exceeds `stale_threshold_s` | Increases when a live/regular simulation motor stops sending readings beyond threshold; decreases when fresh UTC telemetry arrives | `2` if `motor_3` & `motor_4` last reported months ago while threshold is `120s` |
| **Active Alerts** | Count of motors where `latest_risk_category in ("MEDIUM", "HIGH")` **OR** `latest_final_status not in (None, "NORMAL", "STOPPED")` **OR** `latest_anomaly_status == "ANOMALY"` | Motors whose latest state carries risk elevation, abnormal status (`LOW_HEALTH`/`OVERHEAT`/`OVERCURRENT`/`UNBALANCE`/`SENSOR_ERROR`), or Isolation Forest `ANOMALY` | Increases on fault, safety override, critical health, or baseline anomaly; decreases only when all three flags return clean | `4` if 3 motors are `MEDIUM`/`HIGH` and the 4th (`LOW` risk) has `ANOMALY` |

### Critical Distinctions (Never Interchangeable)
- **Healthy Motors vs Low-Risk Motors:** A motor classified `NORMAL` with `LOW` risk (`24.6/100`) that still triggers Isolation Forest `ANOMALY` (`+15..25` pts) counts as a **Low-Risk Motor** (watch status), **not** a **Healthy Motor**.
- **Verified Baselines vs Statistically Ready (`ready_motor_count`):** `ready_motor_count` counts motors with `>= min_samples` statistical data (`CALIBRATION_READY` + `PENDING_HEALTH_VERIFICATION` + `VERIFIED_HEALTHY_BASELINE`). **Verified Baselines** counts *only* engineer-approved `VERIFIED_HEALTHY_BASELINE` baselines.
- **Active Alerts vs Needing Attention:** A motor with `LOW` risk + `ANOMALY` appears in **Active Alerts** (`1`), even though it is **not** in **Needing Attention** (`MEDIUM`/`HIGH`).

---

## 6. Motor Explorer – AI Output Explanation

PredictX AI evaluates every reading across 4 distinct analytical mechanisms and produces **9 separate diagnostic fields** (`ReadingAnalysisResponse` / `HistoricalRecordResponse`):

| # | Output Field | Code Source | Range / Values | Exact Meaning |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Random Forest Prediction** | `MotorFaultPredictor.predict_from_features()` (`predicted_fault` / `predicted_class`) | `NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE` | Supervised 100-tree `RandomForestClassifier.predict()` classification on the 8-feature vector |
| 2 | **RF Ensemble Confidence (`confidence`)** | `float(np.max(estimator.predict_proba(frame)[0]))` (`model_confidence` / `confidence`) | `0.0 – 1.0` (`0% – 100%`) | Maximum ensemble class probability from `RandomForestClassifier.predict_proba()` (scikit-learn averages predicted class probabilities across the 100 trees, rather than counting discrete single-tree hard votes; the simulation UI formats this value with the sublabel `"RF vote share"`). **Not** a calibrated probability of physical motor failure and **not** confidence in a Safety Override |
| 3 | **Isolation Forest Anomaly Detection** | `SharedIsolationForestDetector.score()` (`anomaly_status`, `anomaly_score`) | `NORMAL`, `ANOMALY`, `CALIBRATING`, `INVALID_INPUT` | Negated `decision_function` score (`score > 0.0 -> ANOMALY`) computed on per-motor `(x - median) / scale` deviations. Detects unfamiliar patterns relative to *that motor's own baseline*, even if not a trained fault class |
| 4 | **Safety Override** | `update_fault_state()` (`safety_override_triggered`) | `True` / `False` | Deterministic hard limit check (`temp_C >= temperature_threshold_c` -> `OVERHEAT`; `current_rms >= current_rms_threshold` -> `OVERCURRENT`) that bypasses RF classification and 3-window confirmation immediately |
| 5 | **Final Runtime Status** | `MotorHealthMonitor.evaluate()` (`final_status`) | `NORMAL`, `OVERCURRENT`, `OVERHEAT`, `UNBALANCE`, `STOPPED`, `LOW_HEALTH`, `SENSOR_ERROR` | Authoritative operating state: Safety Override first, otherwise 3-consecutive-window confirmed RF fault (`confirmation_count >= 3`), otherwise `STOPPED` (`rpm < 100`) or `NORMAL`, overridden to `LOW_HEALTH` if `0 <= health_index < 30` |
| 6 | **Health Index** | `compute_motor_health()` (`health_index`) | `0.0 – 100.0` (`-1.0` on error) | EMA-smoothed (`0.3 * raw + 0.7 * prev`) condition indicator based on vibration, current, and temperature threshold ratios. **Not Remaining Useful Life (RUL)** |
| 7 | **Maintenance Score** | `compute_maintenance_score()` (`maintenance_score`) | `0 – 100` (`-1` if invalid) | Deterministic integer rescale `clamp(int(1.25 * (health_index - 20)), 0, 100)` driving `Healthy (>80)`, `Service Soon (>30)`, or `Immediate Maintenance Required (<=30)` |
| 8 | **Risk Score & Category** | `RiskAssessmentEngine.assess()` (`risk_score`, `risk_category`) | `0.0 – 100.0` (`LOW`, `MEDIUM`, `HIGH`) | Rule-based triage sum: health deficit (`<=35`) + confirmed fault/override (`35`) or unconfirmed RF (`12–22`) + IF anomaly (`15–30`) + sensor error (`50`). `LOW < 30 <= MEDIUM < 65 <= HIGH` |
| 9 | **Maintenance Recommendation** | `_select_recommended_action()` (`recommended_action`) | Plain-English string | Actionable inspection guidance selected from `risk_level`, `safety_override_triggered`, confirmed `final_status`, `anomaly_status`, and `calibration_pending` |

### Canonical 8 Model Input Features & Conventions
Verified in `ml/feature_extraction/motor_features.py` (`RF_FEATURE_NAMES`):

| Order | Feature Name | Unit / Domain Convention | Valid Range & Notes |
| :---: | :--- | :--- | :--- |
| 1 | `vib_rms` | `m/s²` (100 Hz magnitude **retaining ~9.81 m/s² gravity**) | `>= 0`; Step-3 normal range `~9.0–9.4 m/s²` |
| 2 | `vib_mean` | `m/s²` (gravity-retained window mean) | `>= 0`; if gravity is omitted (`< 5 m/s²`), RF/IF see strong out-of-distribution shift |
| 3 | `vib_std` | `m/s²` (dynamic population std `ddof=0`) | `>= 0`; default warning/health threshold `0.35 m/s²` |
| 4 | `current_rms` | `A` (ACS37800 bench rectified RMS, `0.05 A` deadband) | `>= 0`; bench normal `~0.21–0.23 A`; default Safety Override `>= 0.25 A` |
| 5 | `current_mean` | `A` (rectified current mean) | `>= 0`; bench normal `~0.17–0.18 A` |
| 6 | `current_std` | `A` (rectified current std) | `>= 0`; bench normal `~0.13–0.14 A` |
| 7 | `rpm` | `RPM` (EMA filtered `0.7*prev + 0.3*raw`) | `[0, 3000]`; `< 100 RPM` classifies as `STOPPED` |
| 8 | `temp_C` | `°C` (surface temperature) | `[-55, 125]`; `-127.0` rejected (DS18B20-style disconnect sentinel); default Safety Override `>= 60.0 °C`. *(Note: planned MLX90614 I²C disconnect codes are not yet mapped)* |

### Why Outputs Differ (Model Prediction vs Runtime Safety Decision)
Because each mechanism inspects a different aspect of safety:
- A single noisy window with `vib_std = 0.585` may produce `predicted_fault = UNBALANCE` (`69.5%` max `predict_proba`) while `final_status` stays `NORMAL` (`1/3` confirmation) until 3 consecutive windows agree.
- An input with `vib_std = 0.8` **and** `current_rms = 2.5 A` may cause RF `predict_proba` to favor `UNBALANCE` (`47.7%`) while the deterministic Safety Override immediately forces `final_status = OVERCURRENT` (`current_rms >= 0.25 A`).
- Running a `standard_fan` (`1330 RPM`) preset against a `high_speed_blower` (`1480 RPM`) baseline can keep RF at `NORMAL` (`100.0%` `predict_proba`) while Isolation Forest flags `ANOMALY` relative to that motor's normal speed/vibration envelope.

---

## 7. Health & Baseline – Complete Lifecycle

### Why Independent Baselines & Robust Statistics Are Used
Every motor differs by mounting stiffness, speed rating, load, and thermal characteristics. `MotorBaselineManager` (`ml/baseline.py`) keeps a dedicated buffer and fitted `MotorBaselineStats` per `motor_id`. Once `sample_count >= min_samples` (default `20`, configurable `3..500`), it computes:
- **Median Center:** `median = np.median(matrix, axis=0)` (resistant to isolated calibration noise).
- **Median Absolute Deviation (MAD):** `MAD = median(|x - median|)`.
- **Consistent Robust Scale:** `scale = max(1.4826 * MAD, MIN_FEATURE_SCALE[feature])`, falling back to normalized IQR (`IQR / 1.3489795`), population std, or documented floor (`vib_rms: 0.02`, `vib_mean: 0.02`, `vib_std: 0.01`, `current_rms/mean/std: 0.005`, `rpm: 10.0`, `temp_C: 0.5`) if variance is near zero.
- **Isolation Forest Normalization:** Features are normalized via `(x - median) / scale` before fitting/scoring the single shared Isolation Forest (`SharedIsolationForestDetector`).

### Separation of Sample Count vs Healthy Verification
Completing **20 confirmed healthy-format windows** only proves statistical sufficiency (`calibration_status = "READY"`). It does **not** automatically prove the physical motor is healthy — a used motor or uninspected unit running with worn bearings could produce 20 consistent abnormal windows. Therefore, PredictX AI enforces a strict distinction:

| Status Code (`verification_status`) | Calibration Stats (`calibration_status`) | Trigger / Condition | Meaning |
| :--- | :--- | :--- | :--- |
| `NOT_CALIBRATED` | `CALIBRATING` | `sample_count == 0` | No calibration samples collected yet |
| `COLLECTING_SAMPLES` | `CALIBRATING` | `0 < sample_count < min_samples` | Collecting healthy windows; anomaly detection returns `CALIBRATING` |
| `CALIBRATION_READY` | `READY` | `sample_count >= min_samples` on Mode 1 (`NEW_MOTOR` with commissioning `inspection_approved=True`), prior to `/baseline/verify` | Median/MAD statistics ready and anomaly scoring active, but explicit baseline healthy verification is not yet signed off |
| `PENDING_HEALTH_VERIFICATION` | `READY` | `sample_count >= min_samples` on legacy motors missing `passport` metadata, Mode 2 (`EXISTING_USED_MOTOR`), Mode 3 (`UNKNOWN_CONDITION`), or any unverified calibration requiring review *(legacy `PROVISIONAL_BASELINE` also maps here)* | Statistics computed and preserved; awaits physical engineer inspection approval (`POST /baseline/verify`) |
| `VERIFIED_HEALTHY_BASELINE` | `READY` | **Only** via `POST /api/v1/motors/{id}/baseline/verify` with `decision="APPROVE"`, `healthy_condition_confirmed=True`, named `reviewer`, and `verified_at` | Engineer has explicitly verified physical motor health and approved the baseline reference |
| `BASELINE_NEEDS_REVIEW` | `CALIBRATING` or `READY` | `POST /baseline/verify` with `decision="REJECT"` or `"REVIEW_REQUIRED"` | Engineer flagged or rejected the baseline; requires inspection or recalibration |

```mermaid
stateDiagram-v2
    [*] --> NOT_CALIBRATED: Register Motor (0 samples)
    NOT_CALIBRATED --> COLLECTING_SAMPLES: Add healthy samples (< min_samples)
    COLLECTING_SAMPLES --> CALIBRATION_READY: Reach min_samples (Mode 1 inspected new motor)
    COLLECTING_SAMPLES --> PENDING_HEALTH_VERIFICATION: Reach min_samples (Used / Unknown / Legacy / Review required)
    CALIBRATION_READY --> VERIFIED_HEALTHY_BASELINE: POST /baseline/verify APPROVE + confirmed
    PENDING_HEALTH_VERIFICATION --> VERIFIED_HEALTHY_BASELINE: POST /baseline/verify APPROVE + confirmed
    CALIBRATION_READY --> BASELINE_NEEDS_REVIEW: POST /baseline/verify REJECT or REVIEW_REQUIRED
    PENDING_HEALTH_VERIFICATION --> BASELINE_NEEDS_REVIEW: POST /baseline/verify REJECT or REVIEW_REQUIRED
    VERIFIED_HEALTHY_BASELINE --> BASELINE_NEEDS_REVIEW: Flagged in review
    BASELINE_NEEDS_REVIEW --> NOT_CALIBRATED: Explicit Reset Calibration
    VERIFIED_HEALTHY_BASELINE --> COLLECTING_SAMPLES: Explicit Reset & New Calibration
```

### Legacy Handling & Reset Protection
- **Legacy Motors:** Motors registered before Motor Passport existed (missing `configuration.passport` or lacking explicit `verify_baseline` sign-off) are automatically resolved by `_resolve_verification_status()` to **`PENDING_HEALTH_VERIFICATION`** while preserving 100% of their stored `baseline_statistics` (`median`, `MAD`, `scale`, `healthy_samples`).
- **Reset Protection:** `BaselineStartRequest.reset_existing` defaults to `False`, CLI `scripts/run_simulation.py` preserves existing baselines (`PRESERVED_EXISTING`) unless `--reset-baselines` is passed, and Page 7 requires opting into an explicit reset checkbox to overwrite existing samples.

---

## 8. Simulation Lab – Complete Workflow

### A. Single-Window Manual Simulation
1. User selects an existing motor or `+ Enter custom Motor ID` (`sim_lab_motor_1`), and selects a preset (`Normal operation`, `Overcurrent`, `Overheating`, `Stopped motor`, `Unbalance`, `Custom input`).
2. Presets populate the 8 numeric controls (`vib_rms`, `vib_mean`, `vib_std`, `rpm`, `current_rms`, `current_mean`, `current_std`, `temp_c`). Users can manually edit any value within Pydantic/widget bounds.
3. Clicking **Run AI Prediction**:
   - Client checks `motor_id` validity and rejects DS18B20 disconnect `-127.0 °C`.
   - Registers custom motor via `POST /api/v1/motors` if unregistered.
   - Compares submitted numbers against the selected preset: if edited, metadata sets `scenario_label="CUSTOM_MANUAL"` and `preset_name="<preset> (custom-edited)"`.
   - Calls `client.submit_feature_reading(...)` -> `POST /api/v1/motors/{id}/readings/features` (`source="SIMULATED"`, omitting `timestamp` so backend stamps current UTC via `utc_now_iso()`).
   - Backend validates 8 features (`validate_eight_features`), runs RF, updates Health EMA & Safety rules, scores Isolation Forest against `motor_id`'s baseline, assesses Risk, persists reading + prediction atomically to SQLite, and returns `ReadingAnalysisResponse`.
   - Frontend renders the 7 separated diagnostic cards, Maintenance Recommendation, Reference Domain expander, Abnormality Explanation, Gauges, Comparison Chart, and Vote Chart.

### B. Fault Scenario Replay
1. User selects a progression sequence (`Normal -> Gradual Unbalance -> Overcurrent`, `Normal -> Thermal Overheat Ramp`, or `Normal -> Unknown Compound Anomaly`), `Replay Timestamp Mode`, and `Replay Seed`.
2. Clicking **Run Fault Scenario Replay** generates a reproducible sequence (`generate_motor_series`) of full tri-axial 150-sample vibration + 500-sample current windows:
   - **Current UTC (Live Simulation):** Anchors windows chronologically ending at `datetime.now(timezone.utc)` (`historical_replay=False`, `origin="FAULT_REPLAY"`), showing `FRESH` in monitoring views.
   - **Historical Replay (Fixed Epoch):** Anchors windows to `2026-01-01T00:00:00Z` (`historical_replay=True`, `origin="HISTORICAL_REPLAY"`), surfaced with distinct `HISTORICAL REPLAY` badges rather than misleading live stale alerts, and prevented from displacing newer live readings in `ORDER BY timestamp DESC` latest queries.
3. Each window is POSTed sequentially to `POST /api/v1/motors/{id}/readings`, progressively driving EMA health, 3-window confirmation (`1/3 -> 2/3 -> 3/3`), safety overrides, and risk escalation in `build_fault_replay_trend_chart`.

### Simulation vs Hardware vs Replay vs Live Integration
- **Simulated Data (`source="SIMULATED"`):** Synthetic telemetry generated by `simulator/` or `Simulation Lab`; explicitly badged `SIMULATED`.
- **Historical Replay:** A subset of `SIMULATED` telemetry flagged `historical_replay=True` with past timestamps; cannot mask newer live readings.
- **Hardware Data (`source="HARDWARE"`):** Accepted and stored by FastAPI (`SensorReadingCreateRequest` / `FeatureReadingCreateRequest`) solely as a **client-declared label** (`Literal["SIMULATED", "HARDWARE"]`). The backend does **not** cryptographically authenticate or verify physical device identity, so any HTTP client sending `source="HARDWARE"` is stored as `"HARDWARE"`. No physical sensors are connected in the current local deployment.
- **Actual Physical Sensor Integration:** Planned and specified at the HTTP API boundary, **not connected** in the current local software deployment.

---

## 9. Alerts and Maintenance

- **Alert Generation Criteria (`1_Operations_Overview.py` & `4_Alerts_and_Maintenance.py`):**
  A reading/motor triggers an active alert if **any** of:
  1. `risk_category in ("MEDIUM", "HIGH")`
  2. `final_status not in (None, "NORMAL", "STOPPED")` (i.e., `OVERCURRENT`, `OVERHEAT`, `UNBALANCE`, `LOW_HEALTH`, `SENSOR_ERROR`)
  3. `anomaly_status == "ANOMALY"`
- **Risk Categories (`ml/risk.py`):** `LOW` (`< 30.0`), `MEDIUM` (`30.0–64.99`), `HIGH` (`>= 65.0`).
- **Fault-Specific & Anomaly Handling (`_select_recommended_action`):**
  - `SENSOR_ERROR` -> Inspect sensor wiring, power supply, and calibration.
  - `OVERCURRENT` / `OVERHEAT` (High or Medium safety override) -> Promptly inspect for overcurrent/overheat threshold exceedance, verify electrical load and cooling (plus consider controlled shutdown at `HIGH` risk).
  - `UNBALANCE` / `LOW_HEALTH` (High or Medium confirmed) -> Schedule inspection of bearings, alignment, and vibration/current/temperature trends.
  - `ANOMALY` (Medium without confirmed fault) -> Increase monitoring cadence and inspect for unmodeled anomalies or operating-regime shifts.
- **Recommended Operator Workflow:** Review plain-English evidence -> Inspect supporting telemetry & baseline deviation -> Triage in **Alerts & Maintenance** (`NEW` -> `ACKNOWLEDGED` -> `UNDER_INSPECTION` -> `RESOLVED`, assigning engineer and notes, verified persisted to SQLite `alert_workflows` and `maintenance_events`).
- **AI Warning vs Confirmed Physical Failure:** An AI `predicted_class`, `ANOMALY`, or `risk_score` is an operational triage signal — **not** proof of catastrophic physical failure or RUL; only physical inspection confirms physical damage.

---

## 10. Model Benchmark Lab

- **Why Public Datasets Were Used:** To validate signal-processing pipelines (`ml/datasets/`, `ml/feature_extraction/`) and benchmark generalization on independent external motor/bearing benchmarks without contaminating the deployed production model.
- **CWRU Bearing Benchmark:** 16 `.mat` recordings (`12 kHz` fault + anti-aliased `48 kHz -> 12 kHz` Normal), `450` windows (`4,096` samples), `23` features (`12` time-domain + `11` Welch PSD), `4` classes (`NORMAL`, `INNER_RACE`, `BALL`, `OUTER_RACE`), `4-fold StratifiedGroupKFold` by `source_filename`. Reported results: Random Forest `100.00%` acc/bal-acc/macro-F1; SVM (RBF) `95.56%` acc / `95.24%` bal-acc / `95.34%` macro-F1; XGBoost skipped (`xgboost` not installed).
- **Paderborn Bearing Benchmark:** `240` `.mat` recordings from **3 physical bearing specimens** (`K001` Healthy, `KA01` artificial EDM Outer Race damage, `KI01` artificial EDM Inner Race damage — 80 recordings per bearing specimen), `960` non-interpolated `1.0 s` multi-rate windows (`~64 kHz` vibration/currents -> `57` waveform features; `~4 kHz` speed/torque/force -> `14` features; `~1 Hz` bearing temp -> `6` features = `77` total), evaluated via `5-fold StratifiedGroupKFold` grouped by `recording_id`. Reported results: Random Forest & SVM (RBF) both achieved `100.00%` acc/bal-acc/macro-F1. **Critical Specimen Overlap Caveat:** Because there is only 1 physical specimen per class (`K001`, `KA01`, `KI01`), grouping by `recording_id` prevents windows from the same recording from spanning train/test folds, **but different recordings from the same physical bearing specimens appear in both training and test folds**. Thus, `100.00%` accuracy does **not** demonstrate generalization to unseen physical bearings or natural fatigue faults.
- **Metrics Explained:** Accuracy (`(TP+TN)/N`), Balanced Accuracy (mean per-class recall), Precision (`TP/(TP+FP)`), Recall (`TP/(TP+FN)`), Macro F1 (unweighted mean of class F1 scores), and Group Cross-Validation (ensuring windows from the same recording never span train and test folds).
- **Model Training Provenance & Isolation Rule:** Upstream source data in `Machine_Learning/dataset.txt` (`sha256: 66ad6643e293369d362eb2bb5b9492f610a45d624880039bde326af3786bea4e`) contained **919 raw rows** deduplicated/processed into **833 distinct real benchtop vectors** (`NORMAL`: 532, `OVERCURRENT`: 110, `STOPPED`: 77, `UNBALANCE`: 68, `OVERHEAT`: 46). Both root `model_manifest.json` and `models/pretrained/ATTRIBUTION.md` record `synthetic_augmentation_used: False` (upstream's separate `640`-row `synthetic_dataset.csv` was not used in `motor_fault_model.pkl`). Neither CWRU (23 features) nor Paderborn (77 features) trained the deployed 8-feature Random Forest.

---

## 11. Motor Management & Passport

- **Motor Registration & ID:** Any unique non-empty string (`1–128` chars, no `/`, `\`, or control chars) registered dynamically via `POST /api/v1/motors`.
- **Passport Metadata Fields (`MotorPassportSchema`):** `motor_type`, `manufacturer`, `power_rating_kw`, `location`, `installation_date`, `approximate_age_years`, `operating_hours`, `initial_condition`, `maintenance_history`, `bearing_replacement_history`, `inspection_approved`, plus `description` and `is_active`. Missing values render transparently as `Unknown / Not provided`.
- **Three Onboarding Modes:**
  1. `NEW_MOTOR` — Fresh installation; still requires explicit `verify_baseline` sign-off after statistical calibration (`CALIBRATION_READY -> VERIFIED_HEALTHY_BASELINE`).
  2. `EXISTING_USED_MOTOR` — Pre-existing unit entering monitoring; requires inspection approval (`PENDING_HEALTH_VERIFICATION`).
  3. `UNKNOWN_CONDITION` — Forces `initial_condition = "UNKNOWN"` and `inspection_approved = False`; operates provisionally under `PENDING_HEALTH_VERIFICATION` until inspected.
- **Motor-Specific Configuration:** Per-motor `vib_std_threshold`, `current_rms_threshold`, `temperature_threshold_c`, and `baseline_min_samples` (`3..500`), stored in `motors.configuration` JSON.
- **Fleet Benefit:** Preserves historical telemetry and audit logs cleanly across decommissioning (`is_active = False`), baseline resets (requiring explicit checkbox opt-in), and engineer handoffs.

---

## 12. System & Sensor Monitoring

- **Data Freshness & Stale Detection (`evaluate_data_freshness`):** Parses UTC timestamp, compares against `datetime.now(timezone.utc)` and user-configured `stale_threshold_s` (`120s` default):
  - `FRESH`: age `<= stale_threshold_s` (`Fresh (Ns ago)`)
  - `STALE`: age `> stale_threshold_s` and not historical replay, formatted compactly (`Stale (15m old)`, `Stale (339d 4h old)`)
  - `HISTORICAL_REPLAY`: `latest_is_historical_replay=True` (`Historical replay (339d 4h ago)`)
  - `FUTURE_TIMESTAMP`: clock skew `> 5s` ahead of UTC now
  - `MISSING`: no readings stored (`No readings received`)
  - `INVALID`: sensor validity failed (`SENSOR_ERROR`)
- **Source Indicators:** Explicitly renders `HARDWARE` vs `SIMULATED` vs `UNKNOWN SOURCE`. Note that `source="HARDWARE"` reflects the client-declared payload field stored by FastAPI rather than cryptographic hardware authentication.
- **Backend Health vs Motor Health:** System & Sensor Monitoring checks API availability (`200 READY` vs `503 NOT_READY`), SQLite connectivity, RF model SHA-256 readiness, shared Isolation Forest fit state, telemetry freshness, and sensor errors — distinct from whether a specific physical motor has mechanical or thermal faults.

---

## 13. Complete Frontend-to-Backend Data Flow

```mermaid
flowchart TB
    P1["Pages 1–8 (dashboard/pages/*.py)"] -->|"HTTP Calls"| C["PredictXAPIClient (dashboard/api_client.py)"]
    C -->|"GET /overview, /motors, /baseline, /latest, /history, /maintenance-events, /health"| R["FastAPI Router (backend/main.py)"]
    C -->|"POST /motors, /readings, /readings/features, /baseline/start, /baseline/verify"| R
    C -->|"PATCH /motors/{id}, /alerts/{reading_id}"| R
    R --> S["PredictXBackendService (backend/services.py)"]
    S --> FE["Feature Extraction & Validation (ml/feature_extraction/*)"]
    S --> RF["MotorFaultPredictor (ml/inference.py)"]
    S --> BL["MotorBaselineManager (ml/baseline.py)"]
    S --> IF["SharedIsolationForestDetector (ml/anomaly_detection.py)"]
    S --> HM["MotorHealthMonitor (ml/health.py)"]
    S --> RK["RiskAssessmentEngine (ml/risk.py)"]
    S --> MR["MotorRepository & ReadingPredictionRepository (backend/repositories.py)"]
    MR --> SQL[("SQLite data/predictx.db")]
    R -->|"Pydantic JSON Response"| C
    C -->|"Parsed Dict / Error Notice"| P1
```

### API Endpoint Mapping (`dashboard/api_client.py` <-> `backend/main.py`)

| HTTP Method & Path | `PredictXAPIClient` Method | Purpose | Pages Using It |
| :--- | :--- | :--- | :--- |
| `GET /api/v1/health` | `check_health()` | API, SQLite, RF model, and Isolation Forest readiness probe | All pages (via `render_sidebar`), Page 6, Page 7, Page 8 |
| `GET /api/v1/overview` | `get_overview()` | Fleet summary counts and per-motor latest status | Page 1, Page 4, Page 8 |
| `GET /api/v1/motors` | `list_motors()` | Paginated registered motor registry | Page 2, Page 3, Page 5, Page 7 |
| `POST /api/v1/motors` | `register_motor()` | Dynamically register motor + threshold/passport config | Page 5, Page 7 |
| `GET /api/v1/motors/{motor_id}` | `get_motor()` | Retrieve full motor metadata & calibration/verification state | Page 2, Page 7 |
| `PATCH /api/v1/motors/{motor_id}` | `update_motor()` | Toggle `is_active`, rename, or update thresholds | Page 7 |
| `POST /api/v1/motors/{motor_id}/readings` | `submit_sensor_reading()` | Ingest raw 150-vib + 500-curr + rpm + temp_c windows | Page 5 (Fault Replay), external hardware/CLI |
| `POST /api/v1/motors/{motor_id}/readings/features` | `submit_feature_reading()` | Ingest manual pre-extracted 8-feature telemetry | Page 5 (Single-Window Manual Simulation) |
| `GET /api/v1/motors/{motor_id}/baseline` | `get_baseline()` | Retrieve Median/MAD/Scale stats & verification state | Page 2, Page 3, Page 4, Page 5, Page 7 |
| `POST /api/v1/motors/{motor_id}/baseline/start` | `start_baseline()` | Start/update calibration with explicit healthy confirmation & optional reset | Page 7 (plus CLI `run_simulation.py`) |
| `POST /api/v1/motors/{motor_id}/baseline/verify` | `verify_baseline()` | Engineer `APPROVE` / `REVIEW_REQUIRED` / `REJECT` decision | Page 3 |
| `GET /api/v1/motors/{motor_id}/latest` | `get_latest_reading()` | Fetch newest reading + prediction (`ORDER BY timestamp DESC`) | Page 2, Page 3, Page 7 |
| `GET /api/v1/motors/{motor_id}/history` | `get_motor_history()`, `fetch_history_records()` | Paginated, time- & source-filtered telemetry history | Page 1, Page 2, Page 3, Page 4, Page 5 |
| `PATCH /api/v1/alerts/{reading_id}` | `update_alert_workflow()` | Persist alert status (`NEW`/`ACKNOWLEDGED`/`UNDER_INSPECTION`/`RESOLVED`) | Page 4 |
| `GET /api/v1/motors/{motor_id}/maintenance-events` | `list_maintenance_events()` | Retrieve append-only maintenance & verification audit events | Page 2, Page 4, Page 7 |

---

## 14. Reusable Frontend Components (`dashboard/`)

- **Entrypoint (`dashboard/app.py`):** Configures `st.set_page_config`, injects SCADA theme (`apply_industrial_theme()`), builds `st.navigation` across all 8 pages.
- **Configuration (`dashboard/config.py`):** Defines `APP_TITLE`, `DEFAULT_BACKEND_URL`, `DEFAULT_STALE_THRESHOLD_SECONDS` (`120`), `REFRESH_OPTIONS_SECONDS` (min `5s` cadence), `THEME_COLORS`, `RISK_ORDER`, `VIEW_MODE_ENGINEER` / `VIEW_MODE_TECHNICAL`, and `PLANNED_ESP32_SENSOR_STACK`.
- **HTTP Client (`dashboard/api_client.py`):** `PredictXAPIClient` + typed errors (`APIClientError`, `BackendConnectionError`, `BackendHTTPError`, `HealthCheckResult`), strictly HTTP-only.
- **Components (`dashboard/components/`):**
  - `sidebar.py`: `render_sidebar()` — View mode selector, FastAPI URL & timeout inputs, live `/health` probe, Refresh Now / auto-refresh selector (every page).
  - `status_indicators.py`: `apply_industrial_theme()`, `render_page_header()`, `render_metric_card()`, `render_empty_state()`, `render_ai_vs_confirmed_notice()`, `render_backend_error()`, `risk_badge_html()`, `status_badge_html()`, `verification_badge_html()`, `source_badge_html()`, `evaluate_data_freshness()`, `sensor_reliability_badge_html()`, `describe_motor_condition_plain_english()`.
  - `motor_cards.py`: `render_motor_cards()` — Fleet overview motor card grid with navigation buttons (Page 1).
  - `passport.py`: `render_calibration_progress()` (Pages 3, 7), `render_motor_passport()` (Page 7), `render_abnormality_explanation()` (Pages 2, 5).
  - `alerts.py`: `render_alert_card()` (Page 4), `render_maintenance_action_card()` (Pages 2, 4, 7).
  - `benchmarks.py`: `render_cwru_benchmark_tab()`, `render_paderborn_benchmark_tab()`, `render_main_model_tab()`, `render_benchmark_limitations_box()` (Page 6).
  - `charts.py`: `history_records_to_dataframe()` and 16 Plotly chart builders (`build_fleet_risk_chart`, `build_condition_distribution_chart`, `build_temperature_chart`, `build_current_chart`, `build_vibration_chart`, `build_rpm_chart`, `build_health_trend_chart`, `build_risk_trend_chart`, `build_fault_occurrence_chart`, `build_class_probabilities_chart`, `build_sensor_comparison_chart`, `build_simulation_gauges_chart`, `build_baseline_comparison_chart`, `build_benchmark_metrics_chart`, `build_confusion_matrix_chart`, `build_fault_replay_trend_chart`).

---

## 15. Frontend User Workflows

```mermaid
flowchart LR
    W1["1. Onboard Motor (Page 7)"] --> W2["2. Collect 20 Healthy Samples"]
    W2 --> W3["3. Baseline Verification (Page 3)"]
    W3 --> W4["4. Monitor Fleet (Page 1)"]
    W4 --> W5["5. Investigate Alert (Page 2)"]
    W5 --> W6["6. Triage & Save Action (Page 4)"]
```

1. **Registering a New Motor:** Open Page 7 -> *Smart Motor Onboarding* -> Select `Mode 1 · New Motor` -> Fill ID/name/optional passport fields -> Submit (**POST `/api/v1/motors`**) -> Motor starts in `NOT_CALIBRATED`.
2. **Onboarding an Existing / Unknown Motor:** Same wizard on Page 7 selecting `Mode 2 · Existing / Used Motor` or `Mode 3 · Unknown Condition` -> Enforces `PENDING_HEALTH_VERIFICATION` until manual inspection approval.
3. **Calibrating a Motor Baseline:** Submit >=20 healthy `NORMAL` calibration windows via Page 7 calibration start, API `/baseline/start`, or CLI initial calibration (`COLLECTING_SAMPLES -> CALIBRATION_READY` or `PENDING_HEALTH_VERIFICATION`, computing Median/MAD stats).
4. **Verifying a Healthy Baseline:** Open Page 3 -> Inspect Median/MAD/Scale table and baseline comparison bands -> Select `APPROVE`, check *I confirm physical inspection...*, enter reviewer & notes -> Submit (**POST `/baseline/verify`**) -> Transitions to `VERIFIED_HEALTHY_BASELINE`.
5. **Viewing Fleet Health:** Open Page 1 -> Inspect 8 KPI counters, apply risk/active filters, inspect Motor Cards and Health Trend lines.
6. **Investigating an Abnormal Motor:** Click **View Motor** on a card -> Page 2 opens that motor -> Compare Random Forest vote share, Safety Override, Final Status, Anomaly Detection, plain-English evidence, and zoomed `Last hour` charts.
7. **Running Manual Simulation:** Open Page 5 -> Choose Motor ID (or custom ID) & Preset -> Edit 8 features if desired -> Click **Run AI Prediction** -> Inspect separated 7-card response and simulation history.
8. **Running Fault Scenario Replay:** Open Page 5 -> *Fault Scenario Replay* tab -> Pick progression (`Unbalance -> Overcurrent`, `Overheat Ramp`, or `Unknown Compound`), select `Current UTC` or `Historical Replay`, click **Run Fault Scenario Replay** -> Inspect step-by-step confirmation/risk escalation.
9. **Viewing & Acting on Maintenance Recommendations:** Open Page 4 -> Filter `HIGH`/`MEDIUM` open alerts -> Expand evidence -> Update Workflow Status, Engineer, Notes -> Click **Save Action State** (**PATCH `/alerts/{reading_id}`**).
10. **Reviewing Model Benchmarks:** Open Page 6 -> Inspect CWRU (`Tab A`), Paderborn (`Tab B`), and Deployed 8-Feature Model (`Tab C`) along with explicit disclosure notes.

---

## 16. Real Hardware Integration Readiness

### Planned Hardware Pipeline (Not Yet Connected)
`Physical Sensors -> ESP32-S3 Microcontroller -> Wi-Fi HTTP POST -> FastAPI Backend -> AI Engine -> SQLite -> Streamlit Dashboard`

| Planned Component (`PLANNED_ESP32_SENSOR_STACK`) | Target Sampling / Protocol | Target Role |
| :--- | :--- | :--- |
| **MPU6050 (3-Axis Accelerometer)** | `100 Hz` (~150-sample window) | Tri-axial acceleration keeping ~9.81 m/s² gravity magnitude |
| **MLX90614 (IR Temperature Sensor)** | 1 scalar reading per window (`°C`) | Non-contact motor housing surface temperature |
| **ACS37800 (Current / Power Sensor)** | `500`-sample rectified window (`0.05 A` deadband) | RMS/mean/std phase current monitoring |
| **Hall-Effect RPM Sensor** | Scalar RPM (backend applies `0.7*prev + 0.3*raw` EMA) | Rotational speed and stopped-state (`< 100 RPM`) detection |
| **ESP32-S3 Wi-Fi Gateway** | Configurable periodic batch HTTP POST (~`2 s` target, **not** per 100 Hz sample) | Buffers sensor windows and transmits `source="HARDWARE"` payloads |

### Clear Implementation Status
- **Implemented in Software:** FastAPI ingestion schemas & routes (`/readings` for raw arrays and `/readings/features` for edge-extracted 8 features), `source="HARDWARE"` vs `"SIMULATED"` declared-source persistence and UI badges (without device-level cryptographic authentication), freshness/stale detection, DS18B20-style `-127.0 °C` disconnect sentinel rejection (`validate_temperature()`), per-motor baselines, ML inference, and HTTP contract documentation (`docs/hardware/HARDWARE_INTEGRATION_GUIDE.md`, Page 8).
- **Planned / Not Connected:** Physical ESP32-S3 firmware deployment, real Wi-Fi gateway device provisioning, and physical sensor wiring (including `MLX90614` I²C disconnect/fault-code mapping, which is **not implemented** in software yet).
- **Requires Physical Bench Validation Before Production:** Hardware-specific disconnect/error mapping (such as MLX90614 IR fault flags vs DS18B20 `-127 °C`), threshold re-calibration (`vib_std_threshold`, `current_rms_threshold`, `temperature_threshold_c`), hardware current scaling relative to the `0.25 A` bench model, EMI/noise verification, device authentication, and sustained sampling cadence validation on target motors.

---

## 17. Important Terminology Glossary

- **Predictive Maintenance:** Monitoring equipment condition continuously to schedule maintenance before unexpected breakdown instead of reacting after failure or servicing on rigid fixed calendars.
- **Condition Monitoring:** Measuring physical signals such as vibration, electrical current, temperature, and speed to track machine operating state.
- **Vibration RMS (`vib_rms`):** Root Mean Square (`sqrt(mean(x^2))`) measuring total vibration signal energy, retaining ~`9.81 m/s²` static gravity in this system's accelerometer magnitude.
- **Standard Deviation (`vib_std`, `current_std`):** Measure of dynamic fluctuation around the window mean (`vib_std` captures oscillatory rotor unbalance/looseness independent of static gravity offset).
- **Median:** Middle value of a sorted set of healthy calibration windows; resists single-window spikes better than an arithmetic average.
- **Median Absolute Deviation (MAD):** Median distance of healthy samples from the Median (`median(|x - median|)`), scaled by `1.4826` (with documented minimum floors) to measure normal operating variation robustly.
- **Random Forest Prediction & Ensemble Confidence (`predict_proba`):** Ensemble classification across 100 decision trees (`motor_fault_model.pkl`) outputting one of 5 classes; `confidence` is `max(predict_proba)` — the maximum ensemble class probability averaged across trees (**not** literal discrete individual tree vote counts and **not** a calibrated failure probability).
- **Isolation Forest Anomaly Score:** Unsupervised baseline-deviation indicator computed on normalized features `(x - median) / scale`; scores `> 0.0` flag `ANOMALY` (unusual behaviour relative to that motor's baseline, not automatically a known fault).
- **Safety Override:** Hard deterministic firmware/backend rule forcing `OVERHEAT` (`>= 60 °C` default) or `OVERCURRENT` (`>= 0.25 A` default) immediately when safety limits are exceeded, even if ML tree votes point elsewhere.
- **3-Window Confirmation:** Anti-noise filter requiring 3 consecutive abnormal RF predictions (without Safety Override) before confirming a fault in `final_status`.
- **Health Index & Maintenance Score:** EMA-smoothed (`0.3 * raw + 0.7 * prev`) `0–100` condition indicator and rescaled maintenance score; strictly condition triage indicators, **not Remaining Useful Life (RUL)**.
- **Risk Score (`LOW` / `MEDIUM` / `HIGH`):** Transparent rule-based `0–100` operational priority score combining health deficit, fault status, anomaly score, and sensor validity.
- **Statistical Calibration (`READY`) vs Healthy Verification (`VERIFIED_HEALTHY_BASELINE`):** Collecting `>= 20` healthy-format samples completes statistical center/scale computation (`CALIBRATION_READY` / `PENDING_HEALTH_VERIFICATION`), whereas `VERIFIED_HEALTHY_BASELINE` is granted **only** after explicit engineer approval confirms the physical machine is healthy.
- **Historical Replay (`historical_replay`):** Synthetic simulation windows stamped at a past reference timestamp (`2026-01-01`) for offline timeline demonstrations, tagged explicitly so they are never mistaken for live or stale current telemetry.


---

## 18. Team Presentation Guide

### 30-Second Summary of Each Frontend Page
1. **Operations Overview:** Our live command center. It shows 8 fleet KPI cards (separating genuinely healthy motors, low-risk motors, verified baselines, active calibrations, stale readings, and alerts), clickable per-motor monitoring cards, and fleet health trends.
2. **Motor Explorer:** Our single-motor diagnostic microscope. Clicking any motor opens all 7 separated outputs—Random Forest prediction (`max(predict_proba)`), Isolation Forest anomaly score, Safety Override trigger, Final Runtime Status, Health Index, Maintenance Score, Risk Score—plus plain-English evidence and time-filtered telemetry trends.
3. **Health & Baseline:** Explains *what normal looks like for that specific motor*. It separates statistical sample collection (`20` samples -> Median/MAD) from human engineer verification (`APPROVE` -> `VERIFIED_HEALTHY_BASELINE`) and overlays current readings against healthy `±2×scale` reference bands.
4. **Alerts & Maintenance:** Prioritized maintenance queue sorting `HIGH` risk alerts first, explaining why each alert fired, and saving persistent workflow states (`NEW -> ACKNOWLEDGED -> UNDER_INSPECTION -> RESOLVED`), assigned engineer, and inspection notes to SQLite.
5. **Simulation Lab:** Safe synthetic sandbox (`source=SIMULATED`) allowing both manual 8-feature testing (with presets and `CUSTOM_MANUAL` audit tagging) and multi-window Fault Scenario Replay (`Current UTC` or `Historical Replay`) through the live backend API.
6. **Model Benchmark Lab:** Separates research dataset benchmarks (CWRU 23 features, Paderborn 77 features) from our deployed 8-feature Random Forest model, explicitly disclosing specimen limits and provenance (`833` real benchtop vectors, `synthetic_augmentation_used: False`).
7. **Motor Management & Passport:** Asset onboarding and lifecycle controller. Supports Mode 1 (New), Mode 2 (Used/Existing), and Mode 3 (Unknown Condition) motors with metadata passports, active/inactive toggles, and opt-in baseline reset protection.
8. **System & Sensor Monitoring:** Telemetry trustworthiness page tracking backend `/health`, `SIMULATED` vs `HARDWARE` provenance, configurable stale thresholds, and our planned (not-yet-connected) ESP32-S3 hardware HTTP contract.

### Five-Minute Project Presentation Script

- **[0:00 – 0:45] Introduction & Architecture:**
  *"PredictX AI is an industrial motor health monitoring and predictive maintenance platform built on a strict three-tier design: a **Streamlit frontend** (`dashboard/`) that renders interactive industrial visuals, a **FastAPI backend** (`backend/`) backed by **SQLite**, and a **multi-stage AI & safety engine** (`ml/`) combining a pretrained 8-feature Random Forest, per-motor robust baselines, an Isolation Forest anomaly detector, and deterministic safety overrides. Notice that Streamlit never touches SQLite or runs ML locally—every view communicates strictly over HTTP."*
- **[0:45 – 1:45] Operations Overview & Honesty Controls (Page 1 & Page 8):**
  *"On **Operations Overview**, we deliberately separate counters that other dashboards conflate: **Healthy Motors** vs **Low-Risk Motors** (so an anomaly-watch motor isn't mislabeled healthy), **Verified Baselines** vs **Undergoing Calibration**, and **Stale Readings**. Switching to **System & Sensor Monitoring**, the UI explicitly flags `SIMULATED` sources and discloses that physical ESP32-S3 hardware is planned—not connected."*
- **[1:45 – 3:00] Onboarding, Baseline Separation & Verification (Page 7 & Page 3):**
  *"In **Motor Management & Passport**, new, used, or unknown-condition motors can be onboarded dynamically without fixed motor limits. Collecting 20 calibration samples computes Median and MAD statistics (`CALIBRATION_READY` or `PENDING_HEALTH_VERIFICATION`), **but never auto-verifies the motor as healthy**. An engineer must review the baseline bands in **Health & Baseline** and click `APPROVE` with physical inspection confirmation."*
- **[3:00 – 4:15] Live Simulation & Explainable Diagnostics (Page 5, Page 2, Page 4):**
  *"In **Simulation Lab**, we can test single feature vectors or run a multi-step **Fault Scenario Replay**. Submitting a high current or unbalance vibration flows through FastAPI to SQLite. Opening **Motor Explorer**, the operator sees each decision layer separately: Random Forest ensemble class probability, Isolation Forest anomaly score, deterministic Safety Override, Final Runtime Status, EMA Health Index, and plain-English reasoning—then triages the alert persistently in **Alerts & Maintenance**."*
- **[4:15 – 5:00] Scientific Integrity & Closing (Page 6):**
  *"Finally, **Model Benchmark Lab** keeps public CWRU and Paderborn evaluations strictly separate from our deployed 8-feature Random Forest (`model_manifest.json`), openly noting dataset limits so we never overclaim model accuracy."*

### How to Explain Frontend vs Backend vs AI Engine
- **Frontend (`dashboard/`):** "The glass cockpit." Displays gauges, badges, trends, and forms, and sends HTTP requests (`PredictXAPIClient`). Contains zero database drivers and zero `.pkl` files.
- **Backend (`backend/`):** "The traffic controller & ledger." Validates incoming telemetry (`Pydantic`), orchestrates per-motor state (`PredictXBackendService`), persists every reading/prediction/workflow transactionally in SQLite (`data/predictx.db`), and serves JSON endpoints.
- **AI & Safety Engine (`ml/`):** "The diagnostic brain + hard circuit breaker." Extracts 8 physical features, runs `RandomForestClassifier` inference, normalizes deviations per motor via Median/MAD for `SharedIsolationForestDetector`, enforces deterministic `OVERHEAT`/`OVERCURRENT` Safety Overrides, smooths Health Index via EMA, and computes triage Risk Score.

### Step-by-Step Live Demo Workflow
1. Open **Operations Overview** -> verify backend `READY` in sidebar -> switch sidebar between `Engineer View` and `Technical View`.
2. Open **Motor Management & Passport** -> onboard a test motor (`Mode 2 · Existing Used Motor`, ID e.g. `demo_pump_01`).
3. Open **Simulation Lab** -> select `demo_pump_01`, switch to **Fault Scenario Replay**, pick `Normal -> Thermal Overheat Ramp`, leave `Current UTC (Live Simulation)` active -> click **Run Fault Scenario Replay**.
4. Open **Motor Explorer** -> select `demo_pump_01` -> show separated **Random Forest Prediction**, **Safety Override: TRIGGERED (OVERHEAT)**, **Health Index**, and Plotly trend charts.
5. Open **Alerts & Maintenance** -> save a persistent workflow action (`UNDER_INSPECTION`, engineer name, notes) -> refresh page to prove SQLite persistence.

### Critical Points Presenters Must NEVER Overclaim
- Do **not** claim physical ESP32-S3, MPU6050, MLX90614, ACS37800, or Hall sensors are physically wired or live-streaming right now.
- Do **not** present **Risk Score** (`0–100`) or `max(predict_proba)` confidence as calibrated probability of motor failure.
- Do **not** present **Health Index** or **Maintenance Score** (`0–100`) as Remaining Useful Life (RUL) or hours to failure.
- Do **not** claim CWRU (23 features) or Paderborn (77 features, `100%` CV across 3 bearings) accuracy represents live accuracy of the deployed 8-feature Random Forest.
- Do **not** claim `20` calibration samples prove physical motor health without engineer inspection (`verify_baseline`), nor claim `source="HARDWARE"` cryptographically authenticates a device.

---

## 19. Teammate Questions and Answers

1. **Q: Why was Streamlit selected instead of React or Angular?**  
   **A:** Our entire ML pipeline, Pydantic schemas, and Plotly charts are in Python 3.12. Streamlit lets the team build an 8-page multipage SCADA UI, dark-mode Plotly dashboards, and controlled HTTP polling directly in Python without maintaining a separate Node/React build pipeline.

2. **Q: Why is FastAPI used between Streamlit and SQLite/ML?**  
   **A:** FastAPI enforces strict `Pydantic` input validation, shares one loaded Random Forest model (`motor_fault_model.pkl`) safely in memory across requests, exposes a clean REST contract that future hardware gateways (like an ESP32-S3) can POST to directly, and keeps Streamlit stateless regarding business logic.

3. **Q: Why is SQLite used instead of PostgreSQL/MySQL?**  
   **A:** SQLite (`data/predictx.db`) provides zero-configuration, file-based, ACID-transactional persistence (`backend/database.py`) that runs identically across local developer laptops and offline test suites while still enforcing foreign keys and check constraints.

4. **Q: Why does the Streamlit frontend never access SQLite directly?**  
   **A:** Direct UI-to-DB reads/writes would bypass Pydantic validation, risk write locks alongside FastAPI transactions, duplicate state restoration logic, and break our API-first architecture required for external sensor ingestion.

5. **Q: How do the eight pages share context cleanly?**  
   **A:** `dashboard/app.py` registers all 8 pages via `st.navigation`, `render_sidebar()` synchronizes global settings (`backend_url`, `request_timeout_s`, `view_mode`, `refresh_label`) in `st.session_state`, and navigation buttons pass `st.session_state["selected_motor_id"]` before calling `st.switch_page()`.

6. **Q: How does data travel when a user clicks *Run AI Prediction* in Simulation Lab?**  
   **A:** Widget inputs are validated -> packaged into JSON -> sent by `PredictXAPIClient.submit_feature_reading()` via `HTTP POST /api/v1/motors/{id}/readings/features` -> validated by FastAPI (`FeatureReadingCreateRequest`) -> evaluated by `PredictXBackendService.process_feature_reading()` across RF, Health/Safety, Isolation Forest, and Risk -> atomically saved to SQLite `readings` + `predictions` -> returned as JSON (`ReadingAnalysisResponse`) to render cards and charts.

7. **Q: How does the Random Forest predict motor faults?**  
   **A:** `MotorFaultPredictor.predict_from_features()` (`ml/inference.py`) builds a 1-row DataFrame matching `RF_FEATURE_NAMES` (`vib_rms`, `vib_mean`, `vib_std`, `current_rms`, `current_mean`, `current_std`, `rpm`, `temp_C`) and calls `RandomForestClassifier.predict()` across 100 pretrained decision trees to classify into `NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, or `UNBALANCE`.

8. **Q: What does the Isolation Forest do differently from the Random Forest?**  
   **A:** Random Forest only classifies the 5 known training patterns. `SharedIsolationForestDetector` (`ml/anomaly_detection.py`) is unsupervised: it takes each motor's `(x - median) / scale` normalized deviations and flags unfamiliar operating shifts (`anomaly_status = "ANOMALY"` when negated `decision_function > 0.0`), even for compound or unknown regimes.

9. **Q: What does Random Forest "confidence" actually mean mathematically?**  
   **A:** In `ml/inference.py`, `confidence` equals `float(np.max(estimator.predict_proba(frame)[0]))` — the **maximum ensemble class probability** averaged across the 100 trees in scikit-learn. It is **not** a count of discrete hard tree votes, **not** calibrated failure probability, and never applies to deterministic Safety Overrides.

10. **Q: What does a Safety Override do, and why can its result differ from the Random Forest prediction?**  
    **A:** In `ml/health.py` (`update_fault_state()`), if `temp_C >= temperature_threshold_c` (`60.0 °C` default) or `current_rms >= current_rms_threshold` (`0.25 A` default), the deterministic safety rule **immediately** forces `final_status` to `OVERHEAT` or `OVERCURRENT` (`safety_override_triggered = True`). It acts as a hard circuit breaker even when RF probabilities lean toward another class like `UNBALANCE`.

11. **Q: Why is three-window confirmation (`3/3`) used?**  
    **A:** Single-window vibrations can spike momentarily from benign transient bumps. Without a hard Safety Override, `update_fault_state()` requires **3 consecutive** windows predicting the same non-`NORMAL`/`STOPPED` class before flipping `final_status` to that fault (`ABNORMAL_CONFIRM_COUNT = 3`), preventing alert chatter.

12. **Q: How is Health Index calculated?**  
    **A:** `compute_motor_health()` (`ml/health.py`) computes stress deficits when `vib_std / vib_thresh > 0.6`, `current_rms / curr_thresh > 0.6`, or `temp_C / temp_thresh > 0.7`, subtracts total stress from `100.0` (`raw_health`), and applies an Exponential Moving Average (`0.3 * raw_health + 0.7 * previous_health`) clamped to `[0.0, 100.0]`.

13. **Q: Why is Health Index NOT Remaining Useful Life (RUL)?**  
    **A:** Health Index and Maintenance Score are instantaneous/EMA condition indicators measured relative to static threshold ratios. PredictX AI has no degradation run-to-failure physics model or operating-hours survival curve trained for motor RUL estimation.

14. **Q: How do motor-specific baselines work, and why are they independent per motor?**  
    **A:** A high-speed blower (`1480 RPM`) and low-speed pump (`1150 RPM`) have completely different healthy vibration and current signatures. `MotorBaselineManager` maintains separate `MotorBaselineStats` (`median`, `MAD`, `scale`) per `motor_id`, normalizing `(x - median) / scale` independently before passing deviations to the shared Isolation Forest.

15. **Q: Why use Median and Median Absolute Deviation (MAD) instead of Mean and Standard Deviation?**  
    **A:** Mean and std are heavily skewed by a single outlier spike during calibration. Median and `scale = max(1.4826 * MAD, floor)` remain stable against isolated spikes and avoid zero-division via `MIN_FEATURE_SCALE` floors (`ml/baseline.py`).

16. **Q: Why are 20 calibration samples required by default?**  
    **A:** `DEFAULT_MIN_CALIBRATION_SAMPLES = 20` (`~30 s` at `1.5 s` window step) balances collecting enough healthy windows for stable Median/MAD estimates without overly delaying motor commissioning (configurable `3..500` per motor).

17. **Q: Why is engineer verification required even after 20 samples finish?**  
    **A:** Completing `20/20` windows only proves statistical sample count (`CALIBRATION_READY` or `PENDING_HEALTH_VERIFICATION`). A used or legacy motor running abnormally could emit 20 self-consistent faulty windows, so explicit human inspection (`POST /baseline/verify` with `healthy_condition_confirmed=True`) is required for `VERIFIED_HEALTHY_BASELINE`.

18. **Q: How does simulation work, and does it ever alter existing baselines?**  
    **A:** `simulator/` synthesizes realistic 150-vib + 500-current waveforms or 8-feature presets (`source="SIMULATED"`). Ordinary CLI (`scripts/run_simulation.py`) and Simulation Lab runs **append** readings while preserving existing baselines; resetting baselines requires explicit `--reset-baselines` CLI opt-in or checking the reset box in Page 7.

19. **Q: Are physical sensors connected to this system right now?**  
    **A:** **No.** No ESP32-S3, MPU6050, MLX90614, ACS37800, or Hall sensor is physically connected in this deployment. All current data is simulated (`source="SIMULATED"`). Even `source="HARDWARE"` in the API is currently a client-declared string without cryptographic device authentication.

20. **Q: How are alert triage workflows stored?**  
    **A:** Saving an alert action on Page 4 sends `PATCH /api/v1/alerts/{reading_id}` -> updates `alert_workflows` (`workflow_status`, `assigned_engineer`, `action_notes`, `updated_at`) and inserts an audit log row in `maintenance_events` inside `data/predictx.db`.

21. **Q: What do the CWRU and Paderborn benchmarks demonstrate?**  
    **A:** They verify that our signal-processing (`ml/datasets/`, `ml/feature_extraction/`) and leakage-guarded CV pipelines (`ml/benchmarks.py`) work cleanly on public high-frequency bearing (`12 kHz` CWRU, 23 features) and multi-rate (`64 kHz`/`4 kHz`/`1 Hz` Paderborn, 77 features) datasets.

22. **Q: Why cannot CWRU/Paderborn benchmark accuracy (e.g., 100%) be presented as deployed model accuracy?**  
    **A:** Three reasons: (1) those offline models use 23 or 77 features from high-frequency lab rigs—completely different from our deployed 8-feature bench model; (2) the CWRU/Paderborn scripts did **not** train `motor_fault_model.pkl`; and (3) Paderborn's subset has only **3 physical bearing specimens (`K001`, `KA01`, `KI01`)** grouped by `recording_id`, meaning recordings from the same physical bearing appear in both training and test folds.

23. **Q: What happens in the frontend if the FastAPI backend is offline or its model is missing (HTTP 503)?**  
    **A:** `PredictXAPIClient` catches `httpx` connection/timeout errors (`BackendConnectionError`) and HTTP `503` responses (`check_health()`). Pages call `render_backend_error()` showing an explicit `Backend Offline` or `HTTP 503 MODEL_NOT_READY` alert + launch command—never displaying fabricated predictions or mock data.

24. **Q: How does the system handle stale timestamps vs historical replay timestamps?**  
    **A:** `evaluate_data_freshness()` (`status_indicators.py`) compares UTC reading timestamps against `stale_threshold_s` (`120 s` default). Old non-replay readings display `STALE · <age>` (`339d 4h old`) and increment **Stale Readings**, while readings flagged `historical_replay=True` display a purple `HISTORICAL REPLAY` badge separately and do not overwrite newer live readings in `latest` queries.

25. **Q: What does future real ESP32-S3 hardware integration still require?**  
    **A:** Writing/flashing embedded ESP32-S3 Wi-Fi batch HTTP client firmware, verifying sensor scaling (including calibrating current thresholds vs the `0.25 A` bench model and mapping **MLX90614** I²C fault/disconnect handling, which differs from the DS18B20 `-127 °C` convention), authenticating `source="HARDWARE"` senders, and bench testing real motors.

---

## 20. File-by-File Frontend Reference

Exact inventory of every Python file present in `dashboard/` (verified from filesystem):

### Top-Level Dashboard Modules
| File | Responsibility | Key Exports / Functions |
| :--- | :--- | :--- |
| `dashboard/__init__.py` | Marks `dashboard` as an importable Python package | — |
| `dashboard/app.py` | Streamlit multipage application entrypoint & theme initializer | `main()` (`st.set_page_config`, `apply_industrial_theme()`, `st.navigation`, `nav.run()`) |
| `dashboard/config.py` | Centralized constants, dark SCADA color tokens, view modes, refresh options, and planned ESP32 specs | `APP_TITLE`, `DEFAULT_BACKEND_URL`, `DEFAULT_TIMEOUT_SECONDS`, `DEFAULT_STALE_THRESHOLD_SECONDS`, `REFRESH_OPTIONS_SECONDS`, `THEME_COLORS`, `RISK_ORDER`, `PLANNED_ESP32_SENSOR_STACK`, `DashboardConfig` |
| `dashboard/api_client.py` | Synchronous HTTP client (`httpx`) communicating with FastAPI `/api/v1/*` | `APIClientError`, `BackendConnectionError`, `BackendHTTPError`, `HealthCheckResult`, `PredictXAPIClient` (`check_health`, `get_overview`, `list_motors`, `get_motor`, `register_motor`, `update_motor`, `get_baseline`, `start_baseline`, `verify_baseline`, `get_latest_reading`, `submit_sensor_reading`, `submit_feature_reading`, `update_alert_workflow`, `list_maintenance_events`, `get_motor_history`, `fetch_history_records`) |

### Pages (`dashboard/pages/`)
| File | Sidebar Title | Primary Data Calls (`PredictXAPIClient`) |
| :--- | :--- | :--- |
| `dashboard/pages/1_Operations_Overview.py` | Operations Overview *(default)* | `get_overview()`, `get_motor_history()` |
| `dashboard/pages/2_Motor_Explorer.py` | Motor Explorer | `list_motors()`, `get_motor()`, `get_baseline()`, `get_latest_reading()`, `list_maintenance_events()`, `fetch_history_records()` |
| `dashboard/pages/3_Health_and_Baseline.py` | Health & Baseline | `list_motors()`, `get_baseline()`, `get_latest_reading()`, `fetch_history_records()`, `verify_baseline()` |
| `dashboard/pages/4_Alerts_and_Maintenance.py` | Alerts & Maintenance | `get_overview()`, `get_baseline()`, `get_motor_history()`, `update_alert_workflow()`, `list_maintenance_events()` |
| `dashboard/pages/5_Simulation_Lab.py` | Simulation Lab | `list_motors()`, `register_motor()`, `submit_feature_reading()`, `submit_sensor_reading()`, `get_baseline()`, `get_motor_history()` |
| `dashboard/pages/6_Model_Benchmark_Lab.py` | Model Benchmark Lab | `check_health()` (plus static historical summaries in `benchmarks.py` & `model_manifest.json`) |
| `dashboard/pages/7_Motor_Management_Passport.py` | Motor Management & Passport | `check_health()`, `register_motor()`, `list_motors()`, `get_motor()`, `get_baseline()`, `get_latest_reading()`, `list_maintenance_events()`, `update_motor()`, `start_baseline()` |
| `dashboard/pages/8_System_and_Sensor_Monitoring.py` | System & Sensor Monitoring | `check_health()`, `get_overview()` |

### Reusable Components (`dashboard/components/`)
| File | Key Functions / Purpose | Pages Importing / Using It |
| :--- | :--- | :--- |
| `dashboard/components/__init__.py` | Re-exports component functions across `dashboard.components` | Package convenience exports |
| `dashboard/components/sidebar.py` | `render_sidebar()` — View mode radio, backend URL/timeout config, `/health` status widget, refresh cadence | Pages 1, 2, 3, 4, 5, 6, 7, 8 |
| `dashboard/components/status_indicators.py` | `apply_industrial_theme()`, `render_page_header()`, `render_metric_card()`, `render_empty_state()`, `render_ai_vs_confirmed_notice()`, `render_backend_error()`, badge HTML helpers, `evaluate_data_freshness()`, `describe_motor_condition_plain_english()` | `app.py` + Pages 1–8 (shared UI/freshness utilities) |
| `dashboard/components/motor_cards.py` | `render_motor_cards()`, `_render_single_card()` — 3-column fleet monitoring cards with `View Motor` navigation | Page 1 (`1_Operations_Overview.py`) |
| `dashboard/components/passport.py` | `render_calibration_progress()`, `render_motor_passport()`, `render_abnormality_explanation()` | Pages 2, 3, 5, 7 (plus imported helper patterns) |
| `dashboard/components/alerts.py` | `WORKFLOW_STATES`, `WORKFLOW_LABELS`, `render_alert_card()`, `render_maintenance_action_card()` | Pages 2, 4, 7 |
| `dashboard/components/benchmarks.py` | `load_deployed_model_manifest()`, `get_reported_cwru_benchmark()`, `get_reported_paderborn_benchmark()`, `render_benchmark_limitations_box()`, `render_cwru_benchmark_tab()`, `render_paderborn_benchmark_tab()`, `render_main_model_tab()` | Page 6 (`6_Model_Benchmark_Lab.py`) |
| `dashboard/components/charts.py` | `history_records_to_dataframe()` and 16 Plotly builders (`build_fleet_risk_chart`, `build_condition_distribution_chart`, `build_temperature_chart`, `build_current_chart`, `build_vibration_chart`, `build_rpm_chart`, `build_health_trend_chart`, `build_risk_trend_chart`, `build_fault_occurrence_chart`, `build_class_probabilities_chart`, `build_sensor_comparison_chart`, `build_simulation_gauges_chart`, `build_baseline_comparison_chart`, `build_benchmark_metrics_chart`, `build_confusion_matrix_chart`, `build_fault_replay_trend_chart`) | Pages 1, 2, 3, 5, 6 (via `benchmarks.py`) |

### Application Startup & Communication Summary
1. Start FastAPI backend first: `.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000` (loads verified `motor_fault_model.pkl`, restores SQLite motor states/baselines, fits shared Isolation Forest).
2. Start Streamlit frontend: `.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py`.
3. Every page loads `render_sidebar()`, constructs `PredictXAPIClient(base_url, timeout_seconds)`, probes `GET /api/v1/health`, and executes all telemetry/workflow reads and writes via HTTP JSON against FastAPI (`@st.fragment(run_every=refresh_seconds)` for controlled periodic refresh on live pages).

---

## Final Documentation Verification Checklist

| Item / Subsystem | Verification Status | Evidence Source Inspected |
| :--- | :---: | :--- |
| Exact `dashboard/` file inventory (20 `.py` files) | **VERIFIED** | Filesystem scan + direct reads of `app.py`, `config.py`, `api_client.py`, `pages/1..8`, `components/*` |
| All FastAPI routes (`GET`/`POST`/`PATCH` `/api/v1/*`) & `PredictXAPIClient` methods | **VERIFIED** | `backend/main.py` & `dashboard/api_client.py` |
| Operations Overview 8 KPI formulas & separation rules | **VERIFIED** | `backend/services.py` (`get_overview()`) & `dashboard/pages/1_Operations_Overview.py` |
| `RandomForestClassifier` confidence = `max(predict_proba)` | **VERIFIED** | `ml/inference.py` (`predict_from_features()`) |
| Calibration vs verification states (`6` canonical states + legacy handling) | **VERIFIED** | `backend/schemas.py`, `backend/services.py` (`_resolve_verification_status`) |
| `temp_C` bounds `[-55, 125]` & DS18B20 `-127.0` sentinel vs MLX90614 unverified status | **VERIFIED** | `ml/feature_extraction/motor_features.py`, `dashboard/config.py` |
| Pretrained model provenance (`919` raw / `833` real vectors, `synthetic_augmentation_used: False`) | **VERIFIED** | `model_manifest.json`, `models/pretrained/ATTRIBUTION.md`, `docs/reports/MODEL_AUDIT.md`, `docs/benchmark-reports/STEP2_REPORT.md` |
| Declared `source="HARDWARE"` (no cryptographic device auth) & physical sensors NOT connected | **VERIFIED** | `backend/schemas.py`, `backend/main.py`, `dashboard/pages/8_System_and_Sensor_Monitoring.py` |
| Paderborn 3-specimen (`K001`, `KA01`, `KI01`) `recording_id` CV overlap caveat | **VERIFIED** | `docs/benchmark-reports/STEP4C_REPORT.md` & `dashboard/components/benchmarks.py` |
| Live ESP32-S3 hardware connection, MLX90614 I²C faults, & production current scaling | **NOT IMPLEMENTED / UNVERIFIED** | Explicitly marked planned / requiring physical bench validation |
