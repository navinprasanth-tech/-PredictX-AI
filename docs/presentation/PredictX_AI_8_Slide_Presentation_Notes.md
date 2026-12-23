# PredictX AI — 8-Slide Final Evaluation Presenter Notes

**Presentation File:** [`PredictX_AI_Final_Evaluation_8_Slides.pptx`](PredictX_AI_Final_Evaluation_8_Slides.pptx)  
**Project:** PREDICTX AI – Rotating Machinery Predictive Maintenance and Diagnostics Platform  
**Team ID:** 07 | **Institution:** Bannari Amman Institute of Technology  
**Recommended Total Presentation Time:** 6–8 minutes (approx. 45–60 seconds per slide) + Q&A

> **Golden Presentation Rule for All Speakers:** Keep statements honest, evidence-backed, and simple. Always distinguish clearly between **(1)** the verified software proof of concept running on synthetic data today, **(2)** the pretrained MIT-licensed Random Forest model integrated into our platform, **(3)** offline public benchmark experiments (CWRU and Paderborn), and **(4)** planned physical ESP32-S3 hardware integration (not yet assembled or field-tested). Do **not** claim Remaining Useful Life (RUL), failure-prevention guarantees, or costs.

---

## Slide 1 — Introducing PredictX AI *(~35 sec)*

### Opening Script
> "Good morning/afternoon judges. We are **Team 07** from **Bannari Amman Institute of Technology**, presenting **PredictX AI** — a rotating machinery predictive maintenance and diagnostics platform.
>
> In one line: *PredictX AI is an intelligent multi-sensor motor monitoring platform combining machine learning, anomaly detection and condition-based maintenance.*
>
> Today we will walk you through the industrial problem we address, our end-to-end architecture, our four-motor hardware design, the dual-model AI pipeline and its honest evaluation, our working software dashboard, our recorded simulation results, and our roadmap to physical hardware integration."

### Quick Reminders
- Introduce the six team members briefly only if asked (full role breakdown is on Slide 8).
- Notice the motor illustration on Slide 1 represents industrial rotating machinery conceptually — it is a hero visual, not a photograph of our assembled rig.

---

## Slide 2 — The Problem and Our Solution *(~50 sec)*

### Main Message
Move industrial motors from **breakdown repairs** and **blind calendar schedules** to **condition-based monitoring** using four complementary sensor signals together.

### Talking Points
1. **Why unexpected motor failure hurts:** Industrial motors drive pumps, compressors, conveyors, and HVAC systems continuously. When a fault develops unnoticed, it causes unplanned production interruption, secondary mechanical or electrical damage, and emergency maintenance work.
2. **Why reactive maintenance falls short:** You only discover the fault *after* the motor stops or gets damaged.
3. **Why fixed-schedule preventive maintenance falls short:** Calendar checks service healthy motors unnecessarily while still missing sudden electrical or thermal faults that start *between* scheduled inspections.
4. **Why we monitor four parameters together:**
   - **Vibration (MPU6050):** catches mechanical unbalance, looseness, and impacts.
   - **Current (ACS37800):** catches electrical overload and abnormal load draw.
   - **Temperature (MLX90614):** catches overheating and cooling loss before vibration necessarily spikes.
   - **Speed / RPM (Hall-effect):** catches motor stall, slip, and speed instability.
5. **What PredictX AI does:** It tracks all four parameters continuously per motor, compares readings against that motor's *own* healthy baseline, runs fault classification plus anomaly detection, and provides structured inspection triage.

### Likely Judge Questions
- *Does PredictX AI predict exact remaining hours before breakdown (RUL)?*
  **Answer:** No. We intentionally do **not** claim Remaining Useful Life (RUL). Our Health Index (0–100) and Risk Score (0–100) are operational condition and triage indicators designed to help engineers prioritize inspections earlier.

---

## Slide 3 — Complete System Architecture *(~55 sec)*

### Main Message
Our architecture cleanly separates the **planned physical hardware / ESP32-S3 layer** (dashed amber zone) from the **implemented, verified software proof of concept** (solid green zone).

### Talking Points (Follow Left to Right)
1. **Proposed Physical Hardware Layer (Pending):**
   - Four rotating motors monitored by four sensor types: **MPU6050** (vibration), **MLX90614** (non-contact IR temperature), **ACS37800** (current/power), and **Hall-effect** (RPM pulses).
   - **ESP32-S3** buffers complete measurement windows (`150` vibration samples at `100 Hz`, `500` current samples, RPM, and temperature) rather than spamming individual HTTP calls.
   - Sends one JSON window over **Wi-Fi HTTP `POST`** to FastAPI (`source: "HARDWARE"`).
2. **Implemented Software Proof of Concept (Working Today):**
   - Currently fed by our **Synthetic Simulator** and **Manual Test** interface (`source: "SIMULATED"`).
   - **Python / FastAPI Backend:** validates request payloads and enforces the REST API boundary (`/api/v1/motors/{motor_id}/readings`).
   - **Data Quality Validation:** runs 8 automated checks (missing values, NaN/Inf, out-of-range limits, spikes, stuck sensors, abnormal rate-of-change, duplicates, and stale timestamps) *before* inference.
   - **8-Feature Extraction:** converts raw sensor windows into the exact 8 ordered features used by our models.
   - **Dual AI Inference:** runs the **Random Forest** classifier (5 known classes + tree-path fault explanation) in parallel with a shared **Isolation Forest** anomaly detector.
   - **Baseline, Safety, Health & Risk Engine:** applies per-motor `Median/MAD` normalization, deterministic safety overrides, 3-window anti-chatter confirmation, EMA Health Index, and rule-based Risk Score.
   - **SQLite (`data/predictx.db`):** stores motors, readings, predictions, baselines, quality events, and explanations with foreign keys and UTC timestamps (8 tables).
   - **Streamlit Dashboard:** reads strictly over HTTP from FastAPI — it never accesses SQLite directly and never runs a duplicate AI engine.
3. **Offline Research Track (Separate):** CWRU and Paderborn bearing datasets are benchmarked offline and are **not** mixed into the live 8-feature pipeline.

### Likely Judge Questions
- *Why not let Streamlit read SQLite directly?*
  **Answer:** Keeping FastAPI as the single source of truth enforces schema validation, consistent AI/safety processing, and clean readiness for future ESP32-S3 devices sending telemetry over HTTP.
- *Why send buffered windows instead of raw streaming samples?*
  **Answer:** Sending one HTTP POST per window (e.g., ~2 seconds) avoids overwhelming Wi-Fi and FastAPI with 100+ requests per second per motor while still preserving population RMS/mean/std statistics.

---

## Slide 4 — Hardware and IoT Design *(~50 sec)*

### Main Message
We have designed the **four-motor prototype schematic** and finalized the **FastAPI HTTP ingestion contract**, while transparently marking physical assembly and bench testing as **pending**.

### Talking Points
1. **Four demonstration motors (M1–M4):** driven by a motor driver powered from a **dedicated isolated motor power supply**, separate from the regulated **3.3 V / 5 V sensor and logic rail** (sharing only a reference ground) to minimize electrical noise on sensor readings.
2. **Sensor mounting & interfacing:**
   - **MPU6050 (3-axis accelerometer, 100 Hz):** rigidly mounted near the bearing housing; **I²C (`SDA/SCL`)** interface.
   - **MLX90614 (IR surface temperature):** non-contact alignment toward the motor stator casing; **I²C (`SDA/SCL`)** interface.
   - **ACS37800 (current/power sensor):** wired in-line with motor phase current; **I²C** isolated sensing. Requires unloaded zero-offset calibration before live streaming.
   - **Hall-effect RPM sensor:** triggered by a shaft magnet; **digital GPIO interrupt (IRQ)** on ESP32-S3.
3. **Scaling note (great engineering detail to mention!):** Multiple identical I²C sensors (e.g., 4× MPU6050 or 4× MLX90614) share default I²C addresses. In Phase 3 wiring, we will use either an **I²C multiplexer**, separate I²C buses, or dedicated per-motor ESP32-S3 edge nodes.
4. **Software readiness today:** FastAPI already accepts both raw windows (`150` vib + `500` current + RPM + temp) and edge-extracted 8-feature payloads tagged `source: "HARDWARE"`, and Streamlit displays distinct `HARDWARE` vs `SIMULATED` badges.
5. **Honest status:** Physical rig assembly, soldering/wiring, ESP32-S3 firmware flashing, and real-motor testing are **pending** (Phase 3). No component prices or budgets are included in this deck.

### Likely Judge Questions
- *What about temperature sensor disconnect detection?*
  **Answer:** Our backend currently rejects the `-127.0 °C` sentinel (standard DS18B20 disconnect error code from the reference dataset) plus out-of-range values outside `[-55, 125] °C`. Because our planned sensor is **MLX90614** (I²C IR sensor), MLX90614-specific I²C fault/disconnect handling will be implemented and tested during Phase 3 firmware integration.
- *Do physical motor currents match the pretrained model's 0.25 A threshold?*
  **Answer:** Great catch! The `0.25 A` default threshold comes from the low-power benchtop fan motor used in the pretrained dataset. For higher-power physical motors, per-motor thresholds and calibration scaling (or retraining on collected rig data) will be configured during Phase 3.

---

## Slide 5 — AI/ML and Dataset Implementation *(~70 sec)*

### Main Message
PredictX AI uses **two complementary models** — supervised **Random Forest** fault classification and unsupervised **Isolation Forest** anomaly detection — plus **per-motor baseline verification**, and keeps **CWRU/Paderborn** benchmarks completely separate.

### Talking Points

#### 1. Random Forest Classifier (`models/pretrained/motor_fault_model.pkl`)
- **Provenance (BE 100% TRANSPARENT):** Integrated from the MIT-licensed open-source project *Real-Time Motor Health Monitoring and Predictive Fault Detection* by **Aishik Tokdar** (SHA-256 verified via `model_manifest.json`). **We did not train this deployed classifier from scratch.**
- **Configuration:** `RandomForestClassifier`, **100 decision trees**, `min_samples_leaf=2`, `random_state=42`, serialized with `scikit-learn==1.8.0`.
- **Dataset behind it:** `919` raw rows / `833` distinct real benchtop motor vectors (`NORMAL`: 532, `OVERCURRENT`: 110, `STOPPED`: 77, `UNBALANCE`: 68, `OVERHEAT`: 46; `synthetic_augmentation_used: false`).
- **How ensemble classification works:** All 100 trees inspect the 8 numeric features independently and output class probabilities; `predict_proba()` averages them across the forest. The highest-probability class becomes the prediction. *Note:* This maximum ensemble probability is **not** a calibrated probability of physical motor failure.
- **5 output classes:** `NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`.
- **8 exact input features (in order):**
  - Vibration (`150` samples @ `100 Hz`, gravity retained `~9.81 m/s²`): `vib_rms`, `vib_mean`, `vib_std`
  - Current (`500` samples, rectified `|I|`, `0.05 A` deadband): `current_rms`, `current_mean`, `current_std`
  - Speed (EMA-filtered): `rpm`
  - Thermal: `temp_C`
- **Fault Explanation (`ml/explainability.py`):** Exact Random Forest tree-path decomposition across all 100 trees (`method="rf_tree_path_decomposition"`, additivity verified numerically to `~2e-16`; `shap` is not installed, and we never fabricate SHAP values).

#### 2. Isolation Forest Anomaly Detector (`ml/anomaly_detection.py`)
- **Why add a second model?** Random Forest can only predict its 5 trained classes. Isolation Forest flags *any* unfamiliar operating pattern that deviates from a motor's own healthy envelope.
- **Architecture:** **One single shared** `IsolationForest` across all motors — `n_estimators=200`, `contamination=0.02`, `random_state=42`, `model_version="iforest-baseline-norm-v1.0"`.
- **Per-motor normalization:** Before entering the shared model, each reading is normalized strictly against that motor's own `Median` and `MAD` (`1.4826 × MAD`, with zero-variance floors): `(x - median_m) / scale_m`.
- **Healthy-sample fitting:** Trained strictly on healthy (`NORMAL`) baseline-normalized samples with leakage guards rejecting any non-`NORMAL` scenario labels or unhealthy flags.
- **Actual execution evidence:** In `data/predictx.db`, **all 5 registered motors** have `READY` (`20/20`) baselines and **`1,004` stored predictions** carry real non-null Isolation Forest anomaly scores (`224` earlier readings were correctly held at `CALIBRATING` with `score = None`).

#### 3. Crucial Distinction — Do NOT Confuse These Three Concepts
1. **Fault Classification (Random Forest):** *"Which of the 5 known patterns does this look like?"*
2. **Anomaly Detection (Isolation Forest):** *"How far is this from this motor's own normal baseline?"*
3. **Baseline Verification (State Machine):** *"Has a human engineer physically verified that this baseline actually represents a healthy motor?"* (`20/20` samples → `READY` / `PENDING_HEALTH_VERIFICATION`, **never** automatically `VERIFIED_HEALTHY`!).

#### 4. Offline Public Bearing Benchmarks (Separate Research Track)
- **CWRU (`STEP4A_CWRU_REPORT.md`):** `16` `.mat` files, `450` windows (`4,096` samples @ `12 kHz`; `48 kHz` Normal anti-alias resampled via `resample_poly(1, 4)`), `23` features (12 time + 11 Welch PSD), `4` classes (`NORMAL`, `INNER_RACE`, `BALL`, `OUTER_RACE`). 4-fold recording-grouped CV: **RF `100.0%`**, **SVM (RBF) `95.56%`** (Balanced Acc `95.24%`, Macro F1 `0.9534`). Note: 14 of those 16 files overlap with the reference repo's `cwru_xgboost.pkl` train/val splits, so we do not claim independent test accuracy for `cwru_xgboost.pkl`.
- **Paderborn (`STEP4C_REPORT.md`):** `240` `.mat` files (`80` `K001` healthy, `80` `KA01` artificial outer-race EDM, `80` `KI01` artificial inner-race EDM), `960` non-interpolated 1.0 s windows across `64 kHz` vibration & 2 currents + `4 kHz` speed/torque/force + `1 Hz` temp, `77` features. 5-fold recording-grouped CV: **RF `100.0%`**, **SVM (RBF) `100.0%`**.
  - **Mandatory Limitation:** Only **3 physical bearing specimens** (`K001`, `KA01`, `KI01` — one per class). Perfect accuracy does **not** prove generalization to unseen physical bearings or natural fatigue wear!
- **Never merged:** Neither dataset trained the deployed 8-feature Random Forest model.

---

## Slide 6 — Software and Live Dashboard *(~55 sec)*

### Main Message
PredictX AI is a **working end-to-end software platform**: Streamlit communicates strictly over HTTP with FastAPI, backed by SQLite, displaying real-time diagnostics, baseline states, explanations, and data quality.

### Talking Points (Point to the Real Screenshots)
- **Top-left screenshot — `Live Monitor` (real capture showing `motor_4`):** Default landing page with motor selector, `Start/Stop Simulation` tick-by-tick streaming (`1` window per ~1.5 s interval), 4 sensor cards (Vibration, Current, Temperature, RPM), large condition banner, AI diagnosis, Health Index, Risk Score, calibration/verification panel, and live trend chart.
- **Right screenshots — `Dataset & Model Insights` & `Operations Overview`:** Show genuine model provenance, the `833`-vector class distribution, and fleet-wide KPI cards separating **Healthy Motors**, **Low-Risk Motors**, **Verified Baselines**, **Undergoing Calibration**, **Stale Readings**, and **Active Alerts**.
- **Navigation structure (simplified):**
  - Core workflow: `Live Monitor`, `Add Motor`, `Manual Test`
  - Research & Benchmarks: `Dataset & Model Insights`, `Model Benchmark Lab`
  - Advanced Tools (collapsed): `Operations Overview`, `Motor Explorer`, `Health & Baseline`, `Alerts & Maintenance`, `Motor Management & Passport`, `System & Sensor Monitoring`, `Classic Simulation Lab`
- **Single-reading lifecycle (bottom strip):**
  `Input Window` → `Quality Validation (8 checks)` → `8-Feature Extraction` → `RF + IF Inference` → `Safety Override & Health EMA` → `Risk & Explanation` → `SQLite (8 tables)` → `Streamlit UI`
- **Key safety feature:** A suspicious sensor reading (`INVALID` / `STALE` / `WARNING`) is flagged as a *sensor data quality issue* — it is **never** silently discarded, never automatically labeled a motor fault, and blocked from contaminating baseline calibration!

### Likely Judge Questions
- *How did you handle conflicting outputs between Random Forest and Safety Overrides?*
  **Answer:** We display them **separately**: Random Forest prediction (with its ensemble probability), Isolation Forest anomaly status, deterministic Safety Override (`temp_C >= 60.0 °C` or `current_rms >= 0.25 A`), 3-window confirmation count (`X/3`), and Final Runtime Status. That way an engineer always knows *why* a motor was flagged.
- *What happens if the FastAPI backend stops?*
  **Answer:** Streamlit shows a clear backend-offline connection error and **never** falls back to fake or cached predictions.

---

## Slide 7 — Simulation, Testing and Results *(~60 sec)*

### Main Message
Our **recorded 4-motor, 40-reading synthetic simulation** validates the full software pipeline end-to-end, while our **model audit** transparently documents both strong accuracy and a known **grouped-CV limitation**.

### Talking Points

#### Left Chart — Recorded 4-Motor, 40-Reading Simulation (`data/predictx.db`, Synthetic)
- Explicitly state: **"These 40 simulation readings are synthetic data for pipeline validation, not physical motor test results."**
- **10 windows per motor (`2026-01-01` historical-replay batch in SQLite):**
  - `motor_1` (**NORMAL**): 10/10 RF `NORMAL`; Health `91.9–97.8` (final `92.3`); Risk `0.8–18.5` (final `2.7`, **LOW**); 2/10 transient IF anomaly flags.
  - `motor_2` (**OVERCURRENT**): 10/10 RF `OVERCURRENT` + IF `ANOMALY`; Health `85.8–95.4` (final `86.0`); Risk `54.3–60.2` (final `58.4`, **MEDIUM**).
  - `motor_3` (**OVERHEAT**): 1 warmup window at `59.2 °C` (`NORMAL`, Risk `20.5`), then 9/10 `OVERHEAT` (`60.1–61.5 °C`); Health `87.0–96.1` (final `87.0`); Risk `20.5–62.0` (final `39.5`, **MEDIUM**).
  - `motor_4` (**UNBALANCE**): 10/10 RF `UNBALANCE` + IF `ANOMALY`; Health dropped `90.3 → 49.7` (final `50.5`); Risk `44.0–76.1` (final `73.2`, **HIGH on 7/10 windows** — **1 high-risk motor!**).
- **Cumulative test database:** Across subsequent live tests and development runs, `data/predictx.db` now stores `1,228` simulated readings across `5` motors (`73` persisted data-quality events and `73` fault explanations).
- **Automated testing:** **`99 passed, 0 failed`** via `pytest` covering feature extraction, inference, baselines, Isolation Forest, risk engine, FastAPI routes, SQLite persistence, live monitor, baseline audit, explainability, and data quality.

#### Right Chart — Pretrained Random Forest Model Audit (`833` Distinct Real Vectors)
- **Stratified 5-Fold CV:** Accuracy **`93.52%`**, Balanced Accuracy **`94.66%`**, Macro F1 **`0.9314`**, Normal False-Fault Rate **`6.77%`**.
- **Grouped Time-Block 5-Fold CV (30 s blocks):** Accuracy **`87.64%`**, Balanced Accuracy **`74.14%`**, Macro F1 **`0.7165`**, Normal False-Fault Rate **`6.95%`**.
- **Why do Balanced Accuracy & Macro F1 drop in grouped CV?**
  - **Honest Limitation:** In grouped time-block validation, **`OVERHEAT` recall drops to `0%`** because all `46` overheat examples in `dataset.txt` sit inside **one single 30-second time block**. When that block is held out as validation, zero overheat examples remain in training!
  - **How our runtime protects against this:** Deterministic safety override triggers immediately at `temp_C >= 60.0 °C` (and `current_rms >= 0.25 A` for overcurrent), so thermal faults are caught even without relying solely on the tree model.

### Likely Judge Questions
- *Why did `motor_2` (OVERCURRENT) and `motor_3` (OVERHEAT) stay at MEDIUM risk while `motor_4` (UNBALANCE) hit HIGH risk?*
  **Answer:** Because the Health Index starts near 100 and decays via EMA (`0.3 × raw + 0.7 × prev`). Over 10 windows, `motor_4`'s high vibration (`vib_std` ~0.45–0.56 m/s²) pushed its health down to `~50`, adding ~17 health-deficit points on top of fault (35 pts) and anomaly points (~21 pts) to cross the `HIGH >= 65` threshold. Sustained `OVERCURRENT`/`OVERHEAT` at higher stress or longer duration also escalates toward `HIGH`.
- *Why did `motor_1` show 2/10 IF anomaly flags if it's NORMAL?*
  **Answer:** With `contamination=0.02` and only 20 baseline samples per motor, slight random variations (`current_rms` `0.231–0.236 A` vs baseline `~0.217 A`) occasionally cross the `0.0` anomaly threshold. That is why we pair Isolation Forest with 3-window fault confirmation and RF classification so single transient spikes stay at `LOW` risk (`18.5`) instead of causing false alarms!

---

## Slide 8 — Our Progress, Team and Conclusion *(~45 sec)*

### Main Message
Our **entire software platform is complete, integrated, and tested (`99/99` passing)**; our focus next in **Phase 3** is building, wiring, and validating the **four-motor physical prototype**.

### Status Summary
- **Completed (Software Proof of Concept):**
  - 8-feature extraction pipeline & SHA-256 verified pretrained Random Forest integration
  - Per-motor `Median/MAD` baseline calibration & separate verification state machine
  - Shared baseline-normalized Isolation Forest anomaly detection (`1,004` scored readings)
  - Deterministic safety overrides, 3-window confirmation, Health Index & Risk Score engine
  - RF tree-path Fault Explanation Engine & 8-check Sensor Data Quality Monitor
  - FastAPI backend + 8-table SQLite persistence + Streamlit Live Monitor dashboard
  - Separate CWRU & Paderborn benchmark pipelines + `99` passing automated tests
- **In Progress (Hardware Preparation):**
  - Sensor selection, power/ground separation schematic, and mounting plan
  - ESP32-S3 HTTP `POST` JSON payload contract documented (`HARDWARE_INTEGRATION_GUIDE.md`)
- **Phase 3 Roadmap (Physical Integration):**
  1. Assemble the four-motor test rig
  2. Connect MPU6050, MLX90614, ACS37800, and Hall-effect sensors to ESP32-S3
  3. Implement and test ESP32-S3 window-buffering firmware
  4. Send real sensor readings over Wi-Fi (`source: "HARDWARE"`)
  5. Integrate live streams with FastAPI (auth/TLS & I²C scaling)
  6. Validate performance and calibrate thresholds on physical motors

### Team 07 Contributions (Bannari Amman Institute of Technology)
| Team Member | Assigned Responsibility |
| :--- | :--- |
| **Navin Prasanth M** | Software architecture and AI integration |
| **Induja R** | ML and dataset research |
| **Thanushree D** | Dashboard and documentation |
| **Balakamal G** | Embedded and hardware |
| **Ashwin S** | Electrical and calibration |
| **Boobesh Kannaa Devarajan** | Rig assembly and integration |

### Closing Script
> "In summary, **PredictX AI** gives us a tested, transparent multi-motor monitoring platform today — combining fault classification, anomaly detection, baseline verification, data quality checks, and explainable risk triage behind a clean FastAPI contract. With our software stack verified, we are ready to connect the four-motor ESP32-S3 hardware rig in Phase 3 and validate on real physical measurements. Thank you — we welcome your questions."

---

## Quick Technical Fact-Check Sheet (For Rapid Q&A)

| Question / Metric | Exact Verified Value |
| :--- | :--- |
| RF artifact & SHA-256 prefix | `models/pretrained/motor_fault_model.pkl` (`bfee7dca...`, Aishik Tokdar, MIT) |
| RF hyperparams | `n_estimators=100`, `min_samples_leaf=2`, `random_state=42`, `sklearn==1.8.0` |
| RF dataset counts | `919` raw / `833` distinct (`NORMAL 532`, `OVERCURRENT 110`, `STOPPED 77`, `UNBALANCE 68`, `OVERHEAT 46`) |
| IF hyperparams | `n_estimators=200`, `contamination=0.02`, `random_state=42`, threshold `0.0` |
| Baseline min samples | `20` explicitly confirmed healthy samples (`Median + 1.4826×MAD` floored scale) |
| Provisional safety limits | `vib_std >= 0.35 m/s²`, `current_rms >= 0.25 A`, `temp_C >= 60.0 °C`, `rpm >= 100` |
| Risk score bands | `LOW < 30`, `MEDIUM 30–64.99`, `HIGH >= 65` (triage score, NOT failure probability) |
| Health Index EMA | `0.3 × raw_health + 0.7 × prev_health`, warning `75`, critical `30` (NOT RUL) |
| Explainability method | Exact RF tree-path decomposition (`shap` not installed; additivity error `~2e-16`) |
| Automated tests | `99 passed, 0 failed` (`pytest`) |
| Database state (`predictx.db`) | `8` tables, `5` motors, `1,228` readings (`1,004` IF-scored), `73` quality & explanation rows |
| Recorded 4-motor run | `4` motors × `10` windows = `40` synthetic readings (`1` high-risk motor: `motor_4`) |
| RF Audit (Stratified / Grouped) | Acc `93.52%` / `87.64%`, Bal Acc `94.66%` / `74.14%`, Macro F1 `0.9314` / `0.7165` |
| Key RF Audit limit | `0%` grouped `OVERHEAT` recall (all `46` overheat rows in one 30 s block) |
| CWRU Benchmark | `16` `.mat` files, `450` windows, `23` features, 4-fold grouped: RF `100.0%`, SVM `95.56%` |
| Paderborn Benchmark | `240` `.mat` files (`K001`, `KA01`, `KI01`), `960` windows, `77` features, 5-fold grouped: RF/SVM `100.0%` (*3 specimens only!*) |
| Hardware status | Planned / pending physical assembly & testing (`ESP32-S3`, `MPU6050`, `MLX90614`, `ACS37800`, `Hall RPM`) |
