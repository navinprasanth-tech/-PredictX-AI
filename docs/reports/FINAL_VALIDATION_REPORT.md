# PredictX AI – Final Validation Report

**Branch:** `feature/predictx-ai-professional-dashboard`  
**Validation Date (UTC):** `2026-12-06`  
**Model Artifact:** `models/pretrained/motor_fault_model.pkl` (unchanged)  
**Database Verified Read-Only:** `data/predictx.db` (`4` motors, `189` readings, `4` baselines — preserved unmodified)

---

## 1. Complete End-to-End Architecture Audit (Phase 1)

Traced data flow across all subsystems from ingestion to SQLite persistence and Streamlit rendering:

1. **Sensor / Manual Input (`dashboard/pages/5_Simulation_Lab.py`, `backend/main.py`):**
   - Raw 100 Hz telemetry (`150` vibration samples, `500` current samples, scalar `rpm`, `temp_c`) hits `POST /api/v1/motors/{motor_id}/readings` (`SensorReadingCreateRequest`).
   - Pre-extracted 8-feature manual telemetry (`vib_rms`, `vib_mean`, `vib_std`, `current_rms`, `current_mean`, `current_std`, `rpm`, `temp_C`) hits `POST /api/v1/motors/{motor_id}/readings/features` (`FeatureReadingCreateRequest`).
   - Simulation metadata (`simulation_metadata`) is isolated for audit/display only and **never** enters ML features.
2. **Feature Extraction & Validation (`ml/feature_extraction/motor_features.py`, `vibration.py`, `current.py`):**
   - Vibration pipeline computes magnitude `sqrt(ax^2 + ay^2 + az^2)` preserving Earth gravity (~`9.81 m/s²`), enforcing `>= 0.1 m/s²` sensor floor and 150-sample length.
   - Current pipeline zeroes `|I| < 0.05 A` deadband and extracts rectified RMS/mean/population-std over 500 samples.
   - Canonical 8-feature order enforced by `RF_FEATURE_NAMES`:
     `("vib_rms", "vib_mean", "vib_std", "current_rms", "current_mean", "current_std", "rpm", "temp_C")`.
   - Validation rejects `NaN`/`Inf`, negative magnitudes/RMS/std, `rpm > 3000`, `temp_C == -127` (DS18B20 disconnect sentinel), and out-of-range temperatures outside `[-55, 125] °C`.
3. **Random Forest Classification (`ml/inference.py`, `ml/model_loader.py`):**
   - Loads SHA-256 verified `models/pretrained/motor_fault_model.pkl` once at FastAPI startup (`PredictXBackendService._predictor`).
   - Passes a 1-row pandas DataFrame with exact column names `RF_FEATURE_NAMES`. Outputs `predicted_class` across 5 classes (`NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`), `confidence` (maximum tree vote proportion), and `class_probabilities`.
4. **Per-Motor Baseline Comparison & Anomaly Detection (`ml/baseline.py`, `ml/anomaly_detection.py`):**
   - Each motor maintains independent robust calibration (`median`, `MAD`, floored scale `max(1.4826 * MAD, floor)`) in `MotorBaselineManager` + `motor_baselines`.
   - Baseline normalization computes `(x - median) / scale` strictly per `motor_id` before scoring with ONE shared `IsolationForest` (`SharedIsolationForestDetector`).
   - If a motor has `< min_samples`, anomaly status returns `CALIBRATING` with `anomaly_score=None` without fabricating scores.
5. **Safety Override, Confirmation & Health Index (`ml/health.py`):**
   - Evaluates isolated per-motor `MotorHealthState`:
     - Hard safety threshold check (`temp_C >= temperature_threshold_c` -> `OVERHEAT`; `current_rms >= current_rms_threshold` -> `OVERCURRENT`) triggers immediate `safety_override_triggered = True`.
     - Without override, non-`NORMAL`/`STOPPED` classifier outputs require **3 consecutive windows** (`confirmation_count == 3`) before changing `final_status`.
     - Health Index uses EMA `0.3 * raw_health + 0.7 * prev` clamped to `[0, 100]` (`raw_health` penalizes vibration ratio `> 0.6`, current ratio `> 0.6`, temperature ratio `> 0.7`). Health `< 30.0` triggers `LOW_HEALTH`.
6. **Risk Assessment & Recommendations (`ml/risk.py`):**
   - Deterministic rule-based `0–100` triage index combining `health_points (<=35)`, `rf_fault_points (<=35)`, `anomaly_points (<=30)`, and `sensor_reliability_points (50)`.
   - Maps to `LOW (<30)`, `MEDIUM (30–64.99)`, `HIGH (>=65)`.
7. **SQLite Persistence & Latest-Reading Queries (`backend/repositories.py`, `backend/database.py`):**
   - Normalized UTC timestamps (`normalize_utc_timestamp`), strict JSON serialization (`allow_nan=False`), atomic inserts into `readings` and `predictions`, and latest lookup ordered by `ORDER BY timestamp DESC, rowid DESC LIMIT 1`.
8. **Dashboard Display (`dashboard/`):**
   - Streamlit pages communicate strictly over HTTP via `PredictXAPIClient` (`dashboard/api_client.py`) without accessing SQLite directly or recomputing ML inference.

---

## 2. Identified Bugs & Root Causes

| # | Location | Bug / Issue | Root Cause | Resolution |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `dashboard/pages/5_Simulation_Lab.py` | Metric card displayed `Confirmed: OVERCURRENT (47.7%)` during manual mismatch test | Combined `final_status` (`OVERCURRENT` from Safety Override) with `model_confidence` (`47.7%` RF vote share for `UNBALANCE`) on one sublabel | Split into dedicated **Random Forest Prediction** (`RF vote share`), **Anomaly Detection**, **Safety Override**, and **Final Runtime Status** cards |
| 2 | `dashboard/pages/2_Motor_Explorer.py` | Displayed `Confirmed: OVERCURRENT (0/3)` when Safety Override triggered | Hardcoded `(confirmation_count/3)` even when deterministic safety rule bypassed 3-window confirmation | Added explicit **Safety Override** card and context-aware sublabel (`Deterministic safety override` vs `Confirmation window: X/3`) |
| 3 | `ml/risk.py` | `_select_recommended_action` returned generic unmodeled-anomaly text on `MEDIUM`-risk `OVERCURRENT`/`OVERHEAT` | In `RISK_LEVEL_MEDIUM`, `anomaly_status == "ANOMALY"` branch was checked before `health.safety_override_triggered` / `CONFIRMED_FAULT_STATUSES` | Prioritized safety-override & confirmed-fault inspection advice before generic anomaly advice in `MEDIUM` branch |
| 4 | `dashboard/pages/5_Simulation_Lab.py` | Edited manual inputs retained `"scenario_label": "NORMAL"` in `simulation_metadata` | Metadata read selected preset code unconditionally without checking if widgets were edited | Compares submitted values against selected preset and tags modified vectors as `CUSTOM_MANUAL` |
| 5 | `dashboard/components/passport.py` | `render_abnormality_explanation` labeled `CALIBRATION_READY` / `PENDING_HEALTH_VERIFICATION` baselines as `"Healthy Reference"` | Checked only `v_status == "PROVISIONAL_BASELINE"` | Added full status label map and explicit 4-stage decision explanation plus gravity-domain input guidance |
| 6 | Previously resolved (`backend/services.py`, `simulator/`, `scripts/`, `dashboard/`) | Auto-verified 20-sample & legacy baselines; hardcoded `2026-01-01` sim clock; CLI overwrote baselines (`reset_existing=True`) | Missing verification check separated from sample count; legacy fallback assumed `NEW_MOTOR` healthy | Enforced `CALIBRATION_READY` vs `PENDING_HEALTH_VERIFICATION` vs explicit `verify_baseline`, UTC timestamps, and `--reset-baselines` opt-in |

---

## 3. Changes Implemented & Modified Files

- **ML / Risk Engine:**
  - `ml/risk.py`: Updated `_select_recommended_action()` for `MEDIUM`-risk safety-override and confirmed-fault guidance.
- **Backend & Persistence:**
  - `backend/schemas.py`: Expanded `VerificationStatus` (`CALIBRATION_READY`, `PENDING_HEALTH_VERIFICATION`, etc.), defaulted `BaselineStartRequest.reset_existing = False`, added `healthy_motor_count`, `verified_baseline_motor_count`, `pending_verification_motor_count`, `needs_review_baseline_motor_count`, `latest_is_historical_replay`, `latest_simulation_origin`.
  - `backend/repositories.py`: Decoded `simulation_metadata` historical replay origin in `get_fleet_overview_rows()`.
  - `backend/services.py`: Enforced strict separation between statistical readiness and `VERIFIED_HEALTHY_BASELINE`, blocked auto-verification of legacy motors missing passports, computed new overview counters.
- **Simulator & CLI Runner:**
  - `simulator/generate_data.py` & `simulator/motor_simulator.py`: Replaced hardcoded `2026-01-01` clock with current UTC timestamps (`resolve_simulation_timestamp()`), added explicit `historical_replay` flag.
  - `scripts/run_simulation.py`: Preserves existing motor baselines on normal runs (`PRESERVED_EXISTING`); added explicit `--reset-baselines` and `--historical-replay` flags.
- **Dashboard Components & Pages:**
  - `dashboard/components/status_indicators.py`: Added badges for all verification states, compact stale duration formatting, `HISTORICAL_REPLAY` freshness distinction.
  - `dashboard/components/motor_cards.py`: Updated fallback status and historical replay badge wiring.
  - `dashboard/components/passport.py`: Updated `render_calibration_progress()` and `render_abnormality_explanation()` for full 7-output clarity and accurate unverified baseline labeling.
  - `dashboard/pages/1_Operations_Overview.py`: Separated Healthy Motors, Low-Risk Motors, Verified Baselines, Undergoing Calibration, Stale Readings, and Active Alerts across two 4-column KPI rows.
  - `dashboard/pages/2_Motor_Explorer.py` & `dashboard/pages/5_Simulation_Lab.py`: Separated Random Forest vote share, Anomaly Detection, Safety Override, Final Runtime Status, Health Index, Maintenance Score, Risk Score, domain/units guide, and custom manual tagging.
  - `dashboard/pages/3_Health_and_Baseline.py`, `dashboard/pages/7_Motor_Management_Passport.py`, `dashboard/pages/8_System_and_Sensor_Monitoring.py`: Aligned labels, explicit baseline reset confirmation checkbox, and replay/stale monitoring counters.
- **Tests Added / Updated:**
  - `tests/test_api.py`, `tests/test_simulator.py`, `tests/test_dashboard.py`
  - `tests/test_reliability_corrections.py` (new)
  - `tests/test_final_validation.py` (new)

---

## 4. Database & Model Integrity Verification

- **Database (`data/predictx.db` — checked read-only):**
  - Motors: `4` (`motor_1`, `motor_2`, `motor_3`, `motor_4`)
  - Readings: `189` (`motor_1`: 68, `motor_2`: 41, `motor_3`: 40, `motor_4`: 40)
  - Baselines: `4` rows (`calibration_status = 'READY'`, `sample_count = 20` each, statistics preserved; resolved verification status = `PENDING_HEALTH_VERIFICATION`)
- **Pretrained Model (`models/pretrained/motor_fault_model.pkl`):**
  - Manifest `model_manifest.json` SHA-256 verified **match**: `bfee7dcaedbf9a8ab781b48d0869e89434d3894bf4185c340db2ace9b7eaf738`
  - Feature contract unchanged: `('vib_rms', 'vib_mean', 'vib_std', 'current_rms', 'current_mean', 'current_std', 'rpm', 'temp_C')`

---

## 5. Automated Test Results

Executed full test suite after all final code edits:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

- **Result:** **85 passed in 60.38s (0 failed, 0 skipped)** (1 pre-existing Starlette `httpx` deprecation warning).

---

## 6. Remaining Limitations

1. **Sensor Scale Calibration Scope:** Default safety thresholds (`vib_std >= 0.35 m/s²`, `current_rms >= 0.25 A`, `temp_C >= 60.0 °C`) and the pretrained RF training domain originate from the ACS37800/MPU6050 bench dataset (`references/multisensor_reference`) with gravity retained (`~9.0–9.4 m/s²`) and low bench current (`~0.22 A`). Physical motors drawing larger currents require recalibrating thresholds/model or edge scaling.
2. **Sequential Replay State Effect:** Submitting `Simulation Lab` windows directly against an active production `motor_id` updates that motor's live EMA health state in memory until the next readings arrive; interactive experiments should use a dedicated sandbox `motor_id`.
3. **Runtime SQLite Tracking in Git:** `data/predictx.db` is currently tracked in Git and should be untracked prior to pushing (detailed in `docs/reports/GITHUB_READINESS_REPORT.md`).

---

## 7. Exact Commands to Run Backend & Frontend

Run in two separate terminals from `d:\PredictX_AI`:

1. **Start FastAPI Backend:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
2. **Start Streamlit Frontend:**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
   ```
3. **Optional CLI Batch Simulation (preserves existing baselines by default):**
   ```powershell
   .\.venv\Scripts\python.exe scripts/run_simulation.py
   ```
