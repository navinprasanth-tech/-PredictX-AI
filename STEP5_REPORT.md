# PredictX AI — Step 5 FastAPI Backend & SQLite Persistence Report (`STEP5_REPORT.md`)

**Scope Completed:** Step 5 Only — FastAPI REST API (`backend/`), SQLite persistence (`data/predictx.db`), full integration of Step 2/3 AI engines (`MotorFaultPredictor`, `MotorHealthMonitor`, `MotorBaselineManager`, `SharedIsolationForestDetector`, `RiskAssessmentEngine`), Step 3 simulator runner (`scripts/run_simulation.py`), backend unit/integration tests, and documentation updates (`STEP5_REPORT.md`, `README.md`).  
**Out-of-Scope (Deferred):** Streamlit dashboard, physical hardware DAQ integration, Remaining Useful Life (RUL) modeling, retraining `motor_fault_model.pkl`, or altering CWRU/Paderborn pipelines.

---

## 1. Pre-Implementation Model Availability Check

- Verified [`models/pretrained/motor_fault_model.pkl`](file:///d:/PredictX_AI/models/pretrained/motor_fault_model.pkl) (`1,090,039` bytes) and [`model_manifest.json`](file:///d:/PredictX_AI/model_manifest.json) exist and load independently of `references/` (`SHA-256: bfee7dcaedbf9a8ab781b48d0869e89434d3894bf4185c340db2ace9b7eaf738`).
- Graceful readiness safeguard implemented in [`backend/services.py`](file:///d:/PredictX_AI/backend/services.py): if the model artifact is missing, corrupted, or fails SHA-256 verification, `PredictXBackendService` logs the exact error, sets `model_ready=False`, returns HTTP `503 Service Unavailable` on `/api/v1/health` and `/api/v1/motors/{motor_id}/readings`, and **never** returns fabricated AI predictions.

---

## 2. Backend Architecture (`backend/`)

| File | Responsibility |
| :--- | :--- |
| [`backend/__init__.py`](file:///d:/PredictX_AI/backend/__init__.py) | Exports `Settings`, `get_settings`, and `DatabaseManager`. |
| [`backend/config.py`](file:///d:/PredictX_AI/backend/config.py) | `Settings` dataclass with localhost binding default (`127.0.0.1:8000`), `data/predictx.db`, model/manifest paths, and environment overrides (`PREDICTX_*`). |
| [`backend/database.py`](file:///d:/PredictX_AI/backend/database.py) | `DatabaseManager`: thread-safe SQLite connection pool/context with `PRAGMA foreign_keys = ON`, `WAL`, strict JSON serialization (`allow_nan=False`), UTC ISO-8601 timestamps, and explicit transaction handling. |
| [`backend/repositories.py`](file:///d:/PredictX_AI/backend/repositories.py) | `MotorRepository` & `ReadingPredictionRepository`: parameterized SQL queries for `motors`, `motor_baselines`, `readings`, `predictions`, pagination, time-range filtering, and fleet overview joins. |
| [`backend/schemas.py`](file:///d:/PredictX_AI/backend/schemas.py) | Strict Pydantic v2 request/response schemas (`extra="forbid"`), validating 150-sample vibration (`1D` or `(150, 3)`), 500-sample current, `rpm`, `temp_c`, `source`, and rejecting incompatible CWRU/Paderborn records and top-level label leakage. |
| [`backend/services.py`](file:///d:/PredictX_AI/backend/services.py) | `PredictXBackendService`: coordinates single shared `MotorFaultPredictor`, isolated per-motor `MotorHealthMonitor` states, `MotorBaselineManager`, single `SharedIsolationForestDetector`, `RiskAssessmentEngine`, and restart state restoration. |
| [`backend/dependencies.py`](file:///d:/PredictX_AI/backend/dependencies.py) | FastAPI dependency provider `get_backend_service()`. |
| [`backend/main.py`](file:///d:/PredictX_AI/backend/main.py) | `create_app()`, exception-to-HTTP status mapping, APIRouter (`/api/v1/...`), and `uvicorn` localhost launcher. |
| [`requirements.txt`](file:///d:/PredictX_AI/requirements.txt) | Added `fastapi==0.165.2`, `uvicorn==0.55.0`, `pydantic==2.14.4`, `httpx==0.29.0` while preserving `scikit-learn==1.8.0` and Step 2–4 pins. |

---

## 3. SQLite Database Schema (`data/predictx.db`)

All tables enforce foreign keys (`ON DELETE RESTRICT`), UTC timestamps, JSON-encoded structured fields, and parameterized queries. Raw 150-sample vibration and 500-sample current arrays are **not** persisted by default, and motor deactivation (`is_active = 0`) preserves all historical readings, predictions, and baseline records.

| Table | Columns | Indexes / Constraints |
| :--- | :--- | :--- |
| **`motors`** | `motor_id` (PK), `name`, `description`, `created_at`, `is_active` (`0/1`), `configuration` (JSON) | `idx_motors_is_active` |
| **`readings`** | `reading_id` (PK), `motor_id` (FK -> `motors`), `timestamp`, `source` (`SIMULATED`/`HARDWARE`), `extracted_features` (JSON), `diagnostic_features` (JSON), `sensor_reliability` (JSON) | `idx_readings_motor_timestamp`, `idx_readings_timestamp`, `idx_readings_source` |
| **`predictions`** | `prediction_id` (PK), `reading_id` (UNIQUE FK -> `readings`), `predicted_class`, `confidence`, `class_probabilities` (JSON), `anomaly_status`, `anomaly_score`, `health_index`, `maintenance_score`, `risk_score`, `risk_category`, `maintenance_recommendation`, `final_status`, `safety_override_triggered`, `confirmation_count`, `contributing_reasons` (JSON), `calibration_pending` | `idx_predictions_reading_id`, `idx_predictions_risk_category` |
| **`motor_baselines`** | `motor_id` (PK FK -> `motors`), `baseline_statistics` (JSON), `calibration_status` (`CALIBRATING`/`READY`), `sample_count`, `updated_at` | `idx_baselines_status` |

---

## 4. API Endpoints & Error Handling (`/api/v1`)

| Method & Path | Summary | Status Codes |
| :--- | :--- | :--- |
| `POST /api/v1/motors` | Register arbitrary unique motor ID with individual baseline configuration | `201`, `409` duplicate, `422` validation |
| `GET /api/v1/motors` | List registered motors (`active_only`, `limit`, `offset`) | `200` |
| `GET /api/v1/motors/{motor_id}` | Fetch single motor metadata and baseline status | `200`, `404` unknown motor |
| `PATCH /api/v1/motors/{motor_id}` | Update name, description, `is_active`, or individual baseline config | `200`, `404`, `422` |
| `POST /api/v1/motors/{motor_id}/readings` | Validate 150 vib + 500 current + RPM + temp, run Step 2/3 AI pipeline, store in SQLite | `201`, `404` unknown, `409` inactive, `422` invalid/incompatible input, `503` missing model |
| `POST /api/v1/motors/{motor_id}/baseline/start` | Explicitly confirm healthy baseline (`confirm_healthy=true`) with optional healthy calibration samples; rejects abnormal samples | `200`, `400` unconfirmed/contaminated, `404`, `409` inactive, `422`, `503` |
| `GET /api/v1/motors/{motor_id}/baseline` | Get calibration status (`CALIBRATING`/`READY`), sample count, and robust baseline stats | `200`, `404` |
| `GET /api/v1/motors/{motor_id}/latest` | Get latest reading + prediction for a motor | `200`, `404` |
| `GET /api/v1/motors/{motor_id}/history` | Paginated history (`limit`, `offset`, `start_time`, `end_time`, `source`) preserved across deactivation | `200`, `404`, `422` |
| `GET /api/v1/overview` | Fleet-wide motor counts, high/medium/low risk counts, and per-motor latest status | `200` |
| `GET /api/v1/health` | API, SQLite, verified RF model, and Isolation Forest readiness check | `200` (`READY`), `503` (`NOT_READY`) |

### Example Request (`POST /api/v1/motors/pump_east/readings`)
```json
{
  "vibration_samples": [9.02, "... 150 samples (1D magnitude or 150x3 [ax, ay, az]) ..."],
  "current_samples": [0.18, "... 500 samples ..."],
  "rpm": 1332.5,
  "temp_c": 38.4,
  "source": "HARDWARE"
}
```

### Example Response (`201 Created`)
```json
{
  "motor_id": "pump_east",
  "reading_id": "rdg_7f3c9b2e...",
  "prediction_id": "prd_2a94d10f...",
  "timestamp": "2026-12-05T14:25:00+00:00",
  "source": "HARDWARE",
  "extracted_features": {
    "vib_rms": 9.031,
    "vib_mean": 9.028,
    "vib_std": 0.182,
    "current_rms": 0.221,
    "current_mean": 0.176,
    "current_std": 0.133,
    "rpm": 1332.5,
    "temp_C": 38.4
  },
  "diagnostic_features": { "vibration": { "...": "..." }, "current": { "...": "..." } },
  "predicted_fault": "NORMAL",
  "final_status": "NORMAL",
  "model_confidence": 0.99,
  "class_probabilities": {
    "NORMAL": 0.99,
    "OVERCURRENT": 0.0,
    "OVERHEAT": 0.0,
    "STOPPED": 0.0,
    "UNBALANCE": 0.01
  },
  "anomaly_status": "NORMAL",
  "anomaly_score": -0.072,
  "baseline_status": "READY",
  "health_index": 99.8,
  "maintenance_score": 99,
  "maintenance_advice": "Healthy",
  "risk_score": 0.07,
  "risk_category": "LOW",
  "recommended_action": "Continue routine monitoring.",
  "contributing_reasons": ["Operating within healthy baseline and threshold limits"],
  "calibration_pending": false,
  "safety_override_triggered": false,
  "confirmation_count": 0
}
```

---

## 5. AI Engine & Simulator Integration

- **Shared Models, Isolated State:** All motors share **one** `MotorFaultPredictor` (`motor_fault_model.pkl`) and **one** baseline-normalized `SharedIsolationForestDetector`, while per-motor `filtered_rpm`, `previous_health`, 3-window fault confirmation, and robust `median + MAD` baselines remain isolated per `motor_id`.
- **Restart Continuity:** On startup, `_restore_from_database()` reloads registered motors, baseline buffers/statistics, shared Isolation Forest fit (for `READY` motors), and recent EMA/fault-confirmation states from SQLite.
- **No Auto-Baseline Trust:** `NORMAL` Random Forest predictions on `/readings` do **not** advance baseline calibration unless explicit healthy confirmation (`POST /baseline/start` with `confirm_healthy=true`, or explicit `confirm_healthy_baseline=true` while `CALIBRATING`) passes contamination checks.
- **Simulator Runner ([`scripts/run_simulation.py`](file:///d:/PredictX_AI/scripts/run_simulation.py)):** Reuses `MultiMotorSimulator` cleanly, sends `150` vibration + `500` current + RPM + temp windows (`source="SIMULATED"`) through `PredictXBackendService`, retains `scenario_label` strictly as metadata, and verified a 6-motor (`NORMAL`, `OVERCURRENT`, `OVERHEAT`, `UNBALANCE`, `STOPPED`, `UNKNOWN_COMPOUND`) run into an isolated database (`36` stored readings, `2` high-risk motors).

---

## 6. Test Results

Executed inside `.venv`:
```powershell
d:\PredictX_AI\.venv\Scripts\python.exe -m pytest d:\PredictX_AI\tests -v
```
Result: **64 passed in 16.24s** (`0` failures):
- [`tests/test_database.py`](file:///d:/PredictX_AI/tests/test_database.py): **2 passed** (schema, indexes, foreign keys, deactivation preserving history, strict JSON).
- [`tests/test_api.py`](file:///d:/PredictX_AI/tests/test_api.py): **5 passed** (dynamic motor CRUD, inactive protection, CWRU/Paderborn & sensor rejection, 503 missing-model safety, baseline guards & no-auto-normal calibration, history pagination/time-range filtering, overview).
- [`tests/test_backend_integration.py`](file:///d:/PredictX_AI/tests/test_backend_integration.py): **2 passed** (state/baseline/IF restoration across restart, 6-motor simulator-to-backend integration).
- Existing Step 2, 2.5, 3, 4A, and 4C suites: **55 passed**.

*(Note: Under Windows sandboxed terminals where loopback TCP `socketpair()` is blocked, FastAPI `TestClient`'s `anyio` event loop requires normal local execution outside the restricted sandbox.)*

---

## 7. How to Run Backend & Simulation

```powershell
# Start local FastAPI backend (bound to 127.0.0.1:8000)
d:\PredictX_AI\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Run simulated fleet data through the backend service
d:\PredictX_AI\.venv\Scripts\python.exe scripts/run_simulation.py --motors 4 --scenarios NORMAL,OVERCURRENT,OVERHEAT,UNBALANCE --calibration-windows 20 --windows 10
```

---

## 8. Security & Technical Limitations

1. **Localhost Prototype Only (No Auth / Rate Limiting Yet):** Default binding is `127.0.0.1:8000`. Authentication (API keys/OAuth), role-based authorization, TLS, CORS hardening, request rate limiting, and reverse-proxy controls **must** be implemented before exposing this backend to external networks.
2. **Provisional Thresholds & Condition Indicators:** Health thresholds and risk scores remain uncalibrated rule/bench defaults and do **not** represent failure probabilities or Remaining Useful Life (RUL).
3. **Simulation Integration Disclaimer:** `scripts/run_simulation.py` verifies software persistence and inference integration only—not real-world fault detection accuracy.
