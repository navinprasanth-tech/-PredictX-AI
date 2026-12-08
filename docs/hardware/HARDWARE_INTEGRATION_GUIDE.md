# PredictX AI — Hardware Integration Guide (`HARDWARE_INTEGRATION_GUIDE.md`)

> [!IMPORTANT]
> **Current Hardware Status:** Physical ESP32-S3 hardware is **NOT connected or integrated yet**. This document specifies the planned FastAPI HTTP contract so future ESP32-S3 firmware or an edge gateway can stream live motor telemetry without rebuilding the backend, AI engine, SQLite schema, or Streamlit dashboard.

---

## 1. Planned Edge Architecture

```text
MPU6050 (100 Hz 3-axis accel) ──┐
MLX90614 (IR Surface Temp °C)  ─┼──► ESP32-S3 Controller (Wi-Fi) ──► FastAPI Backend (HTTP POST)
ACS37800 (500-sample Current)  ─┤                                          │
Hall-Effect Sensor (RPM)       ─┘                                          ▼
                                                    AI Engine -> SQLite (data/predictx.db) -> Streamlit Dashboard
```

- **Do NOT transmit individual 100 Hz samples as separate HTTP requests.** Buffer each complete sensor window (`150` vibration samples at `100 Hz` ≈ 1.5 s; `500` current samples) on the ESP32-S3 or local edge gateway before issuing one HTTP `POST`.
- **Transmission Cadence:** An initial prototype may collect a window and transmit approximately once every **2 seconds** (or matching the ~1.5 s window step), but the transmission interval **must be configurable** in firmware and validated against actual Wi-Fi latency, sensor acquisition jitter, and motor thermal/electrical dynamics.

---

## 2. Required Motor Identifier & Onboarding First

Before streaming hardware readings for a physical motor:
1. Register the motor once via **Motor Management & Passport** (or `POST /api/v1/motors`) with a unique `motor_id` (e.g., `"pump_bay2_m01"`).
2. Choose the matching onboarding mode (`NEW_MOTOR`, `EXISTING_USED_MOTOR`, or `UNKNOWN_CONDITION`).
3. Ensure `is_active = true` (`PATCH /api/v1/motors/{motor_id}` returns `409 MOTOR_INACTIVE` if disabled).

---

## 3. Supported FastAPI Submission Routes

The ESP32-S3 firmware / gateway can use **either** of the two validated ingestion endpoints under `/api/v1/motors/{motor_id}/`:

### Option A — Raw Window Submission (`POST /api/v1/motors/{motor_id}/readings`) *Recommended when sending full sensor windows*

FastAPI executes Step 2 feature extraction identically to the C++ firmware port (`ml/feature_extraction/`):
- `vibration_samples`: Exactly **150** samples at `100 Hz`, either `150` scalar magnitudes (`sqrt(ax^2 + ay^2 + az^2)`, retaining gravity `~9.81 m/s²`, floor `>= 0.1 m/s²`) **or** `150` tri-axial `[ax, ay, az]` lists.
- `current_samples`: Exactly **500** current readings in Amperes (backend applies `0.05 A` deadband and rectifies `|I|`). Notice zero-offset calibration of unloaded ACS37800 ADC bias is expected on the device prior to transmission.
- `rpm`: Non-negative scalar `[0.0, 3000.0]`. Set `apply_rpm_ema: true` so the backend maintains isolated per-motor EMA (`0.7 * previous + 0.3 * raw`).
- `temp_c`: Surface temperature in Celsius `[-55.0, 125.0]` (`-127.0` sentinel is explicitly rejected as invalid/disconnected).
- `source`: Must be set to **`"HARDWARE"`**.
- `timestamp` *(optional)*: UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SSZ`); backend generates current UTC time if omitted.

**Example JSON Payload (Option A):**
```json
{
  "vibration_samples": [[0.12, -0.05, 9.81], "... 150 [ax, ay, az] rows ..."],
  "current_samples": [0.19, -0.18, "... 500 float samples (A) ..."],
  "rpm": 1475.0,
  "temp_c": 41.2,
  "timestamp": "2026-12-06T09:45:00Z",
  "source": "HARDWARE",
  "apply_rpm_ema": true
}
```

### Option B — Edge-Extracted 8-Feature Submission (`POST /api/v1/motors/{motor_id}/readings/features`)

Use this lower-bandwidth payload ONLY if the ESP32-S3 computes the exact Step 2 population statistics (`ddof=0`, gravity retained, `0.05 A` deadband) on-device:

```json
{
  "vib_rms": 9.814,
  "vib_mean": 9.812,
  "vib_std": 0.185,
  "current_rms": 0.221,
  "current_mean": 0.175,
  "current_std": 0.134,
  "rpm": 1475.0,
  "temp_c": 41.2,
  "timestamp": "2026-12-06T09:45:00Z",
  "source": "HARDWARE"
}
```

---

## 4. Distinguishing `HARDWARE` vs `SIMULATED` Data & Freshness Detection

- Every reading stored in SQLite (`readings.source`) requires either `"HARDWARE"` or `"SIMULATED"`.
- Streamlit displays distinct badges (**HARDWARE** teal vs **SIMULATED** violet vs **UNKNOWN SOURCE**) across `Operations Overview`, `Motor Explorer`, `Alerts & Maintenance`, `Simulation Lab`, and `System & Sensor Monitoring`.
- **Freshness / Stale Detection:** The dashboard evaluates reading age (`now_utc - reading.timestamp`) against the configurable stale threshold (`default = 120 s`) on `System & Sensor Monitoring` and `Operations Overview`:
  - `FRESH`: age `<= threshold` and valid sensors.
  - `STALE`: age `> threshold` (flags interrupted transmissions without falsely claiming hardware unplug detection unless a communication heartbeat confirms it).
  - `SENSOR ERROR`: out-of-range / `-127 °C` sentinel / NaN rejected with HTTP `422` or flagged in health state.

---

## 5. Connecting Future Hardware Without Rebuilding the Frontend

1. Keep the FastAPI backend (`uvicorn backend.main:app`) running with a reverse proxy, TLS, and API-key / bearer authentication enabled before placing it on a plant Wi-Fi LAN.
2. Flash the ESP32-S3 controller with the Wi-Fi credentials, target motor ID, configurable window interval, and Option A or Option B `POST` request setting `"source": "HARDWARE"`.
3. Verify incoming `"HARDWARE"` badges and `FRESH` indicators immediately in **System & Sensor Monitoring** and **Motor Explorer**—zero Streamlit UI code changes are required.
