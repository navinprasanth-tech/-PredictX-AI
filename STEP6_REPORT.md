# PredictX AI — Step 6 Streamlit Industrial Dashboard Report (`STEP6_REPORT.md`)

**Scope Completed:** Step 6 Only — Multi-page Streamlit industrial monitoring UI (`dashboard/`), dark industrial theme configuration (`.streamlit/config.toml`), reusable HTTP-only API client (`dashboard/api_client.py`), reusable cards/charts/status components (`dashboard/components/`), all 5 application pages (`dashboard/pages/`), API client & dashboard unit/integration tests (`tests/test_api_client.py`, `tests/test_dashboard.py`), and documentation updates (`STEP6_REPORT.md`, `README.md`).  
**Architecture Boundary Preserved:** Streamlit communicates strictly with FastAPI over HTTP (`http://127.0.0.1:8000` default) and never accesses SQLite directly, duplicates AI inference/math, or invents fallback metrics when offline or missing data.

---

## 1. Dashboard Architecture & Files Created

| File | Responsibility |
| :--- | :--- |
| [`.streamlit/config.toml`](file:///d:/PredictX_AI/.streamlit/config.toml) | Sets default industrial dark theme (`#0B111A` canvas, `#121B28` panels, `#38BDF8` accent), localhost binding (`127.0.0.1:8501`), and headless execution. |
| [`dashboard/__init__.py`](file:///d:/PredictX_AI/dashboard/__init__.py) | Package marker. |
| [`dashboard/config.py`](file:///d:/PredictX_AI/dashboard/config.py) | `DashboardConfig`, `DEFAULT_BACKEND_URL`, `DEFAULT_TIMEOUT_SECONDS`, controlled refresh cadences (`Manual only` or `5s`/`10s`/`30s`/`60s`), and dark theme tokens. |
| [`dashboard/api_client.py`](file:///d:/PredictX_AI/dashboard/api_client.py) | Reusable `PredictXAPIClient` using `httpx.Client` with timeouts, `BackendConnectionError` / `BackendHTTPError`, `check_health()` (preserving `503 NOT_READY` details), paginated history helper, and zero fake data fallback. |
| [`dashboard/components/__init__.py`](file:///d:/PredictX_AI/dashboard/components/__init__.py) | Exports UI components and chart builders. |
| [`dashboard/components/sidebar.py`](file:///d:/PredictX_AI/dashboard/components/sidebar.py) | `PredictX AI · Intelligent Motor Health Monitoring` branding, configurable backend URL/timeout, live health probe badge, manual `Refresh Now` button, and controlled periodic refresh cadence. |
| [`dashboard/components/status_indicators.py`](file:///d:/PredictX_AI/dashboard/components/status_indicators.py) | Industrial CSS styling, KPI metric cards, `LOW`/`MEDIUM`/`HIGH` risk badges, `SIMULATED`/`HARDWARE` source pills, AI-vs-confirmed fault distinction banner, and explicit offline/HTTP error displays. |
| [`dashboard/components/motor_cards.py`](file:///d:/PredictX_AI/dashboard/components/motor_cards.py) | Dynamic grid (`render_motor_cards`) scaling to arbitrary motor counts (`0`, `1`, `4`, `10`, `20`, or any `N`) with escaped HTML and no 4-motor hardcoding. |
| [`dashboard/components/charts.py`](file:///d:/PredictX_AI/dashboard/components/charts.py) | Interactive Plotly dark charts (`history_records_to_dataframe` with `format="ISO8601"` + UTC sorting, fleet risk distribution, temperature, current RMS/mean, vibration RMS/std, RPM, Health Index, Risk Score, fault occurrences, and RF class vote proportions). |
| [`dashboard/app.py`](file:///d:/PredictX_AI/dashboard/app.py) | Operations Command Center entrypoint (`streamlit run dashboard/app.py`), page navigation links, readiness banner, fleet KPI strip, and dynamic fleet card preview. |
| [`dashboard/pages/1_Fleet_Overview.py`](file:///d:/PredictX_AI/dashboard/pages/1_Fleet_Overview.py) | Fleet Overview KPIs, Plotly risk distribution, fleet summary table, active/risk filters, and dynamically generated motor cards. |
| [`dashboard/pages/2_Motor_Management.py`](file:///d:/PredictX_AI/dashboard/pages/2_Motor_Management.py) | Arbitrary motor registration (`POST /motors`), directory view, individual thresholds, activate/deactivate (`PATCH /motors/{id}`), and explicit healthy baseline calibration controls (`GET`/`POST /baseline`). |
| [`dashboard/pages/3_Motor_Diagnostics.py`](file:///d:/PredictX_AI/dashboard/pages/3_Motor_Diagnostics.py) | Selected motor latest telemetry (`temp_C`, `current_rms`, `rpm`, `vib_rms`), RF prediction, vote confidence, anomaly status/score, Health Index, Risk Score, recommendation, `SIMULATED`/`HARDWARE` badge, RF class chart, and signal diagnostics. |
| [`dashboard/pages/4_Historical_Analytics.py`](file:///d:/PredictX_AI/dashboard/pages/4_Historical_Analytics.py) | Paginated & UTC time/source-filtered interactive Plotly graphs for temperature, current, vibration, RPM, Health Index, Risk Score, and fault occurrence counts, handling empty history safely. |
| [`dashboard/pages/5_Maintenance_Recommendations.py`](file:///d:/PredictX_AI/dashboard/pages/5_Maintenance_Recommendations.py) | Prioritized triage queue (high-risk motors sorted first), contributing reasons, inspection actions, recent alerts history, and explicit distinction between unconfirmed AI candidates / anomalies vs confirmed physical faults. |
| [`requirements.txt`](file:///d:/PredictX_AI/requirements.txt) | Added `streamlit==1.68.0` and `plotly==7.2.0` alongside existing Python 3.12 ML/FastAPI pins. |

---

## 2. Backend API Connections (Strictly HTTP)

Every dashboard page delegates all computation and storage exclusively to FastAPI (`http://127.0.0.1:8000` by default):

- `GET /api/v1/health` -> Sidebar connection indicator, Command Center model/DB readiness probe (`200 READY` vs `503 NOT_READY` vs offline).
- `GET /api/v1/overview` -> `app.py`, `1_Fleet_Overview.py`, and `5_Maintenance_Recommendations.py`.
- `GET /api/v1/motors`, `POST /api/v1/motors`, `GET /api/v1/motors/{motor_id}`, `PATCH /api/v1/motors/{motor_id}` -> `2_Motor_Management.py` and dynamic motor selectors in `3_Motor_Diagnostics.py` / `4_Historical_Analytics.py`.
- `GET /api/v1/motors/{motor_id}/baseline`, `POST /api/v1/motors/{motor_id}/baseline/start` -> `2_Motor_Management.py` and `3_Motor_Diagnostics.py`.
- `GET /api/v1/motors/{motor_id}/latest` -> `3_Motor_Diagnostics.py` and `5_Maintenance_Recommendations.py`.
- `GET /api/v1/motors/{motor_id}/history` -> `3_Motor_Diagnostics.py` (recent window log), `4_Historical_Analytics.py` (paginated time/source filtering), and `5_Maintenance_Recommendations.py` (previous alerts).

---

## 3. Installation & Local Startup Instructions

1. Ensure `.venv` has Step 6 dependencies installed (`streamlit==1.68.0`, `plotly==7.2.0`):
   ```powershell
   d:\PredictX_AI\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Start the FastAPI backend (`127.0.0.1:8000`):
   ```powershell
   d:\PredictX_AI\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```
3. (Optional) Populate simulated multi-motor fleet telemetry into `data/predictx.db`:
   ```powershell
   d:\PredictX_AI\.venv\Scripts\python.exe scripts/run_simulation.py --motors 6 --scenarios NORMAL,OVERCURRENT,OVERHEAT,UNBALANCE,STOPPED,UNKNOWN_COMPOUND --calibration-windows 20 --windows 10
   ```
4. Launch the Streamlit dashboard (`127.0.0.1:8501`):
   ```powershell
   d:\PredictX_AI\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
   ```
- *(Live startup probe executed in `.venv`: FastAPI `/api/v1/health` returned `200 READY`, Streamlit `/_stcore/health` returned `200 ok`, and `http://127.0.0.1:8511` served `200 OK`; no graphical browser screenshot file was captured in headless CLI verification.)*

---

## 4. Test Verification & Bug Fixes Caught During Testing

- Fixed `pandas==3.1.2` timestamp parsing bug in [`history_records_to_dataframe()`](file:///d:/PredictX_AI/dashboard/components/charts.py#L69) by passing `format="ISO8601"` (preventing integer-second vs fractional-second `.500000` simulator timestamps from turning into `NaT`).
- New Step 6 tests verified in [`tests/test_api_client.py`](file:///d:/PredictX_AI/tests/test_api_client.py) (`4` tests) and [`tests/test_dashboard.py`](file:///d:/PredictX_AI/tests/test_dashboard.py) (`3` integration suites using Streamlit `AppTest` bridged over HTTP to real FastAPI + SQLite temporary databases):
  - API client validation, connection/timeout handling, `503`/`404`/JSON error handling, and paginated `fetch_history_records()`.
  - Offline backend handling and empty motor registry (`0` motors) across `app.py` and all 5 pages.
  - Multi-motor dynamic display (`6` simulated motors + `spare_no_data` + UI-registered `pump_ui_registered_08`), missing telemetry states (`has_readings=False`), motor registration form over HTTP, risk badges, and all 9 Plotly chart builders.

---

## 5. Limitations

1. **Localhost Prototype Only (No Auth / TLS Yet):** Streamlit (`127.0.0.1:8501`) and FastAPI (`127.0.0.1:8000`) do not enforce authentication, authorization, or TLS; network exposure requires production authentication and reverse-proxy security first.
2. **Manual Baseline Sample Submission Scope:** `2_Motor_Management.py` starts/resets baseline calibration cleanly and displays `CALIBRATING`/`READY` statistics, while bulk healthy sample windows arrive via `POST /api/v1/motors/{id}/baseline/start`, `POST /readings` (`confirm_healthy_baseline=true`), or `scripts/run_simulation.py` (no hardware DAQ upload implemented yet).
3. **Decision Disclaimers Preserved:** Random Forest confidence is an internal tree-vote proportion (not a calibrated probability), Isolation Forest `ANOMALY` does not equate to a known physical fault, and `health_index` / `risk_score` are operational triage indicators—not Remaining Useful Life (RUL).
