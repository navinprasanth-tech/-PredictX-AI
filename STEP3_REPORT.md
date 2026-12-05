# PredictX AI — Step 3 Implementation Report (`STEP3_REPORT.md`)

**Scope Completed:** Step 3 Only — Scalable multi-motor synthetic data simulator (`simulator/`), per-motor robust baseline learning (`ml/baseline.py`), shared baseline-normalized Isolation Forest anomaly detector (`ml/anomaly_detection.py`), transparent rule-based risk assessment engine (`ml/risk.py`), and unit tests.  
**Out-of-Scope (Deferred):** FastAPI backend, SQLite database, Streamlit dashboard, hardware integration, CWRU XGBoost integration, and RUL modeling. Working Step 2 behavior and reference repositories remain unmodified.

---

## 1. Simulator Architecture (`simulator/`)

| Module | Role |
| :--- | :--- |
| `simulator/scenarios.py` | Defines `SCENARIO_NAMES` (`NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`, `UNKNOWN_COMPOUND`), `ScenarioSpec`, and 4 distinct `MotorOperatingProfile` presets grounded in `dataset.txt` scales. |
| `simulator/generate_data.py` | Synthesizes reproducible 150-sample @ 100 Hz tri-axial vibration waveforms (retaining gravity), 500-sample AC/noise current waveforms, gradual temperature/vibration evolution, and RPM with EMA filtering (`0.7 * prev + 0.3 * raw`). Outputs `SimulatedWindowRecord` (`source="SIMULATED"`). |
| `simulator/motor_simulator.py` | `MultiMotorSimulator` supporting configurable `motor_count` (`1`, `4`, `10`, `20`, or arbitrary `N`) or custom `motor_ids`, per-motor RNG seeds, chronological non-overlapping clock progression, and 5 simulation modes. |

### Simulation Modes Implemented
1. **Healthy Baseline Calibration Mode** (`simulate_baseline_calibration`)
2. **Healthy Operating Simulation Mode** (`simulate_healthy_operation`)
3. **Known Fault Simulation Mode** (`simulate_known_fault` for `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE` with optional healthy warmup)
4. **Unknown Abnormality Simulation Mode** (`simulate_unknown_abnormality` for `UNKNOWN_COMPOUND`)
5. **Multiple-Motor Fleet Simulation Mode** (`simulate_fleet` with independent per-motor scenario sequences)

**Leakage Rule:** `scenario_label` and `source` are strictly simulation metadata. `SimulatedWindowRecord.model_input_features()` exposes only the 8 numeric features (`RF_FEATURE_NAMES`).

---

## 2. Operating Scenarios & Observed Generated Feature Ranges

Measured across 20 simulated windows (`seed=42`, standard profile `standard_fan_1330`, `generate_motor_series`):

| Scenario | `vib_rms` ($\text{m/s}^2$) | `vib_mean` ($\text{m/s}^2$) | `vib_std` ($\text{m/s}^2$) | `current_rms` (A) | `current_mean` (A) | `current_std` (A) | `rpm` | `temp_C` (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NORMAL** | 9.020–9.036 | 9.018–9.034 | 0.154–0.199 | 0.199–0.228 | 0.155–0.179 | 0.124–0.142 | 1330.8–1337.1 | 37.6–38.4 |
| **OVERCURRENT** | 9.021–9.037 | 9.018–9.035 | 0.162–0.209 | 0.247–0.277 | 0.195–0.218 | 0.152–0.170 | 1310.5–1318.4 | 40.6–41.4 |
| **OVERHEAT** | 9.023–9.043 | 9.019–9.040 | 0.186–0.265 | 0.205–0.235 | 0.160–0.184 | 0.128–0.146 | 1331.0–1336.5 | 60.7–64.2 |
| **STOPPED** | 9.019–9.025 | 9.019–9.024 | 0.050–0.059 | 0.039–0.045 | 0.020–0.025 | 0.034–0.037 | 0.0 | 30.3–31.5 |
| **UNBALANCE** | 9.044–9.125 | 9.031–9.098 | 0.429–0.739 | 0.216–0.246 | 0.170–0.193 | 0.134–0.152 | 1323.7–1332.4 | 42.1–42.9 |
| **UNKNOWN_COMPOUND** | 9.038–9.099 | 9.029–9.080 | 0.350–0.629 | 0.222–0.252 | 0.174–0.197 | 0.139–0.157 | 1204.0–1247.5 | 52.6–53.4 |

### Simulation Assumptions
- Gravity (~8.95–9.35 $\text{m/s}^2$) is retained in tri-axial acceleration magnitude, with vibration projected across radial and vertical axes so `vib_std` matches `dataset.txt` magnitudes.
- Current waveforms combine DC + 50 Hz AC ripple + noise so post-deadband (`0.05 A`) rectified `current_rms`, `current_mean`, and `current_std` match `dataset.txt` ratios.
- `UNKNOWN_COMPOUND` combines a secondary 37 Hz vibration harmonic, gradual vibration drift, sub-threshold thermal creep (~53 °C), 13 Hz current ripple, and RPM hunting (~1,226 RPM).

---

## 3. Individual Motor Baseline Design (`ml/baseline.py`)

- `MotorBaselineManager` stores independent calibration buffers and `MotorBaselineStats` for every registered motor (`RF_FEATURE_NAMES`).
- **Lifecycle States:** `CALIBRATING` until `min_samples` (default `20`) explicitly healthy samples are collected, then `READY`.
- **Contamination Guards:** `add_healthy_sample` and `fit_healthy_baseline` raise `BaselineContaminationError` if `is_healthy=False`, `detected_abnormal=True`, `predicted_class != "NORMAL"`, or `scenario_label != "NORMAL"`. A `READY` baseline is never silently overwritten by abnormalities; explicit `recalibrate()` / `start_recalibration()` is required.
- **Robust Statistics & Zero-Variance Fallbacks:** Computes `median` and Gaussian-scaled MAD (`1.4826 * median(|x - median|)`). When MAD $\le 10^{-9}$, falls back sequentially to `IQR / 1.3489795`, `std(ddof=0)`, and documented minimum physical floors (`MIN_FEATURE_SCALE`: `0.02` for `vib_rms`/`vib_mean`, `0.01` for `vib_std`, `0.005` for current features, `10.0` for `rpm`, `0.5` for `temp_C`).

---

## 4. Shared Isolation Forest & Leakage Prevention (`ml/anomaly_detection.py`)

- **Architecture:** Each motor's 8-feature reading is transformed via its own `MotorBaselineManager` entry into dimensionless deviations $(x - \text{median}_m) / \text{scale}_m$. **One single shared** `IsolationForest` (`n_estimators=200`, `contamination=0.02`, `random_state=42` configurable) is trained on pooled healthy normalized deviations and reused across all registered motors (including newly added motors once their own baseline reaches `READY`).
- **Train/Test Separation:** `train_from_disjoint_splits()` enforces zero object overlap and zero timestamp overlap between baseline calibration samples and Isolation Forest training samples before fitting; `fit_shared_model()` rejects any non-healthy flag or non-`NORMAL` scenario label; `score()` strips label metadata before normalization.
- **Outputs (`AnomalyResult`):** `motor_id`, `anomaly_status` (`CALIBRATING`, `NORMAL`, `ANOMALY`, or `INVALID_INPUT`), `anomaly_score` (`-decision_function`, higher = more anomalous; `None` when `CALIBRATING`/`INVALID_INPUT`), `model_version`, `is_anomalous`, and `note`. An anomaly indicates baseline deviation and is **not** automatically a known fault class.

---

## 5. Risk Assessment Formula (`ml/risk.py`)

`RiskAssessmentEngine` computes a deterministic 0–100 rule-based triage index (`RiskConfig` configurable):

$$\text{risk\_score} = \operatorname{clamp}\left(\text{sensor\_pts} + \text{health\_pts} + \text{rf\_pts} + \text{anomaly\_pts},\; 0,\; 100\right)$$

- **Sensor Reliability (`sensor_pts`):** `50.0` pts when `sensor_valid=False` or `SENSOR_ERROR` (ensures faulty sensors are never labeled `LOW` risk); `0.0` otherwise.
- **Health Index Deficit (`health_pts`):** `35.0 * (100.0 - health_index) / 100.0` for valid `health_index >= 0`.
- **Random Forest / Firmware State (`rf_pts`):** `35.0` pts on safety overrides (`OVERHEAT`/`OVERCURRENT`) or confirmed faults; `12.0 + 10.0 * confidence` on unconfirmed abnormal RF candidates (`1–2/3` windows); `0.0` on `NORMAL`/`STOPPED`.
- **Isolation Forest Anomaly (`anomaly_pts`):** `15.0 + 15.0 * min(excess / 0.15, 1.0)` when `anomaly_status == "ANOMALY"`; `0.0` when `NORMAL` or `CALIBRATING` (`calibration_pending=True`).
- **Risk Categories:** `LOW` (`< 30.0`), `MEDIUM` (`30.0 <= score < 65.0`), `HIGH` (`>= 65.0`).
- **Disclaimers:** `risk_score` is a rule-based triage score, **not** a failure probability; `anomaly_score` and RF vote proportions are **not** probabilities; `recommended_action` is inspection guidance, **not** a maintenance guarantee.

---

## 6. Test Results

Command executed inside `.venv`:
```powershell
d:\PredictX_AI\.venv\Scripts\python.exe -m pytest d:\PredictX_AI\tests -v
```
Result: **45 passed in 5.28s**:
- `tests/test_simulator.py`: 7 passed (`1, 4, 10, 20` motors, arbitrary IDs, seed reproducibility, all 6 scenarios, all 5 modes, gradual trends).
- `tests/test_baseline.py`: 3 passed (healthy-only calibration, contamination rejection, zero-variance fallbacks, isolation, recalibration).
- `tests/test_anomaly_detection.py`: 6 passed (`1, 4, 10, 20` motors, `CALIBRATING` handling, dynamic registration, leakage guards).
- `tests/test_risk.py`: 3 passed (`LOW`/`MEDIUM`/`HIGH` scoring, `SENSOR_ERROR`, `CALIBRATING`, end-to-end pipeline).
- Existing Step 2 + 2.5 tests: 26 passed (`test_feature_extraction.py`, `test_inference.py`, `test_health.py`, `test_dynamic_motors.py`).

---

## 7. Current Limitations

1. **Synthetic Data Is Not Real-World Validation:** Simulated scenarios validate software contracts, baseline isolation, and anomaly-scoring mechanics; they do **not** establish real-world motor fault detection accuracy.
2. **Provisional Thresholds & Risk Weights:** Both firmware health thresholds and `RiskConfig` weights are rule-based defaults pending calibration against site-specific motor telemetry.
3. **No Persistence / API / UI Yet:** FastAPI endpoints, SQLite storage, and Streamlit visualization remain deferred to subsequent steps.
