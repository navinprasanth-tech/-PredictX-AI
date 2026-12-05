# PredictX AI — Step 2 Implementation Report (`STEP2_REPORT.md`)

**Scope Completed:** Step 2 & Step 2.5 — Isolated Python 3.12 environment, MIT license & portability packaging (`models/pretrained/`), SHA-256 verified model loading, multi-sensor feature extraction, shared Random Forest inference wrapper, dynamic multi-motor registry & health engine, and unit tests.  
**Out-of-Scope (Deferred):** FastAPI backend, SQLite persistence, Streamlit dashboard, hardware serial DAQ, CWRU XGBoost integration, RUL prediction, and new model training. Reference repositories remain unmodified.

---

## 1. Files Created

| File | Purpose |
| :--- | :--- |
| `requirements.txt` | Pinned Step 2 Python 3.12 dependencies (`scikit-learn==1.8.0`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `joblib==1.6.0`, `pytest==9.2.0`). |
| `model_manifest.json` | Provenance, MIT attribution, and SHA-256 manifest pointing to `models/pretrained/motor_fault_model.pkl`. |
| `models/pretrained/motor_fault_model.pkl` | Portable copy (1,090,039 bytes) of the pretrained Random Forest artifact for GitHub deployment without `references/`. |
| `models/pretrained/LICENSE` | Exact MIT License notice (`Copyright (c) 2026 Aishik Tokdar`) preserved alongside the redistributed artifact. |
| `models/pretrained/ATTRIBUTION.md` | Upstream author, repository URL, MIT license, SHA-256, and dataset provenance record. |
| `ml/__init__.py` | Package marker and public exports for `ml/` (`MotorRegistry`, `MotorBaseline`, `MotorHealthMonitor`, `SharedMotorInferenceEngine`, `MotorFaultPredictor`). |
| `ml/feature_extraction/__init__.py` | Exports core 8-feature extractors, diagnostic extractors, and validation helpers. |
| `ml/feature_extraction/vibration.py` | 100 Hz / 150-sample vibration magnitude + core RF stats (`vib_rms`, `vib_mean`, `vib_std`) and diagnostic metrics (peak, peak-to-peak, kurtosis, skewness, crest factor, FFT). |
| `ml/feature_extraction/current.py` | 500-sample rectified current extraction with `0.05 A` deadband (`current_rms`, `current_mean`, `current_std`) + diagnostic variation metrics. |
| `ml/feature_extraction/motor_features.py` | RPM EMA (`0.7 * prev + 0.3 * curr`), DS18B20 temperature validation (`[-55, 125] °C`, `-127` rejected), canonical 8-feature ordering, and DataFrame builder. |
| `ml/model_loader.py` | SHA-256 pre-load verification, `InconsistentVersionWarning`-as-error deserialization guard, and model contract validation. |
| `ml/inference.py` | `MotorFaultPredictor`, `InferenceResult`, and `SharedMotorInferenceEngine` (one shared classifier across arbitrary registered motors). |
| `ml/health.py` | Port of `Firmware/health_model.h`, `ai_engine.h`, `alerts.h`, and `config.h` with `MotorRegistry`, `MotorBaseline`, and isolated per-motor state/history. |
| `tests/test_feature_extraction.py` | Unit tests for all mathematical features, windowing rules, invalid-input rejection, and `dataset.txt` schema consistency. |
| `tests/test_inference.py` | Unit tests for SHA-256 verification, contract checks, shuffled-key invariance, and 100% prediction/probability parity against `motor_fault_model.pkl`. |
| `tests/test_health.py` | Unit tests for health scoring, maintenance score/advice, 3-window fault confirmation, safety overrides, `LOW_HEALTH`, `SENSOR_ERROR`, and 4-motor isolation. |
| `tests/test_dynamic_motors.py` | Unit tests for dynamic `MotorRegistry` add/remove, per-motor `MotorBaseline` isolation, shared single classifier verification, and 1, 4, 10, and 20 motor scaling. |
| `STEP2_REPORT.md` | This Step 2 technical report. |

---

## 2. Environment & Dependencies

- **Python Interpreter:** Python `3.12.10` in isolated virtual environment `.venv/` (`d:\PredictX_AI\.venv\Scripts\python.exe`). System Python was not modified.
- **Installed Packages (`.venv`):**
  - `scikit-learn==1.8.0` (exact match to the serialized `motor_fault_model.pkl`)
  - `numpy==2.5.5`
  - `pandas==3.1.2`
  - `scipy==1.18.1`
  - `joblib==1.6.0`
  - `pytest==9.2.0`

---

## 3. Feature Extraction Methods

### Core 8-Feature Random Forest Pipeline (`ml/feature_extraction/`)
Reproduces `references/multisensor_reference/Firmware/sensors.h` and `Machine_Learning/training.py`:
1. **Vibration (`vibration.py`):**
   - Window: **150 samples at 100 Hz** (~1.5 s). Accepts 1D magnitudes or `(150, 3)` tri-axial `(ax, ay, az)` where $\text{mag} = \sqrt{a_x^2 + a_y^2 + a_z^2}$, **retaining gravity** (~9.81 $\text{m/s}^2$).
   - Rejects non-finite values, wrong window sizes, and magnitudes `< 0.1` $\text{m/s}^2$.
   - Computes population mean (`vib_mean`), population std (`vib_std`, `ddof=0`), and `vib_rms = sqrt(var + mean^2)`.
2. **Current (`current.py`):**
   - Window: **500 samples**. Applies `0.05 A` deadband (`|I| < 0.05 -> 0.0`), takes absolute magnitude `|I|`, and computes `current_mean`, `current_std` (`ddof=0`), and `current_rms = sqrt(var + mean^2)`.
3. **RPM & Temperature (`motor_features.py`):**
   - RPM EMA filter: `0.7 * previous_rpm + 0.3 * raw_rpm`, bounded to `[0.0, 3000.0]`.
   - Temperature bounded to `[-55.0, 125.0] °C` with explicit rejection of `-127.0 °C` sentinel.

### Diagnostic-Only Features (Excluded from RF Input)
- **Vibration diagnostics (`extract_vibration_diagnostic_features`):** `rms`, `mean`, `std`, `peak` (`max(|x|)`), `peak_to_peak`, Pearson `kurtosis` (`fisher=False, bias=False` with zero-variance guard), `skewness` (`bias=False` with zero-variance guard), `crest_factor`, and 100 Hz DC-removed `rfft` features (`fft_dominant_freq_hz`, `fft_peak_magnitude`, `fft_spectral_rms`, `fft_spectral_energy`, `fft_spectral_centroid_hz`, and `0–15`, `15–35`, `35–50` Hz band energies).
- **Current diagnostics (`extract_current_diagnostic_features`):** `current_variation` (peak-to-peak of rectified deadband-filtered current) and `current_cv`.

---

## 4. Model Integration & Verification

- **Deployed Artifact:** `models/pretrained/motor_fault_model.pkl` (`DEFAULT_MODEL_PATH` in `ml/model_loader.py`), copied without modification from `references/multisensor_reference/Machine_Learning/motor_fault_model.pkl` under MIT License (`Copyright (c) 2026 Aishik Tokdar`).
- **SHA-256:** `bfee7dcaedbf9a8ab781b48d0869e89434d3894bf4185c340db2ace9b7eaf738`
- **Training Dataset Provenance (`dataset.txt`, not bundled):** `66ad6643e293369d362eb2bb5b9492f610a45d624880039bde326af3786bea4e`
- **Verified Metadata (`training_metadata_` inside artifact):** `RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=42)` trained on 833 distinct real vectors (`NORMAL`: 532, `OVERCURRENT`: 110, `STOPPED`: 77, `UNBALANCE`: 68, `OVERHEAT`: 46) with `synthetic_augmentation` disabled.
- **Safety & Portability in `ml/model_loader.py`:** Resolves `artifact_path` relative to `manifest_path`'s parent directory (never referencing `references/`), verifies SHA-256 via `hmac.compare_digest` before calling `joblib.load()`, promotes `InconsistentVersionWarning` to an error, and enforces exact `feature_names_in_` and `classes_` contracts.

---

## 5. Input / Output Schemas

### Model Inference Input (`RF_FEATURE_NAMES`, Exact Order)
1. `vib_rms` (float, $\ge 0$, $\text{m/s}^2$)
2. `vib_mean` (float, $\ge 0$, $\text{m/s}^2$)
3. `vib_std` (float, $\ge 0$, $\text{m/s}^2$)
4. `current_rms` (float, $\ge 0$, A)
5. `current_mean` (float, $\ge 0$, A)
6. `current_std` (float, $\ge 0$, A)
7. `rpm` (float, $[0, 3000]$, RPM)
8. `temp_C` (float, $[-55, 125]$, °C)

### Model Inference Output (`InferenceResult`)
- `predicted_class`: One of `NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`.
- `confidence`: `float` (`max(probabilities.values())` — Random Forest vote proportion, **not** a calibrated probability or physical failure guarantee).
- `probabilities`: `dict[str, float]` mapping all 5 classes to probabilities summing to `1.0`.
- `features`: Ordered `dict[str, float]` of the 8 validated features.

### Dynamic Motor Registry, Shared Classifier & Health Engine (`ml/health.py`, `ml/inference.py`)
- **`MotorRegistry` & `MotorHealthMonitor`:** Removed the fixed 4-motor limitation. Arbitrary non-empty motor IDs can be registered (`register_motor`) and removed (`remove_motor`) dynamically. Each motor owns an isolated `MotorHealthState` containing its own `previous_health`, `filtered_rpm`, `candidate_fault`, `abnormal_count`, `health_history`, `status_history`, and `MotorBaseline`.
- **`MotorBaseline`:** Prepares the architecture for per-motor healthy baselines (`vib_std_threshold`, `current_rms_threshold`, `temperature_threshold_c`, plus optional `vib_baseline_mean`, `vib_baseline_std`, `current_baseline_rms`, `rpm_nominal`, `temp_baseline_c`), defaulting to the source-derived provisional bench thresholds from `multisensor_reference/Firmware/config.h`:
  - `VIBRATION_THRESHOLD_STD_MS2 = 0.35`, `CURRENT_THRESHOLD_RMS_A = 0.25`, `TEMPERATURE_THRESHOLD_C = 60.0`
  - `RPM_MIN_VALID = 100.0`, `HEALTH_WARNING_LEVEL = 75.0`, `HEALTH_CRITICAL_LEVEL = 30.0`, `ABNORMAL_CONFIRM_COUNT = 3`
- **`SharedMotorInferenceEngine`:** Shares a **single** `MotorFaultPredictor` (`RandomForestClassifier`) across all registered motors without instantiating per-motor classifiers, while routing RPM EMA, health history, fault confirmation, and baselines strictly per motor ID.
- **Outputs (`MotorHealthAssessment`):** `final_status` (`NORMAL`, `OVERCURRENT`, `OVERHEAT`, `STOPPED`, `UNBALANCE`, `LOW_HEALTH`, `SENSOR_ERROR`), `health_index` (`0.0–100.0` or `-1.0`; condition indicator, **not RUL**), `maintenance_score` (`0–100` pts or `-1`), `maintenance_advice`, `warning`, `safety_override_triggered`, `confirmation_count`, and `candidate_fault`.

---

## 6. Test Results

Command executed inside `.venv`:
```powershell
d:\PredictX_AI\.venv\Scripts\python.exe -m pytest d:\PredictX_AI\tests -v
```
Result: **26 passed** (`tests/test_dynamic_motors.py`: 7 passed covering registry add/remove, per-motor baselines, and 1, 4, 10, and 20 motors; `tests/test_feature_extraction.py`: 8 passed; `tests/test_health.py`: 5 passed; `tests/test_inference.py`: 6 passed, including `test_standalone_github_deployment_without_references` verifying standalone loading and inference with zero `references/` directory).

---

## 7. Model Limitations & Unresolved Compatibility Issues

1. **Single-Motor / Single-Block Overheat Bias:** `motor_fault_model.pkl` was trained on 833 distinct vectors from one benchtop fan motor without motor/run IDs; all 46 `OVERHEAT` samples sit in one 30 s block (0% grouped CV recall for `OVERHEAT`). Thermal safety depends on the deterministic `temp_C >= 60.0` override in `ml/health.py`.
2. **Provisional Bench Thresholds:** Health thresholds (`0.35 m/s²` vib std, `0.25 A` current RMS, `60.0 °C` temp) are small benchtop motor defaults from `config.h` and will require calibration when monitoring different electric motors.
3. **Health Index Is Not RUL:** `health_index` and `maintenance_score` measure instantaneous/EMA condition deviation relative to thresholds, not remaining operating hours.
4. **Cross-Repo `scikit-learn` Pinning Conflict (Unresolved for Future CWRU Integration):** Step 2 pins `scikit-learn==1.8.0` to match `motor_fault_model.pkl`. `references/bearing_reference` requires `scikit-learn==1.9.0` (for `cwru_anomaly_detector.pkl`) and `xgboost==3.4.1`, which remain unintegrated until a later step decides whether to isolate CWRU or retrain under one unified version.
5. **No Live Hardware Calibration Pipeline Yet:** `sensors.h` current zero-offset calibration (unloaded 500-sample ADC offset) is assumed to occur upstream of `extract_current_core_features()`.

---

## 8. Step 2.5 — Model Portability & GitHub Deployment

- **Redistribution Verification:** Confirmed `references/multisensor_reference/LICENSE` grants permissive MIT License rights (*"deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software"*) conditioned on retaining the copyright and permission notice (`Copyright (c) 2026 Aishik Tokdar`).
- **Gitignore Compatibility:** `.gitignore` excludes `references/` while tracking `models/`. Placing only `motor_fault_model.pkl`, `LICENSE`, and `ATTRIBUTION.md` in `models/pretrained/` allows independent GitHub deployment without bundling external reference repositories.
- **Zero-Reference Inference Proof:** `test_standalone_github_deployment_without_references` stages `models/pretrained/` and `model_manifest.json` into an isolated temporary directory without `references/`, verifies SHA-256 and license/attribution files, loads the estimator, and executes full feature extraction + inference.
