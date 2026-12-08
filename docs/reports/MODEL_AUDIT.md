# PredictX AI — Reference Model & Repository Audit (`MODEL_AUDIT.md`)

**Audit Scope:** Step 1 Inspection Only (No new models trained; reference repositories unmodified; `.pkl` binaries not blindly unpickled).  
**Target Platform:** PredictX AI — Multi-sensor predictive maintenance for **four rotating electric motors** monitoring **Vibration, Temperature, Electrical Current, and RPM** using Python, FastAPI, Scikit-learn, XGBoost, NumPy, Pandas, SQLite, and Streamlit.  
**Reference Repositories Audited:**
1. `references/multisensor_reference` — *Real-Time Motor Health Monitoring and Predictive Fault Detection* (Author: Aishik Tokdar)
2. `references/bearing_reference` — *Motor Bearing Predictive Maintenance* (Remote: `premkumarrs/motor-bearing-predictive-maintenance`)

---

## Executive Summary & Repository Structure Comparison

| Attribute | `references/multisensor_reference` | `references/bearing_reference` |
| :--- | :--- | :--- |
| **Primary Focus** | Embedded ESP32 multi-sensor motor fault classification + deterministic health index | Bearing vibration benchmark suite (CWRU), turbofan RUL (NASA), and ESP32 physical-rig PoC |
| **Sensors Covered** | 3-axis Vibration (ADXL345 @ 100 Hz), Current (ACS712 20A), Temp (DS18B20), RPM (IR) | 3-axis Vibration (ADXL345 @ 100 Hz), Temp (DS18B20), RPM (Hall-effect) — **No current** (physical rig); 12 kHz 1-axis DE vibration (CWRU); 21 aero sensors (NASA) |
| **License** | **MIT License** (explicit `LICENSE` file, Copyright 2026 Aishik Tokdar) | **MIT License** stated in `README.md` (no standalone `LICENSE` file in repo; bundles CWRU & NASA external datasets) |
| **Key Directories** | `Firmware/`, `Firmware_old/`, `LCD_Display/`, `Machine_Learning/`, `Docs/`, `hardware/`, `Images/` | `data/external/`, `data/raw/`, `data/processed/`, `ml/fault_classification/`, `ml/rul_prediction/`, `models/`, `scripts/`, `src/` |
| **Alignment with PredictX AI** | **High** — Exact 4-sensor match (Vibration, Temp, Current, RPM) | **Partial / Domain-Specific** — High-rate 12 kHz CWRU vibration & 32-feature physical rig lack current; NASA FD001 is aero-engine data |

---

## A. Available Pretrained Models

All model artifacts discovered across both reference repositories (verified on disk; older script references to `models/fault_classifier.pkl` and `models/anomaly_detector.pkl` in `bearing_reference` have no saved `.pkl` files in `models/`):

| # | Repository | Exact File Path | Size (bytes) | Artifact Format | Runtime Role in Source Repo |
| :-: | :--- | :--- | ---: | :--- | :--- |
| 1 | `multisensor_reference` | `Machine_Learning/motor_fault_model.pkl` | 1,090,039 | `joblib` pickle (Scikit-learn estimator) | Offline comparison Random Forest classifier |
| 2 | `multisensor_reference` | `Machine_Learning/tinyml_model.pkl` | 4,671 | `joblib` pickle (Scikit-learn estimator) | Source Decision Tree for TinyML C export |
| 3 | `multisensor_reference` | `Machine_Learning/motor_model.h` *(also synced at `Firmware/motor_model.h`, `Firmware_old/motor_model.h`)* | 3,177 | C++ header (`Eloquent::ML::Port::DecisionTree`) | On-device ESP32 inference model (SHA-256 verified export of `tinyml_model.pkl`) |
| 4 | `bearing_reference` | `models/cwru_anomaly_detector.pkl` | 3,502,040 | `joblib` dict bundle (`model`, `scaler`, `feature_columns`, metadata) | Pillar 1: Unsupervised bearing anomaly detector (CWRU) |
| 5 | `bearing_reference` | `models/cwru_xgboost.pkl` | 1,215,408 | `joblib` dict bundle (`model`, `feature_columns`, `class_names`, metadata) | Pillar 2: Supervised 4-class bearing fault classifier (CWRU) |
| 6 | `bearing_reference` | `models/nasa_fd001_xgboost.pkl` | 2,296,697 | `joblib` dict bundle (`model`, `feature_columns`, `rul_cap_cycles`, metadata) | Pillar 3: Prognostic RUL regressor (NASA C-MAPSS FD001) |
| 7 | `bearing_reference` | `models/physical_rig_classifier.pkl` | 421,873 | `joblib` bare `XGBClassifier` (feature names external in `physical_rig_feature_names.json`) | Proof-of-concept 3-class physical-rig classifier |
| 8 | `bearing_reference` | `models/lstm_proxy_rul.keras` | 467,909 | Keras `.keras` model (no bundled `StandardScaler`) | Exploratory negative-result proxy-RUL LSTM |

---

## B. Model Algorithms

| Model Artifact | Algorithm & Library | Observed Hyperparameters & Training Configuration (from source scripts) |
| :--- | :--- | :--- |
| `motor_fault_model.pkl` | `sklearn.ensemble.RandomForestClassifier` | `n_estimators=100`, `min_samples_leaf=2`, `random_state=42`; sample weights: equal class mass with inverse-sqrt 30 s class/block density (`training.py`, `train_motor_model.py`) |
| `tinyml_model.pkl` & `motor_model.h` | `sklearn.tree.DecisionTreeClassifier` (exported via `micromlgen.port`) | `max_depth=6`, `min_samples_leaf=3`, `random_state=42`; same class/block sample weighting (`training.py`, `train_tinyml_model.py`, `convert_to_c.py`) |
| `cwru_anomaly_detector.pkl` | `sklearn.ensemble.IsolationForest` + `StandardScaler` | `n_estimators=300`, `contamination=0.01`, `random_state=42`, `n_jobs=-1`; fit strictly on healthy baseline (`cwru_anomaly_detection.py`) |
| `cwru_xgboost.pkl` | `xgboost.XGBClassifier` | `n_estimators=350`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=0.85`, `objective="multi:softprob"`, `num_class=4`, `eval_metric="mlogloss"`, `random_state=42` (`cwru_xgboost.py`) |
| `nasa_fd001_xgboost.pkl` | `xgboost.XGBRegressor` | `n_estimators=500`, `max_depth=6`, `learning_rate=0.05`, `subsample=0.85`, `colsample_bytree=0.85`, `objective="reg:squarederror"`, `eval_metric="mae"`, `random_state=42`; piecewise linear target capped at `125.0` cycles (`nasa_fd001_xgboost.py`) |
| `physical_rig_classifier.pkl` | `xgboost.XGBClassifier` | `n_estimators=100`, `max_depth=4`, `learning_rate=0.08`, `subsample=0.85`, `colsample_bytree=0.85`, `eval_metric="mlogloss"`, `random_state=42` (`train_physical_rig_model.py`) |
| `lstm_proxy_rul.keras` | `tensorflow.keras.Sequential` (2-layer LSTM) | `Input(30, 23)` -> `LSTM(64, return_sequences=True)` -> `Dropout(0.2)` -> `LSTM(32)` -> `Dropout(0.2)` -> `Dense(16, relu)` -> `Dense(1, linear)`; Adam `lr=0.001`, MSE loss, EarlyStopping `patience=10` (`proxy_rul_lstm.py`) |

---

## C. Model Input Features (Exact Schemas & Order)

### 1. `multisensor_reference` (`motor_fault_model.pkl`, `tinyml_model.pkl`, `motor_model.h`) — 8 Features
Exact feature order from `Machine_Learning/training.py` (`FEATURES`) and `Firmware/features.h`:
1. `vib_rms` — Acceleration magnitude RMS ($\text{m/s}^2$, includes gravity; 150 samples @ 100 Hz)
2. `vib_mean` — Acceleration magnitude mean ($\text{m/s}^2$)
3. `vib_std` — Acceleration magnitude standard deviation ($\text{m/s}^2$, population `ddof=0`)
4. `current_rms` — Rectified current RMS (A; 500 samples)
5. `current_mean` — Absolute current mean (A)
6. `current_std` — Absolute current standard deviation (A, `ddof=0`)
7. `rpm` — EMA-filtered rotational speed (`0.7 * prev + 0.3 * raw`, RPM)
8. `temp_C` — Surface temperature (°C)

### 2. `bearing_reference` CWRU Models (`cwru_anomaly_detector.pkl`, `cwru_xgboost.pkl`) — 23 Features
> **Documentation Discrepancy Noted:** `bearing_reference/README.md` (line 217) and `dashboard.py` (lines 664, 801) refer to "21" features, whereas the actual code (`cwru_xgboost.py` lines 94–131) and `data/processed/cwru_feature_importance.csv` extract and use **23 features** per 4,096-sample window (~0.341 s @ 12 kHz Drive-End `_DE_time`):

- **Time-Domain (12, in order):** `mean`, `std`, `variance`, `rms`, `peak`, `peak_to_peak`, `crest_factor`, `kurtosis`, `skewness`, `impulse_factor`, `shape_factor`, `clearance_factor`
- **Frequency-Domain via Welch PSD (11, in order):** `dominant_frequency_hz`, `spectral_rms`, `spectral_energy`, `spectral_centroid_hz`, `spectral_bandwidth_hz`, `spectral_kurtosis`, `spectral_entropy`, `band_energy_0_1000_hz`, `band_energy_1000_2000_hz`, `band_energy_2000_4000_hz`, `band_energy_4000_6000_hz`

### 3. `bearing_reference` Physical-Rig Classifier (`physical_rig_classifier.pkl`) — 32 Features
Exact order from `data/processed/physical_rig_feature_names.json` and `scripts/train_physical_rig_model.py` (100-sample / 1.0 s window @ 100 Hz):
- `accel_x_mean`, `accel_x_std`, `accel_x_rms`, `accel_x_peak`, `accel_x_p2p`, `accel_x_crest` (1–6)
- `accel_y_mean`, `accel_y_std`, `accel_y_rms`, `accel_y_peak`, `accel_y_p2p`, `accel_y_crest` (7–12)
- `accel_z_mean`, `accel_z_std`, `accel_z_rms`, `accel_z_peak`, `accel_z_p2p`, `accel_z_crest` (13–18)
- `vibration_mean`, `vibration_std`, `vibration_rms`, `vibration_peak`, `vibration_p2p`, `vibration_crest` (19–24)
- `spectral_rms`, `dominant_freq`, `spectral_centroid`, `spectral_energy` (25–28)
- `temperature_mean`, `temperature_std`, `rpm_mean`, `rpm_std` (29–32)

### 4. `bearing_reference` NASA FD001 RUL (`nasa_fd001_xgboost.pkl`) — 88 Features
Exact order from `ml/rul_prediction/nasa_fd001_xgboost.py`:
- `cycle`, `setting_1`, `setting_2`, `setting_3` (4)
- `sensor_1` through `sensor_21` (21 raw channels)
- For each `sensor_1`..`sensor_21`: `{sensor}_diff`, `{sensor}_rolling_mean` (5-cycle), `{sensor}_rolling_std` (5-cycle) (63 engineered features)

### 5. `bearing_reference` LSTM Proxy RUL (`lstm_proxy_rul.keras`) — Shape `(30, 23)`
30-second sequences of 23 features (`proxy_rul_lstm.py` `MODEL_FEATURES`):
- 21 physical features (`temperature_mean`, `temperature_std`, `rpm_mean`, `rpm_std`, `rpm_min`, `rpm_max`, `accel_x_std`, `accel_x_rms`, `accel_x_peak`, `accel_y_std`, `accel_y_rms`, `accel_y_peak`, `accel_z_std`, `accel_z_rms`, `accel_z_peak`, `vibration_mean`, `vibration_std`, `vibration_rms`, `vibration_peak`, `vibration_min`, `vibration_range`) + `health_score` + `anomaly_score`.

---

## D. Output Classification Labels & Formats

| Model | Task | Output Type & Exact Labels / Mapping |
| :--- | :--- | :--- |
| `motor_fault_model.pkl` | Multi-class Fault Classification | String class labels via `.predict()` / `.predict_proba()`: `["NORMAL", "OVERCURRENT", "OVERHEAT", "STOPPED", "UNBALANCE"]` |
| `tinyml_model.pkl` / `motor_model.h` | Multi-class Fault Classification | `.pkl`: string labels above. `motor_model.h` C++ `predict()`: `0=NORMAL`, `1=OVERCURRENT`, `2=OVERHEAT`, `3=STOPPED`, `4=UNBALANCE` |
| *Firmware Runtime Wrapper* (`ai_engine.h`, `health_model.h`) | Safety & Health Post-Processing | Adds runtime states `SENSOR_ERROR` and `LOW_HEALTH` (`health < 30`). Computes deterministic `MotorHealth` (`0–100`, `-1` invalid) and `MaintenanceScore` (`0–100` pts, `-1` invalid; `>80` Healthy, `>30–80` Service Soon, `0–30` Immediate Maintenance Required) |
| `cwru_anomaly_detector.pkl` | Unsupervised Anomaly Detection | `predict()` -> `+1` (normal) / `-1` (anomaly), mapped to `"NORMAL"` / `"ANOMALY"`; negated `decision_function()` (`-raw_decision`) so higher = more anomalous |
| `cwru_xgboost.pkl` | Bearing Defect Localization | Integer `0..3` (`CLASS_NAMES = ["NORMAL", "BALL", "INNER_RACE", "OUTER_RACE"]`) + 4-class `predict_proba()` |
| `physical_rig_classifier.pkl` | Condition Classification | Integer `0..2` (`{0: "NORMAL", 1: "IMBALANCE", 2: "MISALIGNMENT"}`) + 3-class `predict_proba()` |
| `nasa_fd001_xgboost.pkl` | Prognostic Regression | Non-negative float (`np.maximum(pred, 0.0)`): remaining operating cycles (training target capped at `125.0`) |
| `lstm_proxy_rul.keras` | Exploratory Proxy Regression | Non-negative float: `proxy_RUL_prediction_hours` (hours until `health_score` reaches `30.0`) |

---

## E. Preprocessing, Scaling & Inference Code Locations

### Preprocessing & Scaling
- **No feature scaling (`StandardScaler` / `MinMaxScaler`)** is applied to any tree-based model (`motor_fault_model.pkl`, `tinyml_model.pkl`, `cwru_xgboost.pkl`, `nasa_fd001_xgboost.pkl`, `physical_rig_classifier.pkl`). In `multisensor_reference/Firmware/features.h`, `normalizeFeatures()` is intentionally an empty no-op.
- **`cwru_anomaly_detector.pkl`** requires `StandardScaler` (fitted on healthy loads 0–2 HP and stored inside the `.pkl` bundle under `"scaler"`).
- **`lstm_proxy_rul.keras`** requires `StandardScaler` fitted on `TRAIN_RECORDINGS` (`proxy_rul_lstm.py`), which is **not** saved inside the `.keras` file.
- **Strict Windowing & Signal Rules:**
  - `multisensor_reference`: 150-sample vibration magnitude $\sqrt{a_x^2+a_y^2+a_z^2}$ **retaining gravity** (~9.81 $\text{m/s}^2$, 100 Hz); 500-sample rectified current (`abs(I)`, deadband `< 0.05 A` zeroed) using Welford's single-pass variance and $\text{RMS} = \sqrt{\text{var} + \text{mean}^2}$; domain guards reject nonfinite values, negative magnitudes/RPM, `rpm > 3000`, or `temp_C` outside `[-55, 125]`.
  - `cwru_*`: 4,096 samples @ 12 kHz (`_DE_time`), Welch PSD (`nperseg=min(1024, 4096)`), `kurtosis(fisher=False, bias=False)`, `skew(bias=False)`.
  - `physical_rig_classifier.pkl`: 100 samples @ 100 Hz (1.0 s), Welch PSD (`nperseg=min(len, 64)`), `std(ddof=0)`.
  - `nasa_fd001_xgboost.pkl`: Per-`unit` sorted `diff().fillna(0.0)` and trailing 5-cycle `rolling(5, min_periods=1).mean()` / `.std(ddof=0).fillna(0.0)`.

### Original Inference Code
- **`multisensor_reference`**: No standalone Python inference script is included; `training.py` / `convert_to_c.py` call `joblib.load()` and `model.predict(df[FEATURES])`. Live production inference is in C++:
  - `Firmware/ai_engine.h` (`runAI()`, `classifyFault()`, `updateFaultState()` with `ABNORMAL_CONFIRM_COUNT = 3` and threshold bypass `temp >= 60.0 °C` or `currentRMS >= 0.25 A`)
  - `Firmware/features.h` (`buildFeatureArray()`), `Firmware/sensors.h`, `Firmware/health_model.h`, `Firmware/Firmware.ino`.
- **`bearing_reference`**: `dashboard.py` displays precomputed CSV results and streams raw ESP32 serial data **without running live ML inference**. Model inference is only embedded inside the pipeline scripts (`cwru_anomaly_detection.py`, `cwru_xgboost.py`, `nasa_fd001_xgboost.py`, `train_physical_rig_model.py`, `proxy_rul_lstm.py`).

---

## F. Dataset Information (Real vs. Synthetic Clearly Distinguished)

| Dataset | Repo | Provenance / Type | Scale & Composition | Suitability for PredictX AI |
| :--- | :--- | :--- | :--- | :--- |
| `Machine_Learning/dataset.txt` | `multisensor_reference` | **Real** ESP32 benchtop motor-fan telemetry | **919** raw rows; **833** distinct vectors (`NORMAL`: 532, `OVERCURRENT`: 110, `STOPPED`: 77, `UNBALANCE`: 68, `OVERHEAT`: 46). No motor/run IDs; `OVERHEAT` concentrated in one 30 s block. | **High** — Matches all 4 PredictX AI sensors (`vib`, `current`, `rpm`, `temp`). |
| `Machine_Learning/synthetic_dataset.csv` | `multisensor_reference` | **Synthetic** (`SYNTHETIC_RULE_SIMULATION` via `generate_synthetic_data.py`) | **640** artificial rows (128 per class) generated from uniform range rules. **Not used** in checked-in `.pkl` models (`--synthetic` experimental flag only). | Software testing / rule priors only; **never** valid for physical evaluation. |
| `data/external/CWRU-dataset` | `bearing_reference` | **Real** lab bearing rig (Case Western Reserve Univ.) | **65** Drive-End 12 kHz `.mat` signals across 0–3 HP loads; 2,272 windows (4,096 samples each): Normal, Ball, Inner Race, Outer Race (`0.007"–0.028"`). | Bearing vibration benchmark only; requires 12 kHz waveform data. |
| `data/external/nasa_cmapps` (FD001) | `bearing_reference` | **Synthetic / Simulated** turbofan engine degradation (NASA C-MAPSS) | 100 train engines (20,631 rows) + 100 test engines + `RUL_FD001.txt`; 21 aero sensors + 3 flight settings. | **Not applicable** to electric motors (different physics & sensors). |
| `data/raw/*.csv` (Physical Rig) | `bearing_reference` | **Real** custom ESP32 benchtop motor-rig telemetry | **9** runs × 90,000 samples @ 100 Hz = **810,000** raw samples (**8,100** 1 s windows): 3 `normal`, 3 `imbalance`, 3 `misalignment`. | Useful for 100 Hz tri-axial mechanical fault concepts, but lacks electrical current & thermal faults. |

---

## G. Dependencies & Version Compatibility

| Source | Dependencies & Versions |
| :--- | :--- |
| `multisensor_reference/Machine_Learning/requirements.txt` | `scikit-learn==1.8.0`, `pandas>=2.2,<4`, `numpy>=1.24,<3`, `joblib>=1.4,<2`, `micromlgen==1.1.28` (Python 3.11–3.14 documented) |
| `bearing_reference/requirements.txt` | `numpy==2.5.2`, `pandas==3.0.5`, `scipy==1.18.1`, `scikit-learn==1.9.0`, `joblib==1.5.3`, `matplotlib==3.11.1`, `xgboost==3.4.1`, `tensorflow==2.21.0`, `streamlit==1.62.0`, `plotly==7.0.0`, `pyserial==3.5` (Python 3.10+ badge) |
| **Current PredictX_AI Host Environment** | System Python `3.15` (default `py`) and `3.12` (`C:\Program Files\Python312\python.exe`); **no ML packages installed yet** (`sklearn` absent; no project `.venv`). |

> [!WARNING]
> **Critical Scikit-learn Version Conflict:** `multisensor_reference` pickles were serialized with **`scikit-learn==1.8.0`** (and `convert_to_c.py` fails on `InconsistentVersionWarning`), whereas `bearing_reference` pins **`scikit-learn==1.9.0`**. Loading 1.8.0 `.pkl` files under 1.9.0 (or vice versa) causes version warnings/breakage. PredictX AI should standardize one environment and either pin `1.8.0` for `motor_fault_model.pkl` or re-fit cleanly from `dataset.txt` in a later step.

---

## H. Evaluation Methodology & Reported Results

All metrics below were directly verified from source scripts and `data/processed/*.csv` / `README.md` artifacts:

1. **`multisensor_reference` — `tinyml_model.pkl` (Decision Tree, 833 distinct real vectors):**
   - **Grouped Time-Block 5-Fold (`StratifiedGroupKFold`, 30 s blocks):** Accuracy **83.67%**, Balanced Acc **74.43%**, Macro F1 **0.6878**, Normal False-Fault Rate **14.85%** (**0% OVERHEAT recall** because all 46 overheat rows sit in one time block).
   - **Stratified 5-Fold (`StratifiedKFold`):** Accuracy **89.80%**, Balanced Acc **94.69%**, Macro F1 **0.9069**, Normal False-Fault Rate **13.72%**.
2. **`multisensor_reference` — `motor_fault_model.pkl` (Random Forest, 833 distinct real vectors):**
   - **Grouped Time-Block 5-Fold:** Accuracy **87.64%**, Balanced Acc **74.14%**, Macro F1 **0.7165**, Normal False-Fault Rate **6.95%** (**0% OVERHEAT recall** in grouped CV).
   - **Stratified 5-Fold:** Accuracy **93.52%**, Balanced Acc **94.66%**, Macro F1 **0.9314**, Normal False-Fault Rate **6.77%**.
3. **`bearing_reference` — `cwru_anomaly_detector.pkl` (Isolation Forest):**
   - Fit on 3 healthy signals (Loads 0–2 HP, 413 windows); evaluated on 1 held-out healthy signal (Load 3 HP, 118 windows) + 60 fault signals (1,741 windows) = 1,859 windows.
   - From `cwru_anomaly_evaluation.csv`: Window Accuracy **99.89%**, Balanced Acc **99.15%**, Fault Recall **100.00%** (1,741/1,741), Specificity **98.31%** (116/118; *README table erroneously prints 99.89% specificity*), ROC-AUC **1.000**, PR-AUC **1.000**; Source majority-vote Accuracy **100.00%** (61/61).
4. **`bearing_reference` — `cwru_xgboost.pkl` (4-Class XGBoost):**
   - Source-grouped split (`47/9/9` signals; `1,638/284/350` windows; `cwru_evaluation.csv`): Test Window Accuracy **98.57%**, Balanced Acc **97.84%**, Macro F1 **98.35%**, ROC-AUC OVR **0.9999**, Source Majority-Vote **100.00%** (9/9).
   - 5-Fold `GroupKFold` across 65 signals (`cwru_cross_validation_results.csv`): Mean Window Accuracy **99.06% ± 1.02%** (pop. std; sample std `1.15%`), Mean Macro F1 **98.98% ± 1.11%**, Source Accuracy **100.00%** in all 5 folds.
5. **`bearing_reference` — `nasa_fd001_xgboost.pkl` (XGBRegressor):**
   - Validated on train engines 81–100; evaluated on 100 official test engines (`nasa_fd001_rul_predictions.csv`): **MAE = 14.2361 cycles**, **RMSE = 18.6810 cycles**, **$R^2$ = 0.7979**, **Spearman = 0.8500**.
6. **`bearing_reference` — `physical_rig_classifier.pkl` (3-Class XGBoost, 32 features):**
   - Strict 3-fold recording-level CV (`*_01`, `*_02`, `*_03`; 8,100 OOF windows; `physical_rig_evaluation.csv`): Overall Accuracy **78.43%**, Balanced Acc **78.43%**, Macro F1 **78.69%**, Macro Precision **84.19%** (*`dashboard.py` fallback prints 78.96%*).
   - **Critical Discrepancy Found in `physical_rig_recording_summary.csv`:** While `bearing_reference/README.md` claims *"Majority Vote: 100%"*, actual saved results show **7/9 PASS, 2/9 FAIL**: `normal_01` achieved **0.00%** window accuracy (predicted `MISALIGNMENT`), and `imbalance_01` achieved **23.44%** window accuracy (predicted `MISALIGNMENT`), attributed in `dashboard.py` (line 1598) to baseline sensor shift in Fold 1.
7. **`bearing_reference` — `lstm_proxy_rul.keras` (Exploratory Negative Result):**
   - Recording-level split (`*_01` train, `*_02` val, `*_03` test; 1,188 test sequences in `lstm_proxy_rul_results.csv`): **MAE = 2.1256 hours**, **RMSE = 20.3560 hours**, **$R^2$ = 0.0006** (no usable predictive signal).

---

## I. Model Limitations & Compatibility Issues

1. **Sensor & Feature Incompatibility Across Repos:**
   - `multisensor_reference` is the **only** codebase covering **Electrical Current** alongside Vibration, Temperature, and RPM.
   - `cwru_*` models require **12 kHz** single-axis accelerometer waveforms (`0–6,000 Hz` Welch spectral bands) and cannot run on 100 Hz or scalar telemetry; they also have no awareness of temperature, current, or RPM.
   - `physical_rig_classifier.pkl` requires 100 Hz tri-axial `(x, y, z)` acceleration (`accel_x/y/z` stats) and lacks current & overheat classes; it also omits `feature_names_in_` metadata inside the pickle.
   - `nasa_fd001_xgboost.pkl` expects 21 simulated jet-engine channels + 3 flight settings — completely incompatible with electric motors.
2. **Dataset Size & Generalization Gaps:**
   - `multisensor_reference/dataset.txt` comes from a single benchtop fan motor without motor/run IDs; all `OVERHEAT` readings sit in one 30 s block (0% grouped CV recall for `OVERHEAT`), necessitating the deterministic threshold safety layer (`temp >= 60 °C`, `currentRMS >= 0.25 A`).
   - `bearing_reference` physical rig has only 9 runs on one motor and suffers cross-run sensor shift (`normal_01` and `imbalance_01` both failed majority vote).
3. **True RUL Gap:** Neither repository provides validated electric-motor run-to-failure RUL labels. `multisensor_reference` explicitly warns its Maintenance Score (`0–100 points`) is a condition indicator, not remaining hours; `bearing_reference`'s NASA RUL is for turbofans, and its physical-rig LSTM proxy failed ($R^2 \approx 0.0006$).
4. **Pickle Security & Version Pinning:** `.pkl` files use `joblib`/pickle (`pickle` can execute arbitrary code and breaks across `scikit-learn` `1.8.0` vs `1.9.0`). Always verify file provenance/SHA-256 and match library versions.
5. **Licensing & Attribution:** Both repos are MIT-licensed, but `bearing_reference` lacks a root `LICENSE` file and includes external CWRU / NASA datasets and a `Patent_Application.pdf` — retain MIT notices and keep third-party benchmark datasets properly attributed/isolated.

---

## J. Recommended Models for PredictX AI

For PredictX AI's 4-motor monitoring platform (**Vibration, Temperature, Electrical Current, RPM**):

1. **Integrate First (Core Primary Model): `multisensor_reference/Machine_Learning/motor_fault_model.pkl` (Random Forest) + Firmware Health/Safety Logic**
   - **Why:** It is the **only** pretrained model whose 8-feature contract (`vib_rms`, `vib_mean`, `vib_std`, `current_rms`, `current_mean`, `current_std`, `rpm`, `temp_C`) maps 1-to-1 onto all four planned PredictX AI sensors. Compared to `tinyml_model.pkl`, the Random Forest cuts the normal false-fault rate in half (`6.95%` vs `14.85%` grouped; `6.77%` vs `13.72%` stratified) and supports `.predict_proba()` confidence scores for FastAPI/Streamlit.
   - **Essential Pairing:** Port `multisensor_reference/Firmware/health_model.h` (`computeMotorHealth` + `computeMaintenanceScore`) and `ai_engine.h` (`ABNORMAL_CONFIRM_COUNT = 3` + thermal/current threshold overrides) into Python so each of the 4 motors gets per-motor state confirmation, a `0–100` health index, and `OVERHEAT`/`OVERCURRENT` protection despite the grouped CV overheat gap.
   - **Fallback / Lightweight Reference:** Retain `tinyml_model.pkl` (or `motor_model.h` logic) only as an ultra-lightweight baseline or edge-port reference.
2. **Integrate Second (Optional Phase 2 Bearing-Diagnostic Module): `cwru_anomaly_detector.pkl` + `cwru_xgboost.pkl`**
   - **Only if** PredictX AI adds a dedicated high-frequency (12 kHz) bearing vibration diagnostic mode/simulator. Do **not** feed 100 Hz scalar motor telemetry into CWRU models.
3. **Conditionally Useful (Reference Only): `physical_rig_classifier.pkl`**
   - Only usable if raw 100 Hz tri-axial `(x, y, z)` streams are simulated/captured to separate `IMBALANCE` from `MISALIGNMENT`, and requires additional calibration/validation due to its 78.43% CV accuracy and Fold-1 shift failures.
4. **Do Not Integrate:** `nasa_fd001_xgboost.pkl` (wrong domain/88 aero features) and `lstm_proxy_rul.keras` (negative experimental result, $R^2 = 0.0006$, missing scaler).

---

## K. Recommended Next Development Step

**Step 2: Environment Setup, Safe Model Verification Wrapper & Shared Feature/Health Contract (`ml/`)**
1. Create a clean Python virtual environment (Python 3.12) and resolve the `scikit-learn` version strategy upfront (either pin `scikit-learn==1.8.0` for `motor_fault_model.pkl` compatibility or explicitly decide to retrain `RandomForestClassifier` from `dataset.txt` in the unified `scikit-learn` + `xgboost` + `fastapi` + `streamlit` environment).
2. Build a standalone ML inference & health-scoring module in `ml/` that:
   - Implements the exact 8-feature window extractor (`vib_rms`, `vib_mean`, `vib_std`, `current_rms`, `current_mean`, `current_std`, `rpm`, `temp_C`) with finite/range validation,
   - Loads `motor_fault_model.pkl` safely (with SHA-256 verification), returning predicted class + probabilities,
   - Ports `computeMotorHealth`, `computeMaintenanceScore`, 3-window fault confirmation, and thermal/current threshold overrides **per motor ID (`motor_1`..`motor_4`)** with isolated per-motor state.
3. Write unit tests in `tests/` verifying feature ordering, per-motor state isolation, and inference parity against `dataset.txt` before building the multi-motor simulator, FastAPI + SQLite backend, and Streamlit dashboard.
