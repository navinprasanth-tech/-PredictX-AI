# PredictX AI — Step 4C Paderborn Multi-Sensor & Public Dataset Benchmarking Report (`STEP4C_REPORT.md`)

**Scope Completed:** Step 4C Only — Paderborn University Bearing DataCenter MATLAB loader (`ml/datasets/paderborn_loader.py`), multi-rate native time-aligned windowing (`64 kHz` host / `4 kHz` mechanical / `1 Hz` temperature without interpolation or cross-rate concatenation), 77-feature multi-sensor extractor (`ml/feature_extraction/paderborn_features.py`), recording-grouped public dataset benchmarking (`ml/benchmarks.py`) kept strictly separate for Paderborn and CWRU, unit tests (`tests/test_paderborn_pipeline.py`), and this report.  
**Out-of-Scope (Deferred):** FastAPI backend, SQLite/database persistence, Streamlit dashboard, hardware integration, Remaining Useful Life (RUL) estimation, installing `xgboost`, or uploading `data/raw/` to GitHub. `references/` and `data/raw/` remain untouched.

---

## 1. Files Created / Updated

| File | Purpose |
| :--- | :--- |
| [`ml/datasets/paderborn_loader.py`](file:///d:/PredictX_AI/ml/datasets/paderborn_loader.py) | Loads all 240 Paderborn `.mat` recordings (`K001`, `KA01`, `KI01`), extracts all 7 required channels and metadata (`measurement_id`, `bearing_id`, `recording_id`, operating condition, effective/nominal sampling rates, documented units), aligns windows across the 3 native time rasters (`[t_start, t_end)`), and provides `assert_no_paderborn_leakage()`. |
| [`ml/datasets/__init__.py`](file:///d:/PredictX_AI/ml/datasets/__init__.py) | Updated to export Paderborn loader/window/leakage APIs alongside existing CWRU APIs. |
| [`ml/feature_extraction/paderborn_features.py`](file:///d:/PredictX_AI/ml/feature_extraction/paderborn_features.py) | Extracts 77 multi-sensor features (`19` `vib_*`, `19` `curr1_*`, `19` `curr2_*`, `20` `speed`/`torque`/`force`/`temp` summary & trend features) and builds a metadata-separated feature table (`PADERBORN_METADATA_COLUMNS` + `PADERBORN_FEATURE_NAMES`). |
| [`ml/benchmarks.py`](file:///d:/PredictX_AI/ml/benchmarks.py) | Runs recording-grouped `StratifiedGroupKFold` benchmarks with strict per-fold recording-overlap rejection and label-leakage rejection (`RandomForest`, `SVM_RBF`, and optional `XGBoost` when `xgboost` is installed). |
| [`tests/test_paderborn_pipeline.py`](file:///d:/PredictX_AI/tests/test_paderborn_pipeline.py) | 5 unit tests covering all 240 MAT files, non-interpolated native multi-rate windowing, 77-feature ordering & frequency/slope math, recording-level split/benchmark leakage guards, and invalid-input validation. |
| [`STEP4C_REPORT.md`](file:///d:/PredictX_AI/STEP4C_REPORT.md) | This Step 4C technical report. |

---

## 2. Paderborn MATLAB Structure, Channels & Multi-Rate Alignment

All **240 / 240** extracted MAT files in `data/raw/paderborn/extracted/` (`80` `K001` = `NORMAL`, `80` `KA01` = `OUTER_RACE`, `80` `KI01` = `INNER_RACE`, across 4 operating conditions `N09_M07_F10`, `N15_M01_F10`, `N15_M07_F04`, `N15_M07_F10`) were verified:

- **Extracted Channels & Documented Units:** Inside Paderborn MAT structs, `Y.Unit` arrays are empty (`''`); documented KAt physical units (`PADERBORN_DOCUMENTED_UNITS`) and nominal rates (`PADERBORN_NOMINAL_RATES_HZ`) are attached explicitly without mutating values:
  - **HostService (~64 kHz, 255,998–277,049 samples per ~4.0 s recording):** `vibration_1` (`m/s^2`), `phase_current_1` (`A`), `phase_current_2` (`A`)
  - **Mech_4kHz (~4 kHz, 16,001–16,008 samples):** `speed` (`rpm`), `torque` (`Nm`), `force` (`N`)
  - **Temp_1Hz (~1 Hz, 4–5 samples):** `temp_2_bearing_module` (`degC`)
- **Synchronization & Alignment Assumptions (No Blind Concatenation / No Cross-Rate Interpolation):**
  - Each channel group stays on its own native time vector (`t_host`, `t_mech`, `t_temp`), with observed bounds `t0` in `[-0.005969, 0.0] s` and `t1` in `[3.999985, 4.0] s`.
  - `segment_paderborn_windows(..., window_duration_s=1.0, n_windows=4)` partitions each ~4.0 s recording into **4 non-overlapping 1.0 s physical time windows** (`[0, 1)`, `[1, 2)`, `[2, 3)`, `[3, 4]` with upper-edge inclusion on the last window). Every native sample across all 3 rasters falls into its matching time window cleanly (`0` empty temperature bins across all `240 * 4 = 960` windows), preserving true sample counts (`host_sample_count`, `mech_sample_count`, `temp_sample_count`) without zero-padding, resampling-up, or interpolating across rates.
  - Because `temp_2_bearing_module` is ~1 Hz (typically 1–2 samples per 1.0 s window), window-level `temp_delta_c` captures intra-window thermal change when $\ge 2$ samples fall in the bin (`0.0` otherwise), while `recording_temp_slope_c_per_s` preserves the ~4 s recording-level thermal slope computed once per recording (`t_temp`, `temp_2_bearing_module`).

---

## 3. Multi-Sensor 77-Feature Pipeline (`ml/feature_extraction/paderborn_features.py`)

`build_paderborn_feature_table()` produces **960 rows × 89 columns** (`12` metadata columns + `77` numeric feature columns, zero `NaN`/`Inf`), keeping `PADERBORN_METADATA_COLUMNS` strictly separated from `PADERBORN_FEATURE_NAMES`:

- **Waveform Channels Extracted Separately (`19 × 3 = 57` features — `vib_*`, `curr1_*`, `curr2_*`):**
  - Time-domain (`ddof=0`, `fisher=False, bias=False`): `rms`, `mean`, `std`, `variance`, `peak`, `peak_to_peak`, `crest_factor`, `kurtosis`, `skewness`
  - Spectral (`scipy.signal.welch` at `fs=64000`, `nperseg=min(4096, len)`): `dominant_frequency_hz`, `spectral_rms`, `spectral_energy`, `spectral_centroid_hz`, `spectral_bandwidth_hz`, `spectral_kurtosis`, `spectral_entropy`, plus 3 band energies (`0–2,000 Hz`, `2,000–10,000 Hz`, `10,000–32,000 Hz`).
- **4 kHz Mechanical & 1 Hz Thermal Features (`20` features):**
  - `speed`: `speed_mean`, `speed_std`, `speed_min`, `speed_max`, `speed_slope_rpm_per_s`
  - `torque`: `torque_mean`, `torque_std`, `torque_min`, `torque_max`, `torque_slope_nm_per_s`
  - `force`: `force_mean`, `force_std`, `force_min`, `force_max`
  - `temp_2_bearing_module`: `temp_mean`, `temp_std`, `temp_min`, `temp_max`, `temp_delta_c`, `recording_temp_slope_c_per_s`
- **Leakage Controls:** `run_recording_grouped_benchmark()` rejects any feature list containing the label or group column (`"NEVER"` guard) and verifies zero overlap between training and validation `recording_id` / `source_filename` groups on every fold.

---

## 4. Recording-Grouped Public Dataset Benchmarks (Kept Strictly Separate)

Both datasets were evaluated separately with `StratifiedGroupKFold(..., shuffle=True, random_state=42)` (`StandardScaler + SVC(kernel="rbf", class_weight="balanced")` for `SVM_RBF`; `RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced")` for `RandomForest`):

| Dataset | Group Column | Splits | Recordings | Windows | Features | Model | Status | Accuracy | Balanced Acc | Macro F1 |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- | :--- | ---: | ---: | ---: |
| **Paderborn** | `recording_id` | 5 | 240 | 960 | 77 | `RandomForest` | `EVALUATED` | `1.0000` | `1.0000` | `1.0000` |
| **Paderborn** | `recording_id` | 5 | 240 | 960 | 77 | `SVM_RBF` | `EVALUATED` | `1.0000` | `1.0000` | `1.0000` |
| **Paderborn** | `recording_id` | 5 | 240 | 960 | 77 | `XGBoost` | `SKIPPED` (`xgboost` not in `.venv`) | `N/A` | `N/A` | `N/A` |
| **CWRU** | `source_filename` | 4 | 16 | 450 | 23 | `RandomForest` | `EVALUATED` | `1.0000` | `1.0000` | `1.0000` |
| **CWRU** | `source_filename` | 4 | 16 | 450 | 23 | `SVM_RBF` | `EVALUATED` | `0.9556` | `0.9524` | `0.9534` |
| **CWRU** | `source_filename` | 4 | 16 | 450 | 23 | `XGBoost` | `SKIPPED` (`xgboost` not in `.venv`) | `N/A` | `N/A` | `N/A` |

### 4.1 Paderborn Per-Class Breakdown (`NORMAL`: 320, `OUTER_RACE`: 320, `INNER_RACE`: 320)

- **RandomForest (5-fold recording-grouped OOF):**
  - Confusion matrix (`[NORMAL, OUTER_RACE, INNER_RACE]`): `[[320, 0, 0], [0, 320, 0], [0, 0, 320]]`
  - Per-class Precision / Recall / F1: `1.0000 / 1.0000 / 1.0000` across all 3 classes.
- **SVM_RBF (5-fold recording-grouped OOF):**
  - Confusion matrix (`[NORMAL, OUTER_RACE, INNER_RACE]`): `[[320, 0, 0], [0, 320, 0], [0, 0, 320]]`
  - Per-class Precision / Recall / F1: `1.0000 / 1.0000 / 1.0000` across all 3 classes.

### 4.2 CWRU Per-Class Breakdown (`NORMAL`: 101, `INNER_RACE`: 117, `BALL`: 116, `OUTER_RACE`: 116)

- **RandomForest (4-fold recording-grouped OOF):**
  - Confusion matrix (`[NORMAL, INNER_RACE, BALL, OUTER_RACE]`): `[[101, 0, 0, 0], [0, 117, 0, 0], [0, 0, 116, 0], [0, 0, 0, 116]]`
  - Per-class Precision / Recall / F1: `1.0000 / 1.0000 / 1.0000` across all 4 classes.
- **SVM_RBF (4-fold recording-grouped OOF — Acc `0.9556`, Balanced Acc `0.9524`, Macro F1 `0.9534`):**
  - Confusion matrix (`[NORMAL, INNER_RACE, BALL, OUTER_RACE]`): `[[87, 0, 14, 0], [0, 117, 0, 0], [0, 0, 116, 0], [6, 0, 0, 110]]`
  - Per-class metrics:
    - `NORMAL` (`101`): precision `0.9355`, recall `0.8614`, F1 `0.8969`
    - `INNER_RACE` (`117`): precision `1.0000`, recall `1.0000`, F1 `1.0000`
    - `BALL` (`116`): precision `0.8923`, recall `1.0000`, F1 `0.9431`
    - `OUTER_RACE` (`116`): precision `1.0000`, recall `0.9483`, F1 `0.9735`

### 4.3 CWRU vs. Paderborn Architectural Comparison (Never Merged)

| Dimension | CWRU (`Step 4A` + `ml/benchmarks.py`) | Paderborn (`Step 4C`) |
| :--- | :--- | :--- |
| **Sensors & Rates** | Single-modality vibration (`12 kHz` fault; `48 kHz -> 12 kHz` anti-aliased normal) | 7 heterogeneous channels at 3 native rates (`64 kHz` vib + 2 currents, `4 kHz` speed/torque/force, `1 Hz` temp) |
| **Classes / Labels** | `NORMAL`, `INNER_RACE`, `BALL`, `OUTER_RACE` (4 classes, 16 files / 450 windows) | `NORMAL`, `OUTER_RACE`, `INNER_RACE` (3 classes from `K001`, `KA01`, `KI01`, 240 files / 960 windows) |
| **Feature Schema** | 23 bearing features (`CWRU_FEATURE_NAMES`) | 77 multi-sensor features (`PADERBORN_FEATURE_NAMES`) |
| **Benchmark Handling** | Kept strictly separate (`4-fold` grouped by `source_filename`) | Kept strictly separate (`5-fold` grouped by `recording_id`) |

---

## 5. Mandatory Scientific Disclosures & Limitations

1. **Three-Bearing Subset Limitation (No Bearing-Level Generalization Claim):** Our downloaded Paderborn subset contains **only 3 physical bearing specimens** (`K001` = healthy, `KA01` = artificial EDM outer race damage, `KI01` = artificial EDM inner race damage), 1 specimen per fault class. Recording-grouped cross-validation (`StratifiedGroupKFold` by `recording_id`) prevents window-level leakage across folds, **but it does not prove generalization to unseen physical bearings, natural fatigue faults, or different motor rigs.** With 1 bearing per class, specimen/rig-specific signatures (and artificial EDM damage signatures) cannot be separated from bearing-independent fault physics.
2. **Public Rig Sensors $\neq$ PredictX AI Deployment Sensors:** Paderborn's `64 kHz` industrial piezo/current bench (`vibration_1`, `phase_current_1`, `phase_current_2`, `4 kHz` torque/force/speed, `1 Hz` bearing module temperature) and CWRU's `12 kHz` accelerometer rig do **not** match PredictX AI's future embedded hardware (`100 Hz` IMU/vibration, clamp current, temperature, Hall/tachometer RPM, `8`-feature Random Forest schema in [`ml/feature_extraction/motor_features.py`](file:///d:/PredictX_AI/ml/feature_extraction/motor_features.py)).
3. **Optional Dependency Status (`XGBoost`):** `xgboost` is intentionally not installed in `.venv` (`requirements.txt` pins `scikit-learn==1.8.0` for Step 2 portability); `XGBoost` benchmark entries were cleanly recorded as `SKIPPED` while `RandomForest` and `SVM_RBF` were evaluated.
4. **Git & Raw Data Hygiene:** `data/raw/` and `references/` remain gitignored and unmodified.

---

## 6. Test Suite Verification

Command executed inside `.venv`:
```powershell
d:\PredictX_AI\.venv\Scripts\python.exe -m pytest d:\PredictX_AI\tests -v
```
Result: **55 passed in 14.20s** (`tests/test_paderborn_pipeline.py`: 5 new tests passed; all 50 existing Step 2, 2.5, 3, and 4A tests passed).
