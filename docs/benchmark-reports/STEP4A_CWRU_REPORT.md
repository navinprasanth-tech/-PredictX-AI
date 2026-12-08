# PredictX AI — Step 4A CWRU Pipeline Report (`STEP4A_CWRU_REPORT.md`)

**Scope Completed:** Step 4A Only — CWRU MATLAB dataset loader (`ml/datasets/cwru_loader.py`), anti-alias resampling of 48 kHz Normal baselines to 12 kHz, 4,096-sample windowing, 23-feature bearing signal extractor (`ml/feature_extraction/cwru_features.py`), pretrained `cwru_xgboost.pkl` compatibility & overlap audit, and unit tests (`tests/test_cwru_pipeline.py`).  
**Out-of-Scope (Deferred):** Paderborn integration, CWRU model retraining, FastAPI, Streamlit, database persistence, and hardware integration. Reference repositories and `data/raw/cwru/*.mat` remain unmodified.

---

## 1. Files Created

| File | Purpose |
| :--- | :--- |
| `ml/datasets/__init__.py` | Exports CWRU dataset loader, resampling, windowing, and leakage-guard APIs. |
| `ml/datasets/cwru_loader.py` | Loads all 16 CWRU `.mat` files via file-ID-based variable selection, resamples 48 kHz Normal recordings to 12 kHz, preserves raw signals & metadata, segments 4,096-sample windows, and guards against duplicate signals or split leakage. |
| `ml/feature_extraction/cwru_features.py` | Extracts the exact 23 time-domain (12) and Welch PSD spectral (11) bearing features in `cwru_xgboost.pkl` order. |
| `tests/test_cwru_pipeline.py` | Unit tests covering all 16 files, 48 kHz -> 12 kHz anti-alias resampling, `99.mat` deduplication, 23-feature calculations & ordering, 4,096-sample windowing, and recording-level split isolation. |
| `STEP4A_CWRU_REPORT.md` | This Step 4A technical report. |

---

## 2. Loaded File Counts, Sampling Frequencies & Extracted Windows

`load_cwru_dataset("data/raw/cwru")` loaded **16 / 16** `.mat` files and `segment_cwru_windows(..., window_size=4096, step_size=4096, channel="DE")` produced **450 non-overlapping 12 kHz windows** (`NORMAL`: 101, `INNER_RACE`: 117, `BALL`: 116, `OUTER_RACE`: 116):

| File | Condition | Load | RPM | Original $f_s$ | Raw Samples | Target $f_s$ | 12 kHz Samples | Resampling | 4,096-Sample DE Windows | Selected DE Variable | Ignored Variables |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- |
| `97.mat` | `NORMAL` | 0 HP | `1796` | 48,000 Hz | 243,938 | 12,000 Hz | 60,985 | `resample_poly(up=1, down=4)` | 14 | `X097_DE_time` | `[]` |
| `98.mat` | `NORMAL` | 1 HP | `None` | 48,000 Hz | 483,903 | 12,000 Hz | 120,976 | `resample_poly(up=1, down=4)` | 29 | `X098_DE_time` | `[]` |
| `99.mat` | `NORMAL` | 2 HP | `None` | 48,000 Hz | 485,063 | 12,000 Hz | 121,266 | `resample_poly(up=1, down=4)` | 29 | `X099_DE_time` | `X098_DE_time`, `X098_FE_time`, `ans` |
| `100.mat` | `NORMAL` | 3 HP | `1725` | 48,000 Hz | 485,643 | 12,000 Hz | 121,411 | `resample_poly(up=1, down=4)` | 29 | `X100_DE_time` | `[]` |
| `105.mat` | `INNER_RACE` | 0 HP | `1797` | 12,000 Hz | 121,265 | 12,000 Hz | 121,265 | `none` (exact copy) | 29 | `X105_DE_time` | `[]` |
| `106.mat` | `INNER_RACE` | 1 HP | `1772` | 12,000 Hz | 121,991 | 12,000 Hz | 121,991 | `none` (exact copy) | 29 | `X106_DE_time` | `[]` |
| `107.mat` | `INNER_RACE` | 2 HP | `1748` | 12,000 Hz | 122,136 | 12,000 Hz | 122,136 | `none` (exact copy) | 29 | `X107_DE_time` | `[]` |
| `108.mat` | `INNER_RACE` | 3 HP | `1721` | 12,000 Hz | 122,917 | 12,000 Hz | 122,917 | `none` (exact copy) | 30 | `X108_DE_time` | `[]` |
| `118.mat` | `BALL` | 0 HP | `1796` | 12,000 Hz | 122,571 | 12,000 Hz | 122,571 | `none` (exact copy) | 29 | `X118_DE_time` | `[]` |
| `119.mat` | `BALL` | 1 HP | `1772` | 12,000 Hz | 121,410 | 12,000 Hz | 121,410 | `none` (exact copy) | 29 | `X119_DE_time` | `[]` |
| `120.mat` | `BALL` | 2 HP | `1748` | 12,000 Hz | 121,556 | 12,000 Hz | 121,556 | `none` (exact copy) | 29 | `X120_DE_time` | `[]` |
| `121.mat` | `BALL` | 3 HP | `1722` | 12,000 Hz | 121,556 | 12,000 Hz | 121,556 | `none` (exact copy) | 29 | `X121_DE_time` | `[]` |
| `130.mat` | `OUTER_RACE` | 0 HP | `1796` | 12,000 Hz | 121,991 | 12,000 Hz | 121,991 | `none` (exact copy) | 29 | `X130_DE_time` | `[]` |
| `131.mat` | `OUTER_RACE` | 1 HP | `1773` | 12,000 Hz | 122,426 | 12,000 Hz | 122,426 | `none` (exact copy) | 29 | `X131_DE_time` | `[]` |
| `132.mat` | `OUTER_RACE` | 2 HP | `1750` | 12,000 Hz | 121,410 | 12,000 Hz | 121,410 | `none` (exact copy) | 29 | `X132_DE_time` | `[]` |
| `133.mat` | `OUTER_RACE` | 3 HP | `1725` | 12,000 Hz | 122,571 | 12,000 Hz | 122,571 | `none` (exact copy) | 29 | `X133_DE_time` | `[]` |

- **Channel Availability:** `*_DE_time` and `*_FE_time` extracted for all 16 files; `*_BA_time` extracted for all 12 fault files and preserved as `None` for the 4 Normal files.
- **Missing RPM Preserved:** `98.mat` and `99.mat` omit `RPM` inside the MAT files; `rpm` is preserved as `None` rather than synthesized.
- **Original Signal Preservation:** Every `CWRURecording` retains `de_signal_raw`, `fe_signal_raw`, and `ba_signal_raw` at `original_sample_rate_hz` alongside the `12_000 Hz` arrays.

---

## 3. Duplicate Handling & Anti-Alias Signal Processing

1. **File-ID Variable Selection (`99.mat` Fix):** `load_cwru_recording()` selects only `X{file_id}_DE_time`, `X{file_id}_FE_time`, `X{file_id}_BA_time`, and `X{file_id}RPM`. For `99.mat` (`file_id="099"`), it extracts `X099_DE_time` and `X099_FE_time` while explicitly ignoring `X098_DE_time`, `X098_FE_time`, and `ans`.
2. **Cross-File Duplicate Signal Guard:** `load_cwru_dataset()` tracks both `selected_de_variable` and raw `de_signal_sha256` across loaded recordings and raises `DuplicateSignalError` if any duplicate signal variable or identical payload is encountered.
3. **Anti-Alias Resampling:** `resample_vibration_signal()` uses `scipy.signal.resample_poly(vec, up=1, down=4)` (zero-phase Kaiser-windowed FIR anti-alias low-pass filter before decimation) for 48 kHz -> 12 kHz conversion, verified in `tests/test_cwru_pipeline.py` to attenuate out-of-band 15 kHz tones to $< 0.01$ RMS ($> 40\text{ dB}$ attenuation).

---

## 4. 23-Feature Extraction Validation (`ml/feature_extraction/cwru_features.py`)

Reproduces `references/bearing_reference/ml/fault_classification/cwru_xgboost.py` (`welch(fs=12000, nperseg=min(1024, 4096))`, `ddof=0` variance/std, `kurtosis(fisher=False, bias=False)`, `skew(bias=False)`):
- **Time-Domain (1–12):** `mean`, `std`, `variance`, `rms`, `peak`, `peak_to_peak`, `crest_factor`, `kurtosis`, `skewness`, `impulse_factor`, `shape_factor`, `clearance_factor`
- **Frequency-Domain (13–23):** `dominant_frequency_hz`, `spectral_rms`, `spectral_energy`, `spectral_centroid_hz`, `spectral_bandwidth_hz`, `spectral_kurtosis`, `spectral_entropy`, `band_energy_0_1000_hz`, `band_energy_1000_2000_hz`, `band_energy_2000_4000_hz`, `band_energy_4000_6000_hz`

Exact 23-element tuple equality against `feature_columns` inside `references/bearing_reference/models/cwru_xgboost.pkl` and `cwru_feature_importance.csv` was verified in `test_cwru_23_feature_order_matches_reference_model`. Across all 450 windows from the 16 files, all 23 features are finite with zero `NaN`/`Inf` values.

---

## 5. Pretrained `cwru_xgboost.pkl` Compatibility & Leakage Assessment

Inspection of `references/bearing_reference/ml/fault_classification/cwru_xgboost.py` (`RANDOM_STATE=42`, `grouped_split`) and `data/processed/cwru_predictions.csv` revealed critical overlap and compatibility constraints:

1. **100% Recording Overlap Across Splits (No Independent Test Claim Permitted):**
   - **In `cwru_xgboost.pkl` Train Split (12 of our 16 files + duplicate):** `97.mat`, `100.mat`, `105.mat`, `106.mat`, `107.mat`, `108.mat`, `118.mat`, `119.mat`, `120.mat`, `121.mat`, `131.mat` (`131@6_1.mat`), `133.mat` (`133@6_3.mat`), plus duplicate `X098_DE_time` extracted from `99_Normal_2.mat`.
   - **In `cwru_xgboost.pkl` Validation Split (2 of our 16 files):** `98.mat`, `130.mat` (`130@6_0.mat`).
   - **In `cwru_xgboost.pkl` Test Split (2 of our 16 files):** `99.mat` (`X099_DE_time`), `132.mat` (`132@6_2.mat`).
   - **Conclusion:** Because 14 of the 16 files were directly used to train or validate `cwru_xgboost.pkl` (and the reference repo's `99_Normal_2.mat` even leaked `X098_DE_time` across validation and train), **these 16 recordings MUST NOT be used to claim independent test accuracy for `cwru_xgboost.pkl`.**
2. **48 kHz Normal Sampling Discrepancy:** `cwru_xgboost.py` did **not** resample `97–100` from 48 kHz to 12 kHz (`cwru_xgboost.pkl` saw raw 48 kHz Normal windows mis-scaled as 12 kHz), whereas our Step 4A loader properly downsamples `97–100` to 12 kHz. Consequently, `cwru_xgboost.pkl`'s `NORMAL` spectral decision boundaries differ from properly resampled 12 kHz `NORMAL` features.
3. **Dependency Gap (Unchanged in Step 4A):** `cwru_xgboost.pkl` requires `xgboost==3.4.1` and `scikit-learn==1.9.0`, whereas PredictX AI's `.venv` currently pins `scikit-learn==1.8.0` for `motor_fault_model.pkl` (and does not install `xgboost` yet).
4. **Leakage Guard in PredictX AI:** `assert_no_recording_leakage()` enforces strict disjointness of `source_filename` and `bearing_id` across future train/validation/test splits.

---

## 6. Complete Test Results

Command executed inside `.venv`:
```powershell
d:\PredictX_AI\.venv\Scripts\python.exe -m pytest d:\PredictX_AI\tests -v
```
Result: **50 passed in 6.82s** (`tests/test_cwru_pipeline.py`: 5 new tests passed; all 45 existing Step 2, 2.5, and 3 tests passed).
