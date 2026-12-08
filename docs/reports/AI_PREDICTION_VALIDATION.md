# PredictX AI – AI Prediction & Scenario Validation Report

**Pretrained Model:** `models/pretrained/motor_fault_model.pkl` (`SHA-256: bfee7dcaedbf9a8ab781b48d0869e89434d3894bf4185c340db2ace9b7eaf738`)  
**Feature Schema (`RF_FEATURE_NAMES`):** `("vib_rms", "vib_mean", "vib_std", "current_rms", "current_mean", "current_std", "rpm", "temp_C")`

---

## 1. Phase 2 – Investigation of Manual Input Mismatch

### Submitted Input Values
| Feature | Manual Input | Step-3 Healthy Reference (`motor_1` median) | Default Safety Limit |
| :--- | :---: | :---: | :---: |
| `vib_rms` | `2.0 m/s²` | `9.024 m/s²` | — |
| `vib_mean` | `0.5 m/s²` | `9.023 m/s²` | — |
| `vib_std` | `0.8 m/s²` | `0.183 m/s²` | `0.35 m/s²` |
| `current_rms` | `2.5 A` | `0.217 A` | `0.25 A` (Override) |
| `current_mean` | `2.0 A` | `0.170 A` | — |
| `current_std` | `0.3 A` | `0.135 A` | — |
| `rpm` | `1330.0 RPM` | `1329.9 RPM` | `>= 100 RPM` valid floor |
| `temp_C` | `35.0 °C` | `37.95 °C` | `60.0 °C` (Override) |

### 12-Point Root-Cause Findings
1. **8-Feature Order:** Verified exact match between `ml/feature_extraction/motor_features.py` (`RF_FEATURE_NAMES`), `model_manifest.json`, and pandas DataFrame columns passed to `RandomForestClassifier`.
2. **UI-to-API Mapping:** Verified exact 1-to-1 field mapping from `5_Simulation_Lab.py` -> `POST /api/v1/motors/{id}/readings/features` -> `process_feature_reading()`. Stored DB `extracted_features` on `motor_1` (`2026-12-06T05:07:02Z`) matched every entered number (`{"vib_rms":2.0,"vib_mean":0.5,"vib_std":0.8,"current_rms":2.5,"current_mean":2.0,"current_std":0.3,"rpm":1330.0,"temp_C":35.0}`).
3. **Units, Types, Ranges:** All 8 values are finite floats within schema limits, **but** the pretrained bench model uses **gravity-retained acceleration** (`~9.0–9.4 m/s²`) and **low-power ACS37800 rectified current** (`~0.22 A` healthy). Entering `vib_mean=0.5 m/s²` omits gravity (~`9.81 m/s²`) and `current_rms=2.5 A` is **10×** the `0.25 A` overcurrent limit.
4. **No Accidental Overwrite:** Verified backend does not mutate or rescale `FeatureReadingCreateRequest` values before inference or storage.
5. **Baseline State:** `motor_1` had 20 calibrated samples (`median current_rms = 0.217 A`, `median vib_rms = 9.024 m/s²`).
6. **Per-Motor Baseline Normalization:** Isolation Forest correctly normalized the submission against `motor_1`'s own baseline, producing `ANOMALY` (`score = +0.0976` against `motor_1..4` fleet DB, `+0.0423` on isolated fresh DB).
7. **Safety Override (`OVERCURRENT`):** `current_rms = 2.5 A >= 0.25 A` deliberately triggers deterministic Safety Override `OVERCURRENT` (`ml/health.py:284-288`).
8. **Health Index (`0.0/100`):** `vib_ratio = 0.8/0.35 = 2.286` (`vib_stress = 84.3`) and `current_ratio = 2.5/0.25 = 10.0` (`current_stress = 282.0`) yield `raw_health = -266.3`, pulling `0.3*raw + 0.7*prev` below zero, clamped to `0.0/100`. Consecutive healthy windows recover EMA monotonically (`0.0 -> 30.0 -> 51.0 -> 65.7 -> 76.0+`).
9. **RF vs Safety Engine Divergence:** The Random Forest trees split heavily on elevated `vib_std = 0.8` + anomalous `vib_rms/mean`, yielding vote shares: `UNBALANCE: 47.72%`, `NORMAL: 25.20%`, `OVERCURRENT: 24.73%`, `OVERHEAT: 2.36%`, `STOPPED: 0.0%`. Meanwhile, the deterministic Safety Override rules enforced `OVERCURRENT` due to `2.5 A >= 0.25 A`.
10. **Displayed Confidence Attribution (Bug Fixed):** `47.7%` was **solely the Random Forest vote share for `UNBALANCE`**, NOT confidence in `OVERCURRENT`. `5_Simulation_Lab.py` previously rendered `Confirmed: OVERCURRENT (47.7%)` on the RF card; this was corrected to separate **Random Forest Prediction** (`RF vote share: 47.7%`) from **Safety Override** (`TRIGGERED (OVERCURRENT)`) and **Final Runtime Status** (`OVERCURRENT`).
11. **Maintenance & Risk Scores:** `maintenance_score = max(0, int(1.25 * (0.0 - 20))) = 0` (`Immediate Maintenance Required`); `risk_score = 35.0 (health deficit) + 35.0 (safety override) + 19.2–24.8 (anomaly excess) = 89.2–94.8/100 (HIGH)` — calculated accurately as an operational triage index.
12. **Latest Reading Match:** Dashboard fetched the exact newest row (`ORDER BY timestamp DESC, rowid DESC LIMIT 1`).

---

## 2. Phase 3 – Four-Scenario Validation Results

Evaluated on fresh isolated calibrated motors (`min_samples = 20`, calibrated against `DEFAULT_PROFILES[0]`, clean initial `health = 100.0`) via the real backend pipeline without altering model weights or thresholds:

| Scenario | Input Vector (`vib_rms, vib_mean, vib_std, curr_rms, curr_mean, curr_std, rpm, temp_C`) | Expected Behaviour | Actual RF Prediction (Vote Share) | Anomaly Result (Score) | Safety Override | Final Runtime Status | Health Index | Risk Score / Cat. | Maintenance Recommendation |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **Test A: Normal** | `9.028, 9.026, 0.178, 0.214, 0.167, 0.133, 1334.0, 38.0` | Healthy `NORMAL`, `LOW` risk | `NORMAL` (`100.0%`) | `NORMAL` (`-0.1631`) | `False` | `NORMAL` | `97.7 / 100` (`maint: 97`) | `0.81` / `LOW` | *Continue routine monitoring.* |
| **Test B: Overcurrent** | `9.029, 9.027, 0.185, 0.272, 0.214, 0.168, 1314.0, 41.0` | Electrical overload (`>=0.25 A`) | `OVERCURRENT` (`93.4%`) | `ANOMALY` (`+0.0261`) | `True` (`OVERCURRENT`) | `OVERCURRENT` | `95.6 / 100` (`maint: 94`) | `54.15` / `MEDIUM` | *Promptly inspect motor for overcurrent threshold exceedance, verify electrical load and cooling, and monitor trend closely.* |
| **Test C: Overheating** | `9.033, 9.030, 0.218, 0.220, 0.172, 0.137, 1333.0, 62.5` | Thermal warning (`>=60.0 °C`) | `OVERHEAT` (`82.7%`) | `NORMAL` (`-0.0050`) | `True` (`OVERHEAT`) | `OVERHEAT` | `95.1 / 100` (`maint: 93`) | `36.72` / `MEDIUM` | *Promptly inspect motor for overheat threshold exceedance, verify electrical load and cooling, and monitor trend closely.* |
| **Test D: Unbalance (1st window)** | `9.085, 9.066, 0.585, 0.231, 0.182, 0.143, 1328.0, 42.5` | `UNBALANCE` RF candidate + anomaly | `UNBALANCE` (`69.5%`) | `ANOMALY` (`+0.0542`) | `False` | `NORMAL` (`1/3` confirm) | `81.0 / 100` (`maint: 76`) | `46.03` / `MEDIUM` | *Increase monitoring cadence and inspect motor for emerging unmodeled anomalies or operating-regime shifts.* |
| **Test D: Unbalance (3rd window)** | Same × 3 consecutive windows | Confirmed `UNBALANCE` fault (`3/3`) | `UNBALANCE` (`69.5%`) | `ANOMALY` (`+0.0542`) | `False` | `UNBALANCE` (`3/3` confirmed) | Decays progressively | Escalates to `HIGH` | *Schedule immediate physical inspection of bearings, alignment, and operating telemetry...* |

> **Notes on Observed Model Behaviour:**
> - Single-window `Test B` & `Test C` start at `MEDIUM` risk (`54.15` and `36.72`) because EMA health begins at `100.0` (`~95` after window 1) and escalates toward `HIGH` as sustained fault windows depress the EMA health deficit.
> - `Test C` (`temp_C=62.5`) sits near the Isolation Forest boundary (`-0.0050 -> NORMAL`), while both Random Forest (`82.7%`) and Safety Override (`>= 60 °C`) detect the thermal fault reliably.
> - `Test D` demonstrates the intended 3-window anti-chatter filter (`ml/health.py:291-299`): window 1 flags an unconfirmed `UNBALANCE` candidate + `ANOMALY`, and 3 consecutive windows confirm `final_status = UNBALANCE` at `HIGH` risk.
