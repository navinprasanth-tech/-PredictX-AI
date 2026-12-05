# Paderborn Bearing Dataset Subset Verification Report (`PADERBORN_VERIFICATION.md`)

**Subset Downloaded:** `K001.rar`, `KA01.rar`, `KI01.rar` from `https://groups.uni-paderborn.de/kat/BearingDataCenter/`  
**Locations:** `data/raw/paderborn/archives/` | `data/raw/paderborn/extracted/` | `data/raw/paderborn/manifest.json`  
**Scope:** Step 4B Only — Download, RAR integrity verification, extraction preserving original structure, `.mat` readability & metadata inspection (no signal processing, no model training, no backend/dashboard changes, CWRU untouched).

---

## 1. Archive Download, Integrity & Extraction Summary

| Archive | Bearing Condition | File Size (bytes) | SHA-256 | Format | Extraction Tool | Archive Entries | `.mat` Files | PDFs | Missing / Corrupted |
| :--- | :--- | ---: | :--- | :---: | :--- | ---: | ---: | ---: | :---: |
| `K001.rar` | Healthy baseline (`K001`) | 173,881,721 | `0f119ebdb28fb2f4d9fac1beb1319429f63f7ae1256c23c872f280f3560918e5` | `RAR4` | `bsdtar 3.8.9` (`libarchive 3.8.9`) | 83 | 80 | 2 | **0 / 0** |
| `KA01.rar` | Artificial outer-race damage (`KA01`) | 166,571,438 | `6a6be1e11132730cc6f560d51eacedcbfd5fd74b829e9d8d3728c6c8a7cd4c0e` | `RAR4` | `bsdtar 3.8.9` (`libarchive 3.8.9`) | 83 | 80 | 2 | **0 / 0** |
| `KI01.rar` | Artificial inner-race damage (`KI01`) | 175,265,779 | `b1dd6d99bb64d556f889fefaedb7e6e672900f5f015125615feaae776f055348` | `RAR4` | `bsdtar 3.8.9` (`libarchive 3.8.9`) | 83 | 80 | 2 | **0 / 0** |
| **Total** | **3 bearings** | **515,718,938** | Verified in `manifest.json` | `RAR4` | `tar.exe` (7-Zip/UnRAR not installed) | **249** | **240** | **6** | **0 / 0** |

- **TLS & HTML Guard:** Downloaded via `curl.exe` using strict Windows OS TLS verification (`Schannel`), verified `Rar!` RAR4 magic headers (`Rar!\x1a\x07\x00`), tested archive directory listing (`tar -tf`), and extracted (`tar -xf`) preserving original subdirectories.
- **Git Exclusion Verified:** `git check-ignore -v` confirmed `.gitignore` (`data/raw/`) excludes `data/raw/paderborn/archives/`, `data/raw/paderborn/extracted/`, and `data/raw/paderborn/manifest.json` from Git.

---

## 2. Extracted Folder Structure

```text
data/raw/paderborn/
├── archives/
│   ├── K001.rar
│   ├── KA01.rar
│   └── KI01.rar
├── extracted/
│   ├── K001/
│   │   ├── K001.pdf
│   │   ├── measuring_log_K001.pdf
│   │   └── <OpCond>_K001_<1..20>.mat  (80 files)
│   ├── KA01/
│   │   ├── KA01.pdf
│   │   ├── measuring_log_KA01.pdf
│   │   └── <OpCond>_KA01_<1..20>.mat  (80 files)
│   └── KI01/
│       ├── KI01.pdf
│       ├── measuring_log_KI01.pdf
│       └── <OpCond>_KI01_<1..20>.mat  (80 files)
└── manifest.json
```

All **240 / 240** `.mat` files passed `scipy.io.loadmat` readability checks with **0 corrupted files**.

---

## 3. Measurement & Bearing Metadata Identified

### Operating Conditions (20 Repeat Runs Each = 80 Files / Bearing)
Every bearing folder contains the exact 4 test-bench operating conditions:
- `N09_M07_F10`: 900 RPM, 0.7 Nm load torque, 1,000 N radial load force (20 `.mat` files)
- `N15_M01_F10`: 1,500 RPM, 0.1 Nm load torque, 1,000 N radial load force (20 `.mat` files)
- `N15_M07_F04`: 1,500 RPM, 0.7 Nm load torque, 400 N radial load force (20 `.mat` files)
- `N15_M07_F10`: 1,500 RPM, 0.7 Nm load torque, 1,000 N radial load force (20 `.mat` files)

### MATLAB Struct Schema (Inspected via `scipy.io.loadmat`)
Each `.mat` file stores one top-level dSPACE MATLAB struct matching the filename stem (e.g. `N09_M07_F10_K001_1`) containing:
- **`Info`:** `RevisionMajor` (`2`), `RevisionMinor` (`1`), `MeasurementID` (`22` for `K001_1`, `31` for `KA01_1`, `21` for `KI01_1`).
- **`Description`:**
  - `General`: recording `DateTime` (e.g., `17.09.2015 19:51:22`), `Origin` (`modell_autass_05_14.sdf`, dSPACE `DS1006` Processor Board).
  - `Recording`: `StopCondition = 'Time limit: 4.000000'` (~4-second captures).
  - `Measurement`: `Length = 4`, `XAxisOffset = 0`, `StartTimestamp`, `StopTimestamp`.
- **`X` (3 Time Rasters):**
  1. `Mech_4kHz` (`16,001`–`16,008` samples, 4 kHz)
  2. `HostService` (`256,001`–`256,823` samples, 64 kHz)
  3. `Temp_1Hz` (`5` samples, 1 Hz)
- **`Y` (7 Synchronized Measurement Channels):**

| Channel Name | Raster | Nominal Rate | Sample Count (~4 s) | Physical Quantity |
| :--- | :--- | ---: | ---: | :--- |
| `vibration_1` | `HostService` | 64 kHz | ~256,001–256,823 | Bearing housing acceleration |
| `phase_current_1` | `HostService` | 64 kHz | ~256,001–256,823 | Motor stator phase current 1 |
| `phase_current_2` | `HostService` | 64 kHz | ~256,001–256,823 | Motor stator phase current 2 |
| `force` | `Mech_4kHz` | 4 kHz | ~16,001–16,008 | Radial bearing load force |
| `speed` | `Mech_4kHz` | 4 kHz | ~16,001–16,008 | Shaft rotational speed |
| `torque` | `Mech_4kHz` | 4 kHz | ~16,001–16,008 | Load torque |
| `temp_2_bearing_module` | `Temp_1Hz` | 1 Hz | 5 | Bearing module temperature |

*(Note: Unlike CWRU, Paderborn simultaneously records **vibration, dual-phase motor current, speed (RPM), and bearing temperature**, aligning directly with PredictX AI's four sensor modalities—subject to future downsampling/alignment if integrated.)*

---

## 4. Attribution & License Compliance (**CC BY-NC 4.0**)

- **Dataset:** Paderborn University Bearing Data Center (Chair of Design and Drive Technology — KAt, Paderborn University, Germany).
- **Primary Citation:** C. Lessmeier, J. K. Kimotho, D. Zimmer, and W. Sextro, *"Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification,"* Proceedings of the European Conference of the Prognostics and Health Management Society (PHME), 2016.
- **License:** **Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**.
- **Compliance Constraints for PredictX AI:**
  1. **Attribution Required:** Retain explicit credit to Chair of Design and Drive Technology (KAt), Paderborn University and cite Lessmeier et al. (2016) in documentation and model metadata.
  2. **Non-Commercial Use Only:** Paderborn data and any models/derivatives trained on it may only be used for research, educational, or non-commercial evaluation purposes unless separate permission is obtained from Paderborn University.
  3. **No Raw Data in GitHub:** All archives and extracted `.mat`/`.pdf` files remain strictly inside `data/raw/paderborn/`, which is excluded from version control via `.gitignore` (`data/raw/`).
