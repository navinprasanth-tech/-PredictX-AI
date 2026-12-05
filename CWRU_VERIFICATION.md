# CWRU Bearing Dataset Verification Report (`CWRU_VERIFICATION.md`)

**Inspected Directory:** `data/raw/cwru/`  
**Manifest Verified:** `data/raw/cwru/manifest.json`  
**Inspection Scope:** Read-only file, MATLAB structure, variable, metadata, and SHA-256 verification (no files modified; no features extracted; no models trained).

---

## 1. Overall Verification Summary

| Check | Result | Details |
| :--- | :--- | :--- |
| **Expected Files Present** | **PASS (16 / 16)** | `97.mat`–`100.mat`, `105.mat`–`108.mat`, `118.mat`–`121.mat`, `130.mat`–`133.mat` |
| **Missing Files** | **None (0)** | `[]` |
| **Extra / Unexpected Files** | **None (0)** | Only the 16 `.mat` files + `manifest.json` exist in `data/raw/cwru/` |
| **Corrupted / HTML Files** | **None (0)** | All 16 load cleanly via `scipy.io.loadmat` as `MATLAB 5.0 MAT-file` (`ver=1.0`, `PCWIN`) |
| **Total `.mat` Payload Size** | **65,714,760 bytes** | ~62.67 MiB across 16 files |
| **Manifest & SHA-256 Match** | **PASS (16 / 16)** | Recomputed disk sizes and SHA-256 hashes match `data/raw/cwru/manifest.json` 100% |
| **Git Exclusion** | **PASS** | `.gitignore` (`data/raw/`) excludes all downloaded files and `manifest.json` |

---

## 2. File-by-File Verification & MATLAB Variables

| File | Condition | Size (bytes) | `scipy.io.loadmat` | SHA-256 Match | Vibration Signal Variables (`float64`) | Samples / Channel | Scalar / Other Variables |
| :--- | :--- | ---: | :---: | :---: | :--- | ---: | :--- |
| `97.mat` | `NORMAL` | 3,903,344 | Valid (MATLAB 5.0) | Yes | `X097_DE_time`, `X097_FE_time` | 243,938 | `X097RPM` = `1796` (`uint16`) |
| `98.mat` | `NORMAL` | 7,742,720 | Valid (MATLAB 5.0) | Yes | `X098_DE_time`, `X098_FE_time` | 483,903 | *(No RPM variable)* |
| `99.mat` | `NORMAL` | 15,503,928 | Valid (MATLAB 5.0) | Yes | `X099_DE_time`, `X099_FE_time`, `X098_DE_time`, `X098_FE_time` | 485,063 (`X099`), 483,903 (`X098`) | `ans` = `1` (`uint8`); *(No RPM variable)* |
| `100.mat` | `NORMAL` | 7,770,624 | Valid (MATLAB 5.0) | Yes | `X100_DE_time`, `X100_FE_time` | 485,643 | `X100RPM` = `1725` (`uint16`) |
| `105.mat` | `INNER_RACE` | 2,910,768 | Valid (MATLAB 5.0) | Yes | `X105_DE_time`, `X105_FE_time`, `X105_BA_time` | 121,265 | `X105RPM` = `1797` (`uint16`) |
| `106.mat` | `INNER_RACE` | 2,928,192 | Valid (MATLAB 5.0) | Yes | `X106_DE_time`, `X106_FE_time`, `X106_BA_time` | 121,991 | `X106RPM` = `1772` (`uint16`) |
| `107.mat` | `INNER_RACE` | 2,931,672 | Valid (MATLAB 5.0) | Yes | `X107_DE_time`, `X107_FE_time`, `X107_BA_time` | 122,136 | `X107RPM` = `1748` (`uint16`) |
| `108.mat` | `INNER_RACE` | 2,950,416 | Valid (MATLAB 5.0) | Yes | `X108_DE_time`, `X108_FE_time`, `X108_BA_time` | 122,917 | `X108RPM` = `1721` (`uint16`) |
| `118.mat` | `BALL` | 2,942,112 | Valid (MATLAB 5.0) | Yes | `X118_DE_time`, `X118_FE_time`, `X118_BA_time` | 122,571 | `X118RPM` = `1796` (`uint16`) |
| `119.mat` | `BALL` | 2,914,248 | Valid (MATLAB 5.0) | Yes | `X119_DE_time`, `X119_FE_time`, `X119_BA_time` | 121,410 | `X119RPM` = `1772` (`uint16`) |
| `120.mat` | `BALL` | 2,917,752 | Valid (MATLAB 5.0) | Yes | `X120_DE_time`, `X120_FE_time`, `X120_BA_time` | 121,556 | `X120RPM` = `1748` (`uint16`) |
| `121.mat` | `BALL` | 2,917,752 | Valid (MATLAB 5.0) | Yes | `X121_DE_time`, `X121_FE_time`, `X121_BA_time` | 121,556 | `X121RPM` = `1722` (`uint16`) |
| `130.mat` | `OUTER_RACE` | 2,928,192 | Valid (MATLAB 5.0) | Yes | `X130_DE_time`, `X130_FE_time`, `X130_BA_time` | 121,991 | `X130RPM` = `1796` (`uint16`) |
| `131.mat` | `OUTER_RACE` | 2,938,632 | Valid (MATLAB 5.0) | Yes | `X131_DE_time`, `X131_FE_time`, `X131_BA_time` | 122,426 | `X131RPM` = `1773` (`uint16`) |
| `132.mat` | `OUTER_RACE` | 2,914,248 | Valid (MATLAB 5.0) | Yes | `X132_DE_time`, `X132_FE_time`, `X132_BA_time` | 121,410 | `X132RPM` = `1750` (`uint16`) |
| `133.mat` | `OUTER_RACE` | 2,942,112 | Valid (MATLAB 5.0) | Yes | `X133_DE_time`, `X133_FE_time`, `X133_BA_time` | 122,571 | `X133RPM` = `1725` (`uint16`) |

---

## 3. Vibration Signal Channels & Naming Conventions

- `*_DE_time`: **Drive-End** accelerometer time series (`(N, 1)`, `float64`) — present in **all 16** files.
- `*_FE_time`: **Fan-End** accelerometer time series (`(N, 1)`, `float64`) — present in **all 16** files.
- `*_BA_time`: **Base** accelerometer time series (`(N, 1)`, `float64`) — present in all **12 fault files** (`105`–`108`, `118`–`121`, `130`–`133`), absent in Normal baseline files (`97`–`100`).

---

## 4. Sampling Frequency & Metadata Findings

1. **No Embedded Sampling Rate Inside `.mat` Files:** None of the 16 MATLAB files store an explicit sampling-frequency field (`fs`, `Fs`, or `sample_rate`). Only MATLAB 5.0 file header strings (creation dates Jan 28–31, 2000 on `PCWIN`) and scalar `X***RPM` values (in 14 of 16 files) are present.
2. **Missing RPM Metadata in Two Normal Files:** `98.mat` and `99.mat` omit `X098RPM` / `X099RPM` (expected nominal ~1,772 and ~1,750 RPM for 1 HP and 2 HP loads per CWRU convention, not stored inside the `.mat` files).
3. **Sample-Count & Sampling-Rate Caveat for Future Processing:**
   - Fault files (`105`–`108`, `118`–`121`, `130`–`133`) contain ~121,265–122,917 samples (~10 s at **12 kHz** Drive-End rate).
   - Normal baseline files (`97`–`100`) contain 243,938 samples (`97.mat`) and 483,903–485,643 samples (`98`–`100`), matching the official CWRU 48 kHz baseline capture length (~5.1 s and ~10.1 s at **48 kHz**, or ~20.3 s and ~40.4 s if treated at 12 kHz; note these bytes are identical to `references/bearing_reference/data/external/CWRU-dataset/Normal/*.mat`). Any future CWRU feature extraction must account explicitly for the 48 kHz vs. 12 kHz baseline sampling-rate difference.
4. **Duplicate Variables Inside `99.mat`:** Upstream `99.mat` bundles `X098_DE_time` and `X098_FE_time` (483,903 samples, identical to `98.mat`) alongside `X099_DE_time` and `X099_FE_time`, plus `ans = 1`. Future loaders must select strictly the variable matching the file ID (`X099_DE_time`) or deduplicate signals to avoid cross-file leakage between `98.mat` and `99.mat`.

---

## 5. Manifest & SHA-256 Checksum Verification

All 16 entries in `data/raw/cwru/manifest.json` matched the recomputed disk file sizes and SHA-256 digests:

| File | SHA-256 Checksum |
| :--- | :--- |
| `97.mat` | `16bf48babcf1c7ac224bc1a81cd9eafdb27e42d5cf559761907e067e8eeadf3c` |
| `98.mat` | `37e6612c05e65c415dcfa2ab27a3fda648a5863160fa898b884a14743044e045` |
| `99.mat` | `4b97e6b5361f45efb6951dc3b1aebcdb3b89cb69d0f96d6f5c297dd9f45eee75` |
| `100.mat` | `88a5990cb541320e91505a1d72139e1993500ffe6e292a451011667f4138ca78` |
| `105.mat` | `f80b0ea04fd06b372a0eaec7c056543ea37e4bb4727a5b173d2a5bacd2aa9cab` |
| `106.mat` | `e5cec7cdd138e6cd1deb9ed8634e5aaa9bc1bd7094ddc075bff606580eb6e883` |
| `107.mat` | `111ba8996a115684661a13c913bd74d8029a59294492f88aec7b03e175fdd388` |
| `108.mat` | `d415f0e65128bfa0b118c2051c988fb0dc6ce3e4c8aa45fdc5ad1d0967462e7d` |
| `118.mat` | `b00628f8dd8d1d930af77fa465d1e5cdb385fe259489053f91f3680bda7f640e` |
| `119.mat` | `bc72d9df7668219e004a0f711232b23ec0aed393eb9bd8f9f5483426f6b51330` |
| `120.mat` | `e0b7a584c49af52335ff0904a97d4afcf02d045625c582de63a7c85ce10b489c` |
| `121.mat` | `52f686e984ba8e9b04a047a57416271cdb322cee57ee105dce58926a24b966cb` |
| `130.mat` | `35a095307d0971477049b343a1b5981dde465a58fb7f233ad89b035068c1717d` |
| `131.mat` | `7883f7b83beadc54b2f301767f9145ce07055707182fb0278fdf0a6bb53ce3cb` |
| `132.mat` | `17a69ed5d2270b42532e678e35bbe2fa04a2cc413cf2bf9e88c7692de8662d18` |
| `133.mat` | `53f076cb0d905cf46bffaee7736abce8224ffed777deed03c0c863d762a90c71` |
