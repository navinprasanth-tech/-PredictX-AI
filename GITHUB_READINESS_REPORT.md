# PredictX AI – GitHub Readiness Report

**Current Branch:** `feature/predictx-ai-professional-dashboard`  
**Remote Origin:** `https://github.com/navinprasanth-tech/-PredictX-AI.git`

---

## 1. Repository Safety & Security Checks

| Check | Status | Details |
| :--- | :---: | :--- |
| `.venv/` / `venv/` ignored | PASS | Listed in `.gitignore`; not tracked in Git |
| `__pycache__/` & `*.py[cod]` ignored | PASS | Listed in `.gitignore` |
| `.pytest_cache/`, `.coverage` ignored | PASS | Listed in `.gitignore` |
| `.env` / secrets (`*.pem`, `*.key`) ignored | PASS | Listed in `.gitignore`; no secrets stored in repo |
| `references/` ignored | PASS | Listed in `.gitignore`; not tracked |
| Raw CWRU & Paderborn datasets (`data/raw/`) ignored | PASS | Listed in `.gitignore`; not tracked in `git ls-files` |
| SQLite WAL/SHM/Journal (`*.db-wal`, `*.db-shm`, `*.db-journal`) ignored | PASS | Listed in `.gitignore` (`data/predictx.db-wal` is 4.1 MB and untracked) |
| **Runtime SQLite DB (`data/predictx.db`) tracked in Git** | **ACTION RECOMMENDED** | `data/predictx.db` is currently tracked (`M data/predictx.db` in `git status`) because `*.db` is not in `.gitignore`. Untrack it before pushing if you do not want runtime simulation history stored in Git |
| Pretrained model + manifest integrity | PASS | `models/pretrained/motor_fault_model.pkl` (`1,090,039` bytes) matches `model_manifest.json` SHA-256 `bfee7dcaedbf9a8ab781b48d0869e89434d3894bf4185c340db2ace9b7eaf738` |
| Attribution & License files | PASS | `models/pretrained/LICENSE` and `models/pretrained/ATTRIBUTION.md` verified present |
| Pinned dependencies intact | PASS | No new/unnecessary dependencies introduced |
| Full `pytest` verification | PASS | `85 passed in 60.38s` (`.\.venv\Scripts\python.exe -m pytest -v`) |

---

## 2. Verification of Ignored vs Tracked Data

- Tracked under `data/` and `models/`:
  - `data/predictx.db` (currently modified locally with `4` motors / `189` readings)
  - `models/pretrained/motor_fault_model.pkl`
  - `models/pretrained/LICENSE`
  - `models/pretrained/ATTRIBUTION.md`
- Confirmed **NOT** tracked (`git ls-files references/ data/raw/` empty).

---

## 3. Recommended Pre-Push Commands (Human Review Required)

> Do **not** push or alter Git history automatically without review.

If you want to keep your local `data/predictx.db` file intact on disk while stopping Git from tracking runtime DB mutations:

```powershell
# 1. Remove data/predictx.db from Git index ONLY (keeps local file untouched on disk)
git rm --cached data/predictx.db

# 2. Optionally add *.db to .gitignore before committing
# Add-Content .gitignore "`n*.db"

# 3. Review staged diff & status
git status

# 4. Stage validated source, tests, and documentation
git add backend/ dashboard/ ml/ simulator/ scripts/ tests/ FINAL_VALIDATION_REPORT.md AI_PREDICTION_VALIDATION.md GITHUB_READINESS_REPORT.md .gitignore

# 5. Commit and push to feature branch
git commit -m "Validate AI pipeline, separate calibration/verification, fix timestamps and explainability"
git push -u origin feature/predictx-ai-professional-dashboard
```
