"""Configuration settings for the PredictX AI FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ml.baseline import DEFAULT_MIN_CALIBRATION_SAMPLES
from ml.model_loader import DEFAULT_MANIFEST_PATH, DEFAULT_MODEL_PATH, PROJECT_ROOT


@dataclass(frozen=True)
class Settings:
    """Runtime settings for database, model verification, and localhost binding."""

    app_name: str = "PredictX AI Backend"
    app_version: str = "0.5.0"
    api_prefix: str = "/api/v1"
    db_path: Path = PROJECT_ROOT / "data" / "predictx.db"
    model_path: Path | None = DEFAULT_MODEL_PATH
    manifest_path: Path = DEFAULT_MANIFEST_PATH
    min_baseline_samples: int = DEFAULT_MIN_CALIBRATION_SAMPLES
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings from environment variables with safe local defaults."""
        db_env = os.getenv("PREDICTX_DB_PATH")
        model_env = os.getenv("PREDICTX_MODEL_PATH")
        manifest_env = os.getenv("PREDICTX_MANIFEST_PATH")
        min_samples_env = os.getenv("PREDICTX_MIN_BASELINE_SAMPLES")
        host = os.getenv("PREDICTX_HOST", "127.0.0.1")
        port_env = os.getenv("PREDICTX_PORT")

        return cls(
            db_path=Path(db_env) if db_env else (PROJECT_ROOT / "data" / "predictx.db"),
            model_path=Path(model_env) if model_env else DEFAULT_MODEL_PATH,
            manifest_path=Path(manifest_env) if manifest_env else DEFAULT_MANIFEST_PATH,
            min_baseline_samples=(
                int(min_samples_env) if min_samples_env else DEFAULT_MIN_CALIBRATION_SAMPLES
            ),
            host=host,
            port=int(port_env) if port_env else 8000,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings."""
    return Settings.from_env()
