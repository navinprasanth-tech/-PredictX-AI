"""Safe SHA-256 verified loader for the pretrained multisensor Random Forest model."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning

from ml.feature_extraction.motor_features import RF_FEATURE_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "pretrained" / "motor_fault_model.pkl"
DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "model_manifest.json"
EXPECTED_CLASSES: tuple[str, ...] = (
    "NORMAL",
    "OVERCURRENT",
    "OVERHEAT",
    "STOPPED",
    "UNBALANCE",
)


class ModelLoadError(RuntimeError):
    """Raised when the model artifact or manifest cannot be read."""


class ModelIntegrityError(ModelLoadError):
    """Raised when SHA-256 verification fails prior to unpickling."""


class ModelContractError(ModelLoadError):
    """Raised when the loaded model violates expected type, version, features, or classes."""


@dataclass(frozen=True)
class LoadedModelArtifact:
    """Verified pretrained model container with provenance metadata."""

    estimator: RandomForestClassifier
    sha256: str
    feature_names: tuple[str, ...]
    classes: tuple[str, ...]
    manifest: dict[str, Any]


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def load_manifest(manifest_path: Path | str = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load and validate ``model_manifest.json``."""
    path = Path(manifest_path)
    if not path.is_file():
        raise ModelLoadError(f"Model manifest not found: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadError(f"Failed to parse model manifest {path}: {exc}") from exc

    required = ("artifact_path", "sha256", "expected_features", "expected_classes")
    missing = [key for key in required if key not in manifest]
    if missing:
        raise ModelContractError(f"Manifest missing required keys: {missing}")
    return manifest


def load_motor_fault_model(
    model_path: Path | str | None = None,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    expected_sha256: str | None = None,
) -> LoadedModelArtifact:
    """Verify SHA-256 digest and safely load the pretrained Random Forest model."""
    manifest = load_manifest(manifest_path)

    if model_path is not None:
        resolved_model_path = Path(model_path)
    else:
        artifact_rel = Path(str(manifest["artifact_path"]))
        resolved_model_path = (
            artifact_rel
            if artifact_rel.is_absolute()
            else Path(manifest_path).resolve().parent / artifact_rel
        )
    if not resolved_model_path.is_file():
        raise ModelLoadError(f"Model artifact not found: {resolved_model_path}")

    expected_digest = (expected_sha256 or str(manifest["sha256"])).strip().lower()
    if len(expected_digest) != 64:
        raise ModelIntegrityError("Expected SHA-256 digest must be 64 hex characters")

    try:
        payload = resolved_model_path.read_bytes()
    except OSError as exc:
        raise ModelLoadError(f"Failed to read model file {resolved_model_path}: {exc}") from exc

    actual_digest = hashlib.sha256(payload).hexdigest().lower()
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise ModelIntegrityError(
            f"SHA-256 mismatch for {resolved_model_path}: "
            f"expected {expected_digest}, got {actual_digest}"
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            estimator = joblib.load(io.BytesIO(payload))
    except InconsistentVersionWarning as exc:
        raise ModelContractError(
            f"scikit-learn version mismatch loading {resolved_model_path}: {exc}"
        ) from exc
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to deserialize model artifact {resolved_model_path}: {exc}"
        ) from exc

    if not isinstance(estimator, RandomForestClassifier):
        raise ModelContractError(
            f"Expected RandomForestClassifier, got {type(estimator).__name__}"
        )

    actual_features = tuple(str(name) for name in getattr(estimator, "feature_names_in_", ()))
    if actual_features != RF_FEATURE_NAMES:
        raise ModelContractError(
            f"Model feature contract mismatch: expected {RF_FEATURE_NAMES}, got {actual_features}"
        )

    actual_classes = tuple(str(label) for label in getattr(estimator, "classes_", ()))
    if actual_classes != EXPECTED_CLASSES:
        raise ModelContractError(
            f"Model class contract mismatch: expected {EXPECTED_CLASSES}, got {actual_classes}"
        )

    if tuple(manifest["expected_features"]) != RF_FEATURE_NAMES:
        raise ModelContractError("Manifest expected_features does not match RF_FEATURE_NAMES")
    if tuple(manifest["expected_classes"]) != EXPECTED_CLASSES:
        raise ModelContractError("Manifest expected_classes does not match EXPECTED_CLASSES")

    return LoadedModelArtifact(
        estimator=estimator,
        sha256=actual_digest,
        feature_names=actual_features,
        classes=actual_classes,
        manifest=manifest,
    )
