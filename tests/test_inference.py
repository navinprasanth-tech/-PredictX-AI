"""Unit tests for safe SHA-256 model loading and Random Forest inference."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.feature_extraction.motor_features import RF_FEATURE_NAMES
from ml.feature_extraction.vibration import VIBRATION_WINDOW_SIZE
from ml.feature_extraction.current import CURRENT_WINDOW_SIZE
from ml.inference import InferenceResult, MotorFaultPredictor
from ml.model_loader import (
    DEFAULT_MODEL_PATH,
    EXPECTED_CLASSES,
    ModelIntegrityError,
    ModelLoadError,
    load_motor_fault_model,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "model_manifest.json"
MODEL_PATH = (
    ROOT / "references" / "multisensor_reference" / "Machine_Learning" / "motor_fault_model.pkl"
)
DATASET_PATH = (
    ROOT / "references" / "multisensor_reference" / "Machine_Learning" / "dataset.txt"
)


def test_model_loading_and_manifest_verification() -> None:
    artifact = load_motor_fault_model(manifest_path=MANIFEST_PATH)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    assert artifact.sha256 == manifest["sha256"].lower()
    assert artifact.feature_names == RF_FEATURE_NAMES
    assert artifact.classes == EXPECTED_CLASSES
    assert artifact.estimator.n_estimators == 100


def test_model_loading_rejects_tampered_hash_or_missing_file() -> None:
    with pytest.raises(ModelIntegrityError, match="SHA-256 mismatch"):
        load_motor_fault_model(
            manifest_path=MANIFEST_PATH,
            expected_sha256="0" * 64,
        )

    with pytest.raises(ModelLoadError, match="not found"):
        load_motor_fault_model(
            model_path=ROOT / "does_not_exist.pkl",
            manifest_path=MANIFEST_PATH,
        )


def test_prediction_probabilities_and_feature_order_invariance() -> None:
    predictor = MotorFaultPredictor.from_paths(manifest_path=MANIFEST_PATH)

    canonical_input = {
        "vib_rms": 9.17,
        "vib_mean": 9.17,
        "vib_std": 0.06,
        "current_rms": 0.04,
        "current_mean": 0.02,
        "current_std": 0.04,
        "rpm": 0.0,
        "temp_C": 30.87,
    }
    shuffled_input = {k: canonical_input[k] for k in reversed(RF_FEATURE_NAMES)}

    res_a = predictor.predict_from_features(canonical_input)
    res_b = predictor.predict_from_features(shuffled_input)

    assert isinstance(res_a, InferenceResult)
    assert res_a.predicted_class in EXPECTED_CLASSES
    assert set(res_a.probabilities.keys()) == set(EXPECTED_CLASSES)
    assert np.isclose(sum(res_a.probabilities.values()), 1.0, atol=1e-9)
    assert np.isclose(res_a.confidence, max(res_a.probabilities.values()), atol=1e-12)

    assert res_a.predicted_class == res_b.predicted_class
    assert res_a.probabilities == res_b.probabilities
    assert tuple(res_a.features.keys()) == RF_FEATURE_NAMES


def test_predict_from_raw_windows_and_invalid_inputs() -> None:
    predictor = MotorFaultPredictor.from_paths(manifest_path=MANIFEST_PATH)

    vib = np.full(VIBRATION_WINDOW_SIZE, 9.17)
    curr = np.full(CURRENT_WINDOW_SIZE, 0.0)
    res = predictor.predict_from_windows(
        vibration_samples=vib,
        current_samples=curr,
        rpm=0.0,
        temp_c=30.0,
        previous_rpm=0.0,
        apply_rpm_ema=False,
    )
    assert res.predicted_class == "STOPPED"
    assert res.confidence > 0.5

    with pytest.raises(ValueError):
        predictor.predict_from_features([9.17, 9.17, 0.06, 0.04, 0.02, 0.04, np.nan, 30.0])


@pytest.mark.skipif(
    not (DATASET_PATH.exists() and MODEL_PATH.exists()),
    reason="Optional reference repository not present in standalone GitHub clone",
)
def test_parity_with_original_model_on_real_dataset_samples() -> None:
    """Compare MotorFaultPredictor outputs directly against raw reference RF on real dataset.txt rows."""
    df = pd.read_csv(DATASET_PATH)
    reference_rf = joblib.load(MODEL_PATH)
    predictor = MotorFaultPredictor.from_paths(manifest_path=MANIFEST_PATH)

    # Pick first row from each of the 5 real classes
    sample_indices = [
        int(df.index[df["status"] == label][0])
        for label in EXPECTED_CLASSES
    ]
    sample_df = df.loc[sample_indices, list(RF_FEATURE_NAMES)]
    ref_preds = reference_rf.predict(sample_df)
    ref_probas = reference_rf.predict_proba(sample_df)

    for i, idx in enumerate(sample_indices):
        row_dict = sample_df.iloc[i].to_dict()
        res = predictor.predict_from_features(row_dict)
        assert res.predicted_class == str(ref_preds[i])
        for cls_idx, cls_name in enumerate(reference_rf.classes_):
            assert np.isclose(res.probabilities[str(cls_name)], float(ref_probas[i][cls_idx]), atol=1e-12)


def test_standalone_github_deployment_without_references(tmp_path: Path) -> None:
    """Verify loading, SHA-256 check, license/attribution, and inference work with zero references/ access."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["artifact_path"] == "models/pretrained/motor_fault_model.pkl"
    assert "references" not in manifest["artifact_path"]
    assert DEFAULT_MODEL_PATH == ROOT / "models" / "pretrained" / "motor_fault_model.pkl"
    assert DEFAULT_MODEL_PATH.is_file()

    license_path = ROOT / manifest["license_file"]
    attribution_path = ROOT / manifest["attribution_file"]
    assert license_path.is_file()
    assert attribution_path.is_file()
    assert "MIT License" in license_path.read_text(encoding="utf-8")
    assert "Aishik Tokdar" in license_path.read_text(encoding="utf-8")
    assert "Aishik Tokdar" in attribution_path.read_text(encoding="utf-8")

    # Stage an isolated deployment bundle in tmp_path with NO references/ directory
    isolated_pretrained = tmp_path / "models" / "pretrained"
    isolated_pretrained.mkdir(parents=True)
    shutil.copy2(DEFAULT_MODEL_PATH, isolated_pretrained / "motor_fault_model.pkl")
    shutil.copy2(license_path, isolated_pretrained / "LICENSE")
    shutil.copy2(attribution_path, isolated_pretrained / "ATTRIBUTION.md")
    isolated_manifest = tmp_path / "model_manifest.json"
    shutil.copy2(MANIFEST_PATH, isolated_manifest)

    assert not (tmp_path / "references").exists()

    artifact = load_motor_fault_model(manifest_path=isolated_manifest)
    assert artifact.sha256 == manifest["sha256"].lower()

    predictor = MotorFaultPredictor.from_paths(manifest_path=isolated_manifest)
    res = predictor.predict_from_windows(
        vibration_samples=np.full(VIBRATION_WINDOW_SIZE, 9.17),
        current_samples=np.full(CURRENT_WINDOW_SIZE, 0.0),
        rpm=0.0,
        temp_c=30.0,
        apply_rpm_ema=False,
    )
    assert res.predicted_class == "STOPPED"
    assert np.isclose(sum(res.probabilities.values()), 1.0, atol=1e-9)
