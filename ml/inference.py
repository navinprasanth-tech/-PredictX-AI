"""Motor condition inference wrapper for the verified 8-feature Random Forest model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from ml.feature_extraction.current import CURRENT_DEADBAND_A, CURRENT_WINDOW_SIZE
from ml.feature_extraction.motor_features import (
    RF_FEATURE_NAMES,
    extract_motor_features,
    features_to_dataframe,
)
from ml.feature_extraction.vibration import VIBRATION_MIN_MAGNITUDE_MS2, VIBRATION_WINDOW_SIZE
from ml.health import (
    DEFAULT_MOTOR_IDS,
    MotorBaseline,
    MotorHealthAssessment,
    MotorHealthMonitor,
    MotorHealthState,
    MotorRegistry,
)
from ml.model_loader import (
    DEFAULT_MANIFEST_PATH,
    LoadedModelArtifact,
    load_motor_fault_model,
)


@dataclass(frozen=True)
class InferenceResult:
    """Single-window prediction output from the 8-feature Random Forest model.

    Note: ``confidence`` and ``probabilities`` reflect the Random Forest's internal
    class vote proportions on the 8-feature vector, NOT calibrated probabilities or
    a guarantee of physical motor failure.
    """

    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    features: dict[str, float]


@dataclass(frozen=True)
class MotorEvaluationResult:
    """Combined shared-model inference and isolated per-motor health assessment."""

    motor_id: str
    inference: InferenceResult | None
    health: MotorHealthAssessment


class MotorFaultPredictor:
    """Validates 8-feature motor inputs and executes verified Random Forest inference."""

    def __init__(self, artifact: LoadedModelArtifact | None = None) -> None:
        self._artifact = artifact if artifact is not None else load_motor_fault_model()

    @classmethod
    def from_paths(
        cls,
        model_path: Path | str | None = None,
        manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
        expected_sha256: str | None = None,
    ) -> "MotorFaultPredictor":
        """Construct a predictor after verifying the artifact manifest and SHA-256."""
        artifact = load_motor_fault_model(
            model_path=model_path,
            manifest_path=manifest_path,
            expected_sha256=expected_sha256,
        )
        return cls(artifact=artifact)

    @property
    def artifact(self) -> LoadedModelArtifact:
        return self._artifact

    @property
    def feature_names(self) -> tuple[str, ...]:
        return self._artifact.feature_names

    @property
    def classes(self) -> tuple[str, ...]:
        return self._artifact.classes

    def predict_from_features(
        self,
        features: Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> InferenceResult:
        """Validate 8 features, preserve exact column ordering, and run RF inference."""
        frame = features_to_dataframe(features)
        if tuple(frame.columns) != RF_FEATURE_NAMES:
            raise ValueError(
                f"Feature order mismatch: expected {RF_FEATURE_NAMES}, got {tuple(frame.columns)}"
            )

        predicted = str(self._artifact.estimator.predict(frame)[0])
        proba_row = np.asarray(self._artifact.estimator.predict_proba(frame)[0], dtype=np.float64)
        if proba_row.shape != (len(self._artifact.classes),) or not np.isfinite(proba_row).all():
            raise RuntimeError("Model returned invalid probability vector")

        probabilities = {
            label: float(prob)
            for label, prob in zip(self._artifact.classes, proba_row)
        }
        confidence = float(np.max(proba_row))
        ordered_features = {
            name: float(frame.iloc[0][name])
            for name in RF_FEATURE_NAMES
        }

        return InferenceResult(
            predicted_class=predicted,
            confidence=confidence,
            probabilities=probabilities,
            features=ordered_features,
        )

    def predict_from_windows(
        self,
        vibration_samples: Sequence[float] | np.ndarray,
        current_samples: Sequence[float] | np.ndarray,
        rpm: float,
        temp_c: float,
        previous_rpm: float = 0.0,
        apply_rpm_ema: bool = True,
        expected_vib_samples: int | None = VIBRATION_WINDOW_SIZE,
        expected_current_samples: int | None = CURRENT_WINDOW_SIZE,
        current_deadband_a: float = CURRENT_DEADBAND_A,
        min_vib_magnitude: float = VIBRATION_MIN_MAGNITUDE_MS2,
    ) -> InferenceResult:
        """Extract the exact 8 RF features from raw sensor windows and predict."""
        extracted = extract_motor_features(
            vibration_samples=vibration_samples,
            current_samples=current_samples,
            rpm=rpm,
            temp_c=temp_c,
            previous_rpm=previous_rpm,
            apply_rpm_ema=apply_rpm_ema,
            expected_vib_samples=expected_vib_samples,
            expected_current_samples=expected_current_samples,
            current_deadband_a=current_deadband_a,
            min_vib_magnitude=min_vib_magnitude,
        )
        return self.predict_from_features(extracted)


class SharedMotorInferenceEngine:
    """Evaluates any number of registered motors using ONE shared pretrained model
    while isolating per-motor state, baselines, histories, and fault confirmation.
    """

    def __init__(
        self,
        predictor: MotorFaultPredictor | None = None,
        motor_ids: Iterable[str] | None = DEFAULT_MOTOR_IDS,
        registry: MotorRegistry | None = None,
    ) -> None:
        self._predictor = predictor if predictor is not None else MotorFaultPredictor()
        self._monitor = MotorHealthMonitor(motor_ids=motor_ids, registry=registry)

    @property
    def predictor(self) -> MotorFaultPredictor:
        """Single shared pretrained classifier instance across all motors."""
        return self._predictor

    @property
    def monitor(self) -> MotorHealthMonitor:
        """Per-motor health monitor and registry."""
        return self._monitor

    @property
    def registry(self) -> MotorRegistry:
        """Dynamic motor registry."""
        return self._monitor.registry

    @property
    def motor_ids(self) -> tuple[str, ...]:
        return self._monitor.motor_ids

    def register_motor(
        self,
        motor_id: str,
        baseline: MotorBaseline | None = None,
    ) -> MotorHealthState:
        """Register a motor dynamically without instantiating a new classifier."""
        return self._monitor.register_motor(motor_id, baseline=baseline)

    def remove_motor(self, motor_id: str) -> MotorHealthState:
        """Remove a motor from the registry."""
        return self._monitor.remove_motor(motor_id)

    def process_features(
        self,
        motor_id: str,
        features: Mapping[str, float] | Sequence[float] | np.ndarray,
    ) -> MotorEvaluationResult:
        """Run shared-model inference on pre-extracted 8 features for ``motor_id``."""
        self._monitor.get_state(motor_id)
        try:
            inference = self._predictor.predict_from_features(features)
        except ValueError:
            assessment = self._monitor.evaluate(
                motor_id=motor_id,
                predicted_class=None,
                vib_std=float("nan"),
                current_rms=float("nan"),
                rpm=float("nan"),
                temperature=float("nan"),
                sensor_valid=False,
            )
            return MotorEvaluationResult(motor_id=motor_id, inference=None, health=assessment)

        ordered = inference.features
        assessment = self._monitor.evaluate(
            motor_id=motor_id,
            predicted_class=inference.predicted_class,
            vib_std=ordered["vib_std"],
            current_rms=ordered["current_rms"],
            rpm=ordered["rpm"],
            temperature=ordered["temp_C"],
            sensor_valid=True,
        )
        return MotorEvaluationResult(motor_id=motor_id, inference=inference, health=assessment)

    def process_windows(
        self,
        motor_id: str,
        vibration_samples: Sequence[float] | np.ndarray,
        current_samples: Sequence[float] | np.ndarray,
        rpm: float,
        temp_c: float,
        apply_rpm_ema: bool = True,
        expected_vib_samples: int | None = VIBRATION_WINDOW_SIZE,
        expected_current_samples: int | None = CURRENT_WINDOW_SIZE,
        current_deadband_a: float = CURRENT_DEADBAND_A,
        min_vib_magnitude: float = VIBRATION_MIN_MAGNITUDE_MS2,
    ) -> MotorEvaluationResult:
        """Extract features using ``motor_id``'s isolated RPM state, infer with the
        shared model, and update only ``motor_id``'s health state and history.
        """
        state = self._monitor.get_state(motor_id)
        try:
            extracted = extract_motor_features(
                vibration_samples=vibration_samples,
                current_samples=current_samples,
                rpm=rpm,
                temp_c=temp_c,
                previous_rpm=state.filtered_rpm,
                apply_rpm_ema=apply_rpm_ema,
                expected_vib_samples=expected_vib_samples,
                expected_current_samples=expected_current_samples,
                current_deadband_a=current_deadband_a,
                min_vib_magnitude=min_vib_magnitude,
            )
            inference = self._predictor.predict_from_features(extracted)
        except ValueError:
            assessment = self._monitor.evaluate(
                motor_id=motor_id,
                predicted_class=None,
                vib_std=float("nan"),
                current_rms=float("nan"),
                rpm=float("nan"),
                temperature=float("nan"),
                sensor_valid=False,
            )
            return MotorEvaluationResult(motor_id=motor_id, inference=None, health=assessment)

        state.filtered_rpm = extracted["rpm"]
        assessment = self._monitor.evaluate(
            motor_id=motor_id,
            predicted_class=inference.predicted_class,
            vib_std=extracted["vib_std"],
            current_rms=extracted["current_rms"],
            rpm=extracted["rpm"],
            temperature=extracted["temp_C"],
            sensor_valid=True,
        )
        return MotorEvaluationResult(motor_id=motor_id, inference=inference, health=assessment)
