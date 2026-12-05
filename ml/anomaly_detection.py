"""Shared Isolation Forest anomaly detection on per-motor baseline-normalized deviations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.ensemble import IsolationForest

from ml.baseline import (
    BASELINE_STATUS_CALIBRATING,
    BaselineContaminationError,
    BaselineNotReadyError,
    MotorBaselineManager,
)

DEFAULT_CONTAMINATION = 0.02
DEFAULT_N_ESTIMATORS = 200
DEFAULT_ANOMALY_THRESHOLD = 0.0
DEFAULT_RANDOM_STATE = 42
DEFAULT_MODEL_VERSION = "iforest-baseline-norm-v1.0"


@dataclass(frozen=True)
class AnomalyResult:
    """Single-window output from the shared Isolation Forest anomaly detector.

    Note: ``anomaly_score`` is a negated ``IsolationForest.decision_function`` score
    where higher values indicate stronger deviation from the healthy normalized envelope.
    It is NOT a probability, and an anomaly is NOT automatically a known fault class.
    """

    motor_id: str
    anomaly_status: str
    anomaly_score: float | None
    model_version: str
    is_anomalous: bool
    note: str = ""


def _assert_healthy_training_sample(sample: Any, motor_id: str, idx: int) -> None:
    """Reject labeled faults or unhealthy samples from Isolation Forest training."""
    if hasattr(sample, "scenario_label"):
        label = getattr(sample, "scenario_label")
        if label is not None and str(label).upper() != "NORMAL":
            raise BaselineContaminationError(
                f"Leakage guard: non-healthy scenario {label!r} at {motor_id}[{idx}] "
                "cannot enter healthy Isolation Forest training"
            )
    if isinstance(sample, Mapping):
        for key in ("scenario_label", "status", "label"):
            if key in sample and str(sample[key]).upper() != "NORMAL":
                raise BaselineContaminationError(
                    f"Leakage guard: {key}={sample[key]!r} at {motor_id}[{idx}] "
                    "cannot enter healthy Isolation Forest training"
                )


class SharedIsolationForestDetector:
    """Trains and serves ONE shared Isolation Forest across all registered motors.

    Each motor's raw 8-feature vector is converted to baseline-normalized deviations
    via its own ``MotorBaselineManager`` entry before passing into the shared model.
    """

    def __init__(
        self,
        baseline_manager: MotorBaselineManager,
        *,
        contamination: float | str = DEFAULT_CONTAMINATION,
        n_estimators: int = DEFAULT_N_ESTIMATORS,
        anomaly_threshold: float = DEFAULT_ANOMALY_THRESHOLD,
        random_state: int = DEFAULT_RANDOM_STATE,
        model_version: str = DEFAULT_MODEL_VERSION,
    ) -> None:
        if int(n_estimators) < 10:
            raise ValueError(f"n_estimators must be >= 10, got {n_estimators}")
        if not np.isfinite(float(anomaly_threshold)):
            raise ValueError(f"anomaly_threshold must be finite, got {anomaly_threshold}")

        self._baseline_manager = baseline_manager
        self._contamination = contamination
        self._n_estimators = int(n_estimators)
        self._anomaly_threshold = float(anomaly_threshold)
        self._random_state = int(random_state)
        self._model_version = str(model_version)

        self._model = IsolationForest(
            n_estimators=self._n_estimators,
            contamination=self._contamination,
            random_state=self._random_state,
            n_jobs=1,
        )
        self._is_fitted = False
        self._training_motor_ids: tuple[str, ...] = ()
        self._training_sample_count: int = 0

    @property
    def baseline_manager(self) -> MotorBaselineManager:
        return self._baseline_manager

    @property
    def model(self) -> IsolationForest:
        """Single shared IsolationForest estimator across all motors."""
        return self._model

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def anomaly_threshold(self) -> float:
        return self._anomaly_threshold

    @property
    def training_motor_ids(self) -> tuple[str, ...]:
        return self._training_motor_ids

    @property
    def training_sample_count(self) -> int:
        return self._training_sample_count

    def fit_shared_model(
        self,
        healthy_samples_by_motor: Mapping[str, Sequence[Any]],
        *,
        is_healthy_flags_by_motor: Mapping[str, Sequence[bool]] | None = None,
    ) -> "SharedIsolationForestDetector":
        """Train the single shared Isolation Forest using ONLY healthy normalized deviations."""
        if not healthy_samples_by_motor:
            raise ValueError("healthy_samples_by_motor must not be empty")

        normalized_blocks: list[np.ndarray] = []
        used_motors: list[str] = []

        for motor_id, samples in healthy_samples_by_motor.items():
            sample_list = list(samples)
            if not sample_list:
                raise ValueError(f"Training samples for {motor_id!r} must not be empty")

            if not self._baseline_manager.is_ready(motor_id):
                raise BaselineNotReadyError(
                    f"Motor {motor_id!r} baseline must be READY before training shared IsolationForest"
                )

            flags = (
                is_healthy_flags_by_motor.get(motor_id)
                if is_healthy_flags_by_motor is not None
                else None
            )
            if flags is not None and len(flags) != len(sample_list):
                raise ValueError(f"is_healthy_flags length mismatch for {motor_id!r}")

            for idx, sample in enumerate(sample_list):
                if flags is not None and not bool(flags[idx]):
                    raise BaselineContaminationError(
                        f"Refusing to train IsolationForest on non-healthy sample {motor_id}[{idx}]"
                    )
                _assert_healthy_training_sample(sample, motor_id, idx)

            norm_matrix = self._baseline_manager.normalize_batch(motor_id, sample_list)
            normalized_blocks.append(norm_matrix)
            used_motors.append(motor_id)

        x_train = np.vstack(normalized_blocks)
        if not np.isfinite(x_train).all():
            raise ValueError("Normalized training matrix contains non-finite values")

        self._model.fit(x_train)
        self._is_fitted = True
        self._training_motor_ids = tuple(used_motors)
        self._training_sample_count = int(x_train.shape[0])
        return self

    def train_from_disjoint_splits(
        self,
        calibration_by_motor: Mapping[str, Sequence[Any]],
        healthy_train_by_motor: Mapping[str, Sequence[Any]],
    ) -> "SharedIsolationForestDetector":
        """Fit baselines on calibration split, then train ONE shared IsolationForest on
        a strictly disjoint healthy training split (zero calibration/train/eval overlap).
        """
        # Validate disjointness before mutating any motor baseline state
        for motor_id, cal_samples in calibration_by_motor.items():
            train_samples = healthy_train_by_motor.get(motor_id, ())
            cal_ids = {id(s) for s in cal_samples}
            train_ids = {id(s) for s in train_samples}
            if cal_ids & train_ids:
                raise ValueError(
                    f"Data leakage detected for {motor_id!r}: calibration and training share objects"
                )

            cal_ts = {getattr(s, "timestamp", None) for s in cal_samples} - {None}
            train_ts = {getattr(s, "timestamp", None) for s in train_samples} - {None}
            if cal_ts and train_ts and (cal_ts & train_ts):
                raise ValueError(
                    f"Data leakage detected for {motor_id!r}: overlapping timestamps between calibration and training"
                )

        for motor_id, cal_samples in calibration_by_motor.items():
            if not self._baseline_manager.has_motor(motor_id):
                self._baseline_manager.register_motor(motor_id)
            self._baseline_manager.recalibrate(motor_id, cal_samples)

        return self.fit_shared_model(healthy_train_by_motor)

    def score(
        self,
        motor_id: str,
        sample: Any,
        *,
        sensor_valid: bool = True,
    ) -> AnomalyResult:
        """Score a single sample for ``motor_id`` using its own baseline + shared Isolation Forest.

        Never uses ``scenario_label`` or test labels as model inputs.
        Returns ``CALIBRATING`` when the motor's healthy baseline is insufficient.
        """
        # Explicitly touch registry first so unknown motor_id raises KeyError
        status = self._baseline_manager.get_status(motor_id)
        if not sensor_valid:
            return AnomalyResult(
                motor_id=motor_id,
                anomaly_status="INVALID_INPUT",
                anomaly_score=None,
                model_version=self._model_version,
                is_anomalous=False,
                note="Sensor reading marked invalid; anomaly scoring skipped",
            )

        if status == BASELINE_STATUS_CALIBRATING:
            return AnomalyResult(
                motor_id=motor_id,
                anomaly_status=BASELINE_STATUS_CALIBRATING,
                anomaly_score=None,
                model_version=self._model_version,
                is_anomalous=False,
                note="Motor baseline is CALIBRATING; returning CALIBRATING instead of inventing an anomaly score",
            )

        if not self._is_fitted:
            raise RuntimeError("Shared IsolationForest model must be fitted before scoring")

        # Strip simulation metadata; pass ONLY numeric 8-feature vector
        model_inputs = (
            sample.model_input_features()
            if hasattr(sample, "model_input_features") and callable(sample.model_input_features)
            else sample
        )
        try:
            x_norm = self._baseline_manager.normalize(motor_id, model_inputs).reshape(1, -1)
        except ValueError as exc:
            return AnomalyResult(
                motor_id=motor_id,
                anomaly_status="INVALID_INPUT",
                anomaly_score=None,
                model_version=self._model_version,
                is_anomalous=False,
                note=f"Invalid feature input: {exc}",
            )

        # Negate decision_function so higher = more anomalous (matches bearing_reference convention)
        raw_decision = float(self._model.decision_function(x_norm)[0])
        anomaly_score = -raw_decision
        is_anom = bool(anomaly_score > self._anomaly_threshold)

        return AnomalyResult(
            motor_id=motor_id,
            anomaly_status="ANOMALY" if is_anom else "NORMAL",
            anomaly_score=anomaly_score,
            model_version=self._model_version,
            is_anomalous=is_anom,
            note=(
                "Deviation outside healthy baseline envelope; not automatically a known fault class"
                if is_anom
                else "Within healthy baseline envelope"
            ),
        )
