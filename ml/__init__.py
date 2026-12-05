"""PredictX AI machine learning inference, feature extraction, and health package."""

from ml.health import (
    DEFAULT_MOTOR_IDS,
    MotorBaseline,
    MotorHealthAssessment,
    MotorHealthMonitor,
    MotorHealthState,
    MotorRegistry,
)
from ml.inference import (
    InferenceResult,
    MotorEvaluationResult,
    MotorFaultPredictor,
    SharedMotorInferenceEngine,
)
from ml.model_loader import (
    EXPECTED_CLASSES,
    LoadedModelArtifact,
    load_motor_fault_model,
)

__all__ = [
    "DEFAULT_MOTOR_IDS",
    "EXPECTED_CLASSES",
    "InferenceResult",
    "LoadedModelArtifact",
    "MotorBaseline",
    "MotorEvaluationResult",
    "MotorFaultPredictor",
    "MotorHealthAssessment",
    "MotorHealthMonitor",
    "MotorHealthState",
    "MotorRegistry",
    "SharedMotorInferenceEngine",
    "load_motor_fault_model",
]
