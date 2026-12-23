"""Pydantic request and response schemas for PredictX AI backend endpoints."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from ml.baseline import DEFAULT_MIN_CALIBRATION_SAMPLES
from ml.feature_extraction.current import CURRENT_WINDOW_SIZE
from ml.feature_extraction.motor_features import (
    RF_FEATURE_NAMES,
    RPM_MAX_VALID,
    TEMP_DISCONNECT_SENTINEL_C,
    TEMP_MAX_VALID_C,
    TEMP_MIN_VALID_C,
)
from ml.feature_extraction.vibration import VIBRATION_WINDOW_SIZE
from ml.health import (
    CURRENT_THRESHOLD_RMS_A,
    TEMPERATURE_THRESHOLD_C,
    VIBRATION_THRESHOLD_STD_MS2,
)

FORBIDDEN_INCOMPATIBLE_KEYS: frozenset[str] = frozenset(
    {
        "vibration_1",
        "phase_current_1",
        "phase_current_2",
        "speed",
        "torque",
        "force",
        "temp_2_bearing_module",
        "de_signal",
        "fe_signal",
        "ba_signal",
        "X097_DE_time",
        "X098_DE_time",
        "X099_DE_time",
        "X100_DE_time",
        "scenario_label",
        "label",
    }
)


def _assert_finite_number(val: float, name: str) -> float:
    if isinstance(val, bool) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite numeric value")
    return float(val)


def _validate_motor_id_value(motor_id: str) -> str:
    if not isinstance(motor_id, str) or not motor_id.strip() or motor_id != motor_id.strip():
        raise ValueError("motor_id must be a non-empty string without leading/trailing whitespace")
    if any(ch in motor_id for ch in ("/", "\\", "\x00")):
        raise ValueError("motor_id must not contain '/', '\\', or control characters")
    return motor_id


class MotorPassportSchema(BaseModel):
    """Optional engineering passport metadata for smart motor onboarding (stored in configuration JSON)."""

    model_config = ConfigDict(extra="allow")

    onboarding_mode: Literal[
        "NEW_MOTOR",
        "EXISTING_USED_MOTOR",
        "UNKNOWN_CONDITION",
    ] = "NEW_MOTOR"
    motor_type: str = ""
    manufacturer: str = ""
    power_rating_kw: float | None = Field(default=None, ge=0.0, le=100000.0)
    installation_date: str | None = None
    approximate_age_years: float | None = Field(default=None, ge=0.0, le=150.0)
    operating_hours: float | None = Field(default=None, ge=0.0, le=10000000.0)
    location: str = ""
    initial_condition: Literal[
        "UNKNOWN",
        "VERIFIED_HEALTHY",
        "NEEDS_INSPECTION",
        "DEGRADED",
    ] = "UNKNOWN"
    maintenance_history: str = ""
    bearing_replacement_history: str = ""
    inspection_approved: bool = False


class MotorConfigurationSchema(BaseModel):
    """Per-motor health threshold, calibration, and onboarding passport configuration."""

    model_config = ConfigDict(extra="forbid")

    vib_std_threshold: float = Field(default=VIBRATION_THRESHOLD_STD_MS2, gt=0.0, le=50.0)
    current_rms_threshold: float = Field(default=CURRENT_THRESHOLD_RMS_A, gt=0.0, le=500.0)
    temperature_threshold_c: float = Field(
        default=TEMPERATURE_THRESHOLD_C, gt=0.0, le=TEMP_MAX_VALID_C
    )
    vib_baseline_mean: float | None = Field(default=None, ge=0.0)
    vib_baseline_std: float | None = Field(default=None, ge=0.0)
    current_baseline_rms: float | None = Field(default=None, ge=0.0)
    rpm_nominal: float | None = Field(default=None, ge=0.0, le=RPM_MAX_VALID)
    temp_baseline_c: float | None = Field(
        default=None, ge=TEMP_MIN_VALID_C, le=TEMP_MAX_VALID_C
    )
    baseline_min_samples: int = Field(
        default=DEFAULT_MIN_CALIBRATION_SAMPLES, ge=3, le=500
    )
    passport: MotorPassportSchema = Field(default_factory=MotorPassportSchema)


class MotorCreateRequest(BaseModel):
    """Register a new motor dynamically."""

    model_config = ConfigDict(extra="forbid")

    motor_id: str = Field(..., min_length=1, max_length=128)
    name: str | None = Field(default=None, max_length=200)
    description: str = Field(default="", max_length=1000)
    is_active: bool = True
    configuration: MotorConfigurationSchema = Field(default_factory=MotorConfigurationSchema)

    @field_validator("motor_id")
    @classmethod
    def _validate_motor_id(cls, value: str) -> str:
        return _validate_motor_id_value(value)

    @model_validator(mode="after")
    def _fill_default_name(self) -> "MotorCreateRequest":
        if self.name is None or not self.name.strip():
            self.name = self.motor_id
        else:
            self.name = self.name.strip()
        return self


class MotorUpdateRequest(BaseModel):
    """Update motor metadata, active state, or individual thresholds."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=1000)
    is_active: bool | None = None
    configuration: MotorConfigurationSchema | None = None

    @field_validator("name")
    @classmethod
    def _strip_name(cls, value: str | None) -> str | None:
        if value is not None:
            stripped = value.strip()
            if not stripped:
                raise ValueError("name must not be empty whitespace")
            return stripped
        return None


VerificationStatus = Literal[
    "NOT_CALIBRATED",
    "COLLECTING_SAMPLES",
    "CALIBRATION_READY",
    "PENDING_HEALTH_VERIFICATION",
    "PROVISIONAL_BASELINE",
    "VERIFIED_HEALTHY_BASELINE",
    "BASELINE_NEEDS_REVIEW",
    "CALIBRATION_FAILED",
]

BaselineState = Literal[
    "NOT_CALIBRATED",
    "CALIBRATING",
    "BASELINE_READY",
    "CALIBRATION_FAILED",
]


class MotorResponse(BaseModel):
    """Registered motor representation including baseline calibration state."""

    motor_id: str
    name: str
    description: str
    created_at: str
    is_active: bool
    configuration: MotorConfigurationSchema
    calibration_status: Literal["CALIBRATING", "READY"]
    baseline_state: BaselineState = "NOT_CALIBRATED"
    verification_status: VerificationStatus = "NOT_CALIBRATED"
    sample_count: int
    calibration_active: bool = False
    rejected_sample_count: int = 0
    last_rejection_reason: str | None = None
    baseline_updated_at: str | None = None


class MotorListResponse(BaseModel):
    """Paginated list of registered motors."""

    total: int
    limit: int
    offset: int
    motors: list[MotorResponse]


class SensorReadingCreateRequest(BaseModel):
    """Validated live or simulated 8-feature motor sensor window payload."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    vibration_samples: list[float] | list[list[float]] = Field(
        ...,
        description="150 vibration magnitude samples (m/s^2) or 150 tri-axial [ax, ay, az] samples at 100 Hz.",
    )
    current_samples: list[float] = Field(
        ...,
        description="500 current samples (A).",
    )
    rpm: float = Field(..., ge=0.0, le=RPM_MAX_VALID)
    temp_c: float = Field(
        ...,
        validation_alias=AliasChoices("temp_c", "temp_C"),
        ge=TEMP_MIN_VALID_C,
        le=TEMP_MAX_VALID_C,
    )
    timestamp: datetime | str | None = None
    source: Literal["SIMULATED", "HARDWARE"]
    apply_rpm_ema: bool = True
    simulation_metadata: dict[str, Any] | None = Field(
        default=None,
        description="Optional simulation metadata retained for audit/eval only; NEVER passed to ML models.",
    )
    confirm_healthy_baseline: bool = Field(
        default=False,
        description="Optional explicit healthy confirmation flag when calibrating this motor.",
    )

    @field_validator("vibration_samples")
    @classmethod
    def _validate_vibration(cls, value: list[float] | list[list[float]]) -> list[float] | list[list[float]]:
        if len(value) != VIBRATION_WINDOW_SIZE:
            raise ValueError(
                f"Expected exactly {VIBRATION_WINDOW_SIZE} vibration samples for 100 Hz live motor inference "
                f"(incompatible CWRU/Paderborn windows are rejected), got {len(value)}"
            )
        first = value[0]
        if isinstance(first, list):
            for idx, row in enumerate(value):
                if not isinstance(row, list) or len(row) != 3:
                    raise ValueError(f"Tri-axial vibration sample at index {idx} must have 3 axes [ax, ay, az]")
                for axis_val in row:
                    _assert_finite_number(axis_val, f"vibration_samples[{idx}]")
        else:
            for idx, sample in enumerate(value):
                if isinstance(sample, list):
                    raise ValueError("Cannot mix scalar magnitudes and tri-axial vectors in vibration_samples")
                _assert_finite_number(sample, f"vibration_samples[{idx}]")
        return value

    @field_validator("current_samples")
    @classmethod
    def _validate_current(cls, value: list[float]) -> list[float]:
        if len(value) != CURRENT_WINDOW_SIZE:
            raise ValueError(
                f"Expected exactly {CURRENT_WINDOW_SIZE} current samples for live motor inference "
                f"(incompatible CWRU/Paderborn records are rejected), got {len(value)}"
            )
        for idx, sample in enumerate(value):
            _assert_finite_number(sample, f"current_samples[{idx}]")
        return value

    @field_validator("rpm")
    @classmethod
    def _validate_rpm(cls, value: float) -> float:
        return _assert_finite_number(value, "rpm")

    @field_validator("temp_c")
    @classmethod
    def _validate_temp(cls, value: float) -> float:
        val = _assert_finite_number(value, "temp_c")
        if val == TEMP_DISCONNECT_SENTINEL_C:
            raise ValueError("Temperature matches DS18B20 disconnect sentinel (-127 C)")
        return val


class FeatureReadingCreateRequest(BaseModel):
    """Validated 8-feature reading payload for Simulation Lab interactive evaluation."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    vib_rms: float = Field(..., ge=0.0, le=200.0)
    vib_mean: float = Field(..., ge=0.0, le=200.0)
    vib_std: float = Field(..., ge=0.0, le=100.0)
    current_rms: float = Field(..., ge=0.0, le=500.0)
    current_mean: float = Field(..., ge=0.0, le=500.0)
    current_std: float = Field(..., ge=0.0, le=500.0)
    rpm: float = Field(..., ge=0.0, le=RPM_MAX_VALID)
    temp_c: float = Field(
        ...,
        validation_alias=AliasChoices("temp_c", "temp_C"),
        ge=TEMP_MIN_VALID_C,
        le=TEMP_MAX_VALID_C,
    )
    timestamp: datetime | str | None = None
    source: Literal["SIMULATED", "HARDWARE"] = "SIMULATED"
    simulation_metadata: dict[str, Any] | None = Field(
        default=None,
        description="Optional simulation metadata retained for display/audit only; NEVER passed to ML models.",
    )
    confirm_healthy_baseline: bool = Field(
        default=False,
        description="Optional explicit healthy confirmation flag when calibrating this motor.",
    )

    @field_validator("vib_rms", "vib_mean", "vib_std", "current_rms", "current_mean", "current_std", "rpm")
    @classmethod
    def _validate_numeric(cls, value: float, info: Any) -> float:
        return _assert_finite_number(value, info.field_name)

    @field_validator("temp_c")
    @classmethod
    def _validate_temp(cls, value: float) -> float:
        val = _assert_finite_number(value, "temp_c")
        if val == TEMP_DISCONNECT_SENTINEL_C:
            raise ValueError("Temperature matches DS18B20 disconnect sentinel (-127 C)")
        return val


class SensorQualityReportSchema(BaseModel):
    """Per-reading intelligent sensor data quality evaluation summary."""

    quality_event_id: str | None = None
    motor_id: str
    reading_id: str | None = None
    timestamp: str
    source: str = "SIMULATED"
    overall_status: Literal["VALID", "WARNING", "INVALID", "STALE"]
    quality_score: float
    suitable_for_inference: bool
    baseline_eligible: bool | None = None
    detected_issues: list[str] = Field(default_factory=list)
    sensor_results: dict[str, dict[str, Any]] = Field(default_factory=dict)
    explanation: str
    score_formula: str | None = None


class SensorQualityHistoryResponse(BaseModel):
    """Recent sensor quality events and summary status counts for one motor."""

    motor_id: str
    total_events: int
    status_counts: dict[str, int]
    events: list[SensorQualityReportSchema]


class FaultExplanationSchema(BaseModel):
    """Model-specific AI Fault Explanation payload (Random Forest tree-path attributions)."""

    explanation_id: str | None = None
    reading_id: str | None = None
    prediction_id: str | None = None
    motor_id: str | None = None
    timestamp: str | None = None
    predicted_class: str
    confidence: float
    method: str
    shap_available: bool = False
    base_value: float
    reconstructed_probability: float | None = None
    feature_contributions: dict[str, float]
    global_feature_importances: dict[str, float] = Field(default_factory=dict)
    top_features: list[dict[str, Any]]
    sensor_observations: list[str]
    explanation_summary: str
    recommended_next_action: str


class ReadingAnalysisResponse(BaseModel):
    """Complete ML inference, health, anomaly, and risk result for one sensor window."""

    motor_id: str
    reading_id: str
    prediction_id: str
    timestamp: str
    source: Literal["SIMULATED", "HARDWARE"]
    extracted_features: dict[str, float]
    diagnostic_features: dict[str, Any]
    predicted_fault: str
    final_status: str
    model_confidence: float
    class_probabilities: dict[str, float]
    anomaly_status: str
    anomaly_score: float | None = None
    baseline_status: Literal["CALIBRATING", "READY"]
    baseline_state: BaselineState | None = None
    verification_status: VerificationStatus | None = None
    baseline_sample_count: int | None = None
    baseline_min_samples: int | None = None
    baseline_sample_accepted: bool | None = None
    baseline_rejection_reason: str | None = None
    health_index: float
    maintenance_score: int
    maintenance_advice: str
    risk_score: float
    risk_category: Literal["LOW", "MEDIUM", "HIGH"]
    recommended_action: str
    contributing_reasons: list[str]
    calibration_pending: bool
    workflow_status: Literal["NEW", "ACKNOWLEDGED", "UNDER_INSPECTION", "RESOLVED"] = "NEW"
    assigned_engineer: str = ""
    action_notes: str = ""
    workflow_updated_at: str | None = None
    sensor_quality: SensorQualityReportSchema | None = None
    fault_explanation: FaultExplanationSchema | None = None
    safety_override_triggered: bool
    confirmation_count: int
    sensor_quality: SensorQualityReportSchema | None = None
    fault_explanation: FaultExplanationSchema | None = None


class BaselineSampleInput(BaseModel):
    """Confirmed healthy calibration sample (either raw windows or 8-feature dict)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    features: dict[str, float] | None = None
    vibration_samples: list[float] | list[list[float]] | None = None
    current_samples: list[float] | None = None
    rpm: float | None = Field(default=None, ge=0.0, le=RPM_MAX_VALID)
    temp_c: float | None = Field(
        default=None,
        validation_alias=AliasChoices("temp_c", "temp_C"),
        ge=TEMP_MIN_VALID_C,
        le=TEMP_MAX_VALID_C,
    )
    is_healthy: bool = True
    detected_abnormal: bool = False
    scenario_label: str | None = None

    @model_validator(mode="after")
    def _validate_shape(self) -> "BaselineSampleInput":
        has_feats = self.features is not None
        has_raw = (
            self.vibration_samples is not None
            and self.current_samples is not None
            and self.rpm is not None
            and self.temp_c is not None
        )
        if has_feats == has_raw:
            raise ValueError(
                "Provide either 'features' (8-feature dict) OR all raw window fields "
                "('vibration_samples', 'current_samples', 'rpm', 'temp_c')"
            )
        if self.features is not None:
            missing = [k for k in RF_FEATURE_NAMES if k not in self.features]
            if missing:
                raise ValueError(f"features missing required keys: {missing}")
            for key, val in self.features.items():
                if key not in RF_FEATURE_NAMES:
                    raise ValueError(f"Unexpected feature key {key!r}; expected {RF_FEATURE_NAMES}")
                _assert_finite_number(val, f"features.{key}")
        else:
            if len(self.vibration_samples or []) != VIBRATION_WINDOW_SIZE:
                raise ValueError(
                    f"Expected {VIBRATION_WINDOW_SIZE} vibration samples, got {len(self.vibration_samples or [])}"
                )
            if len(self.current_samples or []) != CURRENT_WINDOW_SIZE:
                raise ValueError(
                    f"Expected {CURRENT_WINDOW_SIZE} current samples, got {len(self.current_samples or [])}"
                )
        return self


class BaselineStartRequest(BaseModel):
    """Explicit healthy baseline calibration start/update payload."""

    model_config = ConfigDict(extra="forbid")

    confirm_healthy: bool = Field(
        ...,
        description="Explicit confirmation that the motor is in verified healthy condition.",
    )
    min_samples: int | None = Field(default=None, ge=3, le=500)
    reset_existing: bool = False
    require_inspection_approval: bool = False
    inspection_notes: str = ""
    samples: list[BaselineSampleInput] | None = None


class BaselineVerifyRequest(BaseModel):
    """Engineer inspection verification step separating sample count from healthy approval."""

    model_config = ConfigDict(extra="forbid")

    decision: Literal["APPROVE", "REJECT", "REVIEW_REQUIRED"]
    healthy_condition_confirmed: bool = False
    reviewer: str = Field(default="engineer", min_length=1, max_length=128)
    inspection_notes: str = Field(default="", max_length=1000)


class BaselineResponse(BaseModel):
    """Current calibration status and robust statistics for one motor."""

    motor_id: str
    calibration_status: Literal["CALIBRATING", "READY"]
    baseline_state: BaselineState = "NOT_CALIBRATED"
    verification_status: VerificationStatus = "NOT_CALIBRATED"
    sample_count: int
    min_samples: int
    calibration_active: bool = False
    rejected_sample_count: int = 0
    last_rejection_reason: str | None = None
    updated_at: str | None = None
    verification_details: dict[str, Any] = Field(default_factory=dict)
    baseline_statistics: dict[str, Any]


class HistoricalRecordResponse(BaseModel):
    """Joined reading + prediction record for history and latest endpoints."""

    reading_id: str
    prediction_id: str
    motor_id: str
    timestamp: str
    source: Literal["SIMULATED", "HARDWARE"]
    extracted_features: dict[str, float]
    diagnostic_features: dict[str, Any]
    sensor_reliability: dict[str, Any]
    predicted_class: str
    final_status: str
    confidence: float
    class_probabilities: dict[str, float]
    anomaly_status: str
    anomaly_score: float | None = None
    health_index: float
    maintenance_score: int
    risk_score: float
    risk_category: Literal["LOW", "MEDIUM", "HIGH"]
    maintenance_recommendation: str
    safety_override_triggered: bool
    confirmation_count: int
    sensor_quality: SensorQualityReportSchema | None = None
    fault_explanation: FaultExplanationSchema | None = None
    contributing_reasons: list[str]
    calibration_pending: bool
    workflow_status: Literal["NEW", "ACKNOWLEDGED", "UNDER_INSPECTION", "RESOLVED"] = "NEW"
    assigned_engineer: str = ""
    action_notes: str = ""
    workflow_updated_at: str | None = None
    sensor_quality: SensorQualityReportSchema | None = None
    fault_explanation: FaultExplanationSchema | None = None


class LatestMotorReadingResponse(BaseModel):
    """Latest reading and prediction summary for one motor."""

    motor_id: str
    has_readings: bool
    latest: HistoricalRecordResponse | None = None


class MotorHistoryResponse(BaseModel):
    """Paginated reading and prediction history for one motor."""

    motor_id: str
    total: int
    limit: int
    offset: int
    items: list[HistoricalRecordResponse]


class OverviewMotorSummary(BaseModel):
    """Per-motor summary item in fleet overview."""

    motor_id: str
    name: str
    is_active: bool
    calibration_status: Literal["CALIBRATING", "READY"]
    baseline_state: BaselineState = "NOT_CALIBRATED"
    verification_status: VerificationStatus = "NOT_CALIBRATED"
    sample_count: int
    calibration_active: bool = False
    rejected_sample_count: int = 0
    last_rejection_reason: str | None = None
    latest_reading_id: str | None = None
    latest_timestamp: str | None = None
    latest_source: Literal["SIMULATED", "HARDWARE"] | None = None
    latest_predicted_class: str | None = None
    latest_final_status: str | None = None
    latest_confidence: float | None = None
    latest_anomaly_status: str | None = None
    latest_anomaly_score: float | None = None
    latest_health_index: float | None = None
    latest_maintenance_score: int | None = None
    latest_risk_score: float | None = None
    latest_risk_category: Literal["LOW", "MEDIUM", "HIGH"] | None = None
    latest_recommendation: str | None = None
    latest_is_historical_replay: bool = False
    latest_simulation_origin: str | None = None


class FleetOverviewResponse(BaseModel):
    """Fleet-wide summary of registered motors, calibration state, and risk counts."""

    total_registered_motors: int
    active_motors: int
    inactive_motors: int
    high_risk_motor_count: int
    medium_risk_motor_count: int
    low_risk_motor_count: int
    healthy_motor_count: int = 0
    calibrating_motor_count: int
    ready_motor_count: int
    verified_baseline_motor_count: int = 0
    pending_verification_motor_count: int = 0
    needs_review_baseline_motor_count: int = 0
    total_readings: int
    model_ready: bool
    motors: list[OverviewMotorSummary]


class AlertWorkflowUpdateRequest(BaseModel):
    """Persistent alert triage state transition for an existing reading/alert."""

    model_config = ConfigDict(extra="forbid")

    workflow_status: Literal["NEW", "ACKNOWLEDGED", "UNDER_INSPECTION", "RESOLVED"]
    assigned_engineer: str = Field(default="", max_length=128)
    action_notes: str = Field(default="", max_length=1000)


class AlertWorkflowResponse(BaseModel):
    """Updated alert triage state persisted in SQLite."""

    reading_id: str
    motor_id: str
    workflow_status: Literal["NEW", "ACKNOWLEDGED", "UNDER_INSPECTION", "RESOLVED"]
    assigned_engineer: str
    action_notes: str
    updated_at: str


class MaintenanceEventResponse(BaseModel):
    """Append-only maintenance or baseline inspection audit event."""

    event_id: str
    motor_id: str
    reading_id: str | None = None
    event_type: str
    status: str
    engineer: str
    notes: str
    created_at: str


class MaintenanceEventListResponse(BaseModel):
    """List of recorded maintenance and baseline verification events for one motor."""

    motor_id: str
    total: int
    events: list[MaintenanceEventResponse]


class HealthReadinessResponse(BaseModel):
    """API, SQLite, and ML model readiness status."""

    status: Literal["READY", "NOT_READY"]
    api_ready: bool
    database_ready: bool
    model_ready: bool
    model_status: Literal["READY", "UNAVAILABLE"]
    model_sha256: str | None = None
    model_error: str | None = None
    isolation_forest_fitted: bool
    ready_baseline_motors: int
    total_registered_motors: int
    timestamp: str
