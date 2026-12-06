"""Transparent rule-based operational risk assessment engine.

Combines:
1. Random Forest classification output (``InferenceResult``)
2. Isolation Forest anomaly output (``AnomalyResult``)
3. Per-motor health assessment (``MotorHealthAssessment``)
4. Sensor reliability & baseline readiness status

IMPORTANT DISCLAIMERS:
- The 0-100 ``risk_score`` is a deterministic rule-based operational triage index,
  NOT a physical failure probability.
- ``anomaly_score`` and RF ``confidence`` are NOT treated as failure probabilities.
- ``recommended_action`` provides inspection guidance only and does NOT guarantee
  maintenance outcomes or remaining useful lifetime.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ml.anomaly_detection import AnomalyResult, DEFAULT_ANOMALY_THRESHOLD
from ml.health import MotorHealthAssessment
from ml.inference import InferenceResult

RISK_LEVEL_LOW = "LOW"
RISK_LEVEL_MEDIUM = "MEDIUM"
RISK_LEVEL_HIGH = "HIGH"

CONFIRMED_FAULT_STATUSES: tuple[str, ...] = (
    "OVERCURRENT",
    "OVERHEAT",
    "UNBALANCE",
    "LOW_HEALTH",
)
ABNORMAL_RF_CLASSES: tuple[str, ...] = (
    "OVERCURRENT",
    "OVERHEAT",
    "UNBALANCE",
)


@dataclass(frozen=True)
class RiskConfig:
    """Configurable weights and category thresholds for the rule-based risk scorer."""

    max_health_points: float = 35.0
    confirmed_fault_points: float = 35.0
    unconfirmed_rf_base_points: float = 12.0
    unconfirmed_rf_confidence_span: float = 10.0
    anomaly_base_points: float = 15.0
    anomaly_excess_span: float = 15.0
    anomaly_saturation_excess: float = 0.15
    sensor_error_points: float = 50.0
    medium_threshold: float = 30.0
    high_threshold: float = 65.0

    def __post_init__(self) -> None:
        numeric_fields = (
            self.max_health_points,
            self.confirmed_fault_points,
            self.unconfirmed_rf_base_points,
            self.unconfirmed_rf_confidence_span,
            self.anomaly_base_points,
            self.anomaly_excess_span,
            self.anomaly_saturation_excess,
            self.sensor_error_points,
            self.medium_threshold,
            self.high_threshold,
        )
        if any(not math.isfinite(float(v)) or float(v) < 0.0 for v in numeric_fields):
            raise ValueError("All RiskConfig weights and thresholds must be finite and >= 0")
        if self.anomaly_saturation_excess <= 0.0:
            raise ValueError("anomaly_saturation_excess must be > 0")
        if not (0.0 < self.medium_threshold < self.high_threshold <= 100.0):
            raise ValueError(
                "Risk thresholds must satisfy 0 < medium_threshold < high_threshold <= 100"
            )


@dataclass(frozen=True)
class RiskAssessment:
    """Rule-based multi-signal risk summary for a single motor window.

    Note: ``risk_score`` (0-100) is an operational triage index, NOT a failure
    probability or a guaranteed maintenance prediction.
    """

    motor_id: str
    risk_score: float
    risk_level: str
    contributing_reasons: list[str]
    recommended_action: str
    calibration_pending: bool
    component_breakdown: dict[str, float]


class RiskAssessmentEngine:
    """Configurable rule-based risk scorer combining RF, Isolation Forest, Health, and Sensor state."""

    def __init__(
        self,
        config: RiskConfig | None = None,
        anomaly_threshold: float = DEFAULT_ANOMALY_THRESHOLD,
    ) -> None:
        self._config = config if config is not None else RiskConfig()
        if not math.isfinite(float(anomaly_threshold)):
            raise ValueError("anomaly_threshold must be finite")
        self._anomaly_threshold = float(anomaly_threshold)

    @property
    def config(self) -> RiskConfig:
        return self._config

    def assess(
        self,
        motor_id: str,
        *,
        health: MotorHealthAssessment,
        inference: InferenceResult | None = None,
        anomaly: AnomalyResult | None = None,
        sensor_valid: bool = True,
    ) -> RiskAssessment:
        """Compute a 0-100 rule-based risk score and inspection action for ``motor_id``."""
        if health.motor_id != motor_id:
            raise ValueError(
                f"Mismatched motor_id: expected {motor_id!r}, got health.motor_id={health.motor_id!r}"
            )
        if anomaly is not None and anomaly.motor_id != motor_id:
            raise ValueError(
                f"Mismatched motor_id: expected {motor_id!r}, got anomaly.motor_id={anomaly.motor_id!r}"
            )

        cfg = self._config
        reasons: list[str] = []

        # 1. Sensor reliability assessment
        sensor_ok = (
            bool(sensor_valid)
            and health.final_status != "SENSOR_ERROR"
            and health.health_index >= 0.0
            and (anomaly is None or anomaly.anomaly_status != "INVALID_INPUT")
        )
        sensor_pts = 0.0
        if not sensor_ok:
            sensor_pts = cfg.sensor_error_points
            reasons.append("Sensor readings invalid or unreliable (SENSOR_ERROR)")

        # 2. Motor health index deficit (0-100 condition indicator)
        health_pts = 0.0
        if health.health_index >= 0.0:
            deficit_fraction = max(0.0, min(1.0, (100.0 - health.health_index) / 100.0))
            health_pts = cfg.max_health_points * deficit_fraction
            if health.health_index < 30.0:
                reasons.append(f"Critical health index ({health.health_index:.1f}/100)")
            elif health.health_index < 75.0:
                reasons.append(f"Degraded health index ({health.health_index:.1f}/100)")

        # 3. Random Forest prediction + firmware confirmation / safety override
        rf_pts = 0.0
        if health.safety_override_triggered:
            rf_pts = cfg.confirmed_fault_points
            reasons.append(f"Safety threshold override triggered ({health.final_status})")
        elif health.final_status in CONFIRMED_FAULT_STATUSES:
            rf_pts = cfg.confirmed_fault_points
            reasons.append(f"Confirmed fault condition ({health.final_status})")
        elif inference is not None and inference.predicted_class in ABNORMAL_RF_CLASSES:
            vote_prop = max(0.0, min(1.0, float(inference.confidence)))
            rf_pts = cfg.unconfirmed_rf_base_points + cfg.unconfirmed_rf_confidence_span * vote_prop
            reasons.append(
                f"Unconfirmed classifier candidate: {inference.predicted_class} "
                f"(confirmation {health.confirmation_count}/3, RF vote proportion {vote_prop:.2f})"
            )

        # 4. Isolation Forest unknown-anomaly contribution (non-probabilistic score)
        anomaly_pts = 0.0
        calibration_pending = False
        if anomaly is not None:
            if anomaly.anomaly_status == "CALIBRATING":
                calibration_pending = True
                reasons.append("Healthy baseline calibrating; anomaly scoring pending")
            elif anomaly.anomaly_status == "ANOMALY" and anomaly.anomaly_score is not None:
                excess = max(0.0, float(anomaly.anomaly_score) - self._anomaly_threshold)
                norm_excess = min(1.0, excess / cfg.anomaly_saturation_excess)
                anomaly_pts = cfg.anomaly_base_points + cfg.anomaly_excess_span * norm_excess
                reasons.append(
                    f"Isolation Forest flagged unknown baseline deviation "
                    f"(anomaly_score={anomaly.anomaly_score:.4f}; not necessarily a known fault class)"
                )

        total_score = float(min(100.0, max(0.0, sensor_pts + health_pts + rf_pts + anomaly_pts)))

        if total_score >= cfg.high_threshold:
            risk_level = RISK_LEVEL_HIGH
        elif total_score >= cfg.medium_threshold:
            risk_level = RISK_LEVEL_MEDIUM
        else:
            risk_level = RISK_LEVEL_LOW

        if not reasons:
            if health.final_status == "STOPPED":
                reasons.append("Motor is stationary (STOPPED) with valid sensors")
            else:
                reasons.append("Operating within healthy baseline and threshold limits")

        recommended_action = _select_recommended_action(
            risk_level=risk_level,
            sensor_ok=sensor_ok,
            health=health,
            anomaly=anomaly,
            calibration_pending=calibration_pending,
        )

        return RiskAssessment(
            motor_id=motor_id,
            risk_score=total_score,
            risk_level=risk_level,
            contributing_reasons=reasons,
            recommended_action=recommended_action,
            calibration_pending=calibration_pending,
            component_breakdown={
                "health_points": round(health_pts, 4),
                "rf_fault_points": round(rf_pts, 4),
                "anomaly_points": round(anomaly_pts, 4),
                "sensor_reliability_points": round(sensor_pts, 4),
            },
        )


def _select_recommended_action(
    *,
    risk_level: str,
    sensor_ok: bool,
    health: MotorHealthAssessment,
    anomaly: AnomalyResult | None,
    calibration_pending: bool,
) -> str:
    if not sensor_ok:
        return (
            "Inspect sensor wiring, power supply, and calibration before relying on automated diagnostics."
        )
    if risk_level == RISK_LEVEL_HIGH:
        if health.safety_override_triggered or health.final_status in ("OVERHEAT", "OVERCURRENT"):
            return (
                f"Promptly inspect motor for {health.final_status.lower()} condition, "
                "verify electrical load and cooling, and consider controlled shutdown."
            )
        return (
            "Schedule immediate physical inspection of bearings, alignment, and operating telemetry; "
            "verify whether condition reflects mechanical wear or an unmodeled operating shift."
        )
    if risk_level == RISK_LEVEL_MEDIUM:
        if health.safety_override_triggered or health.final_status in ("OVERHEAT", "OVERCURRENT"):
            return (
                f"Promptly inspect motor for {health.final_status.lower()} threshold exceedance, "
                "verify electrical load and cooling, and monitor trend closely."
            )
        if health.final_status in CONFIRMED_FAULT_STATUSES:
            return (
                f"Schedule preventive inspection for confirmed {health.final_status.lower()} condition "
                "and review vibration, current, and temperature trends."
            )
        if anomaly is not None and anomaly.anomaly_status == "ANOMALY":
            return (
                "Increase monitoring cadence and inspect motor for emerging unmodeled anomalies "
                "or operating-regime shifts."
            )
        return "Schedule preventive inspection and monitor vibration, current, and temperature trends."
    if calibration_pending:
        return "Continue collecting designated healthy windows until motor baseline calibration completes."
    if health.final_status == "STOPPED":
        return "Motor is stationary; verify expected idle schedule and maintain routine checks."
    return "Continue routine monitoring."
