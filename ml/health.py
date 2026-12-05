"""Dynamic per-motor health index, maintenance score, confirmation filter, and safety overrides.

Ported directly from ``references/multisensor_reference/Firmware/health_model.h``,
``ai_engine.h``, ``alerts.h``, ``config.h``, and ``Firmware.ino``.

IMPORTANT DISCLAIMERS:
- Default threshold values below are source-derived provisional bench thresholds from
  ``multisensor_reference/Firmware/config.h`` and have not been independently
  calibrated for other motors or industrial installations.
- Motor Health Index (0-100) and Maintenance Score (0-100 points) are deterministic
  condition indicators, NOT Remaining Useful Life (RUL) or hours-to-failure predictions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Mapping

from ml.feature_extraction.motor_features import RPM_MAX_VALID, TEMP_MAX_VALID_C, TEMP_MIN_VALID_C

# Source-derived provisional thresholds from multisensor_reference/Firmware/config.h
VIBRATION_THRESHOLD_STD_MS2 = 0.35
CURRENT_THRESHOLD_RMS_A = 0.25
TEMPERATURE_THRESHOLD_C = 60.0
RPM_MIN_VALID = 100.0
HEALTH_WARNING_LEVEL = 75.0
HEALTH_CRITICAL_LEVEL = 30.0
ABNORMAL_CONFIRM_COUNT = 3

VALID_MODEL_CLASSES: tuple[str, ...] = (
    "NORMAL",
    "OVERCURRENT",
    "OVERHEAT",
    "STOPPED",
    "UNBALANCE",
)

DEFAULT_MOTOR_IDS: tuple[str, ...] = ("motor_1", "motor_2", "motor_3", "motor_4")
# Alias preserved for backwards compatibility; no fixed 4-motor limit is enforced.
MOTOR_IDS: tuple[str, ...] = DEFAULT_MOTOR_IDS


def _validate_motor_id(motor_id: str) -> str:
    if not isinstance(motor_id, str) or not motor_id.strip() or motor_id != motor_id.strip():
        raise ValueError(
            f"motor_id must be a non-empty string without leading/trailing whitespace, got {motor_id!r}"
        )
    return motor_id


def _validate_optional_finite(value: float | None, name: str, min_val: float | None = None, max_val: float | None = None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite when provided, got {value!r}")
    v = float(value)
    if min_val is not None and v < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {v}")
    if max_val is not None and v > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {v}")


@dataclass(frozen=True)
class MotorBaseline:
    """Per-motor healthy baseline and threshold configuration.

    Defaults match the source-derived provisional bench thresholds in
    ``multisensor_reference/Firmware/config.h``. Optional baseline reference
    fields prepare the architecture for future per-motor baseline calibration.
    """

    vib_std_threshold: float = VIBRATION_THRESHOLD_STD_MS2
    current_rms_threshold: float = CURRENT_THRESHOLD_RMS_A
    temperature_threshold_c: float = TEMPERATURE_THRESHOLD_C
    vib_baseline_mean: float | None = None
    vib_baseline_std: float | None = None
    current_baseline_rms: float | None = None
    rpm_nominal: float | None = None
    temp_baseline_c: float | None = None

    def __post_init__(self) -> None:
        for attr, val in (
            ("vib_std_threshold", self.vib_std_threshold),
            ("current_rms_threshold", self.current_rms_threshold),
            ("temperature_threshold_c", self.temperature_threshold_c),
        ):
            if val is None or isinstance(val, bool) or not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{attr} must be finite and > 0, got {val!r}")
        if float(self.temperature_threshold_c) > TEMP_MAX_VALID_C:
            raise ValueError(
                f"temperature_threshold_c must be <= {TEMP_MAX_VALID_C}, got {self.temperature_threshold_c}"
            )
        _validate_optional_finite(self.vib_baseline_mean, "vib_baseline_mean", min_val=0.0)
        _validate_optional_finite(self.vib_baseline_std, "vib_baseline_std", min_val=0.0)
        _validate_optional_finite(self.current_baseline_rms, "current_baseline_rms", min_val=0.0)
        _validate_optional_finite(self.rpm_nominal, "rpm_nominal", min_val=0.0, max_val=RPM_MAX_VALID)
        _validate_optional_finite(
            self.temp_baseline_c,
            "temp_baseline_c",
            min_val=TEMP_MIN_VALID_C,
            max_val=TEMP_MAX_VALID_C,
        )


@dataclass
class MotorHealthState:
    """Isolated runtime state, history, and baseline for a single electric motor."""

    motor_id: str
    baseline: MotorBaseline = field(default_factory=MotorBaseline)
    previous_health: float = 100.0
    candidate_fault: str = "NORMAL"
    abnormal_count: int = 0
    filtered_rpm: float = 0.0
    health_history: list[float] = field(default_factory=list)
    status_history: list[str] = field(default_factory=list)

    def reset(self) -> None:
        """Reset this motor's dynamic state and histories while keeping its baseline."""
        self.previous_health = 100.0
        self.candidate_fault = "NORMAL"
        self.abnormal_count = 0
        self.filtered_rpm = 0.0
        self.health_history.clear()
        self.status_history.clear()


@dataclass(frozen=True)
class MotorHealthAssessment:
    """Result of one health & fault-state evaluation cycle for a single motor."""

    motor_id: str
    final_status: str
    model_prediction: str | None
    health_index: float
    maintenance_score: int
    maintenance_advice: str
    warning: bool
    safety_override_triggered: bool
    confirmation_count: int
    candidate_fault: str


def _is_valid_sensor_values(
    vib_std: float,
    current_rms: float,
    temperature: float,
    rpm: float,
) -> bool:
    values = (vib_std, current_rms, temperature, rpm)
    if any(v is None or isinstance(v, bool) or not math.isfinite(float(v)) for v in values):
        return False
    if float(vib_std) < 0.0 or float(current_rms) < 0.0:
        return False
    if float(rpm) < 0.0 or float(rpm) > RPM_MAX_VALID:
        return False
    if float(temperature) < TEMP_MIN_VALID_C or float(temperature) > TEMP_MAX_VALID_C:
        return False
    return True


def compute_motor_health(
    vib_std: float,
    current_rms: float,
    temperature: float,
    previous_health: float = 100.0,
    baseline: MotorBaseline | None = None,
) -> tuple[float, float]:
    """Compute EMA-filtered Motor Health Index (0-100) matching ``health_model.h``.

    Returns ``(health_index, next_previous_health)``. When inputs are invalid,
    returns ``(-1.0, previous_health)`` without modifying ``previous_health``.
    """
    for val in (vib_std, current_rms, temperature, previous_health):
        if val is None or isinstance(val, bool) or not math.isfinite(float(val)):
            safe_prev = (
                float(previous_health)
                if previous_health is not None and not isinstance(previous_health, bool) and math.isfinite(float(previous_health))
                else 100.0
            )
            return -1.0, safe_prev

    v_std = float(vib_std)
    i_rms = float(current_rms)
    temp = float(temperature)
    prev = float(previous_health)

    if v_std < 0.0 or i_rms < 0.0 or temp < TEMP_MIN_VALID_C or temp > TEMP_MAX_VALID_C:
        return -1.0, prev

    thresholds = baseline if baseline is not None else MotorBaseline()
    vib_ratio = v_std / thresholds.vib_std_threshold
    current_ratio = i_rms / thresholds.current_rms_threshold
    temp_ratio = temp / thresholds.temperature_threshold_c

    vib_stress = (vib_ratio - 0.6) * 50.0 if vib_ratio > 0.6 else 0.0
    current_stress = (current_ratio - 0.6) * 30.0 if current_ratio > 0.6 else 0.0
    temp_stress = (temp_ratio - 0.7) * 20.0 if temp_ratio > 0.7 else 0.0

    raw_health = 100.0 - (vib_stress + current_stress + temp_stress)
    filtered_health = 0.3 * raw_health + 0.7 * prev
    filtered_health = min(100.0, max(0.0, filtered_health))
    return float(filtered_health), float(filtered_health)


def compute_maintenance_score(motor_health: float) -> int:
    """Compute rescaled Maintenance Score (0-100 points, -1 if unavailable).

    Matches ``health_model.h::computeMaintenanceScore``:
    ``int(1.25 * (motor_health - 20))``, clamped to ``[0, 100]``.
    """
    if motor_health is None or isinstance(motor_health, bool) or not math.isfinite(float(motor_health)):
        return -1
    h = float(motor_health)
    if h < 0.0:
        return -1
    score = int(1.25 * (h - 20.0))
    if score > 100:
        return 100
    if score < 0:
        return 0
    return score


def maintenance_advice(maintenance_score: int) -> str:
    """Return human-readable maintenance advice matching ``health_model.h``."""
    if maintenance_score < 0:
        return "Sensor check required"
    if maintenance_score > 80:
        return "Healthy"
    if maintenance_score > 30:
        return "Service Soon"
    return "Immediate Maintenance Required"


def check_warning_state(motor_health: float) -> bool:
    """Return True if valid health is below the provisional warning threshold (75)."""
    if motor_health is None or isinstance(motor_health, bool) or not math.isfinite(float(motor_health)):
        return False
    h = float(motor_health)
    return 0.0 <= h < HEALTH_WARNING_LEVEL


def update_fault_state(
    state: MotorHealthState,
    predicted_class: str | None,
    rpm: float,
    current_rms: float,
    temperature: float,
) -> tuple[str, bool]:
    """Port of ``ai_engine.h::updateFaultState`` mutating only ``state``.

    Returns ``(fault_state, safety_override_triggered)``.
    """
    if (
        predicted_class not in VALID_MODEL_CLASSES
        or rpm is None
        or current_rms is None
        or temperature is None
        or isinstance(rpm, bool)
        or isinstance(current_rms, bool)
        or isinstance(temperature, bool)
        or not math.isfinite(float(rpm))
        or not math.isfinite(float(current_rms))
        or not math.isfinite(float(temperature))
        or float(rpm) < 0.0
        or float(rpm) > RPM_MAX_VALID
        or float(current_rms) < 0.0
        or float(temperature) < TEMP_MIN_VALID_C
        or float(temperature) > TEMP_MAX_VALID_C
    ):
        state.candidate_fault = "NORMAL"
        state.abnormal_count = 0
        return "SENSOR_ERROR", False

    rpm_f = float(rpm)
    curr_f = float(current_rms)
    temp_f = float(temperature)

    # Safety threshold bypass (ai_engine.h lines 47-51)
    temp_thresh = state.baseline.temperature_threshold_c
    curr_thresh = state.baseline.current_rms_threshold
    if temp_f >= temp_thresh or curr_f >= curr_thresh:
        state.candidate_fault = "NORMAL"
        state.abnormal_count = 0
        override_label = "OVERHEAT" if temp_f >= temp_thresh else "OVERCURRENT"
        return override_label, True

    # Three-window abnormality confirmation (ai_engine.h lines 52-64)
    abnormal = predicted_class not in ("NORMAL", "STOPPED")
    if abnormal:
        if state.candidate_fault != predicted_class:
            state.candidate_fault = predicted_class
            state.abnormal_count = 0
        if state.abnormal_count < ABNORMAL_CONFIRM_COUNT:
            state.abnormal_count += 1
        if state.abnormal_count >= ABNORMAL_CONFIRM_COUNT:
            return predicted_class, False
    else:
        state.candidate_fault = "NORMAL"
        state.abnormal_count = 0

    return ("STOPPED" if rpm_f < RPM_MIN_VALID else "NORMAL"), False


class MotorRegistry:
    """Dynamic registry managing arbitrary motor IDs, isolated states, and baselines."""

    def __init__(
        self,
        motor_ids: Iterable[str] = (),
        baselines: Mapping[str, MotorBaseline] | None = None,
    ) -> None:
        self._states: dict[str, MotorHealthState] = {}
        baseline_map = dict(baselines) if baselines is not None else {}
        for motor_id in motor_ids:
            self.register_motor(motor_id, baseline=baseline_map.get(motor_id))

    def __len__(self) -> int:
        return len(self._states)

    def __contains__(self, motor_id: object) -> bool:
        return motor_id in self._states

    def __iter__(self) -> Iterator[str]:
        return iter(self._states)

    @property
    def motor_ids(self) -> tuple[str, ...]:
        """Return currently registered motor IDs in registration order."""
        return tuple(self._states.keys())

    def has_motor(self, motor_id: str) -> bool:
        """Return True if ``motor_id`` is currently registered."""
        return motor_id in self._states

    def register_motor(
        self,
        motor_id: str,
        baseline: MotorBaseline | None = None,
    ) -> MotorHealthState:
        """Register a new motor with its own isolated state and optional healthy baseline."""
        validated_id = _validate_motor_id(motor_id)
        if validated_id in self._states:
            raise ValueError(f"Motor {validated_id!r} is already registered")
        if baseline is not None and not isinstance(baseline, MotorBaseline):
            raise TypeError(f"baseline must be MotorBaseline or None, got {type(baseline).__name__}")
        state = MotorHealthState(
            motor_id=validated_id,
            baseline=baseline if baseline is not None else MotorBaseline(),
        )
        self._states[validated_id] = state
        return state

    def remove_motor(self, motor_id: str) -> MotorHealthState:
        """Remove a registered motor and return its final isolated state."""
        if motor_id not in self._states:
            raise KeyError(
                f"Unknown motor_id {motor_id!r}; registered motors: {tuple(self._states.keys())}"
            )
        return self._states.pop(motor_id)

    def get_state(self, motor_id: str) -> MotorHealthState:
        """Return the isolated state object for a registered motor."""
        if motor_id not in self._states:
            raise KeyError(
                f"Unknown motor_id {motor_id!r}; registered motors: {tuple(self._states.keys())}"
            )
        return self._states[motor_id]

    def set_baseline(self, motor_id: str, baseline: MotorBaseline) -> None:
        """Update the healthy baseline for ``motor_id`` without affecting other motors."""
        if not isinstance(baseline, MotorBaseline):
            raise TypeError(f"baseline must be MotorBaseline, got {type(baseline).__name__}")
        self.get_state(motor_id).baseline = baseline

    def get_baseline(self, motor_id: str) -> MotorBaseline:
        """Return the healthy baseline configuration for ``motor_id``."""
        return self.get_state(motor_id).baseline

    def reset_motor(self, motor_id: str) -> None:
        """Reset dynamic state and histories for a single motor without affecting others."""
        self.get_state(motor_id).reset()


class MotorHealthMonitor:
    """Manages completely isolated health & fault confirmation state for registered motors."""

    def __init__(
        self,
        motor_ids: Iterable[str] | None = DEFAULT_MOTOR_IDS,
        registry: MotorRegistry | None = None,
    ) -> None:
        if registry is not None:
            self._registry = registry
        else:
            initial_ids = DEFAULT_MOTOR_IDS if motor_ids is None else motor_ids
            self._registry = MotorRegistry(initial_ids)

    @property
    def registry(self) -> MotorRegistry:
        """Underlying dynamic motor registry."""
        return self._registry

    @property
    def motor_ids(self) -> tuple[str, ...]:
        """Return currently registered motor IDs."""
        return self._registry.motor_ids

    def register_motor(
        self,
        motor_id: str,
        baseline: MotorBaseline | None = None,
    ) -> MotorHealthState:
        """Register an additional motor dynamically."""
        return self._registry.register_motor(motor_id, baseline=baseline)

    def remove_motor(self, motor_id: str) -> MotorHealthState:
        """Remove a motor dynamically."""
        return self._registry.remove_motor(motor_id)

    def has_motor(self, motor_id: str) -> bool:
        """Check if ``motor_id`` is registered."""
        return self._registry.has_motor(motor_id)

    def get_state(self, motor_id: str) -> MotorHealthState:
        """Return the isolated state object for a registered motor."""
        return self._registry.get_state(motor_id)

    def set_baseline(self, motor_id: str, baseline: MotorBaseline) -> None:
        """Set per-motor healthy baseline configuration."""
        self._registry.set_baseline(motor_id, baseline)

    def get_baseline(self, motor_id: str) -> MotorBaseline:
        """Get per-motor healthy baseline configuration."""
        return self._registry.get_baseline(motor_id)

    def reset_motor(self, motor_id: str) -> None:
        """Reset state for a single motor without affecting others."""
        self._registry.reset_motor(motor_id)

    def evaluate(
        self,
        motor_id: str,
        predicted_class: str | None,
        vib_std: float,
        current_rms: float,
        rpm: float,
        temperature: float,
        sensor_valid: bool = True,
    ) -> MotorHealthAssessment:
        """Evaluate one window for ``motor_id`` using only that motor's isolated state."""
        state = self._registry.get_state(motor_id)
        inputs_ok = sensor_valid and _is_valid_sensor_values(
            vib_std=vib_std,
            current_rms=current_rms,
            temperature=temperature,
            rpm=rpm,
        )

        effective_prediction = predicted_class if inputs_ok else None
        fault, override_triggered = update_fault_state(
            state=state,
            predicted_class=effective_prediction,
            rpm=rpm if inputs_ok else float("nan"),
            current_rms=current_rms if inputs_ok else float("nan"),
            temperature=temperature if inputs_ok else float("nan"),
        )

        if inputs_ok and effective_prediction in VALID_MODEL_CLASSES:
            health, next_prev = compute_motor_health(
                vib_std=vib_std,
                current_rms=current_rms,
                temperature=temperature,
                previous_health=state.previous_health,
                baseline=state.baseline,
            )
            state.previous_health = next_prev
        else:
            health = -1.0

        # Firmware.ino lines 112-113: LOW_HEALTH override
        if 0.0 <= health < HEALTH_CRITICAL_LEVEL and fault in ("NORMAL", "STOPPED"):
            fault = "LOW_HEALTH"

        state.health_history.append(health)
        state.status_history.append(fault)

        maint_score = compute_maintenance_score(health)
        advice = maintenance_advice(maint_score)
        warning = check_warning_state(health)

        return MotorHealthAssessment(
            motor_id=motor_id,
            final_status=fault,
            model_prediction=predicted_class if predicted_class in VALID_MODEL_CLASSES else None,
            health_index=health,
            maintenance_score=maint_score,
            maintenance_advice=advice,
            warning=warning,
            safety_override_triggered=override_triggered,
            confirmation_count=state.abnormal_count,
            candidate_fault=state.candidate_fault,
        )
