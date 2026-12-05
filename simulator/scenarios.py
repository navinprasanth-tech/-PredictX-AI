"""Operating profiles and simulation scenario specifications grounded in reference distributions."""

from __future__ import annotations

from dataclasses import dataclass

SCENARIO_NAMES: tuple[str, ...] = (
    "NORMAL",
    "OVERCURRENT",
    "OVERHEAT",
    "STOPPED",
    "UNBALANCE",
    "UNKNOWN_COMPOUND",
)


@dataclass(frozen=True)
class MotorOperatingProfile:
    """Healthy steady-state operating profile for an individual simulated electric motor.

    Ranges are modeled around ``references/multisensor_reference/Machine_Learning/dataset.txt``
    while allowing distinct nominal speeds, currents, and thermal equilibria per motor.
    """

    profile_name: str
    gravity_ms2: float = 9.05
    nominal_vib_std: float = 0.19
    nominal_current_rms: float = 0.225
    nominal_rpm: float = 1332.0
    steady_temp_c: float = 38.0
    primary_freq_hz: float = 22.0


DEFAULT_PROFILES: tuple[MotorOperatingProfile, ...] = (
    MotorOperatingProfile(
        profile_name="standard_fan_1330",
        gravity_ms2=9.02,
        nominal_vib_std=0.19,
        nominal_current_rms=0.225,
        nominal_rpm=1332.0,
        steady_temp_c=38.0,
        primary_freq_hz=22.2,
    ),
    MotorOperatingProfile(
        profile_name="high_speed_blower_1480",
        gravity_ms2=9.35,
        nominal_vib_std=0.21,
        nominal_current_rms=0.215,
        nominal_rpm=1480.0,
        steady_temp_c=41.5,
        primary_freq_hz=24.7,
    ),
    MotorOperatingProfile(
        profile_name="low_speed_pump_1150",
        gravity_ms2=8.95,
        nominal_vib_std=0.17,
        nominal_current_rms=0.210,
        nominal_rpm=1150.0,
        steady_temp_c=35.5,
        primary_freq_hz=19.2,
    ),
    MotorOperatingProfile(
        profile_name="compact_drive_1390",
        gravity_ms2=9.18,
        nominal_vib_std=0.18,
        nominal_current_rms=0.230,
        nominal_rpm=1390.0,
        steady_temp_c=39.5,
        primary_freq_hz=23.2,
    ),
)


@dataclass(frozen=True)
class ScenarioSpec:
    """Simulation parameter modifiers for each supported operating scenario."""

    name: str
    description: str
    is_healthy: bool
    vib_std_multiplier: float
    vib_drift_per_step: float
    current_target_rms: float | None
    current_multiplier: float
    rpm_multiplier: float
    rpm_jitter_std: float
    temp_target_offset_c: float
    temp_rate_per_step: float
    harmonic_freq_hz: float | None = None
    harmonic_ratio: float = 0.0


SCENARIO_SPECS: dict[str, ScenarioSpec] = {
    "NORMAL": ScenarioSpec(
        name="NORMAL",
        description="Healthy steady-state operation with natural fluctuations and sensor noise",
        is_healthy=True,
        vib_std_multiplier=1.0,
        vib_drift_per_step=0.0,
        current_target_rms=None,
        current_multiplier=1.0,
        rpm_multiplier=1.0,
        rpm_jitter_std=8.0,
        temp_target_offset_c=0.0,
        temp_rate_per_step=0.08,
    ),
    "OVERCURRENT": ScenarioSpec(
        name="OVERCURRENT",
        description="Elevated electrical current draw (~0.26-0.31 A RMS) with slight thermal rise",
        is_healthy=False,
        vib_std_multiplier=1.05,
        vib_drift_per_step=0.0,
        current_target_rms=0.275,
        current_multiplier=1.22,
        rpm_multiplier=0.985,
        rpm_jitter_std=10.0,
        temp_target_offset_c=3.0,
        temp_rate_per_step=0.12,
    ),
    "OVERHEAT": ScenarioSpec(
        name="OVERHEAT",
        description="Gradual thermal runaway crossing >= 60 C while electrical current stays near nominal",
        is_healthy=False,
        vib_std_multiplier=1.15,
        vib_drift_per_step=0.002,
        current_target_rms=None,
        current_multiplier=1.03,
        rpm_multiplier=1.0,
        rpm_jitter_std=7.0,
        temp_target_offset_c=26.0,
        temp_rate_per_step=0.45,
    ),
    "STOPPED": ScenarioSpec(
        name="STOPPED",
        description="Stationary motor (0 RPM, sub-deadband residual current, low ambient vibration)",
        is_healthy=False,
        vib_std_multiplier=0.30,
        vib_drift_per_step=0.0,
        current_target_rms=0.04,
        current_multiplier=0.0,
        rpm_multiplier=0.0,
        rpm_jitter_std=0.0,
        temp_target_offset_c=-7.0,
        temp_rate_per_step=0.10,
    ),
    "UNBALANCE": ScenarioSpec(
        name="UNBALANCE",
        description="Gradually increasing rotational vibration (~0.35-0.75 m/s^2 std) at 1x shaft frequency",
        is_healthy=False,
        vib_std_multiplier=2.35,
        vib_drift_per_step=0.015,
        current_target_rms=None,
        current_multiplier=1.08,
        rpm_multiplier=0.995,
        rpm_jitter_std=11.0,
        temp_target_offset_c=4.5,
        temp_rate_per_step=0.12,
    ),
    "UNKNOWN_COMPOUND": ScenarioSpec(
        name="UNKNOWN_COMPOUND",
        description=(
            "Unseen compound degradation combining multi-harmonic vibration drift, "
            "sub-threshold thermal creep, erratic RPM hunting, and current ripple"
        ),
        is_healthy=False,
        vib_std_multiplier=1.75,
        vib_drift_per_step=0.012,
        current_target_rms=0.242,
        current_multiplier=1.07,
        rpm_multiplier=0.91,
        rpm_jitter_std=55.0,
        temp_target_offset_c=15.0,
        temp_rate_per_step=0.28,
        harmonic_freq_hz=37.0,
        harmonic_ratio=0.55,
    ),
}


def get_scenario_spec(scenario: str) -> ScenarioSpec:
    """Return validated scenario specification for ``scenario``."""
    key = scenario.strip().upper()
    if key not in SCENARIO_SPECS:
        raise ValueError(
            f"Unknown simulation scenario {scenario!r}; expected one of {SCENARIO_NAMES}"
        )
    return SCENARIO_SPECS[key]
