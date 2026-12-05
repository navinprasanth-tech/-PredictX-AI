"""Scalable multi-motor synthetic data simulator for PredictX AI."""

from simulator.generate_data import SimulatedWindowRecord, generate_motor_series, generate_window_record
from simulator.motor_simulator import MultiMotorSimulator
from simulator.scenarios import (
    DEFAULT_PROFILES,
    SCENARIO_NAMES,
    MotorOperatingProfile,
    ScenarioSpec,
    get_scenario_spec,
)

__all__ = [
    "DEFAULT_PROFILES",
    "MotorOperatingProfile",
    "MultiMotorSimulator",
    "SCENARIO_NAMES",
    "ScenarioSpec",
    "SimulatedWindowRecord",
    "generate_motor_series",
    "generate_window_record",
    "get_scenario_spec",
]
