"""Single-window and multi-window synthetic sensor waveform and feature generation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

import numpy as np

from ml.feature_extraction.current import CURRENT_WINDOW_SIZE
from ml.feature_extraction.motor_features import RF_FEATURE_NAMES, extract_motor_features
from ml.feature_extraction.vibration import VIBRATION_SAMPLE_RATE_HZ, VIBRATION_WINDOW_SIZE
from simulator.scenarios import DEFAULT_PROFILES, MotorOperatingProfile, get_scenario_spec

SIMULATION_SOURCE = "SIMULATED"
WINDOW_STEP_SECONDS = 1.5
HISTORICAL_REPLAY_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def resolve_simulation_timestamp(
    timestamp: datetime | None = None,
    *,
    historical_replay: bool = False,
) -> tuple[datetime, bool]:
    """Resolve a UTC-aware timestamp and whether it represents a historical replay."""
    if timestamp is not None:
        dt = timestamp if timestamp.tzinfo is not None else timestamp.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc)
        is_hist = bool(historical_replay) or (dt_utc < datetime.now(timezone.utc) - timedelta(hours=24))
        return dt_utc, is_hist
    if historical_replay:
        return HISTORICAL_REPLAY_EPOCH, True
    return datetime.now(timezone.utc), False


@dataclass(frozen=True)
class SimulatedWindowRecord:
    """Complete simulated window record with raw waveforms and extracted Step 2 features.

    ``scenario_label`` and ``source`` are strictly simulation metadata and must
    never be passed as inputs to machine learning models.
    """

    motor_id: str
    timestamp: str
    source: str
    scenario_label: str
    vibration_xyz: np.ndarray
    vibration_magnitude: np.ndarray
    current_samples: np.ndarray
    raw_rpm: float
    temp_C: float
    features: dict[str, float]
    is_historical_replay: bool = False

    def model_input_features(self) -> dict[str, float]:
        """Return only the 8 numeric model features (never scenario_label or metadata)."""
        return {name: float(self.features[name]) for name in RF_FEATURE_NAMES}


@dataclass
class _MotorSimulationCursor:
    """Mutable per-motor progression state inside ``generate_motor_series``."""

    temp_c: float
    vib_drift: float = 0.0
    filtered_rpm: float = 0.0


def _synthesize_vibration_xyz(
    rng: np.random.Generator,
    profile: MotorOperatingProfile,
    target_vib_std: float,
    primary_freq_hz: float,
    harmonic_freq_hz: float | None = None,
    harmonic_ratio: float = 0.0,
) -> np.ndarray:
    """Synthesize 150 tri-axial accelerometer samples at 100 Hz retaining gravity."""
    t = np.arange(VIBRATION_WINDOW_SIZE, dtype=np.float64) / VIBRATION_SAMPLE_RATE_HZ
    phase_x = float(rng.uniform(0.0, 2.0 * np.pi))
    phase_y = float(rng.uniform(0.0, 2.0 * np.pi))
    phase_z = float(rng.uniform(0.0, 2.0 * np.pi))

    # Project vibration across radial (x, y) and gravity-aligned (z) axes so
    # magnitude std(sqrt(ax^2+ay^2+az^2)) directly reflects target_vib_std.
    ac_amp = max(0.02, target_vib_std * 1.32)
    noise_std = max(0.012, target_vib_std * 0.28)

    ax = 0.85 * ac_amp * np.sin(2.0 * np.pi * primary_freq_hz * t + phase_x)
    ay = 0.65 * ac_amp * np.sin(2.0 * np.pi * primary_freq_hz * t + phase_y)
    az = profile.gravity_ms2 + 0.98 * ac_amp * np.sin(2.0 * np.pi * primary_freq_hz * t + phase_z)

    if harmonic_freq_hz is not None and harmonic_ratio > 0.0:
        ax += (harmonic_ratio * ac_amp) * np.sin(2.0 * np.pi * harmonic_freq_hz * t + 0.5)
        az += (0.85 * harmonic_ratio * ac_amp) * np.cos(2.0 * np.pi * harmonic_freq_hz * t)

    ax += rng.normal(0.0, noise_std, size=VIBRATION_WINDOW_SIZE)
    ay += rng.normal(0.0, noise_std, size=VIBRATION_WINDOW_SIZE)
    az += rng.normal(0.0, noise_std, size=VIBRATION_WINDOW_SIZE)
    return np.column_stack([ax, ay, az])


def _synthesize_current_samples(
    rng: np.random.Generator,
    target_current_rms: float,
    is_stopped: bool,
    compound_ripple: bool = False,
) -> np.ndarray:
    """Synthesize 500 raw current samples matching Step 2 0.05 A deadband + abs() stats."""
    if is_stopped:
        # Residual sub-0.06 A noise so post-deadband RMS stays near ~0.04 A
        return rng.normal(0.0, 0.048, size=CURRENT_WINDOW_SIZE)

    t = np.linspace(0.0, 0.2, CURRENT_WINDOW_SIZE, endpoint=False)
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    # Combine DC + 50 Hz AC component so |I| with 0.05 A deadband matches dataset.txt ratio
    # (current_mean ~ 0.19 A, current_std ~ 0.12 A, current_rms ~ 0.23 A)
    scale = target_current_rms / 0.225
    dc = 0.145 * scale
    ac = 0.225 * scale
    waveform = dc + ac * np.sin(2.0 * np.pi * 50.0 * t + phase)
    if compound_ripple:
        waveform += 0.055 * np.sin(2.0 * np.pi * 13.0 * t)
    waveform += rng.normal(0.0, 0.025 * scale, size=CURRENT_WINDOW_SIZE)
    return waveform


def generate_window_record(
    motor_id: str,
    scenario: str = "NORMAL",
    profile: MotorOperatingProfile | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    timestamp: datetime | None = None,
    previous_rpm: float | None = None,
    apply_rpm_ema: bool = True,
    step_index: int = 0,
    initial_temp_c: float | None = None,
    historical_replay: bool = False,
) -> SimulatedWindowRecord:
    """Generate a single simulated window record with raw waveforms and 8 extracted features."""
    if not isinstance(motor_id, str) or not motor_id.strip():
        raise ValueError(f"motor_id must be a non-empty string, got {motor_id!r}")
    spec = get_scenario_spec(scenario)
    prof = profile if profile is not None else DEFAULT_PROFILES[0]
    generator = rng if rng is not None else np.random.default_rng(seed)
    ts, is_hist = resolve_simulation_timestamp(timestamp, historical_replay=historical_replay)

    # Target vibration std with natural fluctuation and gradual drift
    fluct = float(generator.normal(1.0, 0.08))
    target_vib_std = max(
        0.02,
        prof.nominal_vib_std * spec.vib_std_multiplier * fluct + step_index * spec.vib_drift_per_step,
    )

    # Target current RMS with natural fluctuation
    if spec.current_target_rms is not None:
        base_curr = spec.current_target_rms
    else:
        base_curr = prof.nominal_current_rms * spec.current_multiplier
    target_curr_rms = max(0.0, base_curr + float(generator.normal(0.0, 0.007)))

    # RPM with natural variation
    if spec.rpm_multiplier == 0.0:
        raw_rpm = 0.0
    else:
        raw_rpm = float(
            np.clip(
                prof.nominal_rpm * spec.rpm_multiplier + generator.normal(0.0, spec.rpm_jitter_std),
                0.0,
                3000.0,
            )
        )

    # Temperature with gradual approach toward scenario equilibrium
    target_temp = prof.steady_temp_c + spec.temp_target_offset_c
    if initial_temp_c is not None:
        temp_c = float(
            initial_temp_c
            + spec.temp_rate_per_step * (1 if target_temp >= initial_temp_c else -1) * min(step_index, 60)
            + generator.normal(0.0, 0.25)
        )
        if spec.name == "OVERHEAT" and step_index == 0 and initial_temp_c < 60.0:
            # Ensure standalone single-window OVERHEAT calls or immediate overheat start above 60 C if requested
            pass
    else:
        temp_c = float(target_temp + generator.normal(0.0, 0.45))
    temp_c = float(np.clip(temp_c, -50.0, 120.0))

    vib_xyz = _synthesize_vibration_xyz(
        rng=generator,
        profile=prof,
        target_vib_std=target_vib_std,
        primary_freq_hz=prof.primary_freq_hz,
        harmonic_freq_hz=spec.harmonic_freq_hz,
        harmonic_ratio=spec.harmonic_ratio,
    )
    vib_mag = np.sqrt(np.sum(vib_xyz * vib_xyz, axis=1))
    curr_samples = _synthesize_current_samples(
        rng=generator,
        target_current_rms=target_curr_rms,
        is_stopped=(spec.name == "STOPPED"),
        compound_ripple=(spec.name == "UNKNOWN_COMPOUND"),
    )

    prev_rpm = raw_rpm if previous_rpm is None else float(previous_rpm)
    features = extract_motor_features(
        vibration_samples=vib_xyz,
        current_samples=curr_samples,
        rpm=raw_rpm,
        temp_c=temp_c,
        previous_rpm=prev_rpm,
        apply_rpm_ema=apply_rpm_ema,
    )

    return SimulatedWindowRecord(
        motor_id=motor_id,
        timestamp=ts.isoformat(),
        source=SIMULATION_SOURCE,
        scenario_label=spec.name,
        vibration_xyz=vib_xyz,
        vibration_magnitude=vib_mag,
        current_samples=curr_samples,
        raw_rpm=raw_rpm,
        temp_C=temp_c,
        features=features,
        is_historical_replay=is_hist,
    )


def generate_motor_series(
    motor_id: str,
    scenarios: Sequence[str] | str,
    n_windows: int | None = None,
    profile: MotorOperatingProfile | None = None,
    seed: int = 42,
    start_time: datetime | None = None,
    apply_rpm_ema: bool = True,
    historical_replay: bool = False,
) -> list[SimulatedWindowRecord]:
    """Generate a reproducible time-ordered sequence of simulated windows for one motor.

    ``scenarios`` may be either a single scenario name (repeated ``n_windows`` times)
    or an explicit sequence of per-window scenario names.
    """
    if isinstance(scenarios, str):
        if n_windows is None or n_windows < 1:
            raise ValueError("n_windows must be >= 1 when scenarios is a scenario name string")
        scenario_seq = [scenarios] * n_windows
    else:
        scenario_seq = list(scenarios)
        if not scenario_seq:
            raise ValueError("scenarios sequence must not be empty")

    prof = profile if profile is not None else DEFAULT_PROFILES[0]
    rng = np.random.default_rng(seed)
    if start_time is not None:
        base_time, is_hist = resolve_simulation_timestamp(start_time, historical_replay=historical_replay)
    elif historical_replay:
        base_time, is_hist = HISTORICAL_REPLAY_EPOCH, True
    else:
        base_time = datetime.now(timezone.utc) - timedelta(
            seconds=max(0, len(scenario_seq) - 1) * WINDOW_STEP_SECONDS
        )
        is_hist = False

    first_spec = get_scenario_spec(scenario_seq[0])
    cursor = _MotorSimulationCursor(
        temp_c=prof.steady_temp_c + (first_spec.temp_target_offset_c if first_spec.name != "OVERHEAT" else 22.0),
        filtered_rpm=0.0 if first_spec.rpm_multiplier == 0.0 else prof.nominal_rpm * first_spec.rpm_multiplier,
    )

    records: list[SimulatedWindowRecord] = []
    scenario_step = 0
    prev_scenario = None

    for idx, scen in enumerate(scenario_seq):
        spec = get_scenario_spec(scen)
        if scen != prev_scenario:
            scenario_step = 0
            prev_scenario = scen
        else:
            scenario_step += 1

        # Gradual temperature evolution toward scenario equilibrium
        target_temp = prof.steady_temp_c + spec.temp_target_offset_c
        diff = target_temp - cursor.temp_c
        step_size = max(spec.temp_rate_per_step, 0.15)
        if abs(diff) <= step_size:
            cursor.temp_c = target_temp
        else:
            cursor.temp_c += step_size if diff > 0 else -step_size
        if spec.name == "OVERHEAT" and cursor.temp_c < 60.2:
            # Gradual ramp crossing >= 60 C within the overheat phase
            cursor.temp_c = min(target_temp, max(cursor.temp_c, 59.5 + 0.5 * scenario_step))

        # Gradual vibration drift within fault scenario
        cursor.vib_drift = (
            min(0.45, scenario_step * spec.vib_drift_per_step)
            if spec.vib_drift_per_step > 0
            else max(0.0, cursor.vib_drift * 0.5)
        )

        ts = base_time + timedelta(seconds=idx * WINDOW_STEP_SECONDS)
        fluct = float(rng.normal(1.0, 0.07))
        target_vib_std = max(
            0.02,
            prof.nominal_vib_std * spec.vib_std_multiplier * fluct + cursor.vib_drift,
        )
        base_curr = (
            spec.current_target_rms
            if spec.current_target_rms is not None
            else prof.nominal_current_rms * spec.current_multiplier
        )
        target_curr_rms = max(0.0, base_curr + float(rng.normal(0.0, 0.006)))

        if spec.rpm_multiplier == 0.0:
            raw_rpm = 0.0
        else:
            raw_rpm = float(
                np.clip(
                    prof.nominal_rpm * spec.rpm_multiplier + rng.normal(0.0, spec.rpm_jitter_std),
                    0.0,
                    3000.0,
                )
            )
        temp_sample = float(np.clip(cursor.temp_c + rng.normal(0.0, 0.25), -50.0, 120.0))

        vib_xyz = _synthesize_vibration_xyz(
            rng=rng,
            profile=prof,
            target_vib_std=target_vib_std,
            primary_freq_hz=prof.primary_freq_hz,
            harmonic_freq_hz=spec.harmonic_freq_hz,
            harmonic_ratio=spec.harmonic_ratio,
        )
        vib_mag = np.sqrt(np.sum(vib_xyz * vib_xyz, axis=1))
        curr_samples = _synthesize_current_samples(
            rng=rng,
            target_current_rms=target_curr_rms,
            is_stopped=(spec.name == "STOPPED"),
            compound_ripple=(spec.name == "UNKNOWN_COMPOUND"),
        )

        features = extract_motor_features(
            vibration_samples=vib_xyz,
            current_samples=curr_samples,
            rpm=raw_rpm,
            temp_c=temp_sample,
            previous_rpm=cursor.filtered_rpm,
            apply_rpm_ema=apply_rpm_ema,
        )
        cursor.filtered_rpm = features["rpm"]

        records.append(
            SimulatedWindowRecord(
                motor_id=motor_id,
                timestamp=ts.isoformat(),
                source=SIMULATION_SOURCE,
                scenario_label=spec.name,
                vibration_xyz=vib_xyz,
                vibration_magnitude=vib_mag,
                current_samples=curr_samples,
                raw_rpm=raw_rpm,
                temp_C=temp_sample,
                features=features,
                is_historical_replay=is_hist,
            )
        )

    return records
