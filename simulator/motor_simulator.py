"""Multi-motor simulation orchestrator supporting arbitrary motor counts and simulation modes."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Iterable, Mapping, Sequence

import numpy as np

from simulator.generate_data import (
    HISTORICAL_REPLAY_EPOCH,
    SimulatedWindowRecord,
    WINDOW_STEP_SECONDS,
    generate_motor_series,
    resolve_simulation_timestamp,
)
from simulator.scenarios import DEFAULT_PROFILES, MotorOperatingProfile, get_scenario_spec


class MultiMotorSimulator:
    """Reproducible multi-motor simulator supporting 1, 4, 10, 20, or N motors."""

    def __init__(
        self,
        motor_ids: Iterable[str] | None = None,
        motor_count: int | None = None,
        profiles: Mapping[str, MotorOperatingProfile] | None = None,
        seed: int = 42,
        start_time: datetime | None = None,
        historical_replay: bool = False,
    ) -> None:
        if motor_ids is not None and motor_count is not None:
            raise ValueError("Specify either motor_ids or motor_count, not both")

        if motor_ids is not None:
            resolved_ids = tuple(motor_ids)
            if not resolved_ids:
                raise ValueError("motor_ids must not be empty")
            if len(set(resolved_ids)) != len(resolved_ids):
                raise ValueError("motor_ids must be unique")
            for mid in resolved_ids:
                if not isinstance(mid, str) or not mid.strip():
                    raise ValueError(f"Invalid motor_id: {mid!r}")
        else:
            count = 4 if motor_count is None else int(motor_count)
            if count < 1:
                raise ValueError(f"motor_count must be >= 1, got {count}")
            resolved_ids = tuple(f"motor_{i}" for i in range(1, count + 1))

        self._motor_ids = resolved_ids
        self._seed = int(seed)
        if start_time is not None:
            self._clock, self._historical_replay = resolve_simulation_timestamp(
                start_time,
                historical_replay=historical_replay,
            )
        elif historical_replay:
            self._clock = HISTORICAL_REPLAY_EPOCH
            self._historical_replay = True
        else:
            self._clock = datetime.now(timezone.utc)
            self._historical_replay = False
        profile_map = dict(profiles) if profiles is not None else {}
        self._profiles: dict[str, MotorOperatingProfile] = {
            mid: profile_map.get(mid, DEFAULT_PROFILES[idx % len(DEFAULT_PROFILES)])
            for idx, mid in enumerate(self._motor_ids)
        }

    @property
    def motor_ids(self) -> tuple[str, ...]:
        return self._motor_ids

    @property
    def profiles(self) -> dict[str, MotorOperatingProfile]:
        return dict(self._profiles)

    def _motor_seed(self, index: int, mode_offset: int) -> int:
        return self._seed + mode_offset * 10_000 + index * 137

    def simulate_baseline_calibration(
        self,
        n_windows: int = 30,
        start_time: datetime | None = None,
        historical_replay: bool | None = None,
    ) -> dict[str, list[SimulatedWindowRecord]]:
        """Mode 1: Healthy baseline calibration mode (NORMAL scenario only)."""
        return self._run_uniform_scenario(
            scenario="NORMAL",
            n_windows=n_windows,
            mode_offset=1,
            start_time=start_time,
            historical_replay=historical_replay,
        )

    def simulate_healthy_operation(
        self,
        n_windows: int = 20,
        start_time: datetime | None = None,
        historical_replay: bool | None = None,
    ) -> dict[str, list[SimulatedWindowRecord]]:
        """Mode 2: Healthy operating simulation mode (independent seed from calibration)."""
        return self._run_uniform_scenario(
            scenario="NORMAL",
            n_windows=n_windows,
            mode_offset=2,
            start_time=start_time,
            historical_replay=historical_replay,
        )

    def simulate_known_fault(
        self,
        scenario: str,
        n_windows: int = 10,
        target_motors: Sequence[str] | None = None,
        warmup_windows: int = 0,
        start_time: datetime | None = None,
        historical_replay: bool | None = None,
    ) -> dict[str, list[SimulatedWindowRecord]]:
        """Mode 3: Known fault simulation mode (OVERCURRENT, OVERHEAT, STOPPED, UNBALANCE)."""
        spec = get_scenario_spec(scenario)
        if spec.name not in ("OVERCURRENT", "OVERHEAT", "STOPPED", "UNBALANCE"):
            raise ValueError(
                f"Known fault mode requires OVERCURRENT, OVERHEAT, STOPPED, or UNBALANCE; got {spec.name}"
            )
        targets = set(self._motor_ids if target_motors is None else target_motors)
        unknown = targets - set(self._motor_ids)
        if unknown:
            raise KeyError(f"Unknown target_motors: {sorted(unknown)}")

        motor_scenarios = {
            mid: (
                (["NORMAL"] * warmup_windows + [spec.name] * n_windows)
                if mid in targets
                else (["NORMAL"] * (warmup_windows + n_windows))
            )
            for mid in self._motor_ids
        }
        return self.simulate_fleet(
            motor_scenarios=motor_scenarios,
            mode_offset=3,
            start_time=start_time,
            historical_replay=historical_replay,
        )

    def simulate_unknown_abnormality(
        self,
        n_windows: int = 10,
        target_motors: Sequence[str] | None = None,
        warmup_windows: int = 0,
        start_time: datetime | None = None,
        historical_replay: bool | None = None,
    ) -> dict[str, list[SimulatedWindowRecord]]:
        """Mode 4: Unknown compound abnormality simulation mode."""
        targets = set(self._motor_ids if target_motors is None else target_motors)
        unknown = targets - set(self._motor_ids)
        if unknown:
            raise KeyError(f"Unknown target_motors: {sorted(unknown)}")

        motor_scenarios = {
            mid: (
                (["NORMAL"] * warmup_windows + ["UNKNOWN_COMPOUND"] * n_windows)
                if mid in targets
                else (["NORMAL"] * (warmup_windows + n_windows))
            )
            for mid in self._motor_ids
        }
        return self.simulate_fleet(
            motor_scenarios=motor_scenarios,
            mode_offset=4,
            start_time=start_time,
            historical_replay=historical_replay,
        )

    def simulate_fleet(
        self,
        motor_scenarios: Mapping[str, Sequence[str] | str],
        n_windows: int | None = None,
        mode_offset: int = 5,
        start_time: datetime | None = None,
        historical_replay: bool | None = None,
    ) -> dict[str, list[SimulatedWindowRecord]]:
        """Mode 5: Multiple-motor simulation with per-motor scenario sequences."""
        is_hist = self._historical_replay if historical_replay is None else bool(historical_replay)
        if start_time is not None:
            ts, is_hist = resolve_simulation_timestamp(start_time, historical_replay=is_hist)
        elif is_hist and not self._historical_replay:
            ts = HISTORICAL_REPLAY_EPOCH
        else:
            ts = self._clock
        output: dict[str, list[SimulatedWindowRecord]] = {}
        max_len = 0
        for idx, mid in enumerate(self._motor_ids):
            scen = motor_scenarios.get(mid, "NORMAL")
            series = generate_motor_series(
                motor_id=mid,
                scenarios=scen,
                n_windows=n_windows if isinstance(scen, str) else None,
                profile=self._profiles[mid],
                seed=self._motor_seed(idx, mode_offset=mode_offset),
                start_time=ts,
                historical_replay=is_hist,
            )
            output[mid] = series
            max_len = max(max_len, len(series))
        if start_time is None and max_len > 0:
            self._clock = ts + timedelta(seconds=max_len * WINDOW_STEP_SECONDS)
        return output

    def _run_uniform_scenario(
        self,
        scenario: str,
        n_windows: int,
        mode_offset: int,
        start_time: datetime | None = None,
        historical_replay: bool | None = None,
    ) -> dict[str, list[SimulatedWindowRecord]]:
        is_hist = self._historical_replay if historical_replay is None else bool(historical_replay)
        if start_time is not None:
            ts, is_hist = resolve_simulation_timestamp(start_time, historical_replay=is_hist)
        elif is_hist and not self._historical_replay:
            ts = HISTORICAL_REPLAY_EPOCH
        else:
            ts = self._clock
        output = {
            mid: generate_motor_series(
                motor_id=mid,
                scenarios=scenario,
                n_windows=n_windows,
                profile=self._profiles[mid],
                seed=self._motor_seed(idx, mode_offset=mode_offset),
                start_time=ts,
                historical_replay=is_hist,
            )
            for idx, mid in enumerate(self._motor_ids)
        }
        if start_time is None and n_windows > 0:
            self._clock = ts + timedelta(seconds=n_windows * WINDOW_STEP_SECONDS)
        return output
