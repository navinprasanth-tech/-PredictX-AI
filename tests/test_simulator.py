"""Unit tests for the scalable multi-motor synthetic data simulator."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ml.feature_extraction.current import CURRENT_WINDOW_SIZE
from ml.feature_extraction.motor_features import RF_FEATURE_NAMES
from ml.feature_extraction.vibration import VIBRATION_WINDOW_SIZE
from simulator import (
    SCENARIO_NAMES,
    MultiMotorSimulator,
    SimulatedWindowRecord,
    generate_motor_series,
    generate_window_record,
)


@pytest.mark.parametrize("motor_count", [1, 4, 10, 20])
def test_dynamic_motor_counts_and_dimensions(motor_count: int) -> None:
    sim = MultiMotorSimulator(motor_count=motor_count, seed=123)
    assert len(sim.motor_ids) == motor_count

    batch = sim.simulate_healthy_operation(n_windows=5)
    assert len(batch) == motor_count

    for mid, records in batch.items():
        assert len(records) == 5
        for rec in records:
            assert isinstance(rec, SimulatedWindowRecord)
            assert rec.motor_id == mid
            assert rec.source == "SIMULATED"
            assert rec.scenario_label == "NORMAL"
            assert rec.vibration_xyz.shape == (VIBRATION_WINDOW_SIZE, 3)
            assert rec.vibration_magnitude.shape == (VIBRATION_WINDOW_SIZE,)
            assert rec.current_samples.shape == (CURRENT_WINDOW_SIZE,)
            assert tuple(rec.features.keys()) == RF_FEATURE_NAMES
            # model_input_features must exclude metadata/labels
            model_inputs = rec.model_input_features()
            assert tuple(model_inputs.keys()) == RF_FEATURE_NAMES
            assert "scenario_label" not in model_inputs
            assert "source" not in model_inputs


def test_arbitrary_motor_ids_and_seed_reproducibility() -> None:
    custom_ids = ["conveyor_north", "pump_west", "compressor_3"]
    anchor = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    sim_a = MultiMotorSimulator(motor_ids=custom_ids, seed=99, start_time=anchor)
    sim_b = MultiMotorSimulator(motor_ids=custom_ids, seed=99, start_time=anchor)
    sim_c = MultiMotorSimulator(motor_ids=custom_ids, seed=100, start_time=anchor)

    out_a = sim_a.simulate_baseline_calibration(n_windows=6)
    out_b = sim_b.simulate_baseline_calibration(n_windows=6)
    out_c = sim_c.simulate_baseline_calibration(n_windows=6)

    assert tuple(out_a.keys()) == tuple(custom_ids)
    for mid in custom_ids:
        for r_a, r_b, r_c in zip(out_a[mid], out_b[mid], out_c[mid]):
            assert r_a.timestamp == r_b.timestamp
            assert r_a.features == r_b.features
            assert np.array_equal(r_a.vibration_xyz, r_b.vibration_xyz)
            assert np.array_equal(r_a.current_samples, r_b.current_samples)
            assert r_a.features != r_c.features


def test_all_six_scenarios_and_simulation_modes() -> None:
    sim = MultiMotorSimulator(motor_ids=["m1", "m2", "m3"], seed=42)

    cal = sim.simulate_baseline_calibration(n_windows=4)
    assert all(r.scenario_label == "NORMAL" for r in cal["m1"])

    known = sim.simulate_known_fault("OVERHEAT", n_windows=8, target_motors=["m2"], warmup_windows=2)
    assert [r.scenario_label for r in known["m2"]] == ["NORMAL"] * 2 + ["OVERHEAT"] * 8
    assert [r.scenario_label for r in known["m1"]] == ["NORMAL"] * 10
    assert known["m2"][-1].features["temp_C"] >= 60.0

    unknown = sim.simulate_unknown_abnormality(n_windows=6, target_motors=["m3"], warmup_windows=2)
    assert [r.scenario_label for r in unknown["m3"]] == ["NORMAL"] * 2 + ["UNKNOWN_COMPOUND"] * 6

    fleet = sim.simulate_fleet(
        {
            "m1": ["NORMAL"] * 4,
            "m2": ["OVERCURRENT"] * 4,
            "m3": ["STOPPED"] * 4,
        }
    )
    assert fleet["m2"][-1].features["current_rms"] >= 0.25
    assert fleet["m3"][-1].features["rpm"] == 0.0

    # Verify all 6 scenario names generate valid records
    for idx, scen in enumerate(SCENARIO_NAMES):
        rec = generate_window_record(motor_id="check_motor", scenario=scen, seed=idx + 1)
        assert rec.scenario_label == scen
        assert rec.source == "SIMULATED"


def test_gradual_temperature_and_vibration_trends() -> None:
    overheat_series = generate_motor_series("m_heat", scenarios="OVERHEAT", n_windows=12, seed=7)
    assert overheat_series[-1].features["temp_C"] > overheat_series[0].features["temp_C"]

    unbalance_series = generate_motor_series("m_unb", scenarios="UNBALANCE", n_windows=15, seed=7)
    early_std = np.mean([r.features["vib_std"] for r in unbalance_series[:3]])
    late_std = np.mean([r.features["vib_std"] for r in unbalance_series[-3:]])
    assert late_std > early_std

    with pytest.raises(ValueError):
        MultiMotorSimulator(motor_count=0)
    with pytest.raises(ValueError):
        generate_window_record(motor_id="", scenario="NORMAL")
    with pytest.raises(ValueError):
        generate_window_record(motor_id="m1", scenario="NON_EXISTENT")


def test_simulation_timestamps_utc_and_historical_replay_flags() -> None:
    before = datetime.now(timezone.utc)
    live_rec = generate_window_record(motor_id="m_live", scenario="NORMAL", seed=11)
    live_series = generate_motor_series("m_live", scenarios="NORMAL", n_windows=4, seed=12)
    sim_live = MultiMotorSimulator(motor_ids=["m_live"], seed=13)
    sim_batch = sim_live.simulate_healthy_operation(n_windows=3)["m_live"]
    after = datetime.now(timezone.utc)

    for rec in [live_rec, *live_series, *sim_batch]:
        dt = datetime.fromisoformat(rec.timestamp)
        assert dt.tzinfo is not None
        assert rec.is_historical_replay is False
        assert abs((after - dt).total_seconds()) < 30.0
        assert dt >= before - timedelta(seconds=10)

    hist_series = generate_motor_series("m_hist", scenarios="OVERHEAT", n_windows=3, seed=14, historical_replay=True)
    sim_hist = MultiMotorSimulator(motor_ids=["m_hist"], seed=14, historical_replay=True)
    hist_batch = sim_hist.simulate_known_fault("OVERHEAT", n_windows=3)["m_hist"]
    for rec in [*hist_series, *hist_batch]:
        assert rec.is_historical_replay is True
        assert datetime.fromisoformat(rec.timestamp).year == 2026
