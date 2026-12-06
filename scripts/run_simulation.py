"""Step 5 simulator-to-backend integration CLI for PredictX AI.

Uses the Step 3 ``MultiMotorSimulator`` without duplicating synthesis logic and
processes generated sensor windows through the Step 5 FastAPI backend service
and SQLite persistence layer.

Simulation ``scenario_label`` metadata is retained solely for simulation
evaluation reporting and NEVER enters model input features.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

# Ensure project root is importable when invoked as `python scripts/run_simulation.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import Settings
from backend.schemas import (
    BaselineSampleInput,
    BaselineStartRequest,
    MotorConfigurationSchema,
    MotorCreateRequest,
    SensorReadingCreateRequest,
)
from backend.services import PredictXBackendService
from ml.model_loader import DEFAULT_MANIFEST_PATH, DEFAULT_MODEL_PATH
from simulator import MultiMotorSimulator
from simulator.generate_data import WINDOW_STEP_SECONDS, resolve_simulation_timestamp
from simulator.scenarios import SCENARIO_NAMES, get_scenario_spec


def _assign_scenarios(motor_ids: Sequence[str], scenarios: Sequence[str]) -> dict[str, str]:
    validated = [get_scenario_spec(s).name for s in scenarios]
    if len(validated) == 1:
        return {mid: validated[0] for mid in motor_ids}
    return {mid: validated[idx % len(validated)] for idx, mid in enumerate(motor_ids)}


def run_simulation_to_backend(
    *,
    db_path: Path | str | None = None,
    motor_count: int = 4,
    motor_ids: Sequence[str] | None = None,
    scenarios: Sequence[str] | str = ("NORMAL", "OVERCURRENT", "OVERHEAT", "UNBALANCE"),
    calibration_windows: int = 20,
    windows: int = 10,
    seed: int = 42,
    service: PredictXBackendService | None = None,
    reset_baselines: bool = False,
    historical_replay: bool = False,
    start_time: datetime | None = None,
) -> dict[str, Any]:
    """Generate simulated motor windows and process them through ``PredictXBackendService``.

    Existing motor baselines are preserved by default; passing ``reset_baselines=True``
    (or CLI ``--reset-baselines``) is required to overwrite existing baseline records.
    """
    scenario_list = [scenarios] if isinstance(scenarios, str) else list(scenarios)
    if not scenario_list:
        raise ValueError("At least one simulation scenario must be provided")
    if windows < 1:
        raise ValueError(f"windows must be >= 1, got {windows}")
    if calibration_windows < 0:
        raise ValueError(f"calibration_windows must be >= 0, got {calibration_windows}")

    if service is None:
        settings = Settings(
            db_path=Path(db_path) if db_path is not None else (PROJECT_ROOT / "data" / "predictx.db"),
            model_path=DEFAULT_MODEL_PATH,
            manifest_path=DEFAULT_MANIFEST_PATH,
            min_baseline_samples=max(3, calibration_windows) if calibration_windows > 0 else 20,
        )
        backend = PredictXBackendService(settings)
    else:
        backend = service

    if not backend.model_ready:
        raise RuntimeError(f"Backend model is not ready: {backend.model_error}")

    if start_time is not None or historical_replay:
        scenario_start, is_hist_run = resolve_simulation_timestamp(
            start_time,
            historical_replay=historical_replay,
        )
    else:
        scenario_start = datetime.now(timezone.utc) - timedelta(
            seconds=max(0, windows - 1) * WINDOW_STEP_SECONDS
        )
        is_hist_run = False

    cal_start = scenario_start - timedelta(
        seconds=max(1, calibration_windows) * WINDOW_STEP_SECONDS
    )

    sim = (
        MultiMotorSimulator(
            motor_ids=motor_ids,
            seed=seed,
            start_time=cal_start,
            historical_replay=is_hist_run,
        )
        if motor_ids is not None
        else MultiMotorSimulator(
            motor_count=motor_count,
            seed=seed,
            start_time=cal_start,
            historical_replay=is_hist_run,
        )
    )
    assigned_scenarios = _assign_scenarios(sim.motor_ids, scenario_list)

    # 1. Dynamically register motors if not already present
    existing_motors = {m.motor_id: m for m in backend.list_motors(limit=500).motors}
    for mid in sim.motor_ids:
        if mid not in existing_motors:
            min_samples = max(3, calibration_windows) if calibration_windows > 0 else backend.settings.min_baseline_samples
            created = backend.register_motor(
                MotorCreateRequest(
                    motor_id=mid,
                    name=f"Simulated {mid}",
                    description=f"Registered via Step 5 simulator ({sim.profiles[mid].profile_name})",
                    is_active=True,
                    configuration=MotorConfigurationSchema(baseline_min_samples=min_samples),
                )
            )
            existing_motors[mid] = created

    # 2. Optional healthy baseline calibration phase (NEVER reset existing baselines unless explicitly requested)
    baseline_actions: dict[str, str] = {}
    motors_to_calibrate = []
    for mid in sim.motor_ids:
        existing_m = existing_motors.get(mid)
        has_existing = existing_m is not None and (
            existing_m.sample_count > 0 or existing_m.calibration_status == "READY"
        )
        if has_existing and not reset_baselines:
            baseline_actions[mid] = "PRESERVED_EXISTING"
        elif calibration_windows >= 3:
            motors_to_calibrate.append((mid, has_existing))
        else:
            baseline_actions[mid] = "PRESERVED_EXISTING" if has_existing else "SKIPPED"

    if calibration_windows >= 3 and motors_to_calibrate:
        cal_data = sim.simulate_baseline_calibration(
            n_windows=calibration_windows,
            start_time=cal_start,
            historical_replay=is_hist_run,
        )
        for mid, had_existing in motors_to_calibrate:
            cal_records = cal_data[mid]
            samples = [
                BaselineSampleInput(
                    vibration_samples=rec.vibration_xyz.tolist(),
                    current_samples=rec.current_samples.tolist(),
                    rpm=float(rec.raw_rpm),
                    temp_c=float(rec.temp_C),
                    is_healthy=True,
                    detected_abnormal=False,
                    scenario_label=rec.scenario_label,
                )
                for rec in cal_records
            ]
            backend.start_or_update_baseline(
                mid,
                BaselineStartRequest(
                    confirm_healthy=True,
                    min_samples=calibration_windows,
                    reset_existing=bool(reset_baselines and had_existing),
                    samples=samples,
                ),
            )
            baseline_actions[mid] = (
                "RESET_AND_RECALIBRATED" if (reset_baselines and had_existing) else "CALIBRATED_NEW"
            )

    # 3. Generate target scenario windows & stream through backend sensor ingestion service
    sim_series = sim.simulate_fleet(
        motor_scenarios=assigned_scenarios,
        n_windows=windows,
        start_time=scenario_start,
        historical_replay=is_hist_run,
    )

    processed_by_motor: dict[str, list[dict[str, Any]]] = {mid: [] for mid in sim.motor_ids}
    total_processed = 0
    for step_idx in range(windows):
        for mid in sim.motor_ids:
            rec = sim_series[mid][step_idx]
            req = SensorReadingCreateRequest(
                vibration_samples=rec.vibration_xyz.tolist(),
                current_samples=rec.current_samples.tolist(),
                rpm=float(rec.raw_rpm),
                temp_c=float(rec.temp_C),
                timestamp=rec.timestamp,
                source="SIMULATED",
                apply_rpm_ema=True,
                # Metadata ONLY - strictly stripped before model inference/anomaly scoring
                simulation_metadata={
                    "scenario_label": rec.scenario_label,
                    "origin": "HISTORICAL_REPLAY" if rec.is_historical_replay else "BATCH_SIMULATOR",
                    "historical_replay": bool(rec.is_historical_replay),
                },
                confirm_healthy_baseline=False,
            )
            result = backend.process_sensor_reading(mid, req)
            total_processed += 1
            processed_by_motor[mid].append(
                {
                    "reading_id": result.reading_id,
                    "timestamp": result.timestamp,
                    "scenario_label": rec.scenario_label,
                    "predicted_fault": result.predicted_fault,
                    "final_status": result.final_status,
                    "anomaly_status": result.anomaly_status,
                    "anomaly_score": result.anomaly_score,
                    "health_index": result.health_index,
                    "risk_score": result.risk_score,
                    "risk_category": result.risk_category,
                }
            )

    overview = backend.get_overview()
    return {
        "motor_ids": list(sim.motor_ids),
        "assigned_scenarios": assigned_scenarios,
        "baseline_actions": baseline_actions,
        "reset_baselines": reset_baselines,
        "historical_replay": is_hist_run,
        "calibration_windows_per_motor": calibration_windows,
        "scenario_windows_per_motor": windows,
        "total_readings_stored": total_processed,
        "overview": overview.model_dump(),
        "results_by_motor": processed_by_motor,
        "disclaimer": (
            "Synthetic simulation results evaluate software integration only and do not "
            "constitute real-world physical motor validation."
        ),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Step 3 multi-motor simulation through PredictX AI Step 5 backend & SQLite DB."
    )
    parser.add_argument("--motors", type=int, default=4, help="Number of simulated motors (default: 4)")
    parser.add_argument(
        "--scenarios",
        type=str,
        default="NORMAL,OVERCURRENT,OVERHEAT,UNBALANCE",
        help=f"Comma-separated scenario names from {SCENARIO_NAMES}",
    )
    parser.add_argument(
        "--calibration-windows",
        type=int,
        default=20,
        help="Healthy calibration windows for uncalibrated motors (0 to skip; default: 20)",
    )
    parser.add_argument("--windows", type=int, default=10, help="Scenario windows per motor (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--reset-baselines",
        action="store_true",
        default=False,
        help="Explicitly reset and recalibrate existing motor baselines before simulation (default: preserve existing baselines).",
    )
    parser.add_argument(
        "--historical-replay",
        action="store_true",
        default=False,
        help="Mark generated telemetry as historical replay using the historical epoch instead of current UTC timestamps.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "predictx.db",
        help="SQLite database path (default: data/predictx.db)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    scenario_items = [s.strip() for s in args.scenarios.split(",") if s.strip()]
    summary = run_simulation_to_backend(
        db_path=args.db_path,
        motor_count=args.motors,
        scenarios=scenario_items,
        calibration_windows=args.calibration_windows,
        windows=args.windows,
        seed=args.seed,
        reset_baselines=args.reset_baselines,
        historical_replay=args.historical_replay,
    )
    ov = summary["overview"]
    print("=== PredictX AI Simulation -> Backend Summary (SYNTHETIC EVALUATION ONLY) ===")
    print(f"Database: {args.db_path}")
    print(
        f"Motors: {ov['total_registered_motors']} | "
        f"Readings Stored: {summary['total_readings_stored']} | "
        f"High-Risk Motors: {ov['high_risk_motor_count']} | "
        f"Reset Baselines: {summary['reset_baselines']} | "
        f"Historical Replay: {summary['historical_replay']}"
    )
    for m in ov["motors"]:
        mid = m["motor_id"]
        print(
            f"  - {mid}: scenario={summary['assigned_scenarios'].get(mid, 'N/A')} | "
            f"baseline={m['calibration_status']} / {m.get('verification_status')} ({m['sample_count']}) "
            f"[{summary['baseline_actions'].get(mid, 'UNCHANGED')}] | "
            f"latest_rf={m['latest_predicted_class']} | latest_status={m['latest_final_status']} | "
            f"anomaly={m['latest_anomaly_status']} | health={m['latest_health_index']:.1f} | "
            f"risk={m['latest_risk_category']} ({m['latest_risk_score']:.1f})"
        )
    print(f"Note: {summary['disclaimer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
