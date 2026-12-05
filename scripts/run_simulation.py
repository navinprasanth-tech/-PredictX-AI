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
) -> dict[str, Any]:
    """Generate simulated motor windows and process them through ``PredictXBackendService``."""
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

    sim = (
        MultiMotorSimulator(motor_ids=motor_ids, seed=seed)
        if motor_ids is not None
        else MultiMotorSimulator(motor_count=motor_count, seed=seed)
    )
    assigned_scenarios = _assign_scenarios(sim.motor_ids, scenario_list)

    # 1. Dynamically register motors if not already present
    existing = {m.motor_id for m in backend.list_motors(limit=500).motors}
    for mid in sim.motor_ids:
        if mid not in existing:
            min_samples = max(3, calibration_windows) if calibration_windows > 0 else backend.settings.min_baseline_samples
            backend.register_motor(
                MotorCreateRequest(
                    motor_id=mid,
                    name=f"Simulated {mid}",
                    description=f"Registered via Step 5 simulator ({sim.profiles[mid].profile_name})",
                    is_active=True,
                    configuration=MotorConfigurationSchema(baseline_min_samples=min_samples),
                )
            )

    # 2. Optional healthy baseline calibration phase (confirmed NORMAL windows only)
    if calibration_windows >= 3:
        cal_data = sim.simulate_baseline_calibration(n_windows=calibration_windows)
        for mid, cal_records in cal_data.items():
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
                    reset_existing=True,
                    samples=samples,
                ),
            )

    # 3. Generate target scenario windows & stream through backend sensor ingestion service
    sim_series = sim.simulate_fleet(
        motor_scenarios=assigned_scenarios,
        n_windows=windows,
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
                simulation_metadata={"scenario_label": rec.scenario_label},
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
        help="Healthy calibration windows per motor before scenario run (0 to skip; default: 20)",
    )
    parser.add_argument("--windows", type=int, default=10, help="Scenario windows per motor (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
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
    )
    ov = summary["overview"]
    print("=== PredictX AI Simulation -> Backend Summary (SYNTHETIC EVALUATION ONLY) ===")
    print(f"Database: {args.db_path}")
    print(
        f"Motors: {ov['total_registered_motors']} | "
        f"Readings Stored: {summary['total_readings_stored']} | "
        f"High-Risk Motors: {ov['high_risk_motor_count']}"
    )
    for m in ov["motors"]:
        print(
            f"  - {m['motor_id']}: scenario={summary['assigned_scenarios'].get(m['motor_id'], 'N/A')} | "
            f"baseline={m['calibration_status']} ({m['sample_count']}) | "
            f"latest_rf={m['latest_predicted_class']} | latest_status={m['latest_final_status']} | "
            f"anomaly={m['latest_anomaly_status']} | health={m['latest_health_index']:.1f} | "
            f"risk={m['latest_risk_category']} ({m['latest_risk_score']:.1f})"
        )
    print(f"Note: {summary['disclaimer']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
