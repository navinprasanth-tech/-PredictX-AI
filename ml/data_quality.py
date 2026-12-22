"""Intelligent Sensor Data Quality Monitoring for the 8 motor telemetry features.

Validates missing values, NaN/Inf, configured out-of-range limits, disconnect
sentinels, physical RMS consistency, sudden spikes, stuck sensors, abnormal
rates of change, duplicate readings, and stale timestamps.

Sensor data quality anomalies are strictly kept separate from motor faults so
unreliable sensor readings are never silently mislabelled as mechanical/electrical
motor failures or allowed to contaminate healthy baselines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import numpy as np

from ml.baseline import MIN_FEATURE_SCALE
from ml.feature_extraction.motor_features import (
    RF_FEATURE_NAMES,
    RPM_MAX_VALID,
    TEMP_DISCONNECT_SENTINEL_C,
    TEMP_MAX_VALID_C,
    TEMP_MIN_VALID_C,
)
from ml.feature_extraction.vibration import VIBRATION_MIN_MAGNITUDE_MS2

QUALITY_STATUS_VALID = "VALID"
QUALITY_STATUS_WARNING = "WARNING"
QUALITY_STATUS_INVALID = "INVALID"
QUALITY_STATUS_STALE = "STALE"

QUALITY_SCORE_FORMULA = (
    "Starts at 100.0; critical failures (missing/NaN/Inf/sentinel/out-of-range) force INVALID and cap score <= 25.0 (-35/sensor); "
    "stale timestamp deducts 35.0; STUCK_SENSOR deducts 20.0/sensor (max 40); SUDDEN_SPIKE -15.0/sensor (max 30); "
    "ABNORMAL_RATE_OF_CHANGE -15.0/sensor (max 30); DUPLICATE_READING -15.0; consistency/clock warnings -10.0; clamped [0, 100]."
)


@dataclass(frozen=True)
class DataQualityConfig:
    """Configurable statistical & physical boundaries for sensor data quality checks."""

    stale_threshold_seconds: float = 120.0
    future_skew_seconds: float = 30.0
    history_window: int = 12
    stuck_min_consecutive: int = 4
    stuck_temp_min_consecutive: int = 8
    duplicate_tolerance: float = 1e-9
    spike_z_threshold: float = 6.0
    min_spike_delta: dict[str, float] = field(
        default_factory=lambda: {
            "vib_rms": 0.50,
            "vib_mean": 0.50,
            "vib_std": 0.35,
            "current_rms": 0.25,
            "current_mean": 0.25,
            "current_std": 0.20,
            "rpm": 450.0,
            "temp_C": 10.0,
        }
    )
    max_rate_per_second: dict[str, float] = field(
        default_factory=lambda: {
            "vib_rms": 25.0,
            "vib_mean": 25.0,
            "vib_std": 15.0,
            "current_rms": 15.0,
            "current_mean": 15.0,
            "current_std": 10.0,
            "rpm": 1500.0,
            "temp_C": 15.0,
        }
    )
    feature_bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "vib_rms": (VIBRATION_MIN_MAGNITUDE_MS2, 200.0),
            "vib_mean": (0.0, 200.0),
            "vib_std": (0.0, 100.0),
            "current_rms": (0.0, 500.0),
            "current_mean": (0.0, 500.0),
            "current_std": (0.0, 500.0),
            "rpm": (0.0, RPM_MAX_VALID),
            "temp_C": (TEMP_MIN_VALID_C, TEMP_MAX_VALID_C),
        }
    )


@dataclass(frozen=True)
class SensorQualityReport:
    """Structured per-reading data quality validation summary."""

    motor_id: str
    timestamp: str
    overall_status: str
    quality_score: float
    suitable_for_inference: bool
    baseline_eligible: bool
    detected_issues: list[str]
    sensor_results: dict[str, dict[str, Any]]
    explanation: str
    score_formula: str = QUALITY_SCORE_FORMULA

    def to_dict(self) -> dict[str, Any]:
        return {
            "motor_id": self.motor_id,
            "timestamp": self.timestamp,
            "overall_status": self.overall_status,
            "quality_score": self.quality_score,
            "suitable_for_inference": self.suitable_for_inference,
            "baseline_eligible": self.baseline_eligible,
            "detected_issues": list(self.detected_issues),
            "sensor_results": dict(self.sensor_results),
            "explanation": self.explanation,
            "score_formula": self.score_formula,
        }


def _parse_utc_iso(ts_str: str | None) -> datetime | None:
    if not ts_str:
        return None
    try:
        raw = str(ts_str).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _coerce_finite_float(val: Any) -> tuple[bool, float | None, str | None]:
    if val is None or isinstance(val, bool):
        return False, None, "MISSING_VALUE"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return False, None, "INVALID_TYPE"
    if not math.isfinite(fval):
        return False, None, "NAN_OR_INF"
    return True, fval, None


class SensorDataQualityMonitor:
    """Stateful per-motor quality evaluator across all 8 motor features and timestamps."""

    def __init__(self, config: DataQualityConfig | None = None) -> None:
        self._config = config if config is not None else DataQualityConfig()
        # History holds chronological list of {"timestamp": str, "features": dict[str, float]}
        self._history_by_motor: dict[str, list[dict[str, Any]]] = {}

    @property
    def config(self) -> DataQualityConfig:
        return self._config

    def seed_motor_history(
        self,
        motor_id: str,
        records: Sequence[Mapping[str, Any]],
    ) -> None:
        """Restore bounded recent valid feature history for ``motor_id`` on startup."""
        cleaned: list[dict[str, Any]] = []
        for rec in records[-self._config.history_window :]:
            feats = rec.get("extracted_features") if "extracted_features" in rec else rec.get("features")
            ts = rec.get("timestamp")
            if isinstance(feats, Mapping) and all(k in feats for k in RF_FEATURE_NAMES):
                try:
                    cleaned.append(
                        {
                            "timestamp": str(ts or ""),
                            "features": {k: float(feats[k]) for k in RF_FEATURE_NAMES},
                        }
                    )
                except (TypeError, ValueError):
                    continue
        self._history_by_motor[motor_id] = cleaned[-self._config.history_window :]

    def evaluate(
        self,
        motor_id: str,
        raw_features: Mapping[str, Any],
        *,
        timestamp_iso: str | None,
        now_utc: datetime | None = None,
        is_historical_replay: bool = False,
        baseline_stats: Mapping[str, Any] | None = None,
        record_history: bool = True,
    ) -> SensorQualityReport:
        """Evaluate all data-quality dimensions on incoming features before ML interpretation."""
        now_dt = now_utc if now_utc is not None else datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)

        ts_resolved = timestamp_iso or now_dt.isoformat()
        parsed_ts = _parse_utc_iso(ts_resolved)

        detected_issues: list[str] = []
        issue_reasons: list[str] = []
        sensor_results: dict[str, dict[str, Any]] = {}
        critical_sensors = 0
        stuck_sensors = 0
        spike_sensors = 0
        rate_sensors = 0
        consistency_warnings = 0
        stale_flag = False
        clock_skew_flag = False
        duplicate_flag = False

        parsed_vals: dict[str, float] = {}

        # Accept either 'temp_C' or alias 'temp_c' seamlessly
        normalized_input = dict(raw_features)
        if "temp_C" not in normalized_input and "temp_c" in normalized_input:
            normalized_input["temp_C"] = normalized_input["temp_c"]

        # 1–3. Missing values, NaN/Inf, disconnect sentinel, physical out-of-range bounds
        for fname in RF_FEATURE_NAMES:
            if fname not in normalized_input:
                critical_sensors += 1
                if "MISSING_VALUE" not in detected_issues:
                    detected_issues.append("MISSING_VALUE")
                issue_reasons.append(f"{fname} is missing.")
                sensor_results[fname] = {
                    "value": None,
                    "status": QUALITY_STATUS_INVALID,
                    "issues": ["MISSING_VALUE"],
                    "message": "Missing required sensor feature",
                }
                continue

            ok, fval, err_code = _coerce_finite_float(normalized_input[fname])
            if not ok or fval is None:
                critical_sensors += 1
                code = err_code or "INVALID_VALUE"
                if code not in detected_issues:
                    detected_issues.append(code)
                issue_reasons.append(f"{fname} has {code.lower().replace('_', ' ')}.")
                sensor_results[fname] = {
                    "value": None,
                    "status": QUALITY_STATUS_INVALID,
                    "issues": [code],
                    "message": f"Invalid numeric scalar ({code})",
                }
                continue

            if fname == "temp_C" and fval == TEMP_DISCONNECT_SENTINEL_C:
                critical_sensors += 1
                if "DISCONNECT_SENTINEL" not in detected_issues:
                    detected_issues.append("DISCONNECT_SENTINEL")
                issue_reasons.append("temp_C equals -127.0 C disconnect sentinel.")
                sensor_results[fname] = {
                    "value": fval,
                    "status": QUALITY_STATUS_INVALID,
                    "issues": ["DISCONNECT_SENTINEL"],
                    "message": "Disconnect sentinel (-127 C) detected",
                }
                continue

            low, high = self._config.feature_bounds[fname]
            if fval < low or fval > high:
                critical_sensors += 1
                code = "SUB_FLOOR_VIBRATION" if fname == "vib_rms" and fval < low else "OUT_OF_RANGE"
                if code not in detected_issues:
                    detected_issues.append(code)
                issue_reasons.append(f"{fname}={fval:.3f} is outside valid bounds [{low}, {high}].")
                sensor_results[fname] = {
                    "value": fval,
                    "status": QUALITY_STATUS_INVALID,
                    "issues": [code],
                    "message": f"Out of configured range [{low}, {high}]",
                }
                continue

            parsed_vals[fname] = fval
            sensor_results[fname] = {
                "value": fval,
                "status": QUALITY_STATUS_VALID,
                "issues": [],
                "message": "Within configured physical range",
            }

        # Physical RMS consistency checks if structural parsing passed
        if "vib_rms" in parsed_vals and "vib_mean" in parsed_vals:
            if parsed_vals["vib_rms"] + 1e-4 < parsed_vals["vib_mean"]:
                consistency_warnings += 1
                if "PHYSICAL_INCONSISTENCY" not in detected_issues:
                    detected_issues.append("PHYSICAL_INCONSISTENCY")
                issue_reasons.append("vib_rms is lower than vib_mean (mathematically inconsistent).")
                sensor_results["vib_rms"]["status"] = QUALITY_STATUS_WARNING
                sensor_results["vib_rms"]["issues"].append("PHYSICAL_INCONSISTENCY")

        if "current_rms" in parsed_vals and "current_mean" in parsed_vals:
            if parsed_vals["current_rms"] + 1e-4 < parsed_vals["current_mean"]:
                consistency_warnings += 1
                if "PHYSICAL_INCONSISTENCY" not in detected_issues:
                    detected_issues.append("PHYSICAL_INCONSISTENCY")
                issue_reasons.append("current_rms is lower than current_mean.")
                sensor_results["current_rms"]["status"] = QUALITY_STATUS_WARNING
                sensor_results["current_rms"]["issues"].append("PHYSICAL_INCONSISTENCY")

        # 8. Stale & clock skew timestamp checks
        if parsed_ts is None:
            critical_sensors += 1
            if "INVALID_TIMESTAMP" not in detected_issues:
                detected_issues.append("INVALID_TIMESTAMP")
            issue_reasons.append(f"Timestamp {ts_resolved!r} is unparseable.")
        else:
            age_s = (now_dt - parsed_ts).total_seconds()
            if not is_historical_replay and age_s > self._config.stale_threshold_seconds:
                stale_flag = True
                detected_issues.append("STALE_TIMESTAMP")
                issue_reasons.append(
                    f"Reading age ({age_s:.0f}s) exceeds stale threshold ({self._config.stale_threshold_seconds:.0f}s)."
                )
            elif age_s < -self._config.future_skew_seconds:
                clock_skew_flag = True
                detected_issues.append("CLOCK_SKEW")
                issue_reasons.append(f"Reading timestamp is {abs(age_s):.0f}s in the future.")

        # Temporal checks (4. Spike, 5. Stuck, 6. Rate of change, 7. Duplicate)
        history = self._history_by_motor.get(motor_id, [])
        if critical_sensors == 0 and history:
            prev_entry = history[-1]
            prev_feats = prev_entry["features"]
            prev_dt = _parse_utc_iso(prev_entry.get("timestamp"))

            # 7. Duplicate detection (all 8 features essentially bit-identical to previous)
            if all(
                abs(parsed_vals[k] - float(prev_feats[k])) <= self._config.duplicate_tolerance
                for k in RF_FEATURE_NAMES
            ):
                duplicate_flag = True
                detected_issues.append("DUPLICATE_READING")
                issue_reasons.append("All 8 feature values exactly match the immediately preceding reading.")

            # Elapsed seconds for rate-of-change
            dt_s: float | None = None
            if parsed_ts is not None and prev_dt is not None:
                delta_sec = (parsed_ts - prev_dt).total_seconds()
                if delta_sec >= 0.5:
                    dt_s = delta_sec

            baseline_scales = (
                baseline_stats.get("scale", {})
                if isinstance(baseline_stats, Mapping)
                else {}
            )

            for fname in ("vib_rms", "vib_std", "current_rms", "rpm", "temp_C"):
                cur_v = parsed_vals[fname]
                prev_v = float(prev_feats[fname])
                abs_diff = abs(cur_v - prev_v)

                # 5. Stuck sensor check
                req_stuck = (
                    self._config.stuck_temp_min_consecutive
                    if fname == "temp_C"
                    else self._config.stuck_min_consecutive
                )
                is_zero_stationary_rpm = (fname == "rpm" and cur_v == 0.0 and prev_v == 0.0)
                if not is_zero_stationary_rpm and len(history) >= req_stuck - 1:
                    recent_vals = [float(h["features"][fname]) for h in history[-(req_stuck - 1) :]] + [cur_v]
                    if max(recent_vals) - min(recent_vals) <= self._config.duplicate_tolerance:
                        stuck_sensors += 1
                        if "STUCK_SENSOR" not in detected_issues:
                            detected_issues.append("STUCK_SENSOR")
                        sensor_results[fname]["status"] = QUALITY_STATUS_WARNING
                        sensor_results[fname]["issues"].append("STUCK_SENSOR")
                        sensor_results[fname]["message"] = f"Constant value across {req_stuck} readings"
                        issue_reasons.append(f"{fname} stuck at {cur_v:.4f} for {req_stuck} consecutive readings.")

                # 4. Sudden spike check (robust median + MAD over recent history)
                if len(history) >= 3:
                    hist_arr = np.array([float(h["features"][fname]) for h in history[-self._config.history_window :]], dtype=np.float64)
                    med = float(np.median(hist_arr))
                    mad = float(np.median(np.abs(hist_arr - med)))
                    floor = float(baseline_scales.get(fname, MIN_FEATURE_SCALE[fname]))
                    robust_scale = max(1.4826 * mad, floor, MIN_FEATURE_SCALE[fname])
                    z_jump = abs(cur_v - med) / robust_scale
                    min_jump = self._config.min_spike_delta[fname]
                    if z_jump >= self._config.spike_z_threshold and abs_diff >= min_jump:
                        spike_sensors += 1
                        if "SUDDEN_SPIKE" not in detected_issues:
                            detected_issues.append("SUDDEN_SPIKE")
                        sensor_results[fname]["status"] = QUALITY_STATUS_WARNING
                        sensor_results[fname]["issues"].append("SUDDEN_SPIKE")
                        sensor_results[fname]["message"] = f"Sudden jump ({abs_diff:.2f}, {z_jump:.1f}x scale)"
                        issue_reasons.append(f"{fname} jumped sharply to {cur_v:.3f} (delta {abs_diff:.3f}).")

                # 6. Abnormal rate-of-change check
                if dt_s is not None:
                    rate = abs_diff / dt_s
                    max_rate = self._config.max_rate_per_second[fname]
                    if rate > max_rate:
                        rate_sensors += 1
                        if "ABNORMAL_RATE_OF_CHANGE" not in detected_issues:
                            detected_issues.append("ABNORMAL_RATE_OF_CHANGE")
                        sensor_results[fname]["status"] = QUALITY_STATUS_WARNING
                        sensor_results[fname]["issues"].append("ABNORMAL_RATE_OF_CHANGE")
                        sensor_results[fname]["message"] = f"Rate {rate:.2f}/s > limit {max_rate:.1f}/s"
                        issue_reasons.append(f"{fname} rate of change {rate:.2f}/s exceeds {max_rate:.1f}/s.")

        # Compute deterministic Quality Score
        score = 100.0
        if critical_sensors > 0:
            score = max(0.0, min(25.0, 100.0 - 35.0 * critical_sensors))
        else:
            if stale_flag:
                score -= 35.0
            if clock_skew_flag:
                score -= 10.0
            score -= min(40.0, 20.0 * stuck_sensors)
            score -= min(30.0, 15.0 * spike_sensors)
            score -= min(30.0, 15.0 * rate_sensors)
            if duplicate_flag:
                score -= 15.0
            score -= min(20.0, 10.0 * consistency_warnings)
            score = max(0.0, min(100.0, float(score)))

        if critical_sensors > 0:
            overall_status = QUALITY_STATUS_INVALID
            suitable_for_inference = False
            baseline_eligible = False
        elif stale_flag:
            overall_status = QUALITY_STATUS_STALE
            suitable_for_inference = True  # Retrospective scoring allowed, never live baseline calibration
            baseline_eligible = False
        elif detected_issues:
            overall_status = QUALITY_STATUS_WARNING
            suitable_for_inference = True
            baseline_eligible = False
        else:
            overall_status = QUALITY_STATUS_VALID
            suitable_for_inference = True
            baseline_eligible = True

        if not issue_reasons:
            explanation = "All 8 sensor features and timestamps passed physical, temporal, and statistical quality checks."
        else:
            explanation = " ".join(issue_reasons) + " (Note: sensor data quality flags do not automatically indicate a motor fault.)"

        if record_history and critical_sensors == 0:
            buf = self._history_by_motor.setdefault(motor_id, [])
            buf.append({"timestamp": ts_resolved, "features": parsed_vals})
            if len(buf) > self._config.history_window:
                del buf[: len(buf) - self._config.history_window]

        return SensorQualityReport(
            motor_id=motor_id,
            timestamp=ts_resolved,
            overall_status=overall_status,
            quality_score=round(score, 2),
            suitable_for_inference=suitable_for_inference,
            baseline_eligible=baseline_eligible,
            detected_issues=detected_issues,
            sensor_results=sensor_results,
            explanation=explanation,
        )
