"""Core PredictX AI backend orchestration integrating ML engines and SQLite persistence."""

from __future__ import annotations

import logging
import math
import threading
import uuid
from datetime import datetime
from typing import Any, Mapping, Sequence

import numpy as np

from backend.config import Settings
from backend.database import DatabaseManager, normalize_utc_timestamp, utc_now_iso
from backend.repositories import MotorRepository, ReadingPredictionRepository
from backend.schemas import (
    AlertWorkflowResponse,
    AlertWorkflowUpdateRequest,
    BaselineResponse,
    BaselineSampleInput,
    BaselineStartRequest,
    BaselineVerifyRequest,
    FeatureReadingCreateRequest,
    FleetOverviewResponse,
    HealthReadinessResponse,
    HistoricalRecordResponse,
    LatestMotorReadingResponse,
    MaintenanceEventListResponse,
    MaintenanceEventResponse,
    MotorConfigurationSchema,
    MotorCreateRequest,
    MotorHistoryResponse,
    MotorListResponse,
    MotorResponse,
    MotorUpdateRequest,
    OverviewMotorSummary,
    ReadingAnalysisResponse,
    SensorReadingCreateRequest,
)
from ml.anomaly_detection import SharedIsolationForestDetector
from ml.baseline import (
    BASELINE_STATUS_CALIBRATING,
    BASELINE_STATUS_READY,
    BaselineContaminationError,
    MotorBaselineManager,
)
from ml.feature_extraction.current import extract_current_diagnostic_features
from ml.feature_extraction.motor_features import RF_FEATURE_NAMES, extract_motor_features, validate_eight_features
from ml.feature_extraction.vibration import extract_vibration_diagnostic_features
from ml.health import MotorBaseline, RPM_MIN_VALID
from ml.inference import MotorFaultPredictor, SharedMotorInferenceEngine
from ml.model_loader import ModelLoadError, load_motor_fault_model
from ml.risk import RiskAssessmentEngine

logger = logging.getLogger(__name__)


class UnknownMotorError(KeyError):
    """Raised when a referenced motor_id is not registered."""


class MotorAlreadyExistsError(ValueError):
    """Raised when registering an already existing motor_id."""


class InactiveMotorError(RuntimeError):
    """Raised when reading/calibration is requested on an inactive motor."""


class ModelNotReadyError(RuntimeError):
    """Raised when the verified Random Forest artifact is unavailable or invalid."""


class InvalidSensorInputError(ValueError):
    """Raised when incoming sensor telemetry violates physical/window rules."""


class BaselineOperationError(ValueError):
    """Raised when baseline calibration confirmation or contamination rules fail."""


def _config_to_motor_baseline(cfg: MotorConfigurationSchema | Mapping[str, Any]) -> MotorBaseline:
    data = cfg.model_dump() if isinstance(cfg, MotorConfigurationSchema) else dict(cfg)
    return MotorBaseline(
        vib_std_threshold=float(data["vib_std_threshold"]),
        current_rms_threshold=float(data["current_rms_threshold"]),
        temperature_threshold_c=float(data["temperature_threshold_c"]),
        vib_baseline_mean=data.get("vib_baseline_mean"),
        vib_baseline_std=data.get("vib_baseline_std"),
        current_baseline_rms=data.get("current_baseline_rms"),
        rpm_nominal=data.get("rpm_nominal"),
        temp_baseline_c=data.get("temp_baseline_c"),
    )


def _baseline_stats_to_dict(
    *,
    min_samples: int,
    healthy_vectors: Sequence[Sequence[float]],
    stats: Any | None,
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    stats_payload: dict[str, Any] | None = None
    if stats is not None:
        stats_payload = {
            "median": {name: float(stats.median[i]) for i, name in enumerate(RF_FEATURE_NAMES)},
            "mad": {name: float(stats.mad[i]) for i, name in enumerate(RF_FEATURE_NAMES)},
            "scale": {name: float(stats.scale[i]) for i, name in enumerate(RF_FEATURE_NAMES)},
            "scale_sources": {
                name: str(stats.scale_sources[i]) for i, name in enumerate(RF_FEATURE_NAMES)
            },
            "feature_min": {
                name: float(stats.feature_min[i]) for i, name in enumerate(RF_FEATURE_NAMES)
            },
            "feature_max": {
                name: float(stats.feature_max[i]) for i, name in enumerate(RF_FEATURE_NAMES)
            },
            "sample_count": int(stats.sample_count),
        }
    out: dict[str, Any] = {
        "min_samples": int(min_samples),
        "healthy_samples": [[float(v) for v in row] for row in healthy_vectors],
        "stats": stats_payload,
    }
    if verification is not None:
        out["verification"] = dict(verification)
    return out


def _has_explicit_passport(configuration: Mapping[str, Any] | None) -> bool:
    """Return True only when explicit engineering passport metadata exists."""
    return (
        isinstance(configuration, Mapping)
        and isinstance(configuration.get("passport"), Mapping)
        and len(configuration.get("passport") or {}) > 0
    )


def _is_explicitly_verified_healthy(ver: Mapping[str, Any]) -> bool:
    """Return True only when an explicit healthy-condition verification decision approved the baseline."""
    if ver.get("status") != "VERIFIED_HEALTHY_BASELINE":
        return False
    verified_by = ver.get("verified_by")
    if not verified_by or verified_by == "onboarding_confirmation":
        return False
    if not ver.get("verified_at"):
        return False
    return bool(ver.get("healthy_condition_confirmed", ver.get("decision") == "APPROVE"))


def _post_calibration_verification_payload(
    *,
    configuration: Mapping[str, Any],
    existing_ver: Mapping[str, Any],
    sample_count: int,
    min_samples: int,
    calibration_status: str,
    require_inspection_approval_override: bool = False,
    inspection_notes: str = "",
) -> dict[str, Any]:
    """Compute post-calibration verification payload without ever auto-verifying healthy condition."""
    has_passport = _has_explicit_passport(configuration)
    passport = dict(configuration.get("passport") or {}) if isinstance(configuration, Mapping) else {}
    onboarding_mode = str(passport.get("onboarding_mode") or ("NEW_MOTOR" if has_passport else "LEGACY_UNSPECIFIED"))
    require_approval = bool(
        require_inspection_approval_override
        or existing_ver.get("require_inspection_approval", False)
        or not has_passport
        or onboarding_mode != "NEW_MOTOR"
        or not bool(passport.get("inspection_approved", False))
    )

    if sample_count <= 0:
        next_v_status = "NOT_CALIBRATED"
    elif sample_count < min_samples or calibration_status != BASELINE_STATUS_READY:
        next_v_status = "COLLECTING_SAMPLES"
    elif require_approval:
        next_v_status = "PENDING_HEALTH_VERIFICATION"
    else:
        next_v_status = "CALIBRATION_READY"

    return {
        "status": next_v_status,
        "require_inspection_approval": require_approval,
        "onboarding_mode": onboarding_mode,
        "inspection_notes": inspection_notes or str(existing_ver.get("inspection_notes", "")),
        "healthy_condition_confirmed": False,
        "decision": None,
        "verified_by": None,
        "verified_at": None,
    }


def _resolve_verification_status(
    *,
    raw_baseline: Mapping[str, Any],
    configuration: Mapping[str, Any],
    calibration_status: str,
    sample_count: int,
    min_samples: int,
) -> tuple[str, dict[str, Any]]:
    """Separate sample count, stats readiness, and explicit healthy-condition verification."""
    ver = dict(raw_baseline.get("verification") or {}) if isinstance(raw_baseline, Mapping) else {}
    has_passport = _has_explicit_passport(configuration)
    passport = dict(configuration.get("passport") or {}) if isinstance(configuration, Mapping) else {}
    onboarding_mode = str(passport.get("onboarding_mode") or ("NEW_MOTOR" if has_passport else "LEGACY_UNSPECIFIED"))
    require_approval = bool(
        ver.get("require_inspection_approval", False)
        or not has_passport
        or onboarding_mode != "NEW_MOTOR"
        or not bool(passport.get("inspection_approved", False))
    )
    ver["require_inspection_approval"] = require_approval
    ver.setdefault("onboarding_mode", onboarding_mode)

    explicit = ver.get("status")
    if explicit == "BASELINE_NEEDS_REVIEW":
        return "BASELINE_NEEDS_REVIEW", ver
    if sample_count <= 0:
        return "NOT_CALIBRATED", ver
    if sample_count < min_samples or calibration_status != BASELINE_STATUS_READY:
        return "COLLECTING_SAMPLES", ver
    if _is_explicitly_verified_healthy(ver):
        return "VERIFIED_HEALTHY_BASELINE", ver
    if explicit in ("PENDING_HEALTH_VERIFICATION", "PROVISIONAL_BASELINE") or require_approval or not has_passport:
        return "PENDING_HEALTH_VERIFICATION", ver
    return "CALIBRATION_READY", ver


def _public_baseline_view(raw_stats: Mapping[str, Any], status: str, sample_count: int, min_samples: int) -> dict[str, Any]:
    """Return user-facing baseline statistics JSON without exposing large sample arrays."""
    stats = raw_stats.get("stats") if isinstance(raw_stats, Mapping) else None
    return {
        "status": status,
        "collected_samples": int(sample_count),
        "required_samples": int(min_samples),
        "stats": stats,
    }


class PredictXBackendService:
    """Thread-safe coordinator binding SQLite repositories to Step 2/3 ML engines."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._db = DatabaseManager(settings.db_path)
        self._db.initialize_schema()
        self._motor_repo = MotorRepository(self._db)
        self._reading_repo = ReadingPredictionRepository(self._db)

        self._predictor: MotorFaultPredictor | None = None
        self._model_sha256: str | None = None
        self._model_error: str | None = None
        self._load_pretrained_model()

        self._engine = SharedMotorInferenceEngine(
            predictor=self._predictor,
            motor_ids=(),
        ) if self._predictor is not None else None
        # Even if RF predictor is unavailable, maintain MotorHealthMonitor and MotorBaselineManager
        # cleanly so CRUD, health, history, and explicit 503 readiness reporting remain functional.
        from ml.health import MotorHealthMonitor

        self._monitor = (
            self._engine.monitor
            if self._engine is not None
            else MotorHealthMonitor(motor_ids=())
        )
        self._baseline_manager = MotorBaselineManager(
            motor_ids=(),
            min_samples=settings.min_baseline_samples,
        )
        self._detector = SharedIsolationForestDetector(
            self._baseline_manager,
            random_state=42,
        )
        self._risk_engine = RiskAssessmentEngine()
        self._stored_healthy_vectors: dict[str, list[list[float]]] = {}
        self._restore_from_database()

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def db(self) -> DatabaseManager:
        return self._db

    @property
    def model_ready(self) -> bool:
        return self._predictor is not None

    @property
    def model_error(self) -> str | None:
        return self._model_error

    @property
    def model_sha256(self) -> str | None:
        return self._model_sha256

    @property
    def shared_predictor_id(self) -> int | None:
        return id(self._predictor) if self._predictor is not None else None

    def _load_pretrained_model(self) -> None:
        try:
            artifact = load_motor_fault_model(
                model_path=self._settings.model_path,
                manifest_path=self._settings.manifest_path,
            )
            self._predictor = MotorFaultPredictor(artifact=artifact)
            self._model_sha256 = artifact.sha256
            self._model_error = None
        except (ModelLoadError, OSError, ValueError, Exception) as exc:
            self._predictor = None
            self._model_sha256 = None
            self._model_error = f"{type(exc).__name__}: {exc}"
            logger.error("Failed to load pretrained Random Forest model: %s", self._model_error)

    def _restore_from_database(self) -> None:
        """Rebuild per-motor health history, RPM EMA, baselines, and shared Isolation Forest on startup."""
        with self._lock:
            records = self._motor_repo.list_all_motors_and_baselines()
            for item in records:
                motor_id = item["motor_id"]
                cfg = item["configuration"]
                baseline_cfg = _config_to_motor_baseline(cfg)
                min_samples = int(cfg.get("baseline_min_samples", self._settings.min_baseline_samples))

                if not self._monitor.has_motor(motor_id):
                    self._monitor.register_motor(motor_id, baseline=baseline_cfg)
                if not self._baseline_manager.has_motor(motor_id):
                    self._baseline_manager.register_motor(motor_id, min_samples=min_samples)

                raw_baseline = item.get("baseline_statistics") or {}
                healthy_samples = raw_baseline.get("healthy_samples") or []
                restored_vectors: list[list[float]] = []
                if isinstance(healthy_samples, list) and healthy_samples:
                    for vec in healthy_samples:
                        validated = validate_eight_features(vec)
                        restored_vectors.append([validated[name] for name in RF_FEATURE_NAMES])

                self._stored_healthy_vectors[motor_id] = restored_vectors
                if len(restored_vectors) >= min_samples and item["calibration_status"] == BASELINE_STATUS_READY:
                    self._baseline_manager.fit_healthy_baseline(motor_id, restored_vectors)
                else:
                    for vec in restored_vectors:
                        self._baseline_manager.add_healthy_sample(motor_id, vec)

                recent = self._reading_repo.get_recent_for_motor(motor_id, limit=25)
                if recent:
                    state = self._monitor.get_state(motor_id)
                    state.health_history = [float(r["health_index"]) for r in recent]
                    state.status_history = [str(r["final_status"]) for r in recent]
                    last = recent[-1]
                    if float(last["health_index"]) >= 0.0:
                        state.previous_health = float(last["health_index"])
                    last_rpm = last["extracted_features"].get("rpm")
                    if last_rpm is not None and math.isfinite(float(last_rpm)):
                        state.filtered_rpm = float(last_rpm)
                    state.abnormal_count = int(last["confirmation_count"])
                    if state.abnormal_count > 0 and last["predicted_class"] not in ("NORMAL", "STOPPED", "SENSOR_ERROR"):
                        state.candidate_fault = str(last["predicted_class"])
                    else:
                        state.candidate_fault = "NORMAL"

            self._refit_shared_isolation_forest()

    def _refit_shared_isolation_forest(self) -> None:
        """Fit ONE shared IsolationForest across all motors whose baseline is READY."""
        ready_samples: dict[str, list[dict[str, float]]] = {}
        for mid in self._baseline_manager.motor_ids:
            if not self._baseline_manager.is_ready(mid):
                continue
            stored = self._stored_healthy_vectors.get(mid, [])
            if not stored:
                continue
            entry_min = self._baseline_manager._get_entry(mid).min_samples
            # Prefer non-calibration healthy vectors when extra healthy samples exist;
            # otherwise use the motor's verified calibration set so anomaly detection is live immediately.
            training_slice = stored[entry_min:] if len(stored) >= entry_min + 5 else stored
            ready_samples[mid] = [dict(zip(RF_FEATURE_NAMES, vec)) for vec in training_slice]

        detector = SharedIsolationForestDetector(self._baseline_manager, random_state=42)
        if ready_samples:
            detector.fit_shared_model(ready_samples)
        self._detector = detector

    def _require_predictor(self) -> MotorFaultPredictor:
        if self._predictor is None:
            raise ModelNotReadyError(
                f"Pretrained Random Forest model is unavailable; predictions refused ({self._model_error or 'not loaded'})"
            )
        return self._predictor

    def _require_motor_row(self, motor_id: str) -> dict[str, Any]:
        row = self._motor_repo.get_motor(motor_id)
        if row is None:
            raise UnknownMotorError(f"Unknown motor_id {motor_id!r}")
        return row

    @staticmethod
    def _motor_row_to_response(row: dict[str, Any]) -> MotorResponse:
        cfg = row["configuration"]
        raw_b = row.get("baseline_statistics") or {}
        min_samples = int(cfg.get("baseline_min_samples", 20))
        v_status, _ = _resolve_verification_status(
            raw_baseline=raw_b,
            configuration=cfg,
            calibration_status=row["calibration_status"],
            sample_count=int(row["sample_count"]),
            min_samples=min_samples,
        )
        return MotorResponse(
            motor_id=row["motor_id"],
            name=row["name"],
            description=row["description"],
            created_at=row["created_at"],
            is_active=bool(row["is_active"]),
            configuration=MotorConfigurationSchema(**cfg),
            calibration_status=row["calibration_status"],
            verification_status=v_status,  # type: ignore[arg-type]
            sample_count=int(row["sample_count"]),
            baseline_updated_at=row.get("baseline_updated_at"),
        )

    @staticmethod
    def _record_to_history_response(rec: dict[str, Any]) -> HistoricalRecordResponse:
        return HistoricalRecordResponse(**rec)

    def register_motor(self, payload: MotorCreateRequest) -> MotorResponse:
        with self._lock:
            existing = self._motor_repo.get_motor(payload.motor_id)
            if existing is not None:
                raise MotorAlreadyExistsError(f"Motor {payload.motor_id!r} is already registered")

            cfg_dict = payload.configuration.model_dump()
            baseline_obj = _config_to_motor_baseline(cfg_dict)
            min_samples = int(cfg_dict["baseline_min_samples"])
            passport = cfg_dict.get("passport") or {}
            onboarding_mode = str(passport.get("onboarding_mode", "NEW_MOTOR"))
            require_approval = onboarding_mode != "NEW_MOTOR" and not bool(
                passport.get("inspection_approved", False)
            )
            now_iso = utc_now_iso()
            initial_baseline_json = _baseline_stats_to_dict(
                min_samples=min_samples,
                healthy_vectors=[],
                stats=None,
                verification={
                    "status": "NOT_CALIBRATED",
                    "require_inspection_approval": require_approval,
                    "onboarding_mode": onboarding_mode,
                    "inspection_notes": "",
                    "verified_by": None,
                    "verified_at": None,
                },
            )

            created = self._motor_repo.create_motor_with_baseline(
                motor_id=payload.motor_id,
                name=payload.name or payload.motor_id,
                description=payload.description,
                created_at=now_iso,
                is_active=payload.is_active,
                configuration=cfg_dict,
                baseline_statistics=initial_baseline_json,
                calibration_status=BASELINE_STATUS_CALIBRATING,
                sample_count=0,
            )
            self._monitor.register_motor(payload.motor_id, baseline=baseline_obj)
            self._baseline_manager.register_motor(payload.motor_id, min_samples=min_samples)
            self._stored_healthy_vectors[payload.motor_id] = []
            return self._motor_row_to_response(created)

    def list_motors(
        self,
        *,
        active_only: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> MotorListResponse:
        rows, total = self._motor_repo.list_motors(active_only=active_only, limit=limit, offset=offset)
        return MotorListResponse(
            total=total,
            limit=limit,
            offset=offset,
            motors=[self._motor_row_to_response(r) for r in rows],
        )

    def get_motor(self, motor_id: str) -> MotorResponse:
        return self._motor_row_to_response(self._require_motor_row(motor_id))

    def update_motor(self, motor_id: str, payload: MotorUpdateRequest) -> MotorResponse:
        with self._lock:
            self._require_motor_row(motor_id)
            cfg_dict = payload.configuration.model_dump() if payload.configuration is not None else None
            if cfg_dict is not None:
                new_baseline = _config_to_motor_baseline(cfg_dict)
                self._monitor.set_baseline(motor_id, new_baseline)
                new_min = int(cfg_dict["baseline_min_samples"])
                self._baseline_manager._get_entry(motor_id).min_samples = new_min

            updated = self._motor_repo.update_motor(
                motor_id,
                name=payload.name,
                description=payload.description,
                is_active=payload.is_active,
                configuration=cfg_dict,
            )
            if updated is None:  # pragma: no cover - guarded by _require_motor_row
                raise UnknownMotorError(f"Unknown motor_id {motor_id!r}")
            return self._motor_row_to_response(updated)

    def _validate_candidate_healthy_sample(
        self,
        motor_id: str,
        sample: BaselineSampleInput,
        predictor: MotorFaultPredictor,
        baseline_cfg: MotorBaseline,
    ) -> dict[str, float]:
        """Validate a calibration sample strictly without contaminating baseline or motor state."""
        if not sample.is_healthy or sample.detected_abnormal:
            raise BaselineOperationError(
                f"Rejected abnormal/unhealthy sample from healthy baseline calibration for {motor_id!r}"
            )
        if sample.scenario_label is not None and sample.scenario_label.strip().upper() != "NORMAL":
            raise BaselineOperationError(
                f"Rejected non-NORMAL scenario {sample.scenario_label!r} from healthy baseline for {motor_id!r}"
            )

        try:
            if sample.features is not None:
                ordered = validate_eight_features(sample.features)
            else:
                ordered = extract_motor_features(
                    vibration_samples=sample.vibration_samples,  # type: ignore[arg-type]
                    current_samples=sample.current_samples,  # type: ignore[arg-type]
                    rpm=float(sample.rpm),  # type: ignore[arg-type]
                    temp_c=float(sample.temp_c),  # type: ignore[arg-type]
                    previous_rpm=float(sample.rpm),  # type: ignore[arg-type]
                    apply_rpm_ema=False,
                )
        except ValueError as exc:
            raise InvalidSensorInputError(str(exc)) from exc

        if ordered["temp_C"] >= baseline_cfg.temperature_threshold_c:
            raise BaselineOperationError(
                f"Rejected baseline sample for {motor_id!r}: temp_C={ordered['temp_C']:.2f} C "
                f"exceeds healthy threshold {baseline_cfg.temperature_threshold_c:.2f} C"
            )
        if ordered["current_rms"] >= baseline_cfg.current_rms_threshold:
            raise BaselineOperationError(
                f"Rejected baseline sample for {motor_id!r}: current_rms={ordered['current_rms']:.4f} A "
                f"exceeds healthy threshold {baseline_cfg.current_rms_threshold:.4f} A"
            )
        if ordered["rpm"] < RPM_MIN_VALID:
            raise BaselineOperationError(
                f"Rejected baseline sample for {motor_id!r}: rpm={ordered['rpm']:.1f} is below operating floor ({RPM_MIN_VALID})"
            )

        inf = predictor.predict_from_features(ordered)
        if inf.predicted_class != "NORMAL":
            raise BaselineOperationError(
                f"Rejected baseline sample for {motor_id!r}: Random Forest classified sample as {inf.predicted_class} instead of NORMAL"
            )
        return ordered

    def start_or_update_baseline(
        self,
        motor_id: str,
        payload: BaselineStartRequest,
    ) -> BaselineResponse:
        with self._lock:
            row = self._require_motor_row(motor_id)
            if not row["is_active"]:
                raise InactiveMotorError(f"Motor {motor_id!r} is inactive; activate before calibrating baseline")
            if not payload.confirm_healthy:
                raise BaselineOperationError(
                    "Explicit healthy confirmation (confirm_healthy=true) is required before starting baseline calibration"
                )

            cfg = dict(row["configuration"])
            baseline_cfg = _config_to_motor_baseline(cfg)
            min_samples = (
                int(payload.min_samples)
                if payload.min_samples is not None
                else int(cfg.get("baseline_min_samples", self._settings.min_baseline_samples))
            )

            validated_samples: list[dict[str, float]] = []
            if payload.samples:
                predictor = self._require_predictor()
                for s in payload.samples:
                    validated_samples.append(
                        self._validate_candidate_healthy_sample(motor_id, s, predictor, baseline_cfg)
                    )

            # Mutate in-memory state + SQLite only after ALL candidate samples pass validation
            if payload.reset_existing:
                self._baseline_manager.start_recalibration(motor_id)
                self._stored_healthy_vectors[motor_id] = []
            self._baseline_manager._get_entry(motor_id).min_samples = min_samples

            if payload.min_samples is not None and payload.min_samples != cfg.get("baseline_min_samples"):
                cfg["baseline_min_samples"] = min_samples
                self._motor_repo.update_motor(motor_id, configuration=cfg)

            vectors = self._stored_healthy_vectors.setdefault(motor_id, [])
            for feat in validated_samples:
                self._baseline_manager.add_healthy_sample(
                    motor_id,
                    feat,
                    is_healthy=True,
                    detected_abnormal=False,
                    predicted_class="NORMAL",
                )
                vectors.append([float(feat[name]) for name in RF_FEATURE_NAMES])

            status = self._baseline_manager.get_status(motor_id)
            count = self._baseline_manager.sample_count(motor_id)
            stats = self._baseline_manager.get_stats(motor_id)
            now_iso = utc_now_iso()
            existing_raw = row.get("baseline_statistics") or {}
            existing_ver = dict(existing_raw.get("verification") or {})
            if (
                not payload.reset_existing
                and not validated_samples
                and _is_explicitly_verified_healthy(existing_ver)
                and count >= min_samples
                and status == BASELINE_STATUS_READY
            ):
                ver_payload = existing_ver
                if payload.inspection_notes:
                    ver_payload["inspection_notes"] = payload.inspection_notes
                next_v_status = "VERIFIED_HEALTHY_BASELINE"
            else:
                ver_payload = _post_calibration_verification_payload(
                    configuration=cfg,
                    existing_ver={} if payload.reset_existing else existing_ver,
                    sample_count=count,
                    min_samples=min_samples,
                    calibration_status=status,
                    require_inspection_approval_override=payload.require_inspection_approval,
                    inspection_notes=payload.inspection_notes,
                )
                next_v_status = str(ver_payload["status"])
            baseline_json = _baseline_stats_to_dict(
                min_samples=min_samples,
                healthy_vectors=vectors,
                stats=stats,
                verification=ver_payload,
            )
            self._motor_repo.upsert_baseline(
                motor_id=motor_id,
                baseline_statistics=baseline_json,
                calibration_status=status,
                sample_count=count,
                updated_at=now_iso,
            )
            self._reading_repo.append_maintenance_event(
                event_id=f"evt_{uuid.uuid4().hex}",
                motor_id=motor_id,
                reading_id=None,
                event_type="BASELINE_CALIBRATION",
                status=next_v_status,
                engineer="system",
                notes=f"Collected {count}/{min_samples} confirmed healthy samples ({status}).",
                created_at=now_iso,
            )
            self._refit_shared_isolation_forest()

            return BaselineResponse(
                motor_id=motor_id,
                calibration_status=status,  # type: ignore[arg-type]
                verification_status=next_v_status,  # type: ignore[arg-type]
                sample_count=count,
                min_samples=min_samples,
                updated_at=now_iso,
                verification_details=ver_payload,
                baseline_statistics=_public_baseline_view(baseline_json, status, count, min_samples),
            )

    def verify_baseline(
        self,
        motor_id: str,
        payload: BaselineVerifyRequest,
    ) -> BaselineResponse:
        """Explicit engineer inspection approval/rejection step for a motor's baseline."""
        with self._lock:
            row = self._require_motor_row(motor_id)
            min_samples = int(
                row["configuration"].get("baseline_min_samples", self._settings.min_baseline_samples)
            )
            raw_stats = dict(row.get("baseline_statistics") or {})
            cal_status = str(row["calibration_status"])
            count = int(row["sample_count"])
            stats_obj = raw_stats.get("stats")

            if payload.decision == "APPROVE":
                if cal_status != BASELINE_STATUS_READY or count < min_samples or stats_obj is None:
                    raise BaselineOperationError(
                        f"Cannot approve baseline for {motor_id!r}: {count}/{min_samples} samples collected (stats not ready)"
                    )
                if not payload.healthy_condition_confirmed:
                    raise BaselineOperationError(
                        "healthy_condition_confirmed=true is required before approving a verified healthy baseline"
                    )
                next_v_status = "VERIFIED_HEALTHY_BASELINE"
            else:
                next_v_status = "BASELINE_NEEDS_REVIEW"

            now_iso = utc_now_iso()
            existing_ver = dict(raw_stats.get("verification") or {})
            passport = row["configuration"].get("passport") or {}
            onboarding_mode = str(
                passport.get("onboarding_mode")
                or existing_ver.get("onboarding_mode")
                or ("LEGACY_UNSPECIFIED" if not _has_explicit_passport(row["configuration"]) else "NEW_MOTOR")
            )
            ver_payload = {
                "status": next_v_status,
                "require_inspection_approval": existing_ver.get("require_inspection_approval", False),
                "onboarding_mode": onboarding_mode,
                "inspection_notes": payload.inspection_notes,
                "healthy_condition_confirmed": payload.decision == "APPROVE" and bool(payload.healthy_condition_confirmed),
                "decision": payload.decision,
                "verified_by": payload.reviewer,
                "verified_at": now_iso,
            }
            raw_stats["verification"] = ver_payload
            self._motor_repo.upsert_baseline(
                motor_id=motor_id,
                baseline_statistics=raw_stats,
                calibration_status=cal_status,
                sample_count=count,
                updated_at=now_iso,
            )
            self._reading_repo.append_maintenance_event(
                event_id=f"evt_{uuid.uuid4().hex}",
                motor_id=motor_id,
                reading_id=None,
                event_type="BASELINE_VERIFICATION",
                status=next_v_status,
                engineer=payload.reviewer,
                notes=payload.inspection_notes or f"Decision: {payload.decision}",
                created_at=now_iso,
            )

            return BaselineResponse(
                motor_id=motor_id,
                calibration_status=cal_status,  # type: ignore[arg-type]
                verification_status=next_v_status,  # type: ignore[arg-type]
                sample_count=count,
                min_samples=min_samples,
                updated_at=now_iso,
                verification_details=ver_payload,
                baseline_statistics=_public_baseline_view(raw_stats, cal_status, count, min_samples),
            )

    def get_baseline(self, motor_id: str) -> BaselineResponse:
        with self._lock:
            row = self._require_motor_row(motor_id)
            cfg = row["configuration"]
            min_samples = int(cfg.get("baseline_min_samples", self._settings.min_baseline_samples))
            raw_stats = row.get("baseline_statistics") or {}
            status = row["calibration_status"]
            count = int(row["sample_count"])
            v_status, ver_payload = _resolve_verification_status(
                raw_baseline=raw_stats,
                configuration=cfg,
                calibration_status=status,
                sample_count=count,
                min_samples=min_samples,
            )
            return BaselineResponse(
                motor_id=motor_id,
                calibration_status=status,  # type: ignore[arg-type]
                verification_status=v_status,  # type: ignore[arg-type]
                sample_count=count,
                min_samples=min_samples,
                updated_at=row.get("baseline_updated_at"),
                verification_details=ver_payload,
                baseline_statistics=_public_baseline_view(raw_stats, status, count, min_samples),
            )

    def process_sensor_reading(
        self,
        motor_id: str,
        payload: SensorReadingCreateRequest,
    ) -> ReadingAnalysisResponse:
        with self._lock:
            predictor = self._require_predictor()
            row = self._require_motor_row(motor_id)
            if not row["is_active"]:
                raise InactiveMotorError(
                    f"Motor {motor_id!r} is inactive; readings are rejected while motor is deactivated"
                )

            try:
                ts_iso = normalize_utc_timestamp(payload.timestamp)
            except ValueError as exc:
                raise InvalidSensorInputError(f"Invalid timestamp: {exc}") from exc

            state = self._monitor.get_state(motor_id)
            vib_arr = np.asarray(payload.vibration_samples, dtype=np.float64)
            curr_arr = np.asarray(payload.current_samples, dtype=np.float64)

            try:
                extracted = extract_motor_features(
                    vibration_samples=vib_arr,
                    current_samples=curr_arr,
                    rpm=float(payload.rpm),
                    temp_c=float(payload.temp_c),
                    previous_rpm=state.filtered_rpm,
                    apply_rpm_ema=payload.apply_rpm_ema,
                )
                vib_diag = extract_vibration_diagnostic_features(vib_arr)
                curr_diag = extract_current_diagnostic_features(curr_arr)
            except ValueError as exc:
                raise InvalidSensorInputError(f"Invalid sensor reading: {exc}") from exc

            # Strip simulation metadata BEFORE ML inference/anomaly scoring
            sim_meta = dict(payload.simulation_metadata) if payload.simulation_metadata else None
            diag_payload: dict[str, Any] = {
                "vibration": vib_diag,
                "current": curr_diag,
            }
            if sim_meta is not None:
                diag_payload["simulation_metadata"] = sim_meta

            # Execute Step 2/3 AI pipeline using ONE shared predictor and isolated per-motor state
            return self._evaluate_and_persist_features(
                motor_id=motor_id,
                predictor=predictor,
                extracted=extracted,
                diag_payload=diag_payload,
                ts_iso=ts_iso,
                source=payload.source,
                sensor_reliability={
                    "sensor_valid": True,
                    "vib_samples": int(vib_arr.shape[0]),
                    "current_samples": int(curr_arr.shape[0]),
                    "baseline_status": self._baseline_manager.get_status(motor_id),
                },
                confirm_healthy_baseline=payload.confirm_healthy_baseline,
                sim_meta=sim_meta,
            )

    def process_feature_reading(
        self,
        motor_id: str,
        payload: FeatureReadingCreateRequest,
    ) -> ReadingAnalysisResponse:
        """Validate pre-extracted 8-feature telemetry and run the shared backend AI pipeline."""
        with self._lock:
            predictor = self._require_predictor()
            row = self._require_motor_row(motor_id)
            if not row["is_active"]:
                raise InactiveMotorError(
                    f"Motor {motor_id!r} is inactive; readings are rejected while motor is deactivated"
                )

            try:
                ts_iso = normalize_utc_timestamp(payload.timestamp)
            except ValueError as exc:
                raise InvalidSensorInputError(f"Invalid timestamp: {exc}") from exc

            try:
                extracted = validate_eight_features(
                    {
                        "vib_rms": payload.vib_rms,
                        "vib_mean": payload.vib_mean,
                        "vib_std": payload.vib_std,
                        "current_rms": payload.current_rms,
                        "current_mean": payload.current_mean,
                        "current_std": payload.current_std,
                        "rpm": payload.rpm,
                        "temp_C": payload.temp_c,
                    }
                )
            except ValueError as exc:
                raise InvalidSensorInputError(f"Invalid feature reading: {exc}") from exc

            sim_meta = dict(payload.simulation_metadata) if payload.simulation_metadata else None
            diag_payload: dict[str, Any] = {"input_mode": "DIRECT_FEATURES"}
            if sim_meta is not None:
                diag_payload["simulation_metadata"] = sim_meta

            return self._evaluate_and_persist_features(
                motor_id=motor_id,
                predictor=predictor,
                extracted=extracted,
                diag_payload=diag_payload,
                ts_iso=ts_iso,
                source=payload.source,
                sensor_reliability={
                    "sensor_valid": True,
                    "input_mode": "DIRECT_FEATURES",
                    "baseline_status": self._baseline_manager.get_status(motor_id),
                },
                confirm_healthy_baseline=False,
                sim_meta=sim_meta,
            )

    def _evaluate_and_persist_features(
        self,
        *,
        motor_id: str,
        predictor: MotorFaultPredictor,
        extracted: dict[str, float],
        diag_payload: dict[str, Any],
        ts_iso: str,
        source: str,
        sensor_reliability: dict[str, Any],
        confirm_healthy_baseline: bool,
        sim_meta: dict[str, Any] | None,
    ) -> ReadingAnalysisResponse:
        """Shared AI inference, health, anomaly, risk, and SQLite persistence helper."""
        state = self._monitor.get_state(motor_id)
        baseline_update: dict[str, Any] | None = None
        if confirm_healthy_baseline:
            if self._baseline_manager.is_ready(motor_id):
                raise BaselineOperationError(
                    f"Motor {motor_id!r} baseline is already READY; use POST /baseline/start to recalibrate"
                )
            if sim_meta and str(sim_meta.get("scenario_label", "NORMAL")).upper() != "NORMAL":
                raise BaselineOperationError(
                    "Cannot confirm abnormal simulation scenario into healthy baseline"
                )

        inference = predictor.predict_from_features(extracted)
        state.filtered_rpm = extracted["rpm"]
        health = self._monitor.evaluate(
            motor_id=motor_id,
            predicted_class=inference.predicted_class,
            vib_std=extracted["vib_std"],
            current_rms=extracted["current_rms"],
            rpm=extracted["rpm"],
            temperature=extracted["temp_C"],
            sensor_valid=True,
        )

        if confirm_healthy_baseline:
            if (
                inference.predicted_class != "NORMAL"
                or health.safety_override_triggered
                or health.final_status != "NORMAL"
            ):
                raise BaselineOperationError(
                    f"Rejected sample from baseline calibration: predicted={inference.predicted_class}, "
                    f"status={health.final_status}"
                )
            try:
                self._baseline_manager.add_healthy_sample(
                    motor_id,
                    extracted,
                    is_healthy=True,
                    detected_abnormal=False,
                    predicted_class=inference.predicted_class,
                )
            except BaselineContaminationError as exc:
                raise BaselineOperationError(str(exc)) from exc

            vectors = self._stored_healthy_vectors.setdefault(motor_id, [])
            vectors.append([float(extracted[name]) for name in RF_FEATURE_NAMES])
            b_status = self._baseline_manager.get_status(motor_id)
            b_count = self._baseline_manager.sample_count(motor_id)
            b_stats = self._baseline_manager.get_stats(motor_id)
            entry_min = self._baseline_manager._get_entry(motor_id).min_samples
            existing_raw = self._motor_repo.get_baseline(motor_id) or {}
            existing_b_stats = existing_raw.get("baseline_statistics") or {}
            existing_ver = dict(existing_b_stats.get("verification") or {})
            motor_row_cfg = self._require_motor_row(motor_id)["configuration"]
            existing_ver = _post_calibration_verification_payload(
                configuration=motor_row_cfg,
                existing_ver=existing_ver,
                sample_count=b_count,
                min_samples=entry_min,
                calibration_status=b_status,
            )
            baseline_update = {
                "motor_id": motor_id,
                "baseline_statistics": _baseline_stats_to_dict(
                    min_samples=entry_min,
                    healthy_vectors=vectors,
                    stats=b_stats,
                    verification=existing_ver,
                ),
                "calibration_status": b_status,
                "sample_count": b_count,
                "updated_at": ts_iso,
            }
            if b_status == BASELINE_STATUS_READY:
                self._refit_shared_isolation_forest()

        anomaly = self._detector.score(motor_id, extracted, sensor_valid=True)
        risk = self._risk_engine.assess(
            motor_id,
            health=health,
            inference=inference,
            anomaly=anomaly,
            sensor_valid=True,
        )

        reading_id = f"rdg_{uuid.uuid4().hex}"
        prediction_id = f"prd_{uuid.uuid4().hex}"
        current_baseline_status = self._baseline_manager.get_status(motor_id)
        reliability = dict(sensor_reliability)
        reliability["baseline_status"] = current_baseline_status

        reading_row = {
            "reading_id": reading_id,
            "motor_id": motor_id,
            "timestamp": ts_iso,
            "source": source,
            "extracted_features": extracted,
            "diagnostic_features": diag_payload,
            "sensor_reliability": reliability,
        }
        prediction_row = {
            "prediction_id": prediction_id,
            "predicted_class": inference.predicted_class,
            "confidence": inference.confidence,
            "class_probabilities": inference.probabilities,
            "anomaly_status": anomaly.anomaly_status,
            "anomaly_score": anomaly.anomaly_score,
            "health_index": health.health_index,
            "maintenance_score": health.maintenance_score,
            "risk_score": risk.risk_score,
            "risk_category": risk.risk_level,
            "maintenance_recommendation": risk.recommended_action,
            "final_status": health.final_status,
            "safety_override_triggered": health.safety_override_triggered,
            "confirmation_count": health.confirmation_count,
            "contributing_reasons": risk.contributing_reasons,
            "calibration_pending": risk.calibration_pending,
        }

        self._reading_repo.save_reading_and_prediction(
            reading=reading_row,
            prediction=prediction_row,
            baseline_update=baseline_update,
        )

        return ReadingAnalysisResponse(
            motor_id=motor_id,
            reading_id=reading_id,
            prediction_id=prediction_id,
            timestamp=ts_iso,
            source=source,  # type: ignore[arg-type]
            extracted_features=extracted,
            diagnostic_features=diag_payload,
            predicted_fault=inference.predicted_class,
            final_status=health.final_status,
            model_confidence=inference.confidence,
            class_probabilities=inference.probabilities,
            anomaly_status=anomaly.anomaly_status,
            anomaly_score=anomaly.anomaly_score,
            baseline_status=current_baseline_status,  # type: ignore[arg-type]
            health_index=health.health_index,
            maintenance_score=health.maintenance_score,
            maintenance_advice=health.maintenance_advice,
            risk_score=risk.risk_score,
            risk_category=risk.risk_level,  # type: ignore[arg-type]
            recommended_action=risk.recommended_action,
            contributing_reasons=risk.contributing_reasons,
            calibration_pending=risk.calibration_pending,
            safety_override_triggered=health.safety_override_triggered,
            confirmation_count=health.confirmation_count,
        )

    def get_latest_reading(self, motor_id: str) -> LatestMotorReadingResponse:
        self._require_motor_row(motor_id)
        latest = self._reading_repo.get_latest_for_motor(motor_id)
        return LatestMotorReadingResponse(
            motor_id=motor_id,
            has_readings=latest is not None,
            latest=self._record_to_history_response(latest) if latest is not None else None,
        )

    def get_motor_history(
        self,
        motor_id: str,
        *,
        limit: int = 50,
        offset: int = 0,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        source: str | None = None,
    ) -> MotorHistoryResponse:
        self._require_motor_row(motor_id)
        start_iso = normalize_utc_timestamp(start_time) if start_time is not None else None
        end_iso = normalize_utc_timestamp(end_time) if end_time is not None else None
        rows, total = self._reading_repo.get_history_for_motor(
            motor_id,
            limit=limit,
            offset=offset,
            start_time=start_iso,
            end_time=end_iso,
            source=source,
        )
        return MotorHistoryResponse(
            motor_id=motor_id,
            total=total,
            limit=limit,
            offset=offset,
            items=[self._record_to_history_response(r) for r in rows],
        )

    def get_overview(self) -> FleetOverviewResponse:
        motor_rows, total_readings = self._reading_repo.get_fleet_overview_rows()
        summaries: list[OverviewMotorSummary] = []
        for row in motor_rows:
            cfg = row.pop("configuration", {})
            raw_b = row.pop("baseline_statistics", {})
            min_samples = int(cfg.get("baseline_min_samples", self._settings.min_baseline_samples))
            v_status, _ = _resolve_verification_status(
                raw_baseline=raw_b,
                configuration=cfg,
                calibration_status=row["calibration_status"],
                sample_count=int(row["sample_count"]),
                min_samples=min_samples,
            )
            row["verification_status"] = v_status
            summaries.append(OverviewMotorSummary(**row))
        active_count = sum(1 for m in summaries if m.is_active)
        inactive_count = len(summaries) - active_count
        high_risk = sum(1 for m in summaries if m.latest_risk_category == "HIGH")
        med_risk = sum(1 for m in summaries if m.latest_risk_category == "MEDIUM")
        low_risk = sum(1 for m in summaries if m.latest_risk_category == "LOW")
        healthy_count = sum(
            1
            for m in summaries
            if m.latest_final_status == "NORMAL"
            and m.latest_risk_category == "LOW"
            and m.latest_anomaly_status != "ANOMALY"
        )
        ready_count = sum(1 for m in summaries if m.calibration_status == BASELINE_STATUS_READY)
        cal_count = len(summaries) - ready_count
        verified_baseline_count = sum(
            1 for m in summaries if m.verification_status == "VERIFIED_HEALTHY_BASELINE"
        )
        pending_verification_count = sum(
            1
            for m in summaries
            if m.verification_status
            in ("CALIBRATION_READY", "PENDING_HEALTH_VERIFICATION", "PROVISIONAL_BASELINE")
        )
        needs_review_count = sum(
            1 for m in summaries if m.verification_status == "BASELINE_NEEDS_REVIEW"
        )

        return FleetOverviewResponse(
            total_registered_motors=len(summaries),
            active_motors=active_count,
            inactive_motors=inactive_count,
            high_risk_motor_count=high_risk,
            medium_risk_motor_count=med_risk,
            low_risk_motor_count=low_risk,
            healthy_motor_count=healthy_count,
            calibrating_motor_count=cal_count,
            ready_motor_count=ready_count,
            verified_baseline_motor_count=verified_baseline_count,
            pending_verification_motor_count=pending_verification_count,
            needs_review_baseline_motor_count=needs_review_count,
            total_readings=total_readings,
            model_ready=self.model_ready,
            motors=summaries,
        )

    def update_alert_workflow(
        self,
        reading_id: str,
        payload: AlertWorkflowUpdateRequest,
    ) -> AlertWorkflowResponse:
        with self._lock:
            motor_id = self._reading_repo.get_reading_motor_id(reading_id)
            if motor_id is None:
                raise UnknownMotorError(f"Unknown reading_id {reading_id!r}")
            updated = self._reading_repo.update_alert_workflow(
                event_id=f"evt_{uuid.uuid4().hex}",
                reading_id=reading_id,
                motor_id=motor_id,
                workflow_status=payload.workflow_status,
                assigned_engineer=payload.assigned_engineer.strip(),
                action_notes=payload.action_notes.strip(),
                updated_at=utc_now_iso(),
            )
            return AlertWorkflowResponse(**updated)

    def list_maintenance_events(self, motor_id: str, *, limit: int = 50) -> MaintenanceEventListResponse:
        self._require_motor_row(motor_id)
        events = self._reading_repo.list_maintenance_events(motor_id, limit=limit)
        return MaintenanceEventListResponse(
            motor_id=motor_id,
            total=len(events),
            events=[MaintenanceEventResponse(**e) for e in events],
        )

    def get_health_readiness(self) -> HealthReadinessResponse:
        db_ok = self._db.ping()
        model_ok = self.model_ready
        ready_baselines = sum(
            1 for mid in self._baseline_manager.motor_ids if self._baseline_manager.is_ready(mid)
        )
        overall_ready = db_ok and model_ok
        return HealthReadinessResponse(
            status="READY" if overall_ready else "NOT_READY",
            api_ready=True,
            database_ready=db_ok,
            model_ready=model_ok,
            model_status="READY" if model_ok else "UNAVAILABLE",
            model_sha256=self._model_sha256,
            model_error=self._model_error,
            isolation_forest_fitted=self._detector.is_fitted,
            ready_baseline_motors=ready_baselines,
            total_registered_motors=len(self._baseline_manager.motor_ids),
            timestamp=utc_now_iso(),
        )
