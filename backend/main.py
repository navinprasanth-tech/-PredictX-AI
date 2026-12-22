"""FastAPI application factory, exception handlers, and HTTP routes for PredictX AI."""

from __future__ import annotations

from datetime import datetime
import json
import re
from typing import Any, Literal

import uvicorn
from fastapi import APIRouter, Depends, FastAPI, Query, Request, status
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from backend.config import Settings, get_settings
from backend.database import DatabaseOperationError
from backend.dependencies import get_backend_service
from backend.schemas import (
    AlertWorkflowResponse,
    AlertWorkflowUpdateRequest,
    BaselineResponse,
    BaselineStartRequest,
    BaselineVerifyRequest,
    FeatureReadingCreateRequest,
    FaultExplanationSchema,
    FleetOverviewResponse,
    HealthReadinessResponse,
    LatestMotorReadingResponse,
    MaintenanceEventListResponse,
    MotorCreateRequest,
    MotorHistoryResponse,
    MotorListResponse,
    MotorResponse,
    MotorUpdateRequest,
    ReadingAnalysisResponse,
    SensorQualityHistoryResponse,
    SensorQualityReportSchema,
    SensorReadingCreateRequest,
)
from backend.services import (
    BaselineOperationError,
    InactiveMotorError,
    InvalidSensorInputError,
    ModelNotReadyError,
    MotorAlreadyExistsError,
    PredictXBackendService,
    UnknownMotorError,
)


def _error_payload(code: str, detail: str) -> dict[str, str]:
    return {"error_code": code, "detail": detail}


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a PredictX AI FastAPI application instance."""
    cfg = settings if settings is not None else get_settings()
    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Local multi-motor predictive maintenance REST API integrating 8-feature Random Forest "
            "fault classification, per-motor robust baselines, shared Isolation Forest anomaly detection, "
            "firmware-ported health indexing, and rule-based operational risk scoring."
        ),
    )
    app.state.settings = cfg
    app.state.backend_service = PredictXBackendService(cfg)

    @app.exception_handler(UnknownMotorError)
    async def _unknown_motor_handler(_: Request, exc: UnknownMotorError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=_error_payload("UNKNOWN_MOTOR", str(exc)),
        )

    @app.exception_handler(MotorAlreadyExistsError)
    async def _duplicate_motor_handler(_: Request, exc: MotorAlreadyExistsError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=_error_payload("MOTOR_ALREADY_EXISTS", str(exc)),
        )

    @app.exception_handler(InactiveMotorError)
    async def _inactive_motor_handler(_: Request, exc: InactiveMotorError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=_error_payload("MOTOR_INACTIVE", str(exc)),
        )

    @app.exception_handler(ModelNotReadyError)
    async def _model_not_ready_handler(_: Request, exc: ModelNotReadyError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=_error_payload("MODEL_NOT_READY", str(exc)),
        )

    @app.exception_handler(InvalidSensorInputError)
    async def _invalid_sensor_handler(_: Request, exc: InvalidSensorInputError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_payload("INVALID_SENSOR_INPUT", str(exc)),
        )

    @app.exception_handler(BaselineOperationError)
    async def _baseline_error_handler(_: Request, exc: BaselineOperationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=_error_payload("BASELINE_ERROR", str(exc)),
        )

    @app.exception_handler(DatabaseOperationError)
    async def _database_error_handler(_: Request, exc: DatabaseOperationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_payload("DATABASE_ERROR", str(exc)),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_recorder(request: Request, exc: RequestValidationError) -> JSONResponse:
        """Record invalid reading payloads in sensor_quality_events before returning HTTP 422."""
        path = request.url.path
        match = re.search(r"/motors/([^/]+)/readings(?:/features)?$", path)
        if match:
            motor_id = match.group(1)
            raw_payload: Any = {}
            try:
                body_bytes = await request.body()
                if body_bytes:
                    raw_payload = json.loads(body_bytes.decode("utf-8", errors="ignore"))
            except Exception:
                raw_payload = {}
            detail_msg = "; ".join(str(err.get("msg", "validation error")) for err in exc.errors())
            try:
                app.state.backend_service.record_rejected_request_quality(motor_id, raw_payload, detail_msg)
            except Exception:
                pass
        return await request_validation_exception_handler(request, exc)

    router = APIRouter(prefix=cfg.api_prefix)

    @router.post("/motors", response_model=MotorResponse, status_code=status.HTTP_201_CREATED, tags=["Motors"])
    def register_motor(
        payload: MotorCreateRequest,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> MotorResponse:
        return service.register_motor(payload)

    @router.get("/motors", response_model=MotorListResponse, tags=["Motors"])
    def list_motors(
        active_only: bool | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> MotorListResponse:
        return service.list_motors(active_only=active_only, limit=limit, offset=offset)

    @router.get("/motors/{motor_id}", response_model=MotorResponse, tags=["Motors"])
    def get_motor(
        motor_id: str,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> MotorResponse:
        return service.get_motor(motor_id)

    @router.patch("/motors/{motor_id}", response_model=MotorResponse, tags=["Motors"])
    def update_motor(
        motor_id: str,
        payload: MotorUpdateRequest,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> MotorResponse:
        return service.update_motor(motor_id, payload)

    @router.post(
        "/motors/{motor_id}/readings",
        response_model=ReadingAnalysisResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Telemetry & Inference"],
    )
    def ingest_sensor_reading(
        motor_id: str,
        payload: SensorReadingCreateRequest,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> ReadingAnalysisResponse:
        return service.process_sensor_reading(motor_id, payload)

    @router.post(
        "/motors/{motor_id}/readings/features",
        response_model=ReadingAnalysisResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Telemetry & Inference"],
    )
    def ingest_feature_reading(
        motor_id: str,
        payload: FeatureReadingCreateRequest,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> ReadingAnalysisResponse:
        return service.process_feature_reading(motor_id, payload)

    @router.post(
        "/motors/{motor_id}/baseline/start",
        response_model=BaselineResponse,
        tags=["Baseline Calibration"],
    )
    def start_baseline_calibration(
        motor_id: str,
        payload: BaselineStartRequest,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> BaselineResponse:
        return service.start_or_update_baseline(motor_id, payload)

    @router.get(
        "/motors/{motor_id}/baseline",
        response_model=BaselineResponse,
        tags=["Baseline Calibration"],
    )
    def get_baseline_status(
        motor_id: str,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> BaselineResponse:
        return service.get_baseline(motor_id)

    @router.post(
        "/motors/{motor_id}/baseline/verify",
        response_model=BaselineResponse,
        tags=["Baseline Calibration"],
    )
    def verify_baseline_status(
        motor_id: str,
        payload: BaselineVerifyRequest,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> BaselineResponse:
        return service.verify_baseline(motor_id, payload)

    @router.patch(
        "/alerts/{reading_id}",
        response_model=AlertWorkflowResponse,
        tags=["Alerts & Maintenance"],
    )
    def update_alert_workflow(
        reading_id: str,
        payload: AlertWorkflowUpdateRequest,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> AlertWorkflowResponse:
        return service.update_alert_workflow(reading_id, payload)

    @router.get(
        "/motors/{motor_id}/maintenance-events",
        response_model=MaintenanceEventListResponse,
        tags=["Alerts & Maintenance"],
    )
    def list_maintenance_events(
        motor_id: str,
        limit: int = Query(default=50, ge=1, le=200),
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> MaintenanceEventListResponse:
        return service.list_maintenance_events(motor_id, limit=limit)

    @router.get(
        "/motors/{motor_id}/quality",
        response_model=SensorQualityHistoryResponse,
        tags=["Sensor Data Quality"],
    )
    def get_motor_quality_history(
        motor_id: str,
        limit: int = Query(default=50, ge=1, le=200),
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> SensorQualityHistoryResponse:
        return service.get_quality_history(motor_id, limit=limit)

    @router.post(
        "/motors/{motor_id}/quality/evaluate",
        response_model=SensorQualityReportSchema,
        tags=["Sensor Data Quality"],
    )
    async def evaluate_motor_quality(
        motor_id: str,
        request: Request,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> SensorQualityReportSchema:
        try:
            body_bytes = await request.body()
            raw_payload = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
        except Exception as exc:
            raise InvalidSensorInputError(f"Invalid JSON payload for quality evaluation: {exc}") from exc
        if not isinstance(raw_payload, dict):
            raise InvalidSensorInputError("Quality evaluation payload must be a JSON object")
        return service.evaluate_and_record_quality(motor_id, raw_payload)

    @router.get(
        "/motors/{motor_id}/explanation/latest",
        response_model=FaultExplanationSchema,
        tags=["AI Fault Explanation"],
    )
    def get_latest_fault_explanation(
        motor_id: str,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> FaultExplanationSchema:
        return service.get_latest_explanation(motor_id)

    @router.get(
        "/motors/{motor_id}/latest",
        response_model=LatestMotorReadingResponse,
        tags=["History & Overview"],
    )
    def get_latest_reading(
        motor_id: str,
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> LatestMotorReadingResponse:
        return service.get_latest_reading(motor_id)

    @router.get(
        "/motors/{motor_id}/history",
        response_model=MotorHistoryResponse,
        tags=["History & Overview"],
    )
    def get_motor_history(
        motor_id: str,
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        start_time: datetime | None = Query(default=None),
        end_time: datetime | None = Query(default=None),
        source: Literal["SIMULATED", "HARDWARE"] | None = Query(default=None),
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> MotorHistoryResponse:
        return service.get_motor_history(
            motor_id,
            limit=limit,
            offset=offset,
            start_time=start_time,
            end_time=end_time,
            source=source,
        )

    @router.get("/overview", response_model=FleetOverviewResponse, tags=["History & Overview"])
    def get_fleet_overview(
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> FleetOverviewResponse:
        return service.get_overview()

    @router.get(
        "/health",
        response_model=HealthReadinessResponse,
        responses={503: {"model": HealthReadinessResponse}},
        tags=["Health"],
    )
    def get_health_readiness(
        service: PredictXBackendService = Depends(get_backend_service),
    ) -> JSONResponse:
        report = service.get_health_readiness()
        http_status = (
            status.HTTP_200_OK
            if report.status == "READY"
            else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        return JSONResponse(status_code=http_status, content=report.model_dump())

    app.include_router(router)
    return app


app = create_app()


def main() -> None:
    """Run local uvicorn server bound to localhost (127.0.0.1) by default."""
    cfg = get_settings()
    uvicorn.run(app, host=cfg.host, port=cfg.port)


if __name__ == "__main__":
    main()
