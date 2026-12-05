"""FastAPI dependency injection providers for PredictX AI backend."""

from __future__ import annotations

from fastapi import Request

from backend.services import PredictXBackendService


def get_backend_service(request: Request) -> PredictXBackendService:
    """Return the application-scoped PredictXBackendService instance."""
    service = getattr(request.app.state, "backend_service", None)
    if service is None:
        raise RuntimeError("PredictXBackendService is not initialized on app.state")
    return service
