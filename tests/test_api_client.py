"""Unit tests for PredictXAPIClient (timeouts, offline handling, HTTP errors, pagination)."""

from __future__ import annotations

import json

import httpx
import pytest

from dashboard.api_client import (
    APIClientError,
    BackendConnectionError,
    BackendHTTPError,
    PredictXAPIClient,
)


def test_api_client_url_and_timeout_validation() -> None:
    with pytest.raises(ValueError, match="http://"):
        PredictXAPIClient("ftp://127.0.0.1:8000")
    with pytest.raises(ValueError, match="timeout_seconds"):
        PredictXAPIClient("http://127.0.0.1:8000", timeout_seconds=0.0)


def test_api_client_connection_and_timeout_errors_never_fabricate_data() -> None:
    def _connect_err(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    def _timeout_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    offline_client = PredictXAPIClient(
        "http://127.0.0.1:9999",
        timeout_seconds=2.0,
        transport=httpx.MockTransport(_connect_err),
    )
    health = offline_client.check_health()
    assert health.reachable is False
    assert health.payload is None
    assert "offline" in (health.error or "").lower()

    with pytest.raises(BackendConnectionError, match="unavailable"):
        offline_client.get_overview()

    timeout_client = PredictXAPIClient(
        "http://127.0.0.1:9999",
        timeout_seconds=1.5,
        transport=httpx.MockTransport(_timeout_err),
    )
    t_health = timeout_client.check_health()
    assert t_health.reachable is False
    assert "timed out" in (t_health.error or "").lower()

    with pytest.raises(BackendConnectionError, match="timed out"):
        timeout_client.list_motors()


def test_api_client_http_error_and_503_health_handling() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/health":
            return httpx.Response(
                503,
                json={"status": "NOT_READY", "model_ready": False, "model_error": "Model missing"},
            )
        if request.url.path == "/api/v1/motors/missing":
            return httpx.Response(
                404,
                json={"error_code": "UNKNOWN_MOTOR", "detail": "Unknown motor_id 'missing'"},
            )
        if request.url.path == "/api/v1/badjson":
            return httpx.Response(200, text="not-json")
        return httpx.Response(200, json={"ok": True})

    client = PredictXAPIClient(transport=httpx.MockTransport(_handler))

    h = client.check_health()
    assert h.reachable is True
    assert h.http_status == 503
    assert h.payload is not None and h.payload["model_ready"] is False
    assert h.error == "Model missing"

    with pytest.raises(BackendHTTPError) as exc_info:
        client.get_motor("missing")
    assert exc_info.value.status_code == 404
    assert exc_info.value.error_code == "UNKNOWN_MOTOR"

    with pytest.raises(APIClientError, match="invalid JSON"):
        client._request("GET", "/badjson")


def test_api_client_paginated_history_collection() -> None:
    all_records = [
        {"reading_id": f"rdg_{i}", "timestamp": f"2026-01-01T00:00:{i:02d}+00:00"}
        for i in range(5)
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        limit = int(request.url.params["limit"])
        offset = int(request.url.params["offset"])
        assert request.url.params.get("source") == "SIMULATED"
        return httpx.Response(
            200,
            content=json.dumps(
                {
                    "motor_id": "m1",
                    "total": len(all_records),
                    "limit": limit,
                    "offset": offset,
                    "items": all_records[offset : offset + limit],
                }
            ),
            headers={"content-type": "application/json"},
        )

    client = PredictXAPIClient(transport=httpx.MockTransport(_handler))
    items, total = client.fetch_history_records("m1", page_size=2, max_records=4, source="SIMULATED")
    assert total == 5
    assert [it["reading_id"] for it in items] == ["rdg_0", "rdg_1", "rdg_2", "rdg_3"]
