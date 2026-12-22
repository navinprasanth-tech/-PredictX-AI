"""Reusable HTTP client for Streamlit -> FastAPI communication (never accesses SQLite directly)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from dashboard.config import DEFAULT_API_PREFIX, DEFAULT_BACKEND_URL, DEFAULT_TIMEOUT_SECONDS


class APIClientError(RuntimeError):
    """Base error raised by PredictXAPIClient when backend requests fail."""


class BackendConnectionError(APIClientError):
    """Raised when the FastAPI backend is unreachable, offline, or timed out."""


class BackendHTTPError(APIClientError):
    """Raised when the FastAPI backend responds with a 4xx or 5xx error status."""

    def __init__(self, status_code: int, error_code: str, detail: str) -> None:
        self.status_code = int(status_code)
        self.error_code = str(error_code)
        self.detail = str(detail)
        super().__init__(f"HTTP {self.status_code} ({self.error_code}): {self.detail}")


@dataclass(frozen=True)
class HealthCheckResult:
    """Explicit backend reachability and ML readiness summary (never fabricated)."""

    reachable: bool
    http_status: int | None
    payload: dict[str, Any] | None
    error: str | None


class PredictXAPIClient:
    """HTTP-only API client wrapping the PredictX AI FastAPI endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_BACKEND_URL,
        *,
        api_prefix: str = DEFAULT_API_PREFIX,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned_url = str(base_url).strip().rstrip("/")
        if not cleaned_url or not cleaned_url.startswith(("http://", "https://")):
            raise ValueError(f"base_url must start with http:// or https://, got {base_url!r}")
        if float(timeout_seconds) <= 0.0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds}")

        self._base_url = cleaned_url
        self._api_prefix = "/" + str(api_prefix).strip("/")
        self._timeout = float(timeout_seconds)
        self._transport = transport

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def timeout_seconds(self) -> float:
        return self._timeout

    def _endpoint(self, path: str) -> str:
        clean_path = "/" + path.lstrip("/")
        return f"{self._api_prefix}{clean_path}"

    def _client_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "base_url": self._base_url,
            "timeout": self._timeout,
        }
        if self._transport is not None:
            kwargs["transport"] = self._transport
        return kwargs

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = self._endpoint(path)
        try:
            with httpx.Client(**self._client_kwargs()) as client:
                response = client.request(method, url, params=params, json=json_body)
        except httpx.TimeoutException as exc:
            raise BackendConnectionError(
                f"Backend request timed out after {self._timeout:.1f}s ({self._base_url}{url})"
            ) from exc
        except httpx.RequestError as exc:
            raise BackendConnectionError(
                f"Backend service unavailable at {self._base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            error_code = f"HTTP_{response.status_code}"
            detail = response.text or response.reason_phrase or "Request failed"
            try:
                err_json = response.json()
                if isinstance(err_json, dict):
                    error_code = str(err_json.get("error_code", error_code))
                    detail = str(err_json.get("detail", detail))
            except ValueError:
                pass
            raise BackendHTTPError(response.status_code, error_code, detail)

        try:
            data = response.json()
        except ValueError as exc:
            raise APIClientError(f"Backend returned invalid JSON from {url}") from exc
        if not isinstance(data, dict):
            raise APIClientError(f"Expected JSON object from {url}, got {type(data).__name__}")
        return data

    def check_health(self) -> HealthCheckResult:
        """Probe GET /api/v1/health cleanly without raising on 503 NOT_READY JSON responses."""
        url = self._endpoint("/health")
        try:
            with httpx.Client(**self._client_kwargs()) as client:
                response = client.get(url)
        except httpx.TimeoutException as exc:
            return HealthCheckResult(
                reachable=False,
                http_status=None,
                payload=None,
                error=f"Backend timed out after {self._timeout:.1f}s at {self._base_url}",
            )
        except httpx.RequestError as exc:
            return HealthCheckResult(
                reachable=False,
                http_status=None,
                payload=None,
                error=f"Backend offline or unreachable at {self._base_url}: {exc}",
            )

        try:
            payload = response.json()
        except ValueError:
            payload = None

        if response.status_code in (200, 503) and isinstance(payload, dict):
            err_msg = payload.get("model_error") if response.status_code == 503 else None
            return HealthCheckResult(
                reachable=True,
                http_status=response.status_code,
                payload=payload,
                error=str(err_msg) if err_msg else None,
            )

        return HealthCheckResult(
            reachable=True,
            http_status=response.status_code,
            payload=payload if isinstance(payload, dict) else None,
            error=f"Unexpected health status HTTP {response.status_code}",
        )

    def get_overview(self) -> dict[str, Any]:
        return self._request("GET", "/overview")

    def list_motors(
        self,
        *,
        active_only: bool | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": int(limit), "offset": int(offset)}
        if active_only is not None:
            params["active_only"] = bool(active_only)
        return self._request("GET", "/motors", params=params)

    def get_motor(self, motor_id: str) -> dict[str, Any]:
        return self._request("GET", f"/motors/{quote(motor_id, safe='')}")

    def register_motor(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/motors", json_body=payload)

    def update_motor(self, motor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("PATCH", f"/motors/{quote(motor_id, safe='')}", json_body=payload)

    def get_baseline(self, motor_id: str) -> dict[str, Any]:
        return self._request("GET", f"/motors/{quote(motor_id, safe='')}/baseline")

    def start_baseline(self, motor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/motors/{quote(motor_id, safe='')}/baseline/start",
            json_body=payload,
        )

    def verify_baseline(self, motor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit engineer verification decision (APPROVE / REJECT / REVIEW_REQUIRED)."""
        return self._request(
            "POST",
            f"/motors/{quote(motor_id, safe='')}/baseline/verify",
            json_body=payload,
        )

    def get_latest_reading(self, motor_id: str) -> dict[str, Any]:
        return self._request("GET", f"/motors/{quote(motor_id, safe='')}/latest")

    def submit_sensor_reading(self, motor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit raw 150 vib + 500 current + rpm + temp_c window to POST /readings."""
        return self._request(
            "POST",
            f"/motors/{quote(motor_id, safe='')}/readings",
            json_body=payload,
        )

    def submit_feature_reading(self, motor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit pre-extracted 8-feature reading to POST /api/v1/motors/{motor_id}/readings/features."""
        return self._request(
            "POST",
            f"/motors/{quote(motor_id, safe='')}/readings/features",
            json_body=payload,
        )

    def update_alert_workflow(self, reading_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist alert workflow transition (NEW/ACKNOWLEDGED/UNDER_INSPECTION/RESOLVED)."""
        return self._request(
            "PATCH",
            f"/alerts/{quote(reading_id, safe='')}",
            json_body=payload,
        )

    def list_maintenance_events(self, motor_id: str, *, limit: int = 50) -> dict[str, Any]:
        """Fetch append-only maintenance & baseline verification events for a motor."""
        return self._request(
            "GET",
            f"/motors/{quote(motor_id, safe='')}/maintenance-events",
            params={"limit": int(limit)},
        )

    def get_motor_quality(self, motor_id: str, *, limit: int = 50) -> dict[str, Any]:
        """Fetch persisted sensor data quality events and summary status counts for a motor."""
        return self._request(
            "GET",
            f"/motors/{quote(motor_id, safe='')}/quality",
            params={"limit": int(limit)},
        )

    def evaluate_motor_quality(self, motor_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run non-destructive data quality validation and persist event via POST /quality/evaluate."""
        return self._request(
            "POST",
            f"/motors/{quote(motor_id, safe='')}/quality/evaluate",
            json_body=payload,
        )

    def get_latest_explanation(self, motor_id: str) -> dict[str, Any]:
        """Fetch latest persisted (or computed fallback) AI fault explanation for a motor."""
        return self._request("GET", f"/motors/{quote(motor_id, safe='')}/explanation/latest")

    def get_motor_history(
        self,
        motor_id: str,
        *,
        limit: int = 100,
        offset: int = 0,
        start_time: str | None = None,
        end_time: str | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": int(limit), "offset": int(offset)}
        if start_time:
            params["start_time"] = start_time
        if end_time:
            params["end_time"] = end_time
        if source in ("SIMULATED", "HARDWARE"):
            params["source"] = source
        return self._request("GET", f"/motors/{quote(motor_id, safe='')}/history", params=params)

    def fetch_history_records(
        self,
        motor_id: str,
        *,
        page_size: int = 200,
        max_records: int = 1000,
        start_time: str | None = None,
        end_time: str | None = None,
        source: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """Collect paginated history safely across pages up to ``max_records`` without flooding."""
        collected: list[dict[str, Any]] = []
        offset = 0
        total = 0
        bounded_page = max(1, min(int(page_size), 500))
        while len(collected) < max_records:
            batch_limit = min(bounded_page, max_records - len(collected))
            resp = self.get_motor_history(
                motor_id,
                limit=batch_limit,
                offset=offset,
                start_time=start_time,
                end_time=end_time,
                source=source,
            )
            total = int(resp.get("total", 0))
            items = list(resp.get("items", []))
            if not items:
                break
            collected.extend(items)
            offset += len(items)
            if offset >= total or len(items) < batch_limit:
                break
        return collected, total
