import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.observability.logging import request_id_var
from app.observability.metrics import GatewayMetrics

_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _resolve_request_id(header_value: str | None) -> str:
    if header_value and _SAFE_REQUEST_ID.fullmatch(header_value):
        return header_value
    return uuid.uuid4().hex


def _route_label(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    return "unmatched"


class ObservabilityMiddleware(BaseHTTPMiddleware):
    """Attaches safe ``X-Request-ID`` headers and records HTTP metrics."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        request_id = _resolve_request_id(request.headers.get("x-request-id"))
        token = request_id_var.set(request_id)
        started_at = time.monotonic()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            duration = max(0.0, time.monotonic() - started_at)
            metrics = getattr(request.app.state, "metrics", None)
            if isinstance(metrics, GatewayMetrics):
                metrics.record_http_request(
                    method=request.method,
                    route=_route_label(request),
                    status_code=status_code,
                    duration_seconds=duration,
                )
            request_id_var.reset(token)
