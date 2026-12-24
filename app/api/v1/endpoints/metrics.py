from fastapi import APIRouter, Request, Response

from app.observability.metrics import GatewayMetrics

router = APIRouter(tags=["Observability"])

_PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


@router.get("/metrics", name="metrics")
async def metrics_endpoint(request: Request) -> Response:
    """Expose gateway metrics in Prometheus text exposition format."""

    metrics = getattr(request.app.state, "metrics", None)
    body = metrics.render_prometheus() if isinstance(metrics, GatewayMetrics) else ""
    return Response(content=body, media_type=_PROMETHEUS_CONTENT_TYPE)
