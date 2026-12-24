import json
import logging

from fastapi.testclient import TestClient

from app.main import create_application
from app.observability.logging import JsonLogFormatter, request_id_var
from app.observability.metrics import GatewayMetrics


def test_json_log_formatter_redacts_secrets_and_includes_request_id() -> None:
    formatter = JsonLogFormatter()
    token = request_id_var.set("req-abc-123")
    try:
        record = logging.LogRecord(
            name="app.test",
            level=logging.INFO,
            pathname=__file__,
            lineno=1,
            msg="handled request",
            args=(),
            exc_info=None,
        )
        record.authorization = "Bearer nxg_0123abcd_secret"
        record.prompt = "sensitive user prompt"
        record.nested = {"api_key": "raw-secret", "model": "gpt-4o"}
        record.status_code = 200

        rendered = json.loads(formatter.format(record))
    finally:
        request_id_var.reset(token)

    assert rendered["request_id"] == "req-abc-123"
    assert rendered["status_code"] == 200
    assert rendered["authorization"] == "[REDACTED]"
    assert rendered["prompt"] == "[REDACTED]"
    assert rendered["nested"] == {"api_key": "[REDACTED]", "model": "gpt-4o"}
    assert "raw-secret" not in json.dumps(rendered)


def test_metrics_renders_prometheus_counters_and_histograms() -> None:
    metrics = GatewayMetrics(latency_buckets=(0.1, 1.0))

    metrics.record_provider_call(
        provider="openai",
        model_id="gpt-4o-mini",
        latency_seconds=0.25,
        prompt_tokens=10,
        completion_tokens=5,
        cost_micro_usd=42,
    )
    metrics.record_model_selection(
        model_id="gpt-4o-mini",
        tier="SMALL",
        routing_mode="auto",
    )
    metrics.record_rate_limit_rejection(mode="normal")
    metrics.record_provider_failure(provider="openai", outcome="timeout")
    metrics.record_provider_retry(provider="openai", deployment_id="dep-1")
    metrics.record_provider_failover(
        model_id="gpt-4o-mini",
        from_provider="openai",
        to_provider="azure",
    )
    metrics.record_guardrail_decision(
        stage="input",
        category="EMAIL",
        action="redact",
    )

    output = metrics.render_prometheus()

    assert "# TYPE nexus_provider_latency_seconds histogram" in output
    assert (
        'nexus_provider_latency_seconds_bucket{le="0.1",'
        'model_id="gpt-4o-mini",provider="openai"} 0'
    ) in output
    assert (
        'nexus_provider_latency_seconds_bucket{le="1.0",'
        'model_id="gpt-4o-mini",provider="openai"} 1'
    ) in output
    assert (
        'nexus_provider_latency_seconds_bucket{le="+Inf",'
        'model_id="gpt-4o-mini",provider="openai"} 1'
    ) in output
    assert (
        'nexus_tokens_total{kind="prompt",model_id="gpt-4o-mini",provider="openai"} 10'
    ) in output
    assert (
        "nexus_estimated_cost_micro_usd_total{"
        'model_id="gpt-4o-mini",provider="openai"} 42'
    ) in output
    assert (
        "nexus_model_selections_total{"
        'model_id="gpt-4o-mini",routing_mode="auto",tier="SMALL"} 1'
    ) in output
    assert 'nexus_rate_limit_rejections_total{mode="normal"} 1' in output
    assert (
        'nexus_provider_failures_total{outcome="timeout",provider="openai"} 1'
    ) in output
    assert (
        'nexus_provider_retries_total{deployment_id="dep-1",provider="openai"} 1'
    ) in output
    assert (
        "nexus_provider_failovers_total{"
        'from_provider="openai",model_id="gpt-4o-mini",to_provider="azure"} 1'
    ) in output
    assert (
        "nexus_guardrail_decisions_total{"
        'action="redact",category="EMAIL",stage="input"} 1'
    ) in output


def test_middleware_sets_safe_request_id_and_records_unmatched_404_label() -> None:
    app = create_application()
    client = TestClient(app)

    valid_resp = client.get("/health", headers={"X-Request-ID": "trace-01.ok"})
    assert valid_resp.status_code == 200
    assert valid_resp.headers["x-request-id"] == "trace-01.ok"

    # Unsafe request IDs (spaces/CRLF/too long) are replaced cleanly.
    unsafe_resp = client.get("/health", headers={"X-Request-ID": "bad id; drop"})
    assert unsafe_resp.headers["x-request-id"] != "bad id; drop"

    # Unknown paths collapse to route="unmatched" to prevent label explosion.
    not_found = client.get("/random-attacker-path-12345")
    assert not_found.status_code == 404

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.headers["content-type"].startswith("text/plain; version=0.0.4")
    body = metrics_resp.text
    assert (
        'nexus_requests_total{method="GET",route="/health",status_code="200"} 2' in body
    )
    assert (
        'nexus_requests_total{method="GET",route="unmatched",status_code="404"} 1'
        in body
    )
    assert "random-attacker-path-12345" not in body
