import uuid
from collections import deque
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from app.auth.keys import generate_api_key
from app.auth.models import ApiKey, Organization
from app.auth.service import ApiKeyAuthService
from app.budgets.ledger import BudgetLedger, InMemoryBudgetLedger
from app.budgets.schemas import ReservationStatus
from app.gateway.service import GatewayService
from app.main import create_application
from app.providers.exceptions import (
    ProviderNonRetryableError,
    ProviderRetryableError,
    ProviderTimeoutError,
)
from app.providers.router import ProviderRouter
from app.providers.schemas import (
    CompletionRequest,
    CompletionResponse,
    ProviderDeployment,
    TokenUsage,
)
from app.rate_limiting.algorithms.sliding_window import InMemorySlidingWindowCounter
from app.rate_limiting.exceptions import RateLimiterCapacityError
from app.rate_limiting.protocols import RateLimiter
from app.rate_limiting.schemas import RateLimitDecision
from app.routing.schemas import (
    ModelCapability,
    ModelProfile,
    ModelTier,
    RoutingStrategy,
)

TEST_PEPPER = "p" * 32


class FakeApiKeyRepository:
    def __init__(self, records: dict[str, ApiKey]) -> None:
        self._records = records

    async def get_by_hash_with_organization(self, key_hash: str) -> ApiKey | None:
        return self._records.get(key_hash)


class ScriptedProviderClient:
    def __init__(
        self,
        outcomes: dict[str, list[CompletionResponse | Exception]],
    ) -> None:
        self._outcomes = {key: deque(values) for key, values in outcomes.items()}

    async def complete(
        self,
        deployment: ProviderDeployment,
        request: CompletionRequest,
    ) -> CompletionResponse:
        item = self._outcomes[deployment.deployment_id].popleft()
        if isinstance(item, Exception):
            raise item
        return item


class FullCapacityLimiter:
    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        raise RateLimiterCapacityError("capacity reached")


def _model_registry() -> dict[str, ModelProfile]:
    models = [
        ModelProfile(
            model_id="small-text",
            provider="openai",
            tier=ModelTier.SMALL,
            capabilities=frozenset({ModelCapability.TEXT}),
            cost_per_1m_tokens=Decimal("0.15"),
            latency_ms=150,
        ),
        ModelProfile(
            model_id="medium-text",
            provider="openai",
            tier=ModelTier.MEDIUM,
            capabilities=frozenset({ModelCapability.TEXT}),
            cost_per_1m_tokens=Decimal("2.00"),
            latency_ms=220,
        ),
        ModelProfile(
            model_id="large-vision",
            provider="anthropic",
            tier=ModelTier.LARGE,
            capabilities=frozenset({ModelCapability.TEXT, ModelCapability.VISION}),
            cost_per_1m_tokens=Decimal("15.00"),
            latency_ms=400,
        ),
    ]
    return {model.model_id: model for model in models}


def _deployments() -> list[ProviderDeployment]:
    return [
        ProviderDeployment(
            deployment_id="openai-primary",
            model_id="small-text",
            provider="openai",
            litellm_model="openai/small-text",
            priority=1,
            max_retries=0,
        ),
        ProviderDeployment(
            deployment_id="openai-secondary",
            model_id="small-text",
            provider="azure",
            litellm_model="azure/small-text",
            priority=2,
            max_retries=0,
        ),
    ]


def _completion(deployment_id: str, provider: str = "openai") -> CompletionResponse:
    return CompletionResponse(
        model_id="small-text",
        provider=provider,
        deployment_id=deployment_id,
        content="hello from gateway",
        usage=TokenUsage(prompt_tokens=3, completion_tokens=3, total_tokens=6),
        finish_reason="stop",
    )


def _build_client(
    *,
    outcomes: dict[str, list[CompletionResponse | Exception]] | None = None,
    rate_limit_requests: int = 5,
    allowed_models: list[str] | None = None,
    max_tier: ModelTier = ModelTier.MEDIUM,
    routing_enabled: bool = True,
    routing_strategy: RoutingStrategy = RoutingStrategy.COST_OPTIMIZED,
    limiter: RateLimiter | None = None,
    budget_ledger: BudgetLedger | None = None,
) -> tuple[TestClient, str, ApiKey]:
    generated = generate_api_key(pepper=TEST_PEPPER)
    org = Organization(id=uuid.uuid4(), name="Acme", is_active=True)
    record = ApiKey(
        id=uuid.uuid4(),
        organization_id=org.id,
        organization=org,
        name="gateway-key",
        key_prefix=generated.key_prefix,
        key_hash=generated.key_hash,
        is_active=True,
        extension_count=0,
        rate_limit_requests=rate_limit_requests,
        rate_limit_window_seconds=60,
        routing_enabled=routing_enabled,
        allowed_models=allowed_models or ["small-text", "medium-text"],
        max_tier=int(max_tier),
        routing_strategy=routing_strategy.value,
    )

    app = create_application()
    app.state.auth_service = ApiKeyAuthService(
        FakeApiKeyRepository({record.key_hash: record}),
        pepper=TEST_PEPPER,
        clock=lambda: datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
    )
    app.state.gateway_service = GatewayService(
        rate_limiter=limiter or InMemorySlidingWindowCounter(),
        model_registry=_model_registry(),
        provider_router=ProviderRouter(
            ScriptedProviderClient(
                outcomes or {"openai-primary": [_completion("openai-primary")]}
            ),
            deployments=_deployments(),
        ),
        budget_ledger=budget_ledger,
    )
    return TestClient(app), generated.plaintext_key, record


def test_chat_completions_routes_auto_request_and_sets_rate_limit_headers() -> None:
    client, raw_key, _ = _build_client(
        outcomes={
            "openai-primary": [ProviderRetryableError("503", status_code=503)],
            "openai-secondary": [_completion("openai-secondary", provider="azure")],
        },
        rate_limit_requests=3,
    )

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )

    assert response.status_code == 200
    assert response.headers["x-ratelimit-limit"] == "3"
    assert response.headers["x-ratelimit-remaining"] == "2"
    body = response.json()
    assert body["model"] == "small-text"
    assert body["content"] == "hello from gateway"
    assert body["routing"]["selected_model_id"] == "small-text"
    assert body["routing"]["provider"] == "azure"
    assert body["routing"]["deployment_id"] == "openai-secondary"
    assert body["routing"]["routing_mode"] == "auto"
    assert body["routing"]["attempt_count"] == 2


def test_chat_completions_rejects_missing_api_key_with_401() -> None:
    client, _, _ = _build_client()

    response = client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 401


@pytest.mark.parametrize("requested_model", ["large-vision", "does-not-exist"])
def test_chat_completions_returns_uniform_403_for_unpermitted_or_unknown_model(
    requested_model: str,
) -> None:
    client, raw_key, _ = _build_client()

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={
            "model": requested_model,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )

    assert response.status_code == 403


def test_chat_completions_returns_403_when_min_tier_exceeds_max_tier() -> None:
    client, raw_key, _ = _build_client(max_tier=ModelTier.MEDIUM)

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "solve hard proof"}],
            "min_tier": 3,
        },
    )

    assert response.status_code == 403


def test_chat_completions_returns_422_when_no_model_supports_capability() -> None:
    client, raw_key, _ = _build_client()

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "describe image"}],
            "required_capabilities": ["text", "vision"],
        },
    )

    assert response.status_code == 422


def test_chat_completions_returns_429_and_uses_internal_api_key_id() -> None:
    limiter = InMemorySlidingWindowCounter()
    client, raw_key, record = _build_client(rate_limit_requests=1, limiter=limiter)
    headers = {"Authorization": f"Bearer {raw_key}"}
    payload = {"model": "small-text", "messages": [{"role": "user", "content": "hi"}]}

    first = client.post("/v1/chat/completions", headers=headers, json=payload)
    second = client.post("/v1/chat/completions", headers=headers, json=payload)

    assert first.status_code == 200
    assert second.status_code == 429
    assert int(second.headers["retry-after"]) >= 1
    assert second.headers["x-ratelimit-remaining"] == "0"
    assert (str(record.id), 60) in limiter._windows
    assert all(raw_key not in key_id for key_id, _ in limiter._windows)


def test_chat_completions_returns_503_when_fallback_capacity_reached() -> None:
    client, raw_key, _ = _build_client(limiter=FullCapacityLimiter())

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"model": "small-text", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"


def test_chat_completions_maps_provider_timeout_to_504_and_failure_to_502() -> None:
    timeout_client, raw_key, _ = _build_client(
        outcomes={
            "openai-primary": [ProviderTimeoutError("timed out")],
            "openai-secondary": [ProviderRetryableError("503", status_code=503)],
        }
    )
    timeout_resp = timeout_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"model": "small-text", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert timeout_resp.status_code == 504

    bad_gw_client, raw_key2, _ = _build_client(
        outcomes={
            "openai-primary": [ProviderRetryableError("503", status_code=503)],
            "openai-secondary": [ProviderRetryableError("502", status_code=502)],
        }
    )
    bad_gw_resp = bad_gw_client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key2}"},
        json={"model": "small-text", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert bad_gw_resp.status_code == 502


def test_chat_completions_maps_non_retryable_provider_error_to_400() -> None:
    client, raw_key, _ = _build_client(
        outcomes={"openai-primary": [ProviderNonRetryableError("bad prompt")]}
    )

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={"model": "small-text", "messages": [{"role": "user", "content": "hi"}]},
    )

    assert response.status_code == 400


@pytest.mark.asyncio
async def test_chat_completions_commits_actual_cost_on_success() -> None:
    ledger = InMemoryBudgetLedger()
    client, raw_key, record = _build_client(budget_ledger=ledger)
    await ledger.set_limit(str(record.organization_id), 1_000)

    response = client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {raw_key}",
            "Idempotency-Key": "idem-success-1",
        },
        json={
            "model": "small-text",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
        },
    )

    assert response.status_code == 200
    # 6 total tokens * $0.15 / 1M = 0.0000009 USD -> ROUND_CEILING = 1 micro-USD.
    assert response.json()["cost_micro_usd"] == 1
    snapshot = await ledger.get_snapshot(str(record.organization_id))
    assert snapshot.spent_micro_usd == 1
    assert snapshot.reserved_micro_usd == 0


@pytest.mark.asyncio
async def test_chat_completions_returns_402_when_budget_exceeded() -> None:
    ledger = InMemoryBudgetLedger()
    client, raw_key, record = _build_client(budget_ledger=ledger)
    await ledger.set_limit(str(record.organization_id), 0)

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {raw_key}"},
        json={
            "model": "small-text",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
        },
    )

    assert response.status_code == 402


@pytest.mark.asyncio
async def test_chat_completions_releases_on_failure_and_holds_on_timeout() -> None:
    ledger = InMemoryBudgetLedger()
    fail_client, raw_key, record = _build_client(
        outcomes={
            "openai-primary": [ProviderRetryableError("503", status_code=503)],
            "openai-secondary": [ProviderRetryableError("502", status_code=502)],
        },
        budget_ledger=ledger,
    )
    await ledger.set_limit(str(record.organization_id), 1_000)

    fail_resp = fail_client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {raw_key}",
            "Idempotency-Key": "idem-fail-502",
        },
        json={
            "model": "small-text",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
        },
    )
    assert fail_resp.status_code == 502
    assert (
        await ledger.get_snapshot(str(record.organization_id))
    ).reserved_micro_usd == 0

    timeout_client, timeout_key, timeout_record = _build_client(
        outcomes={
            "openai-primary": [ProviderTimeoutError("timed out")],
            "openai-secondary": [ProviderRetryableError("503", status_code=503)],
        },
        budget_ledger=ledger,
    )
    await ledger.set_limit(str(timeout_record.organization_id), 1_000)

    timeout_resp = timeout_client.post(
        "/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {timeout_key}",
            "Idempotency-Key": "idem-timeout-504",
        },
        json={
            "model": "small-text",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 100,
        },
    )
    assert timeout_resp.status_code == 504
    snap = await ledger.get_snapshot(str(timeout_record.organization_id))
    assert snap.reserved_micro_usd > 0
    assert snap.spent_micro_usd == 0
    res_id = ledger._by_idempotency_key["idem-timeout-504"]
    assert (
        ledger._reservations[res_id].status is ReservationStatus.PENDING_RECONCILIATION
    )
