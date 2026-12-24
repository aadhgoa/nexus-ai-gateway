import asyncio
from collections import deque

import pytest

from app.providers.circuit_breaker import CircuitBreakerRegistry, CircuitState
from app.providers.exceptions import (
    AllDeploymentsFailedError,
    NoDeploymentsAvailableError,
    ProviderAuthError,
    ProviderNonRetryableError,
    ProviderRateLimitError,
    ProviderRetryableError,
)
from app.providers.router import ProviderRouter
from app.providers.schemas import (
    AttemptOutcome,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    ProviderDeployment,
    TokenUsage,
)


class FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ScriptedClient:
    """Test double replaying scripted responses, exceptions, or delays."""

    def __init__(
        self,
        outcomes: dict[str, list[CompletionResponse | BaseException | float]],
    ) -> None:
        self._outcomes = {key: deque(values) for key, values in outcomes.items()}
        self.calls: list[str] = []

    async def complete(
        self,
        deployment: ProviderDeployment,
        request: CompletionRequest,
    ) -> CompletionResponse:
        self.calls.append(deployment.deployment_id)
        item = self._outcomes[deployment.deployment_id].popleft()
        if isinstance(item, float):
            await asyncio.sleep(item)
            return _response(deployment)
        if isinstance(item, BaseException):
            raise item
        return item


def _request(
    *,
    model_id: str = "gpt-4o",
    deadline_seconds: float | None = None,
) -> CompletionRequest:
    return CompletionRequest(
        model_id=model_id,
        messages=(ChatMessage(role="user", content="hello"),),
        deadline_seconds=deadline_seconds,
    )


def _deployment(
    deployment_id: str,
    *,
    priority: int = 1,
    provider: str = "openai",
    timeout_seconds: float = 5.0,
    max_retries: int = 1,
    enabled: bool = True,
) -> ProviderDeployment:
    return ProviderDeployment(
        deployment_id=deployment_id,
        model_id="gpt-4o",
        provider=provider,
        litellm_model=f"{provider}/gpt-4o",
        priority=priority,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        enabled=enabled,
    )


def _response(deployment: ProviderDeployment) -> CompletionResponse:
    return CompletionResponse(
        model_id=deployment.model_id,
        provider=deployment.provider,
        deployment_id=deployment.deployment_id,
        content="ok",
        usage=TokenUsage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
        finish_reason="stop",
    )


@pytest.mark.asyncio
async def test_raises_when_no_enabled_deployments_exist() -> None:
    router = ProviderRouter(
        ScriptedClient({}),
        deployments=[_deployment("disabled", enabled=False)],
    )

    with pytest.raises(NoDeploymentsAvailableError):
        await router.execute(_request())


@pytest.mark.asyncio
async def test_retries_transient_error_with_backoff_and_succeeds() -> None:
    primary = _deployment("primary", priority=1, max_retries=1)
    client = ScriptedClient(
        {
            "primary": [
                ProviderRetryableError("503", status_code=503),
                _response(primary),
            ]
        }
    )
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    router = ProviderRouter(
        client,
        [primary],
        base_backoff_seconds=0.5,
        max_backoff_seconds=2.0,
        sleep=fake_sleep,
        random_unit=lambda: 0.5,
    )

    result = await router.execute(_request())

    assert result.response.deployment_id == "primary"
    assert [attempt.outcome for attempt in result.attempts] == [
        AttemptOutcome.RETRYABLE_ERROR,
        AttemptOutcome.SUCCESS,
    ]
    assert sleeps == [0.25]


@pytest.mark.asyncio
async def test_fails_over_in_priority_order_and_skips_auth_retries() -> None:
    primary = _deployment("primary", priority=1, provider="azure", max_retries=3)
    secondary = _deployment("secondary", priority=2, provider="openai", max_retries=0)
    client = ScriptedClient(
        {
            "primary": [ProviderAuthError("401", status_code=401)],
            "secondary": [_response(secondary)],
        }
    )
    router = ProviderRouter(client, [secondary, primary])

    result = await router.execute(_request())

    assert client.calls == ["primary", "secondary"]
    assert result.response.deployment_id == "secondary"
    assert [attempt.outcome for attempt in result.attempts] == [
        AttemptOutcome.AUTH_ERROR,
        AttemptOutcome.SUCCESS,
    ]


@pytest.mark.asyncio
async def test_non_retryable_error_stops_immediately_without_tripping_breaker() -> None:
    primary = _deployment("primary", priority=1, max_retries=2)
    secondary = _deployment("secondary", priority=2, max_retries=0)
    breakers = CircuitBreakerRegistry(failure_threshold=1)
    client = ScriptedClient(
        {
            "primary": [ProviderNonRetryableError("400", status_code=400)],
            "secondary": [_response(secondary)],
        }
    )
    router = ProviderRouter(client, [primary, secondary], circuit_breakers=breakers)

    with pytest.raises(ProviderNonRetryableError):
        await router.execute(_request())

    assert client.calls == ["primary"]
    assert breakers.state("primary") is CircuitState.CLOSED


@pytest.mark.asyncio
async def test_rate_limit_does_not_trip_circuit_breaker() -> None:
    primary = _deployment("primary", priority=1, max_retries=0)
    secondary = _deployment("secondary", priority=2, max_retries=0)
    breakers = CircuitBreakerRegistry(failure_threshold=1)
    client = ScriptedClient(
        {
            "primary": [
                ProviderRateLimitError("429", status_code=429, retry_after_seconds=1.5)
            ],
            "secondary": [_response(secondary)],
        }
    )
    router = ProviderRouter(client, [primary, secondary], circuit_breakers=breakers)

    result = await router.execute(_request())

    assert result.response.deployment_id == "secondary"
    assert breakers.state("primary") is CircuitState.CLOSED
    assert result.attempts[0].outcome is AttemptOutcome.RATE_LIMITED


@pytest.mark.asyncio
async def test_timeout_marks_unknown_outcome_and_opens_breaker() -> None:
    primary = _deployment("primary", priority=1, timeout_seconds=0.02, max_retries=0)
    breakers = CircuitBreakerRegistry(failure_threshold=1)
    client = ScriptedClient({"primary": [0.2]})
    router = ProviderRouter(client, [primary], circuit_breakers=breakers)

    with pytest.raises(AllDeploymentsFailedError) as exc_info:
        await router.execute(_request())

    assert exc_info.value.outcome_unknown is True
    assert exc_info.value.attempts[0].outcome is AttemptOutcome.TIMEOUT
    assert breakers.state("primary") is CircuitState.OPEN


@pytest.mark.asyncio
async def test_skips_open_circuit_deployment_immediately() -> None:
    primary = _deployment("primary", priority=1, max_retries=2)
    secondary = _deployment("secondary", priority=2, max_retries=0)
    breakers = CircuitBreakerRegistry(failure_threshold=1)
    await breakers.record_failure("primary", is_probe=False)
    client = ScriptedClient({"secondary": [_response(secondary)]})
    router = ProviderRouter(client, [primary, secondary], circuit_breakers=breakers)

    result = await router.execute(_request())

    assert client.calls == ["secondary"]
    assert [attempt.outcome for attempt in result.attempts] == [
        AttemptOutcome.CIRCUIT_OPEN,
        AttemptOutcome.SUCCESS,
    ]


@pytest.mark.asyncio
async def test_global_deadline_prevents_sleeping_past_budget() -> None:
    clock = FakeClock()
    primary = _deployment("primary", priority=1, max_retries=2)
    secondary = _deployment("secondary", priority=2, max_retries=0)
    client = ScriptedClient(
        {
            "primary": [ProviderRetryableError("503", status_code=503)],
            "secondary": [_response(secondary)],
        }
    )

    async def fake_sleep(delay: float) -> None:
        clock.advance(delay)

    router = ProviderRouter(
        client,
        [primary, secondary],
        base_backoff_seconds=5.0,
        max_backoff_seconds=5.0,
        clock=clock,
        sleep=fake_sleep,
        random_unit=lambda: 1.0,
    )

    result = await router.execute(_request(deadline_seconds=1.0))

    assert client.calls == ["primary", "secondary"]
    assert result.response.deployment_id == "secondary"
