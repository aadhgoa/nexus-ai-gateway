from types import SimpleNamespace
from typing import Any

import httpx
import litellm.exceptions as litellm_exceptions
import pytest

from app.providers.exceptions import (
    ProviderAuthError,
    ProviderNonRetryableError,
    ProviderRateLimitError,
    ProviderRetryableError,
    ProviderTimeoutError,
)
from app.providers.litellm_adapter import LiteLLMAdapter
from app.providers.schemas import ChatMessage, CompletionRequest, ProviderDeployment


def _deployment(
    *,
    provider: str = "openai",
    litellm_model: str = "openai/gpt-4o",
    timeout_seconds: float = 12.0,
) -> ProviderDeployment:
    return ProviderDeployment(
        deployment_id="dep-1",
        model_id="gpt-4o",
        provider=provider,
        litellm_model=litellm_model,
        timeout_seconds=timeout_seconds,
    )


def _request(
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> CompletionRequest:
    return CompletionRequest(
        model_id="gpt-4o",
        messages=(ChatMessage(role="user", content="hello"),),
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _fake_model_response(
    *,
    content: str = "world",
    finish_reason: str = "stop",
    prompt_tokens: int = 4,
    completion_tokens: int = 2,
    total_tokens: int = 6,
) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )


@pytest.mark.asyncio
async def test_calls_litellm_with_num_retries_zero_and_normalizes_response() -> None:
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return _fake_model_response()

    adapter = LiteLLMAdapter(acompletion=fake_acompletion)
    response = await adapter.complete(
        _deployment(timeout_seconds=15.0),
        _request(temperature=0.4, max_tokens=128),
    )

    assert captured == {
        "model": "openai/gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
        "timeout": 15.0,
        "num_retries": 0,
        "temperature": 0.4,
        "max_tokens": 128,
    }
    assert response.model_id == "gpt-4o"
    assert response.provider == "openai"
    assert response.deployment_id == "dep-1"
    assert response.content == "world"
    assert response.usage.total_tokens == 6
    assert response.finish_reason == "stop"


@pytest.mark.asyncio
async def test_omits_optional_sampling_fields_when_unset() -> None:
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return _fake_model_response()

    adapter = LiteLLMAdapter(acompletion=fake_acompletion)
    await adapter.complete(_deployment(), _request())

    assert "temperature" not in captured
    assert "max_tokens" not in captured
    assert captured["num_retries"] == 0


@pytest.mark.asyncio
async def test_rejects_anthropic_temperature_above_one_without_calling_provider() -> (
    None
):
    called = False

    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        nonlocal called
        called = True
        return _fake_model_response()

    adapter = LiteLLMAdapter(acompletion=fake_acompletion)

    with pytest.raises(ProviderNonRetryableError, match=r"between 0\.0 and 1\.0"):
        await adapter.complete(
            _deployment(provider="anthropic", litellm_model="anthropic/claude-sonnet"),
            _request(temperature=1.5),
        )

    assert called is False


@pytest.mark.asyncio
async def test_maps_timeout_exception_to_unknown_outcome_error() -> None:
    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        raise litellm_exceptions.Timeout(
            message="timed out",
            model="openai/gpt-4o",
            llm_provider="openai",
        )

    adapter = LiteLLMAdapter(acompletion=fake_acompletion)

    with pytest.raises(ProviderTimeoutError) as exc_info:
        await adapter.complete(_deployment(), _request())

    assert exc_info.value.outcome_unknown is True
    assert exc_info.value.deployment_id == "dep-1"


@pytest.mark.asyncio
async def test_maps_rate_limit_and_parses_retry_after_header() -> None:
    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        exc = litellm_exceptions.RateLimitError(
            message="secret-prompt-echo",
            model="openai/gpt-4o",
            llm_provider="openai",
        )
        exc.response = httpx.Response(429, headers={"retry-after": "2.5"})
        raise exc

    adapter = LiteLLMAdapter(acompletion=fake_acompletion)

    with pytest.raises(ProviderRateLimitError) as exc_info:
        await adapter.complete(_deployment(), _request())

    assert exc_info.value.retry_after_seconds == 2.5
    assert exc_info.value.status_code == 429
    assert exc_info.value.outcome_unknown is False
    assert "secret-prompt-echo" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_maps_auth_retryable_and_bad_request_exceptions() -> None:
    async def raise_auth(**kwargs: Any) -> SimpleNamespace:
        raise litellm_exceptions.AuthenticationError(
            message="bad key",
            model="openai/gpt-4o",
            llm_provider="openai",
        )

    async def raise_unavailable(**kwargs: Any) -> SimpleNamespace:
        raise litellm_exceptions.ServiceUnavailableError(
            message="down",
            model="openai/gpt-4o",
            llm_provider="openai",
        )

    async def raise_bad_request(**kwargs: Any) -> SimpleNamespace:
        raise litellm_exceptions.BadRequestError(
            message="invalid",
            model="openai/gpt-4o",
            llm_provider="openai",
        )

    with pytest.raises(ProviderAuthError):
        await LiteLLMAdapter(acompletion=raise_auth).complete(_deployment(), _request())

    with pytest.raises(ProviderRetryableError):
        await LiteLLMAdapter(acompletion=raise_unavailable).complete(
            _deployment(), _request()
        )

    with pytest.raises(ProviderNonRetryableError):
        await LiteLLMAdapter(acompletion=raise_bad_request).complete(
            _deployment(), _request()
        )


@pytest.mark.asyncio
async def test_missing_usage_marks_unknown_outcome_to_prevent_double_billing() -> None:
    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="answer"),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    adapter = LiteLLMAdapter(acompletion=fake_acompletion)

    with pytest.raises(ProviderNonRetryableError) as exc_info:
        await adapter.complete(_deployment(), _request())

    assert exc_info.value.outcome_unknown is True


@pytest.mark.asyncio
async def test_empty_choices_raises_retryable_error() -> None:
    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(choices=[], usage=None)

    adapter = LiteLLMAdapter(acompletion=fake_acompletion)

    with pytest.raises(ProviderRetryableError):
        await adapter.complete(_deployment(), _request())
