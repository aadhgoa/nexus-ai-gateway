import pytest
from pydantic import ValidationError

from app.providers.exceptions import (
    AllDeploymentsFailedError,
    ProviderAuthError,
    ProviderNonRetryableError,
    ProviderRateLimitError,
    ProviderRetryableError,
    ProviderTimeoutError,
)
from app.providers.schemas import (
    AttemptOutcome,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    ProviderAttempt,
    ProviderDeployment,
    ProviderExecutionResult,
    TokenUsage,
)


def test_token_usage_allows_total_greater_than_or_equal_to_parts() -> None:
    exact = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    with_extra = TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=20)

    assert exact.total_tokens == 15
    assert with_extra.total_tokens == 20


def test_token_usage_rejects_total_less_than_parts() -> None:
    with pytest.raises(ValidationError, match="total_tokens must be at least"):
        TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=14)


def test_completion_request_validates_messages_and_bounds() -> None:
    request = CompletionRequest(
        model_id="gpt-4o",
        messages=(ChatMessage(role="user", content="hello"),),
        temperature=0.2,
        max_tokens=256,
        deadline_seconds=15.0,
    )
    assert request.model_id == "gpt-4o"

    with pytest.raises(ValidationError):
        CompletionRequest(model_id="gpt-4o", messages=())

    with pytest.raises(ValidationError):
        CompletionRequest(
            model_id="gpt-4o",
            messages=(ChatMessage(role="user", content="hi"),),
            temperature=2.5,
        )

    with pytest.raises(ValidationError):
        CompletionRequest(
            model_id="gpt-4o",
            messages=(ChatMessage(role="user", content="hi"),),
            deadline_seconds=0.0,
        )


def test_provider_deployment_validation() -> None:
    deployment = ProviderDeployment(
        deployment_id="azure-eastus",
        model_id="gpt-4o",
        provider="azure",
        litellm_model="azure/gpt-4o-eastus",
        priority=1,
        timeout_seconds=10.0,
        max_retries=2,
    )

    assert deployment.enabled is True
    assert deployment.priority == 1

    with pytest.raises(ValidationError):
        ProviderDeployment(
            deployment_id=" bad-id",
            model_id="gpt-4o",
            provider="azure",
            litellm_model="azure/gpt-4o",
        )

    with pytest.raises(ValidationError):
        ProviderDeployment(
            deployment_id="azure-eastus",
            model_id="gpt-4o",
            provider="azure",
            litellm_model="azure/gpt-4o",
            max_retries=10,
        )


def test_error_taxonomy_marks_timeout_as_unknown_outcome() -> None:
    rate_limit = ProviderRateLimitError("429", status_code=429, retry_after_seconds=2.0)
    timeout = ProviderTimeoutError("timed out")
    auth = ProviderAuthError("401", status_code=401)
    bad_req = ProviderNonRetryableError("400", status_code=400)

    assert isinstance(rate_limit, ProviderRetryableError)
    assert rate_limit.outcome_unknown is False
    assert rate_limit.retry_after_seconds == 2.0

    assert isinstance(timeout, ProviderRetryableError)
    assert timeout.outcome_unknown is True

    assert not isinstance(auth, ProviderRetryableError)
    assert not isinstance(bad_req, ProviderRetryableError)


def test_all_deployments_failed_error_propagates_unknown_outcome() -> None:
    known_attempt = ProviderAttempt(
        deployment_id="d1",
        provider="openai",
        attempt_number=1,
        outcome=AttemptOutcome.RATE_LIMITED,
        latency_ms=40,
        error_type="ProviderRateLimitError",
        outcome_unknown=False,
    )
    unknown_attempt = ProviderAttempt(
        deployment_id="d2",
        provider="azure",
        attempt_number=1,
        outcome=AttemptOutcome.TIMEOUT,
        latency_ms=30_000,
        error_type="ProviderTimeoutError",
        outcome_unknown=True,
    )

    known_err = AllDeploymentsFailedError("failed", attempts=(known_attempt,))
    mixed_err = AllDeploymentsFailedError(
        "failed",
        attempts=(known_attempt, unknown_attempt),
    )

    assert known_err.outcome_unknown is False
    assert mixed_err.outcome_unknown is True


def test_execution_result_requires_at_least_one_attempt() -> None:
    response = CompletionResponse(
        model_id="gpt-4o",
        provider="openai",
        deployment_id="openai-primary",
        content="hi there",
        usage=TokenUsage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        finish_reason="stop",
    )
    attempt = ProviderAttempt(
        deployment_id="openai-primary",
        provider="openai",
        attempt_number=1,
        outcome=AttemptOutcome.SUCCESS,
        latency_ms=120,
    )

    result = ProviderExecutionResult(response=response, attempts=(attempt,))
    assert result.response.content == "hi there"

    with pytest.raises(ValidationError):
        ProviderExecutionResult(response=response, attempts=())
