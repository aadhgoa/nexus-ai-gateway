import math
from collections.abc import Awaitable, Callable
from typing import Any

import litellm
import litellm.exceptions as litellm_exceptions

from app.providers.exceptions import (
    ProviderAuthError,
    ProviderError,
    ProviderNonRetryableError,
    ProviderRateLimitError,
    ProviderRetryableError,
    ProviderTimeoutError,
)
from app.providers.schemas import (
    CompletionRequest,
    CompletionResponse,
    ProviderDeployment,
    TokenUsage,
)

CompletionCallable = Callable[..., Awaitable[Any]]

_RETRYABLE_LITELLM_ERRORS: tuple[type[Exception], ...] = (
    litellm_exceptions.ServiceUnavailableError,
    litellm_exceptions.BadGatewayError,
    litellm_exceptions.InternalServerError,
    litellm_exceptions.APIConnectionError,
)

_NON_RETRYABLE_LITELLM_ERRORS: tuple[type[Exception], ...] = (
    litellm_exceptions.BadRequestError,
    litellm_exceptions.ContextWindowExceededError,
    litellm_exceptions.ContentPolicyViolationError,
    litellm_exceptions.UnprocessableEntityError,
    litellm_exceptions.UnsupportedParamsError,
    litellm_exceptions.NotFoundError,
)

_AUTH_LITELLM_ERRORS: tuple[type[Exception], ...] = (
    litellm_exceptions.AuthenticationError,
    litellm_exceptions.PermissionDeniedError,
)


def _extract_status_code(exc: Exception) -> int | None:
    raw = getattr(exc, "status_code", None)
    return raw if isinstance(raw, int) else None


def _extract_retry_after(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None

    raw_value = headers.get("retry-after")
    if raw_value is None:
        return None

    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(parsed) or parsed <= 0:
        return None
    return parsed


def _error_message(deployment: ProviderDeployment, exc: Exception) -> str:
    return (
        f"Provider '{deployment.provider}' deployment '{deployment.deployment_id}' "
        f"failed ({type(exc).__name__})."
    )


def _map_litellm_exception(
    deployment: ProviderDeployment,
    exc: Exception,
) -> ProviderError:
    message = _error_message(deployment, exc)
    status_code = _extract_status_code(exc)

    if isinstance(exc, (litellm_exceptions.Timeout, TimeoutError)):
        return ProviderTimeoutError(
            message,
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
            status_code=status_code,
        )

    if isinstance(exc, litellm_exceptions.RateLimitError):
        return ProviderRateLimitError(
            message,
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
            status_code=status_code or 429,
            retry_after_seconds=_extract_retry_after(exc),
        )

    if isinstance(exc, _AUTH_LITELLM_ERRORS):
        return ProviderAuthError(
            message,
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
            status_code=status_code,
        )

    if isinstance(exc, _RETRYABLE_LITELLM_ERRORS):
        return ProviderRetryableError(
            message,
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
            status_code=status_code,
            retry_after_seconds=_extract_retry_after(exc),
        )

    if isinstance(exc, _NON_RETRYABLE_LITELLM_ERRORS):
        return ProviderNonRetryableError(
            message,
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
            status_code=status_code,
        )

    if isinstance(exc, litellm_exceptions.APIError):
        if status_code == 429:
            return ProviderRateLimitError(
                message,
                deployment_id=deployment.deployment_id,
                provider=deployment.provider,
                status_code=429,
                retry_after_seconds=_extract_retry_after(exc),
            )
        if status_code in (401, 403):
            return ProviderAuthError(
                message,
                deployment_id=deployment.deployment_id,
                provider=deployment.provider,
                status_code=status_code,
            )
        if status_code is not None and status_code >= 500:
            return ProviderRetryableError(
                message,
                deployment_id=deployment.deployment_id,
                provider=deployment.provider,
                status_code=status_code,
            )

    return ProviderNonRetryableError(
        message,
        deployment_id=deployment.deployment_id,
        provider=deployment.provider,
        status_code=status_code,
    )


def _validate_provider_constraints(
    deployment: ProviderDeployment,
    request: CompletionRequest,
) -> None:
    if (
        deployment.provider.lower() == "anthropic"
        and request.temperature is not None
        and request.temperature > 1.0
    ):
        raise ProviderNonRetryableError(
            "Anthropic supports temperature values between 0.0 and 1.0.",
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
            status_code=400,
        )


def _parse_response(
    deployment: ProviderDeployment,
    raw_response: Any,
) -> CompletionResponse:
    choices = getattr(raw_response, "choices", None)
    if not choices:
        raise ProviderRetryableError(
            f"Provider '{deployment.provider}' returned no completion choices.",
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
        )

    usage = getattr(raw_response, "usage", None)
    if usage is None:
        error = ProviderNonRetryableError(
            f"Provider '{deployment.provider}' response was missing token usage.",
            deployment_id=deployment.deployment_id,
            provider=deployment.provider,
        )
        error.outcome_unknown = True
        raise error

    first_choice = choices[0]
    message = getattr(first_choice, "message", None)
    raw_content = getattr(message, "content", None)
    content = raw_content if isinstance(raw_content, str) else ""
    finish_reason = getattr(first_choice, "finish_reason", None)

    return CompletionResponse(
        model_id=deployment.model_id,
        provider=deployment.provider,
        deployment_id=deployment.deployment_id,
        content=content,
        usage=TokenUsage(
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0)),
            completion_tokens=int(getattr(usage, "completion_tokens", 0)),
            total_tokens=int(getattr(usage, "total_tokens", 0)),
        ),
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
    )


class LiteLLMAdapter:
    """Thin anti-corruption layer adapting LiteLLM to ``ProviderClient``.

    Always passes ``num_retries=0`` so retries, backoff, circuit breakers, and
    attempt accounting remain strictly under ``ProviderRouter`` control.
    """

    def __init__(
        self,
        acompletion: CompletionCallable = litellm.acompletion,
    ) -> None:
        self._acompletion = acompletion

    async def complete(
        self,
        deployment: ProviderDeployment,
        request: CompletionRequest,
    ) -> CompletionResponse:
        """Execute one completion request via LiteLLM without hidden retries."""

        _validate_provider_constraints(deployment, request)

        kwargs: dict[str, Any] = {
            "model": deployment.litellm_model,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in request.messages
            ],
            "timeout": deployment.timeout_seconds,
            "num_retries": 0,
        }
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens

        try:
            raw_response = await self._acompletion(**kwargs)
        except ProviderError:
            raise
        except Exception as exc:
            raise _map_litellm_exception(deployment, exc) from exc

        return _parse_response(deployment, raw_response)
