from collections.abc import Mapping

from app.auth.schemas import AuthenticatedApiKey
from app.gateway.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    GatewayRoutingMetadata,
)
from app.providers.router import ProviderRouter
from app.providers.schemas import CompletionRequest
from app.rate_limiting.protocols import RateLimiter
from app.rate_limiting.schemas import RateLimitDecision
from app.routing.schemas import ModelProfile, RoutingRequest
from app.routing.selector import route_request


class RateLimitExceededError(Exception):
    """Raised when an API key exceeds its configured request rate limit."""

    def __init__(self, decision: RateLimitDecision) -> None:
        super().__init__("Rate limit exceeded.")
        self.decision = decision


class GatewayService:
    """Orchestrates rate limiting, model routing, and provider execution."""

    def __init__(
        self,
        *,
        rate_limiter: RateLimiter,
        model_registry: Mapping[str, ModelProfile],
        provider_router: ProviderRouter,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._model_registry = model_registry
        self._provider_router = provider_router

    async def complete(
        self,
        caller: AuthenticatedApiKey,
        payload: ChatCompletionRequest,
    ) -> tuple[ChatCompletionResponse, RateLimitDecision]:
        """Run one authenticated completion request through the gateway pipeline."""

        rate_decision = await self._rate_limiter.check_rate_limit(
            str(caller.api_key_id),
            caller.rate_limit_requests,
            caller.rate_limit_window_seconds,
        )
        if not rate_decision.allowed:
            raise RateLimitExceededError(rate_decision)

        routing_decision = route_request(
            RoutingRequest(
                model=payload.model,
                required_capabilities=payload.required_capabilities,
                min_tier=payload.min_tier,
            ),
            caller.routing_policy,
            self._model_registry,
        )

        execution = await self._provider_router.execute(
            CompletionRequest(
                model_id=routing_decision.selected_model_id,
                messages=payload.messages,
                temperature=payload.temperature,
                max_tokens=payload.max_tokens,
                deadline_seconds=payload.deadline_seconds,
            )
        )

        response = ChatCompletionResponse(
            model=execution.response.model_id,
            content=execution.response.content,
            finish_reason=execution.response.finish_reason,
            usage=execution.response.usage,
            routing=GatewayRoutingMetadata(
                selected_model_id=routing_decision.selected_model_id,
                provider=execution.response.provider,
                deployment_id=execution.response.deployment_id,
                tier=routing_decision.tier,
                routing_mode=routing_decision.mode,
                routing_reason=routing_decision.reason,
                attempt_count=len(execution.attempts),
            ),
        )
        return response, rate_decision
