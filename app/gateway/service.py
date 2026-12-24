import uuid
from collections.abc import Mapping

from app.auth.schemas import AuthenticatedApiKey
from app.budgets.ledger import BudgetLedger
from app.budgets.schemas import calculate_cost_micro_usd
from app.gateway.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    GatewayRoutingMetadata,
)
from app.providers.exceptions import ProviderError
from app.providers.router import ProviderRouter
from app.providers.schemas import CompletionRequest
from app.rate_limiting.protocols import RateLimiter
from app.rate_limiting.schemas import RateLimitDecision
from app.routing.schemas import ModelProfile, RoutingRequest
from app.routing.selector import route_request

DEFAULT_ESTIMATED_COMPLETION_TOKENS = 1024
_CHARS_PER_TOKEN_ESTIMATE = 4
_PROMPT_OVERHEAD_TOKENS = 16


class RateLimitExceededError(Exception):
    """Raised when an API key exceeds its configured request rate limit."""

    def __init__(self, decision: RateLimitDecision) -> None:
        super().__init__("Rate limit exceeded.")
        self.decision = decision


def _estimate_request_tokens(payload: ChatCompletionRequest) -> int:
    prompt_chars = sum(len(message.content) for message in payload.messages)
    prompt_tokens = (
        prompt_chars // _CHARS_PER_TOKEN_ESTIMATE
    ) + _PROMPT_OVERHEAD_TOKENS
    completion_tokens = (
        payload.max_tokens
        if payload.max_tokens is not None
        else DEFAULT_ESTIMATED_COMPLETION_TOKENS
    )
    return prompt_tokens + completion_tokens


class GatewayService:
    """Orchestrates rate limiting, routing, budget enforcement, and execution."""

    def __init__(
        self,
        *,
        rate_limiter: RateLimiter,
        model_registry: Mapping[str, ModelProfile],
        provider_router: ProviderRouter,
        budget_ledger: BudgetLedger | None = None,
    ) -> None:
        self._rate_limiter = rate_limiter
        self._model_registry = model_registry
        self._provider_router = provider_router
        self._budget_ledger = budget_ledger

    async def complete(
        self,
        caller: AuthenticatedApiKey,
        payload: ChatCompletionRequest,
        *,
        idempotency_key: str | None = None,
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
        model_profile = self._model_registry[routing_decision.selected_model_id]

        reservation_id = await self._reserve_budget(
            caller,
            payload,
            model_profile,
            idempotency_key=idempotency_key,
        )

        try:
            execution = await self._provider_router.execute(
                CompletionRequest(
                    model_id=routing_decision.selected_model_id,
                    messages=payload.messages,
                    temperature=payload.temperature,
                    max_tokens=payload.max_tokens,
                    deadline_seconds=payload.deadline_seconds,
                )
            )
        except ProviderError as exc:
            await self._settle_failed_reservation(
                reservation_id,
                outcome_unknown=exc.outcome_unknown,
                reason=type(exc).__name__,
            )
            raise
        except BaseException as exc:
            await self._settle_failed_reservation(
                reservation_id,
                outcome_unknown=True,
                reason=type(exc).__name__,
            )
            raise

        actual_cost_micro_usd: int | None = None
        if self._budget_ledger is not None and reservation_id is not None:
            actual_cost_micro_usd = calculate_cost_micro_usd(
                execution.response.usage.total_tokens,
                model_profile.cost_per_1m_tokens,
            )
            await self._budget_ledger.commit(reservation_id, actual_cost_micro_usd)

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
            cost_micro_usd=actual_cost_micro_usd,
        )
        return response, rate_decision

    async def _reserve_budget(
        self,
        caller: AuthenticatedApiKey,
        payload: ChatCompletionRequest,
        model_profile: ModelProfile,
        *,
        idempotency_key: str | None,
    ) -> str | None:
        if self._budget_ledger is None:
            return None

        estimated_tokens = _estimate_request_tokens(payload)
        estimated_micro_usd = calculate_cost_micro_usd(
            estimated_tokens,
            model_profile.cost_per_1m_tokens,
        )
        reservation = await self._budget_ledger.reserve(
            str(caller.organization_id),
            estimated_micro_usd,
            idempotency_key=idempotency_key or uuid.uuid4().hex,
        )
        return reservation.reservation_id

    async def _settle_failed_reservation(
        self,
        reservation_id: str | None,
        *,
        outcome_unknown: bool,
        reason: str,
    ) -> None:
        if self._budget_ledger is None or reservation_id is None:
            return

        if outcome_unknown:
            await self._budget_ledger.mark_pending_reconciliation(
                reservation_id,
                reason=reason,
            )
        else:
            await self._budget_ledger.release(reservation_id)
