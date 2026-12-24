from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response, status

from app.auth.dependencies import require_api_key
from app.auth.schemas import AuthenticatedApiKey
from app.budgets.exceptions import BudgetExceededError, IdempotencyConflictError
from app.gateway.schemas import ChatCompletionRequest, ChatCompletionResponse
from app.gateway.service import GatewayService, RateLimitExceededError
from app.providers.exceptions import (
    AllDeploymentsFailedError,
    NoDeploymentsAvailableError,
    ProviderNonRetryableError,
)
from app.rate_limiting.exceptions import RateLimiterCapacityError
from app.routing.exceptions import (
    ModelNotFoundError,
    NoEligibleModelError,
    RoutingPolicyError,
)

router = APIRouter(tags=["Chat"])

_CAPACITY_RETRY_AFTER_SECONDS = "5"


def get_gateway_service(request: Request) -> GatewayService:
    """Resolve the configured ``GatewayService`` from application state."""

    service = getattr(request.app.state, "gateway_service", None)
    if not isinstance(service, GatewayService):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Gateway service is not configured.",
        )
    return service


@router.post(
    "/chat/completions",
    name="chat_completions",
    response_model=ChatCompletionResponse,
)
async def chat_completions(
    payload: ChatCompletionRequest,
    response: Response,
    caller: Annotated[AuthenticatedApiKey, Depends(require_api_key)],
    gateway: Annotated[GatewayService, Depends(get_gateway_service)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> ChatCompletionResponse:
    """Execute an authenticated, rate-limited, routed chat completion."""

    try:
        result, rate_decision = await gateway.complete(
            caller,
            payload,
            idempotency_key=idempotency_key,
        )
    except RateLimitExceededError as exc:
        retry_after = (
            exc.decision.retry_after if exc.decision.retry_after is not None else 1
        )
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded.",
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(exc.decision.limit),
                "X-RateLimit-Remaining": "0",
            },
        ) from exc
    except RateLimiterCapacityError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rate limiting service temporarily at capacity.",
            headers={"Retry-After": _CAPACITY_RETRY_AFTER_SECONDS},
        ) from exc
    except RoutingPolicyError as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(exc),
        ) from exc
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except NoEligibleModelError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except BudgetExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail="Insufficient budget for this request.",
        ) from exc
    except IdempotencyConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Idempotency-Key was already used with different parameters.",
        ) from exc
    except NoDeploymentsAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No deployments are currently available for the requested model.",
        ) from exc
    except ProviderNonRetryableError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provider rejected the request.",
        ) from exc
    except AllDeploymentsFailedError as exc:
        if exc.outcome_unknown:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Upstream provider timed out.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="All upstream providers failed.",
        ) from exc

    response.headers["X-RateLimit-Limit"] = str(rate_decision.limit)
    response.headers["X-RateLimit-Remaining"] = str(rate_decision.remaining)
    return result
