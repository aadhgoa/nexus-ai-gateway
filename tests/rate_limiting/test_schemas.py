import pytest
from pydantic import ValidationError

from app.rate_limiting.schemas import RateLimitDecision


def test_rate_limit_decision_allows_request() -> None:
    decision = RateLimitDecision(
        allowed=True,
        limit=100,
        remaining=19,
    )

    assert decision.allowed is True
    assert decision.limit == 100
    assert decision.remaining == 19
    assert decision.retry_after is None


def test_rate_limit_decision_rejects_request() -> None:
    decision = RateLimitDecision(
        allowed=False,
        limit=100,
        remaining=0,
        retry_after=30,
    )

    assert decision.allowed is False
    assert decision.remaining == 0
    assert decision.retry_after == 30


@pytest.mark.parametrize("invalid_limit", [0])
def test_rate_limit_decision_rejects_invalid_limit(invalid_limit: int) -> None:
    with pytest.raises(ValidationError):
        RateLimitDecision(
            allowed=True,
            limit=invalid_limit,
            remaining=0,
        )


@pytest.mark.parametrize("invalid_remaining", [-1])
def test_rate_limit_decision_rejects_negative_remaining(
    invalid_remaining: int,
) -> None:
    with pytest.raises(ValidationError):
        RateLimitDecision(
            allowed=True,
            limit=100,
            remaining=invalid_remaining,
        )
