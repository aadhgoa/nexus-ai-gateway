from typing import Protocol

from app.rate_limiting.schemas import RateLimitDecision


class RateLimiter(Protocol):
    """Contract for rate-limiting implementations."""

    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        """Evaluate whether a request is within its rate limit."""
        ...
