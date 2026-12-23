import asyncio
import math
import time
from collections.abc import Callable
from enum import StrEnum

from redis.exceptions import RedisError

from app.rate_limiting.protocols import RateLimiter
from app.rate_limiting.schemas import RateLimitDecision

DEFAULT_FAILURE_EXCEPTIONS: tuple[type[Exception], ...] = (
    RedisError,
    TimeoutError,
    OSError,
)


class LimiterMode(StrEnum):
    """Operating state of the resilient rate limiter."""

    NORMAL = "normal"
    DEGRADED = "degraded"
    RECOVERING = "recovering"


class ResilientRateLimiter:
    """Rate limiter with Redis primary, bounded fallback, and recovery probes.

    Transitions follow ``NORMAL -> DEGRADED -> RECOVERING -> NORMAL``.
    The internal lock only guards state transitions and is never held across
    network I/O to the primary limiter.
    """

    def __init__(
        self,
        primary: RateLimiter,
        fallback: RateLimiter,
        *,
        fallback_limit_ratio: float = 0.25,
        failure_threshold: int = 3,
        recovery_cooldown_seconds: float = 30.0,
        recovery_success_threshold: int = 2,
        failure_exceptions: tuple[type[Exception], ...] = DEFAULT_FAILURE_EXCEPTIONS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0.0 < fallback_limit_ratio <= 1.0:
            raise ValueError("Fallback limit ratio must be in (0, 1].")

        if failure_threshold <= 0:
            raise ValueError("Failure threshold must be greater than zero.")

        if recovery_cooldown_seconds <= 0:
            raise ValueError("Recovery cooldown must be greater than zero.")

        if recovery_success_threshold <= 0:
            raise ValueError("Recovery success threshold must be greater than zero.")

        if not failure_exceptions:
            raise ValueError("Failure exceptions must not be empty.")

        self._primary = primary
        self._fallback = fallback
        self._fallback_limit_ratio = fallback_limit_ratio
        self._failure_threshold = failure_threshold
        self._recovery_cooldown_seconds = recovery_cooldown_seconds
        self._recovery_success_threshold = recovery_success_threshold
        self._failure_exceptions = failure_exceptions
        self._clock = clock

        self._lock = asyncio.Lock()
        self._mode = LimiterMode.NORMAL
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._degraded_until = 0.0
        self._probe_in_flight = False

    @property
    def mode(self) -> LimiterMode:
        """Return the current operating mode."""
        return self._mode

    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        """Evaluate the rate limit using primary when healthy, else fallback."""

        if not key.strip():
            raise ValueError("API key ID must not be empty.")

        if limit <= 0:
            raise ValueError("Rate limit must be greater than zero.")

        if window_seconds <= 0:
            raise ValueError("Window duration must be greater than zero.")

        attempt_primary, is_probe = await self._begin_attempt()

        if not attempt_primary:
            return await self._check_fallback(key, limit, window_seconds)

        try:
            decision = await self._primary.check_rate_limit(key, limit, window_seconds)
        except self._failure_exceptions:
            await self._record_failure(is_probe=is_probe)
            return await self._check_fallback(key, limit, window_seconds)
        except BaseException:
            if is_probe:
                await self._release_probe()
            raise

        await self._record_success(is_probe=is_probe)
        return decision

    async def _begin_attempt(self) -> tuple[bool, bool]:
        """Decide whether to call primary and whether this call is a probe."""

        async with self._lock:
            if self._mode is LimiterMode.NORMAL:
                return True, False

            if self._mode is LimiterMode.DEGRADED:
                if self._clock() < self._degraded_until:
                    return False, False

                self._mode = LimiterMode.RECOVERING
                self._consecutive_successes = 0
                self._probe_in_flight = True
                return True, True

            if self._probe_in_flight:
                return False, False

            self._probe_in_flight = True
            return True, True

    async def _record_success(self, *, is_probe: bool) -> None:
        async with self._lock:
            self._consecutive_failures = 0

            if not is_probe:
                return

            self._probe_in_flight = False
            self._consecutive_successes += 1

            if self._consecutive_successes >= self._recovery_success_threshold:
                self._mode = LimiterMode.NORMAL
                self._consecutive_successes = 0

    async def _record_failure(self, *, is_probe: bool) -> None:
        async with self._lock:
            if is_probe:
                self._probe_in_flight = False
                self._consecutive_successes = 0
                self._enter_degraded()
                return

            if self._mode is not LimiterMode.NORMAL:
                return

            self._consecutive_failures += 1
            if self._consecutive_failures >= self._failure_threshold:
                self._enter_degraded()

    async def _release_probe(self) -> None:
        async with self._lock:
            self._probe_in_flight = False

    def _enter_degraded(self) -> None:
        self._mode = LimiterMode.DEGRADED
        self._consecutive_failures = 0
        self._degraded_until = self._clock() + self._recovery_cooldown_seconds

    async def _check_fallback(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        fallback_limit = max(1, math.floor(limit * self._fallback_limit_ratio))
        return await self._fallback.check_rate_limit(
            key,
            fallback_limit,
            window_seconds,
        )
