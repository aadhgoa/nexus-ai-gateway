import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from app.rate_limiting.exceptions import RateLimiterCapacityError
from app.rate_limiting.schemas import RateLimitDecision


@dataclass(slots=True)
class WindowState:
    """Counters for the current and previous fixed time buckets."""

    bucket_start: int
    previous_count: int = 0
    current_count: int = 0


class InMemorySlidingWindowCounter:
    """Process-local sliding-window counter rate limiter."""

    def __init__(
        self,
        clock: Callable[[], float] = time.time,
        max_entries: int = 10_000,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("Max entries must be greater than zero.")

        self._clock = clock
        self._max_entries = max_entries
        self._windows: dict[tuple[str, int], WindowState] = {}
        self._lock = asyncio.Lock()

    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        """Atomically evaluate and account for one request."""

        if not key.strip():
            raise ValueError("API key ID must not be empty.")

        if limit <= 0:
            raise ValueError("Rate limit must be greater than zero.")

        if window_seconds <= 0:
            raise ValueError("Window duration must be greater than zero.")

        async with self._lock:
            now = self._clock()
            bucket_start = int(now // window_seconds) * window_seconds

            state_key = (key, window_seconds)
            state = self._windows.get(state_key)

            if state is None:
                self._evict_expired_if_full(now)
                state = WindowState(bucket_start=bucket_start)
                self._windows[state_key] = state
            else:
                self._advance_window(
                    state=state,
                    bucket_start=bucket_start,
                    window_seconds=window_seconds,
                )

            elapsed = max(0.0, now - state.bucket_start)
            weight = (window_seconds - elapsed) / window_seconds

            estimated_usage = state.current_count + state.previous_count * weight

            if estimated_usage + 1 > limit:
                retry_after = max(
                    1,
                    math.ceil(window_seconds - elapsed),
                )

                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    retry_after=retry_after,
                )

            state.current_count += 1

            remaining = max(
                0,
                math.floor(limit - estimated_usage - 1),
            )

            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=remaining,
            )

    @staticmethod
    def _advance_window(
        state: WindowState,
        bucket_start: int,
        window_seconds: int,
    ) -> None:
        """Move counters forward when a new bucket begins."""

        if bucket_start <= state.bucket_start:
            return

        elapsed_buckets = (bucket_start - state.bucket_start) // window_seconds

        if elapsed_buckets == 1:
            state.previous_count = state.current_count
        else:
            state.previous_count = 0

        state.current_count = 0
        state.bucket_start = bucket_start

    def _evict_expired_if_full(self, now: float) -> None:
        """Evict expired entries when at capacity, or raise if still full."""

        if len(self._windows) < self._max_entries:
            return

        expired_keys = [
            state_key
            for state_key, state in self._windows.items()
            if now - state.bucket_start >= 2 * state_key[1]
        ]

        for state_key in expired_keys:
            del self._windows[state_key]

        if len(self._windows) >= self._max_entries:
            raise RateLimiterCapacityError("In-memory rate limiter capacity reached.")
