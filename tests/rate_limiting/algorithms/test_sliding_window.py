import asyncio

import pytest

from app.rate_limiting.algorithms.sliding_window import (
    InMemorySlidingWindowCounter,
)
from app.rate_limiting.exceptions import RateLimiterCapacityError


class FakeClock:
    """Controllable clock for deterministic rate-limit tests."""

    def __init__(self, initial_time: float = 0.0) -> None:
        self.current_time = initial_time

    def __call__(self) -> float:
        return self.current_time

    def advance(self, seconds: float) -> None:
        self.current_time += seconds


@pytest.mark.asyncio
async def test_allows_requests_within_limit() -> None:
    limiter = InMemorySlidingWindowCounter(clock=FakeClock())

    first = await limiter.check_rate_limit("key-1", 3, 60)
    second = await limiter.check_rate_limit("key-1", 3, 60)

    assert first.allowed is True
    assert first.remaining == 2
    assert second.allowed is True
    assert second.remaining == 1


@pytest.mark.asyncio
async def test_rejects_request_when_limit_is_reached() -> None:
    limiter = InMemorySlidingWindowCounter(clock=FakeClock())

    for _ in range(3):
        await limiter.check_rate_limit("key-1", 3, 60)

    decision = await limiter.check_rate_limit("key-1", 3, 60)

    assert decision.allowed is False
    assert decision.remaining == 0
    assert decision.retry_after is not None


@pytest.mark.asyncio
async def test_uses_previous_bucket_weight() -> None:
    clock = FakeClock()
    limiter = InMemorySlidingWindowCounter(clock=clock)

    # Populate the previous bucket with 90 requests.
    for _ in range(90):
        await limiter.check_rate_limit("key-1", 200, 60)

    # Move into the next bucket, with 15 seconds remaining.
    clock.advance(105)

    # Estimated usage = 90 * (15 / 60) = 22.5.
    first = await limiter.check_rate_limit("key-1", 24, 60)
    second = await limiter.check_rate_limit("key-1", 24, 60)

    assert first.allowed is True
    assert first.remaining == 0
    assert second.allowed is False


@pytest.mark.asyncio
async def test_resets_previous_bucket_after_two_windows() -> None:
    clock = FakeClock()
    limiter = InMemorySlidingWindowCounter(clock=clock)

    for _ in range(3):
        await limiter.check_rate_limit("key-1", 3, 60)

    clock.advance(120)

    decision = await limiter.check_rate_limit("key-1", 3, 60)

    assert decision.allowed is True
    assert decision.remaining == 2


@pytest.mark.asyncio
async def test_keeps_api_keys_independent() -> None:
    limiter = InMemorySlidingWindowCounter(clock=FakeClock())

    for _ in range(2):
        await limiter.check_rate_limit("key-1", 2, 60)

    decision = await limiter.check_rate_limit("key-2", 2, 60)

    assert decision.allowed is True
    assert decision.remaining == 1


@pytest.mark.asyncio
async def test_concurrent_requests_do_not_exceed_limit() -> None:
    limiter = InMemorySlidingWindowCounter(clock=FakeClock())

    decisions = await asyncio.gather(
        *[limiter.check_rate_limit("key-1", 10, 60) for _ in range(100)]
    )

    allowed_count = sum(decision.allowed for decision in decisions)

    assert allowed_count == 10


@pytest.mark.asyncio
async def test_removes_expired_entries_when_capacity_is_reached() -> None:
    clock = FakeClock()
    limiter = InMemorySlidingWindowCounter(
        clock=clock,
        max_entries=1,
    )

    await limiter.check_rate_limit("key-1", 10, 60)
    clock.advance(120)

    decision = await limiter.check_rate_limit("key-2", 10, 60)

    assert decision.allowed is True
    assert len(limiter._windows) == 1
    assert ("key-2", 60) in limiter._windows


@pytest.mark.asyncio
async def test_rejects_new_key_when_capacity_is_full() -> None:
    clock = FakeClock()
    limiter = InMemorySlidingWindowCounter(
        clock=clock,
        max_entries=1,
    )

    await limiter.check_rate_limit("key-1", 10, 60)

    with pytest.raises(RateLimiterCapacityError):
        await limiter.check_rate_limit("key-2", 10, 60)


@pytest.mark.parametrize("invalid_max_entries", [0, -1])
def test_rejects_non_positive_max_entries(invalid_max_entries: int) -> None:
    with pytest.raises(ValueError, match=r"Max entries must be greater than zero\."):
        InMemorySlidingWindowCounter(
            clock=FakeClock(),
            max_entries=invalid_max_entries,
        )


@pytest.mark.asyncio
async def test_allows_existing_key_when_capacity_is_full() -> None:
    limiter = InMemorySlidingWindowCounter(
        clock=FakeClock(),
        max_entries=1,
    )

    first = await limiter.check_rate_limit("key-1", 2, 60)
    second = await limiter.check_rate_limit("key-1", 2, 60)

    assert first.allowed is True
    assert second.allowed is True
    assert second.remaining == 0


@pytest.mark.asyncio
async def test_does_not_evict_entry_with_active_previous_bucket() -> None:
    clock = FakeClock()
    limiter = InMemorySlidingWindowCounter(
        clock=clock,
        max_entries=1,
    )

    await limiter.check_rate_limit("key-1", 10, 60)
    clock.advance(90)

    with pytest.raises(RateLimiterCapacityError):
        await limiter.check_rate_limit("key-2", 10, 60)

    assert ("key-1", 60) in limiter._windows
