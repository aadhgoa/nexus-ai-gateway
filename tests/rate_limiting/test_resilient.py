import asyncio

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from app.rate_limiting.exceptions import RateLimiterCapacityError
from app.rate_limiting.resilient import LimiterMode, ResilientRateLimiter
from app.rate_limiting.schemas import RateLimitDecision


class FakeClock:
    """Controllable monotonic clock for deterministic state-machine tests."""

    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class StubLimiter:
    """Configurable test double implementing the RateLimiter protocol."""

    def __init__(
        self,
        *,
        error: BaseException | None = None,
        gate: asyncio.Event | None = None,
        started: asyncio.Event | None = None,
    ) -> None:
        self.error = error
        self.gate = gate
        self.started = started
        self.calls: list[tuple[str, int, int]] = []

    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        self.calls.append((key, limit, window_seconds))
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.error is not None:
            raise self.error
        return RateLimitDecision(
            allowed=True,
            limit=limit,
            remaining=max(0, limit - 1),
        )


def assert_mode(limiter: ResilientRateLimiter, expected: LimiterMode) -> None:
    assert limiter.mode is expected


@pytest.mark.parametrize("ratio", [0.0, -0.5, 1.1])
def test_rejects_invalid_fallback_ratio(ratio: float) -> None:
    with pytest.raises(ValueError, match=r"Fallback limit ratio must be in \(0, 1\]\."):
        ResilientRateLimiter(StubLimiter(), StubLimiter(), fallback_limit_ratio=ratio)


def test_rejects_invalid_configuration() -> None:
    with pytest.raises(
        ValueError, match=r"Failure threshold must be greater than zero\."
    ):
        ResilientRateLimiter(StubLimiter(), StubLimiter(), failure_threshold=0)

    with pytest.raises(
        ValueError, match=r"Recovery cooldown must be greater than zero\."
    ):
        ResilientRateLimiter(StubLimiter(), StubLimiter(), recovery_cooldown_seconds=0)

    with pytest.raises(
        ValueError,
        match=r"Recovery success threshold must be greater than zero\.",
    ):
        ResilientRateLimiter(StubLimiter(), StubLimiter(), recovery_success_threshold=0)

    with pytest.raises(ValueError, match=r"Failure exceptions must not be empty\."):
        ResilientRateLimiter(StubLimiter(), StubLimiter(), failure_exceptions=())


@pytest.mark.asyncio
async def test_uses_primary_when_normal() -> None:
    primary = StubLimiter()
    fallback = StubLimiter()
    limiter = ResilientRateLimiter(primary, fallback, clock=FakeClock())

    decision = await limiter.check_rate_limit("key-1", 100, 60)

    assert decision.allowed is True
    assert decision.limit == 100
    assert_mode(limiter, LimiterMode.NORMAL)
    assert primary.calls == [("key-1", 100, 60)]
    assert fallback.calls == []


@pytest.mark.asyncio
async def test_invalid_inputs_do_not_call_limiters_or_degrade() -> None:
    primary = StubLimiter()
    fallback = StubLimiter()
    limiter = ResilientRateLimiter(primary, fallback, failure_threshold=1)

    with pytest.raises(ValueError, match=r"API key ID must not be empty\."):
        await limiter.check_rate_limit("  ", 10, 60)

    assert_mode(limiter, LimiterMode.NORMAL)
    assert primary.calls == []
    assert fallback.calls == []


@pytest.mark.asyncio
async def test_transitions_to_degraded_and_skips_primary_during_cooldown() -> None:
    clock = FakeClock()
    primary = StubLimiter(error=RedisConnectionError("down"))
    fallback = StubLimiter()
    limiter = ResilientRateLimiter(
        primary,
        fallback,
        fallback_limit_ratio=0.25,
        failure_threshold=2,
        recovery_cooldown_seconds=30.0,
        clock=clock,
    )

    first = await limiter.check_rate_limit("key-1", 100, 60)
    assert first.limit == 25
    assert_mode(limiter, LimiterMode.NORMAL)

    second = await limiter.check_rate_limit("key-1", 100, 60)
    assert second.limit == 25
    assert_mode(limiter, LimiterMode.DEGRADED)
    assert len(primary.calls) == 2

    clock.advance(29.9)
    third = await limiter.check_rate_limit("key-1", 100, 60)
    assert third.limit == 25
    assert len(primary.calls) == 2
    assert len(fallback.calls) == 3


@pytest.mark.asyncio
async def test_allows_only_one_probe_at_a_time_when_recovering() -> None:
    clock = FakeClock()
    started = asyncio.Event()
    gate = asyncio.Event()
    primary = StubLimiter(error=RedisConnectionError("down"))
    fallback = StubLimiter()
    limiter = ResilientRateLimiter(
        primary,
        fallback,
        failure_threshold=1,
        recovery_cooldown_seconds=10.0,
        recovery_success_threshold=2,
        clock=clock,
    )

    await limiter.check_rate_limit("key-1", 100, 60)
    assert_mode(limiter, LimiterMode.DEGRADED)

    clock.advance(10.0)
    primary.error = None
    primary.started = started
    primary.gate = gate

    probe_task = asyncio.create_task(limiter.check_rate_limit("key-1", 100, 60))
    await started.wait()
    assert_mode(limiter, LimiterMode.RECOVERING)

    concurrent = await limiter.check_rate_limit("key-2", 100, 60)
    assert concurrent.limit == 25
    assert len(primary.calls) == 2

    gate.set()
    probe_decision = await probe_task
    assert probe_decision.limit == 100
    assert_mode(limiter, LimiterMode.RECOVERING)


@pytest.mark.asyncio
async def test_recovers_to_normal_after_consecutive_probe_successes() -> None:
    clock = FakeClock()
    primary = StubLimiter(error=RedisConnectionError("down"))
    fallback = StubLimiter()
    limiter = ResilientRateLimiter(
        primary,
        fallback,
        failure_threshold=1,
        recovery_cooldown_seconds=10.0,
        recovery_success_threshold=2,
        clock=clock,
    )

    await limiter.check_rate_limit("key-1", 100, 60)
    clock.advance(10.0)
    primary.error = None

    await limiter.check_rate_limit("key-1", 100, 60)
    assert_mode(limiter, LimiterMode.RECOVERING)

    await limiter.check_rate_limit("key-1", 100, 60)
    assert_mode(limiter, LimiterMode.NORMAL)


@pytest.mark.asyncio
async def test_failed_probe_returns_to_degraded_with_fresh_cooldown() -> None:
    clock = FakeClock()
    primary = StubLimiter(error=RedisConnectionError("down"))
    fallback = StubLimiter()
    limiter = ResilientRateLimiter(
        primary,
        fallback,
        failure_threshold=1,
        recovery_cooldown_seconds=10.0,
        clock=clock,
    )

    await limiter.check_rate_limit("key-1", 100, 60)
    clock.advance(10.0)
    await limiter.check_rate_limit("key-1", 100, 60)

    assert_mode(limiter, LimiterMode.DEGRADED)
    assert len(primary.calls) == 2

    clock.advance(9.0)
    await limiter.check_rate_limit("key-1", 100, 60)
    assert len(primary.calls) == 2


@pytest.mark.asyncio
async def test_cancelled_probe_releases_probe_slot() -> None:
    clock = FakeClock()
    started = asyncio.Event()
    gate = asyncio.Event()
    primary = StubLimiter(error=RedisConnectionError("down"))
    fallback = StubLimiter()
    limiter = ResilientRateLimiter(
        primary,
        fallback,
        failure_threshold=1,
        recovery_cooldown_seconds=10.0,
        recovery_success_threshold=1,
        clock=clock,
    )

    await limiter.check_rate_limit("key-1", 100, 60)
    clock.advance(10.0)

    primary.error = None
    primary.started = started
    primary.gate = gate

    probe_task = asyncio.create_task(limiter.check_rate_limit("key-1", 100, 60))
    await started.wait()
    probe_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await probe_task

    primary.started = None
    primary.gate = None
    decision = await limiter.check_rate_limit("key-1", 100, 60)
    assert decision.limit == 100
    assert_mode(limiter, LimiterMode.NORMAL)


@pytest.mark.asyncio
async def test_propagates_fallback_capacity_error_and_clamps_minimum_limit() -> None:
    primary = StubLimiter(error=TimeoutError("timed out"))
    fallback = StubLimiter(error=RateLimiterCapacityError("full"))
    limiter = ResilientRateLimiter(
        primary,
        fallback,
        fallback_limit_ratio=0.1,
        failure_threshold=1,
    )

    with pytest.raises(RateLimiterCapacityError, match="full"):
        await limiter.check_rate_limit("key-1", 1, 60)

    assert fallback.calls == [("key-1", 1, 60)]
