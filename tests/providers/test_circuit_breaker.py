import pytest

from app.providers.circuit_breaker import CircuitBreakerRegistry, CircuitState


class FakeClock:
    def __init__(self, initial: float = 0.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError, match="Failure threshold"):
        CircuitBreakerRegistry(failure_threshold=0)

    with pytest.raises(ValueError, match="Recovery cooldown"):
        CircuitBreakerRegistry(recovery_cooldown_seconds=0)

    with pytest.raises(ValueError, match="Success threshold"):
        CircuitBreakerRegistry(success_threshold=0)


@pytest.mark.asyncio
async def test_opens_after_failure_threshold_and_isolates_deployments() -> None:
    clock = FakeClock()
    breakers = CircuitBreakerRegistry(
        failure_threshold=2,
        recovery_cooldown_seconds=30.0,
        clock=clock,
    )

    assert await breakers.acquire("dep-a") == (True, False)
    await breakers.record_failure("dep-a", is_probe=False)
    assert breakers.state("dep-a") is CircuitState.CLOSED

    await breakers.record_failure("dep-a", is_probe=False)
    assert breakers.state("dep-a") is CircuitState.OPEN
    assert await breakers.acquire("dep-a") == (False, False)

    # Other deployments remain unaffected.
    assert await breakers.acquire("dep-b") == (True, False)
    assert breakers.state("dep-b") is CircuitState.CLOSED


@pytest.mark.asyncio
async def test_half_open_allows_single_probe_and_closes_after_successes() -> None:
    clock = FakeClock()
    breakers = CircuitBreakerRegistry(
        failure_threshold=1,
        recovery_cooldown_seconds=10.0,
        success_threshold=2,
        clock=clock,
    )

    await breakers.record_failure("dep-a", is_probe=False)
    assert breakers.state("dep-a") is CircuitState.OPEN

    clock.advance(10.0)
    assert await breakers.acquire("dep-a") == (True, True)
    assert breakers.state("dep-a") is CircuitState.HALF_OPEN
    assert await breakers.acquire("dep-a") == (False, False)

    await breakers.record_success("dep-a", is_probe=True)
    assert breakers.state("dep-a") is CircuitState.HALF_OPEN

    assert await breakers.acquire("dep-a") == (True, True)
    await breakers.record_success("dep-a", is_probe=True)
    assert breakers.state("dep-a") is CircuitState.CLOSED


@pytest.mark.asyncio
async def test_failed_probe_reopens_circuit_and_release_probe_preserves_state() -> None:
    clock = FakeClock()
    breakers = CircuitBreakerRegistry(
        failure_threshold=1,
        recovery_cooldown_seconds=10.0,
        clock=clock,
    )

    await breakers.record_failure("dep-a", is_probe=False)
    clock.advance(10.0)

    assert await breakers.acquire("dep-a") == (True, True)
    await breakers.release_probe("dep-a")
    assert breakers.state("dep-a") is CircuitState.HALF_OPEN

    assert await breakers.acquire("dep-a") == (True, True)
    await breakers.record_failure("dep-a", is_probe=True)
    assert breakers.state("dep-a") is CircuitState.OPEN
    assert await breakers.acquire("dep-a") == (False, False)
