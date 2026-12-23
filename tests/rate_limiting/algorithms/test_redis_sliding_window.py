from collections.abc import Sequence

import pytest

from app.rate_limiting.algorithms.redis_sliding_window import (
    SLIDING_WINDOW_SCRIPT,
    RedisSlidingWindowCounter,
)


class FakeAsyncScript:
    """Test double that records script calls and returns a canned response."""

    def __init__(
        self,
        response: Sequence[int] = (1, 0, 0),
        error: Exception | None = None,
    ) -> None:
        self.response = response
        self.error = error
        self.calls: list[tuple[list[str], list[int]]] = []

    async def __call__(
        self,
        keys: Sequence[str],
        args: Sequence[int],
    ) -> Sequence[int]:
        self.calls.append((list(keys), list(args)))
        if self.error is not None:
            raise self.error
        return self.response


class FakeRedisClient:
    """Test double supporting Redis script registration."""

    def __init__(self, script: FakeAsyncScript) -> None:
        self.script = script
        self.registered_script: str | None = None

    def register_script(self, script: str) -> FakeAsyncScript:
        self.registered_script = script
        return self.script


def test_registers_sliding_window_lua_script() -> None:
    client = FakeRedisClient(FakeAsyncScript())

    RedisSlidingWindowCounter(client)

    assert client.registered_script == SLIDING_WINDOW_SCRIPT


@pytest.mark.parametrize("invalid_prefix", ["", "   "])
def test_rejects_empty_key_prefix(invalid_prefix: str) -> None:
    client = FakeRedisClient(FakeAsyncScript())

    with pytest.raises(ValueError, match=r"Redis key prefix must not be empty\."):
        RedisSlidingWindowCounter(client, key_prefix=invalid_prefix)


@pytest.mark.asyncio
async def test_maps_allowed_script_response_and_formats_single_hash_key() -> None:
    script = FakeAsyncScript(response=(1, 9, 0))
    client = FakeRedisClient(script)
    limiter = RedisSlidingWindowCounter(client, key_prefix="nexus_rl")

    decision = await limiter.check_rate_limit("key-123", 10, 60)

    assert decision.allowed is True
    assert decision.limit == 10
    assert decision.remaining == 9
    assert decision.retry_after is None
    assert script.calls == [(["nexus_rl:key-123:60"], [10, 60])]


@pytest.mark.asyncio
async def test_maps_rejected_script_response() -> None:
    script = FakeAsyncScript(response=(0, 0, 17))
    client = FakeRedisClient(script)
    limiter = RedisSlidingWindowCounter(client)

    decision = await limiter.check_rate_limit("key-123", 10, 60)

    assert decision.allowed is False
    assert decision.limit == 10
    assert decision.remaining == 0
    assert decision.retry_after == 17


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "limit", "window_seconds", "message"),
    [
        ("", 10, 60, r"API key ID must not be empty\."),
        ("   ", 10, 60, r"API key ID must not be empty\."),
        ("key-1", 0, 60, r"Rate limit must be greater than zero\."),
        ("key-1", -1, 60, r"Rate limit must be greater than zero\."),
        ("key-1", 10, 0, r"Window duration must be greater than zero\."),
        ("key-1", 10, -5, r"Window duration must be greater than zero\."),
    ],
)
async def test_validates_inputs_before_calling_redis(
    key: str,
    limit: int,
    window_seconds: int,
    message: str,
) -> None:
    script = FakeAsyncScript()
    client = FakeRedisClient(script)
    limiter = RedisSlidingWindowCounter(client)

    with pytest.raises(ValueError, match=message):
        await limiter.check_rate_limit(key, limit, window_seconds)

    assert script.calls == []


@pytest.mark.asyncio
async def test_rejects_malformed_script_response() -> None:
    script = FakeAsyncScript(response=(1, 5))
    client = FakeRedisClient(script)
    limiter = RedisSlidingWindowCounter(client)

    with pytest.raises(ValueError, match=r"Expected 3 values from Redis"):
        await limiter.check_rate_limit("key-1", 10, 60)


@pytest.mark.asyncio
async def test_propagates_redis_errors() -> None:
    script = FakeAsyncScript(error=RuntimeError("Redis unavailable"))
    client = FakeRedisClient(script)
    limiter = RedisSlidingWindowCounter(client)

    with pytest.raises(RuntimeError, match="Redis unavailable"):
        await limiter.check_rate_limit("key-1", 10, 60)
