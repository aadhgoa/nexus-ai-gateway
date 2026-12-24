import asyncio
import os
import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from redis.asyncio import Redis

from app.rate_limiting.algorithms.redis_sliding_window import (
    RedisSlidingWindowCounter,
)

TEST_REDIS_URL = os.getenv("NEXUS_TEST_REDIS_URL")

pytestmark = pytest.mark.skipif(
    not TEST_REDIS_URL,
    reason="Set NEXUS_TEST_REDIS_URL to run live Redis Lua integration tests.",
)


@pytest_asyncio.fixture
async def redis_client() -> AsyncIterator[Redis]:
    assert TEST_REDIS_URL is not None
    client: Redis = Redis.from_url(TEST_REDIS_URL, decode_responses=False)
    try:
        yield client
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_redis_lua_enforces_limit_sets_ttl_and_is_atomic(
    redis_client: Redis,
) -> None:
    prefix = f"nexus_test_{uuid.uuid4().hex}"
    api_key_id = "key-atomic"
    window_seconds = 60
    redis_key = f"{prefix}:{api_key_id}:{window_seconds}"

    limiter = RedisSlidingWindowCounter(redis_client, key_prefix=prefix)
    try:
        decisions = await asyncio.gather(
            *[
                limiter.check_rate_limit(api_key_id, 5, window_seconds)
                for _ in range(25)
            ]
        )

        allowed = [decision for decision in decisions if decision.allowed]
        rejected = [decision for decision in decisions if not decision.allowed]

        assert len(allowed) == 5
        assert len(rejected) == 20
        assert all(
            decision.retry_after is not None and decision.retry_after >= 1
            for decision in rejected
        )

        ttl = await redis_client.ttl(redis_key)
        assert window_seconds < ttl <= window_seconds * 2
    finally:
        await redis_client.delete(redis_key)
