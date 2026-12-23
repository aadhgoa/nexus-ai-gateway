from collections.abc import Sequence
from typing import Protocol

from app.rate_limiting.schemas import RateLimitDecision

SLIDING_WINDOW_SCRIPT = """
local key = KEYS[1]
local limit = tonumber(ARGV[1])
local window_seconds = tonumber(ARGV[2])

local time_result = redis.call("TIME")
local now = tonumber(time_result[1]) + (tonumber(time_result[2]) / 1000000)
local bucket_start = math.floor(now / window_seconds) * window_seconds

local values = redis.call(
    "HMGET",
    key,
    "bucket_start",
    "previous_count",
    "current_count"
)
local stored_bucket_start = tonumber(values[1])
local previous_count = tonumber(values[2]) or 0
local current_count = tonumber(values[3]) or 0

if stored_bucket_start == nil then
    stored_bucket_start = bucket_start
    previous_count = 0
    current_count = 0
elseif bucket_start > stored_bucket_start then
    local elapsed_buckets = math.floor(
        (bucket_start - stored_bucket_start) / window_seconds
    )
    if elapsed_buckets == 1 then
        previous_count = current_count
    else
        previous_count = 0
    end
    current_count = 0
    stored_bucket_start = bucket_start
end

local elapsed = math.max(0, now - stored_bucket_start)
local weight = (window_seconds - elapsed) / window_seconds
local estimated_usage = current_count + previous_count * weight

if estimated_usage + 1 > limit then
    local retry_after = math.max(1, math.ceil(window_seconds - elapsed))
    return {0, 0, retry_after}
end

current_count = current_count + 1
local remaining = math.max(0, math.floor(limit - estimated_usage - 1))

redis.call(
    "HSET",
    key,
    "bucket_start",
    stored_bucket_start,
    "previous_count",
    previous_count,
    "current_count",
    current_count
)
redis.call("EXPIRE", key, window_seconds * 2)

return {1, remaining, 0}
"""


class AsyncRateLimitScript(Protocol):
    """Callable contract returned by Redis script registration."""

    async def __call__(
        self,
        keys: Sequence[str],
        args: Sequence[int],
    ) -> Sequence[int]:
        """Execute the registered Lua script atomically."""
        ...


class RedisScriptClient(Protocol):
    """Minimal Redis client contract required for script registration."""

    def register_script(self, script: str) -> AsyncRateLimitScript:
        """Register a Lua script and return an executable handle."""
        ...


class RedisSlidingWindowCounter:
    """Distributed Redis sliding-window counter backed by an atomic Lua script."""

    def __init__(
        self,
        redis_client: RedisScriptClient,
        key_prefix: str = "rl",
    ) -> None:
        if not key_prefix.strip():
            raise ValueError("Redis key prefix must not be empty.")

        self._key_prefix = key_prefix.strip()
        self._script = redis_client.register_script(SLIDING_WINDOW_SCRIPT)

    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> RateLimitDecision:
        """Atomically evaluate and account for one request in Redis."""

        if not key.strip():
            raise ValueError("API key ID must not be empty.")

        if limit <= 0:
            raise ValueError("Rate limit must be greater than zero.")

        if window_seconds <= 0:
            raise ValueError("Window duration must be greater than zero.")

        redis_key = f"{self._key_prefix}:{key}:{window_seconds}"
        result = await self._script(
            keys=[redis_key],
            args=[limit, window_seconds],
        )

        if len(result) != 3:
            raise ValueError(
                f"Expected 3 values from Redis rate-limit script, got {len(result)}."
            )

        allowed_flag, remaining, retry_after = (
            int(result[0]),
            int(result[1]),
            int(result[2]),
        )

        if allowed_flag == 1:
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=remaining,
            )

        return RateLimitDecision(
            allowed=False,
            limit=limit,
            remaining=0,
            retry_after=retry_after,
        )
