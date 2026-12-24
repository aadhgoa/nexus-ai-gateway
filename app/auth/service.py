from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.auth.exceptions import AuthenticationError
from app.auth.keys import hash_api_key, parse_api_key_prefix, verify_api_key
from app.auth.models import ApiKey
from app.auth.schemas import AuthenticatedApiKey

_UNIFORM_AUTH_ERROR = "Invalid API key."


def _utc_now() -> datetime:
    return datetime.now(UTC)


class ApiKeyRepository(Protocol):
    """Lookup contract for persisted API key records."""

    async def get_by_hash_with_organization(self, key_hash: str) -> ApiKey | None:
        """Fetch an API key and its owning organization by HMAC digest."""
        ...


class SqlAlchemyApiKeyRepository:
    """Async SQLAlchemy repository for API key lookups."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_hash_with_organization(self, key_hash: str) -> ApiKey | None:
        statement = (
            select(ApiKey)
            .options(selectinload(ApiKey.organization))
            .where(ApiKey.key_hash == key_hash)
        )
        result = await self._session.execute(statement)
        return result.scalar_one_or_none()


class ApiKeyAuthService:
    """Authenticates raw API keys into immutable caller contexts.

    Intentionally avoids updating ``last_used_at`` synchronously on every
    request to prevent database write amplification and row-lock contention.
    """

    def __init__(
        self,
        repository: ApiKeyRepository,
        *,
        pepper: str,
        clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        # Validate pepper strength eagerly at construction time.
        hash_api_key("startup-check", pepper=pepper)

        self._repository = repository
        self._pepper = pepper
        self._clock = clock

    async def authenticate(self, raw_key: str | None) -> AuthenticatedApiKey:
        """Validate a raw API key and return its authenticated context."""

        if not raw_key or parse_api_key_prefix(raw_key) is None:
            raise AuthenticationError(_UNIFORM_AUTH_ERROR)

        key_hash = hash_api_key(raw_key, pepper=self._pepper)
        api_key = await self._repository.get_by_hash_with_organization(key_hash)
        if api_key is None:
            raise AuthenticationError(_UNIFORM_AUTH_ERROR)

        if not verify_api_key(raw_key, api_key.key_hash, pepper=self._pepper):
            raise AuthenticationError(_UNIFORM_AUTH_ERROR)

        now = self._clock()
        if not api_key.organization.is_active or not api_key.is_usable(now):
            raise AuthenticationError(_UNIFORM_AUTH_ERROR)

        return AuthenticatedApiKey(
            api_key_id=api_key.id,
            organization_id=api_key.organization_id,
            key_prefix=api_key.key_prefix,
            rate_limit_requests=api_key.rate_limit_requests,
            rate_limit_window_seconds=api_key.rate_limit_window_seconds,
            routing_policy=api_key.to_routing_policy(),
        )
