import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app.auth.dependencies import extract_bearer_token, require_api_key
from app.auth.exceptions import AuthenticationError
from app.auth.keys import generate_api_key
from app.auth.models import ApiKey, Organization
from app.auth.schemas import AuthenticatedApiKey
from app.auth.service import ApiKeyAuthService
from app.routing.schemas import ModelTier, RoutingStrategy

TEST_PEPPER = "p" * 32


class FakeApiKeyRepository:
    def __init__(self, records: dict[str, ApiKey]) -> None:
        self._records = records
        self.lookups: list[str] = []

    async def get_by_hash_with_organization(self, key_hash: str) -> ApiKey | None:
        self.lookups.append(key_hash)
        return self._records.get(key_hash)


def _make_record(
    *,
    key_prefix: str,
    key_hash: str,
    org_active: bool = True,
    is_active: bool = True,
    expires_at: datetime | None = None,
    revoked_at: datetime | None = None,
) -> ApiKey:
    org = Organization(id=uuid.uuid4(), name="Acme", is_active=org_active)
    return ApiKey(
        id=uuid.uuid4(),
        organization_id=org.id,
        organization=org,
        name="prod-key",
        key_prefix=key_prefix,
        key_hash=key_hash,
        is_active=is_active,
        expires_at=expires_at,
        revoked_at=revoked_at,
        extension_count=0,
        rate_limit_requests=100,
        rate_limit_window_seconds=60,
        routing_enabled=True,
        allowed_models=["gpt-4o-mini"],
        max_tier=int(ModelTier.MEDIUM),
        routing_strategy=RoutingStrategy.COST_OPTIMIZED.value,
    )


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("Bearer nxg_0123abcd_secret", "nxg_0123abcd_secret"),
        ("bearer nxg_0123abcd_secret", "nxg_0123abcd_secret"),
        (None, None),
        ("", None),
        ("Basic abc123", None),
        ("Bearer ", None),
        ("Bearer a b", None),
        ("Bearer  nxg_0123abcd_secret", None),
    ],
)
def test_extract_bearer_token(header: str | None, expected: str | None) -> None:
    assert extract_bearer_token(header) == expected


@pytest.mark.asyncio
async def test_authenticate_returns_immutable_context_for_valid_key() -> None:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    generated = generate_api_key(pepper=TEST_PEPPER)
    record = _make_record(
        key_prefix=generated.key_prefix,
        key_hash=generated.key_hash,
        expires_at=now + timedelta(days=7),
    )
    repo = FakeApiKeyRepository({record.key_hash: record})
    service = ApiKeyAuthService(repo, pepper=TEST_PEPPER, clock=lambda: now)

    context = await service.authenticate(generated.plaintext_key)

    assert context.api_key_id == record.id
    assert context.organization_id == record.organization_id
    assert context.key_prefix == generated.key_prefix
    assert context.rate_limit_requests == 100
    assert context.routing_policy.enabled is True
    assert context.routing_policy.max_tier is ModelTier.MEDIUM


@pytest.mark.asyncio
async def test_authenticate_rejects_malformed_key_without_db_lookup() -> None:
    repo = FakeApiKeyRepository({})
    service = ApiKeyAuthService(repo, pepper=TEST_PEPPER)

    with pytest.raises(AuthenticationError, match=r"^Invalid API key\.$"):
        await service.authenticate("not-a-valid-key")

    assert repo.lookups == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    ["missing", "inactive_key", "revoked", "expired", "inactive_org"],
)
async def test_authenticate_raises_uniform_error_for_all_denied_states(
    case: str,
) -> None:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    generated = generate_api_key(pepper=TEST_PEPPER)
    records: dict[str, ApiKey] = {}

    if case != "missing":
        record = _make_record(
            key_prefix=generated.key_prefix,
            key_hash=generated.key_hash,
            org_active=case != "inactive_org",
            is_active=case != "inactive_key",
            revoked_at=now - timedelta(seconds=1) if case == "revoked" else None,
            expires_at=now if case == "expired" else None,
        )
        records[record.key_hash] = record

    service = ApiKeyAuthService(
        FakeApiKeyRepository(records),
        pepper=TEST_PEPPER,
        clock=lambda: now,
    )

    with pytest.raises(AuthenticationError, match=r"^Invalid API key\.$"):
        await service.authenticate(generated.plaintext_key)


def test_require_api_key_dependency_maps_to_401_and_503() -> None:
    app = FastAPI()

    @app.get("/protected")
    async def protected(
        caller: Annotated[AuthenticatedApiKey, Depends(require_api_key)],
    ) -> dict[str, str]:
        return {"api_key_id": str(caller.api_key_id)}

    client = TestClient(app)

    # Unconfigured auth service fails closed with 503.
    unconfigured = client.get("/protected")
    assert unconfigured.status_code == 503

    # Configure service with one active key.
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    generated = generate_api_key(pepper=TEST_PEPPER)
    record = _make_record(
        key_prefix=generated.key_prefix,
        key_hash=generated.key_hash,
    )
    app.state.auth_service = ApiKeyAuthService(
        FakeApiKeyRepository({record.key_hash: record}),
        pepper=TEST_PEPPER,
        clock=lambda: now,
    )

    missing = client.get("/protected")
    assert missing.status_code == 401
    assert missing.headers["www-authenticate"] == "Bearer"

    allowed = client.get(
        "/protected",
        headers={"Authorization": f"Bearer {generated.plaintext_key}"},
    )
    assert allowed.status_code == 200
    assert allowed.json() == {"api_key_id": str(record.id)}
