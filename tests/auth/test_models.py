import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.auth.models import ApiKey
from app.db.base import Base
from app.routing.schemas import ModelTier, RoutingStrategy


def _make_key(
    *,
    expires_at: datetime | None = None,
    revoked_at: datetime | None = None,
    is_active: bool = True,
    extension_count: int = 0,
    routing_enabled: bool = False,
    allowed_models: list[str] | None = None,
    max_tier: int = int(ModelTier.LARGE),
    routing_strategy: str = RoutingStrategy.BALANCED.value,
) -> ApiKey:
    return ApiKey(
        organization_id=uuid.uuid4(),
        name="dev-key",
        key_prefix="nxg_0123abcd",
        key_hash="a" * 64,
        is_active=is_active,
        expires_at=expires_at,
        revoked_at=revoked_at,
        extension_count=extension_count,
        rate_limit_requests=60,
        rate_limit_window_seconds=60,
        routing_enabled=routing_enabled,
        allowed_models=allowed_models or [],
        max_tier=max_tier,
        routing_strategy=routing_strategy,
    )


def test_metadata_registers_organizations_and_api_keys_tables() -> None:
    assert "organizations" in Base.metadata.tables
    assert "api_keys" in Base.metadata.tables


def test_key_usability_checks_active_revoked_and_expiry() -> None:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)

    no_expiry = _make_key(expires_at=None)
    assert no_expiry.is_usable(now) is True

    active = _make_key(expires_at=now + timedelta(days=1))
    assert active.is_usable(now) is True

    at_expiry = _make_key(expires_at=now)
    assert at_expiry.is_expired(now) is True
    assert at_expiry.is_usable(now) is False

    inactive = _make_key(is_active=False)
    assert inactive.is_usable(now) is False

    revoked = _make_key(revoked_at=now - timedelta(minutes=1))
    assert revoked.is_usable(now) is False


def test_revoke_is_idempotent_and_preserves_original_timestamp() -> None:
    first_time = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    later_time = first_time + timedelta(hours=1)
    key = _make_key()

    key.revoke(first_time)
    key.revoke(later_time)

    assert key.is_active is False
    assert key.revoked_at == first_time


def test_extend_expiry_moves_deadline_forward_and_increments_count() -> None:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    old_expiry = now + timedelta(days=7)
    new_expiry = now + timedelta(days=30)
    key = _make_key(expires_at=old_expiry)

    key.extend_expiry(new_expiry, now=now, max_extensions=3)

    assert key.expires_at == new_expiry
    assert key.last_extended_at == now
    assert key.extension_count == 1


def test_extend_expiry_rejects_revoked_capped_past_or_shorter_dates() -> None:
    now = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)
    future = now + timedelta(days=10)

    revoked = _make_key(revoked_at=now)
    with pytest.raises(ValueError, match="revoked"):
        revoked.extend_expiry(future, now=now)

    capped = _make_key(extension_count=2)
    with pytest.raises(ValueError, match="maximum extension limit"):
        capped.extend_expiry(future, now=now, max_extensions=2)

    with pytest.raises(ValueError, match="in the future"):
        _make_key().extend_expiry(now, now=now)

    existing = _make_key(expires_at=future)
    with pytest.raises(ValueError, match="later than current expires_at"):
        existing.extend_expiry(future, now=now)


def test_rejects_timezone_naive_datetimes() -> None:
    naive = datetime(2026, 12, 24, 12, 0)
    aware = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)

    with pytest.raises(ValueError, match="timezone-aware"):
        _make_key(expires_at=aware).is_expired(naive)

    with pytest.raises(ValueError, match="timezone-aware"):
        _make_key().extend_expiry(naive, now=aware)


def test_to_routing_policy_reuses_strict_pydantic_validation() -> None:
    valid_key = _make_key(
        routing_enabled=True,
        allowed_models=["gpt-4o-mini", "gpt-4o"],
        max_tier=int(ModelTier.MEDIUM),
        routing_strategy=RoutingStrategy.COST_OPTIMIZED.value,
    )
    policy = valid_key.to_routing_policy()
    assert policy.enabled is True
    assert policy.allowed_models == frozenset({"gpt-4o-mini", "gpt-4o"})
    assert policy.max_tier is ModelTier.MEDIUM
    assert policy.strategy is RoutingStrategy.COST_OPTIMIZED

    corrupted_key = _make_key(routing_enabled=True, allowed_models=[])
    with pytest.raises(ValueError, match="allowed_models must not be empty"):
        corrupted_key.to_routing_policy()
