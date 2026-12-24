import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.routing.schemas import ApiKeyRoutingPolicy, ModelTier, RoutingStrategy

DEFAULT_MAX_KEY_EXTENSIONS = 5


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _ensure_aware(value: datetime, field_name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")


class Organization(Base):
    """Tenant boundary owning API keys, policies, and usage budgets."""

    __tablename__ = "organizations"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(String(120), unique=True, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        nullable=False,
    )

    api_keys: Mapped[list["ApiKey"]] = relationship(back_populates="organization")


class ApiKey(Base):
    """Persisted API key record storing only a keyed digest and policy."""

    __tablename__ = "api_keys"
    __table_args__ = (
        CheckConstraint("extension_count >= 0", name="extension_count_non_negative"),
        CheckConstraint("rate_limit_requests > 0", name="rate_limit_requests_positive"),
        CheckConstraint(
            "rate_limit_window_seconds > 0",
            name="rate_limit_window_positive",
        ),
        CheckConstraint("max_tier IN (1, 2, 3)", name="max_tier_valid"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("organizations.id", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    key_prefix: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    key_hash: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        index=True,
        nullable=False,
    )

    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    last_extended_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    extension_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    rate_limit_requests: Mapped[int] = mapped_column(
        Integer,
        default=60,
        nullable=False,
    )
    rate_limit_window_seconds: Mapped[int] = mapped_column(
        Integer,
        default=60,
        nullable=False,
    )

    routing_enabled: Mapped[bool] = mapped_column(
        Boolean, default=False, nullable=False
    )
    allowed_models: Mapped[list[str]] = mapped_column(
        JSON().with_variant(JSONB(), "postgresql"),
        default=list,
        nullable=False,
    )
    max_tier: Mapped[int] = mapped_column(
        Integer,
        default=int(ModelTier.LARGE),
        nullable=False,
    )
    routing_strategy: Mapped[str] = mapped_column(
        String(32),
        default=RoutingStrategy.BALANCED.value,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utc_now,
        onupdate=_utc_now,
        nullable=False,
    )

    organization: Mapped[Organization] = relationship(back_populates="api_keys")

    def is_expired(self, now: datetime) -> bool:
        """Return ``True`` if the key has passed its expiry timestamp."""

        _ensure_aware(now, "now")
        if self.expires_at is None:
            return False
        _ensure_aware(self.expires_at, "expires_at")
        return now >= self.expires_at

    def is_usable(self, now: datetime) -> bool:
        """Return ``True`` when the key is active, unrevoked, and unexpired."""

        return self.is_active and self.revoked_at is None and not self.is_expired(now)

    def revoke(self, now: datetime) -> None:
        """Soft-revoke the key while preserving audit and billing history."""

        _ensure_aware(now, "now")
        self.is_active = False
        if self.revoked_at is None:
            self.revoked_at = now

    def extend_expiry(
        self,
        new_expires_at: datetime,
        *,
        now: datetime,
        max_extensions: int = DEFAULT_MAX_KEY_EXTENSIONS,
    ) -> None:
        """Extend the key's expiry forward while enforcing rotation bounds."""

        _ensure_aware(now, "now")
        _ensure_aware(new_expires_at, "new_expires_at")

        if max_extensions <= 0:
            raise ValueError("max_extensions must be greater than zero.")
        if self.revoked_at is not None:
            raise ValueError("Cannot extend a revoked API key.")
        if self.extension_count >= max_extensions:
            raise ValueError("API key has reached its maximum extension limit.")
        if new_expires_at <= now:
            raise ValueError("new_expires_at must be in the future.")
        if self.expires_at is not None:
            _ensure_aware(self.expires_at, "expires_at")
            if new_expires_at <= self.expires_at:
                raise ValueError(
                    "new_expires_at must be later than current expires_at."
                )

        self.expires_at = new_expires_at
        self.last_extended_at = now
        self.extension_count += 1

    def to_routing_policy(self) -> ApiKeyRoutingPolicy:
        """Convert persisted routing columns into a validated policy object."""

        return ApiKeyRoutingPolicy(
            enabled=self.routing_enabled,
            allowed_models=frozenset(self.allowed_models),
            max_tier=ModelTier(self.max_tier),
            strategy=RoutingStrategy(self.routing_strategy),
        )
