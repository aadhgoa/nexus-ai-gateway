from datetime import UTC, datetime

from sqlalchemy import BigInteger, CheckConstraint, DateTime, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.budgets.schemas import ReservationStatus
from app.db.base import Base


def _utc_now() -> datetime:
    return datetime.now(UTC)


class BudgetAccount(Base):
    """Persisted budget counters stored in integer micro-dollars."""

    __tablename__ = "budget_accounts"
    __table_args__ = (
        CheckConstraint("limit_micro_usd >= 0", name="limit_non_negative"),
        CheckConstraint("spent_micro_usd >= 0", name="spent_non_negative"),
        CheckConstraint("reserved_micro_usd >= 0", name="reserved_non_negative"),
    )

    account_id: Mapped[str] = mapped_column(String(120), primary_key=True)
    limit_micro_usd: Mapped[int] = mapped_column(BigInteger, nullable=False)
    spent_micro_usd: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)
    reserved_micro_usd: Mapped[int] = mapped_column(
        BigInteger,
        default=0,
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


class BudgetReservationRecord(Base):
    """Persisted two-phase budget reservation and reconciliation record."""

    __tablename__ = "budget_reservations"
    __table_args__ = (
        CheckConstraint("estimated_micro_usd >= 0", name="estimated_non_negative"),
        CheckConstraint(
            "actual_micro_usd IS NULL OR actual_micro_usd >= 0",
            name="actual_non_negative",
        ),
        CheckConstraint(
            "status IN ('reserved', 'committed', 'released', 'pending_reconciliation')",
            name="status_valid",
        ),
    )

    reservation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    account_id: Mapped[str] = mapped_column(
        String(120),
        ForeignKey("budget_accounts.account_id", ondelete="RESTRICT"),
        index=True,
        nullable=False,
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(255),
        unique=True,
        index=True,
        nullable=False,
    )
    estimated_micro_usd: Mapped[int] = mapped_column(BigInteger, nullable=False)
    actual_micro_usd: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    status: Mapped[str] = mapped_column(
        String(32),
        default=ReservationStatus.RESERVED.value,
        nullable=False,
    )
    reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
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
