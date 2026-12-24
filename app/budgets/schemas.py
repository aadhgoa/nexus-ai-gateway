from decimal import ROUND_CEILING, Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

MICRO_USD_PER_USD = 1_000_000
_TOKENS_PER_MILLION = Decimal("1000000")


class ReservationStatus(StrEnum):
    """Lifecycle states for a two-phase budget reservation."""

    RESERVED = "reserved"
    COMMITTED = "committed"
    RELEASED = "released"
    PENDING_RECONCILIATION = "pending_reconciliation"


class BudgetSnapshot(BaseModel):
    """Read-only view of an account's budget counters in micro-dollars."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    account_id: str = Field(min_length=1)
    limit_micro_usd: int = Field(ge=0)
    spent_micro_usd: int = Field(ge=0)
    reserved_micro_usd: int = Field(ge=0)

    @property
    def available_micro_usd(self) -> int:
        """Remaining budget available for new reservations."""
        return max(
            0,
            self.limit_micro_usd - self.spent_micro_usd - self.reserved_micro_usd,
        )


class BudgetReservation(BaseModel):
    """Immutable snapshot of a single budget reservation record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reservation_id: str = Field(min_length=1)
    account_id: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1)
    estimated_micro_usd: int = Field(ge=0)
    actual_micro_usd: int | None = Field(default=None, ge=0)
    status: ReservationStatus
    reason: str | None = None


def usd_to_micro_usd(amount_usd: Decimal) -> int:
    """Convert a non-negative finite USD amount to integer micro-dollars.

    Always rounds up (``ROUND_CEILING``) so reservations and billed costs
    never silently under-account fractional micro-dollars.
    """

    if not amount_usd.is_finite() or amount_usd < 0:
        raise ValueError("USD amount must be finite and non-negative.")

    scaled = amount_usd * Decimal(MICRO_USD_PER_USD)
    return int(scaled.to_integral_value(rounding=ROUND_CEILING))


def calculate_cost_micro_usd(
    tokens: int,
    cost_per_1m_tokens: Decimal,
) -> int:
    """Compute exact token cost in integer micro-dollars, rounding up."""

    if tokens < 0:
        raise ValueError("tokens must not be negative.")
    if not cost_per_1m_tokens.is_finite() or cost_per_1m_tokens < 0:
        raise ValueError("cost_per_1m_tokens must be finite and non-negative.")

    cost_usd = (Decimal(tokens) / _TOKENS_PER_MILLION) * cost_per_1m_tokens
    return usd_to_micro_usd(cost_usd)
