import asyncio
from decimal import Decimal

import pytest

from app.budgets.exceptions import (
    BudgetExceededError,
    BudgetNotFoundError,
    IdempotencyConflictError,
    InvalidReservationStateError,
)
from app.budgets.ledger import InMemoryBudgetLedger
from app.budgets.schemas import (
    MICRO_USD_PER_USD,
    ReservationStatus,
    calculate_cost_micro_usd,
    usd_to_micro_usd,
)


def test_cost_calculations_use_micro_dollars_and_round_up() -> None:
    assert usd_to_micro_usd(Decimal("1.00")) == MICRO_USD_PER_USD
    # Fractional micro-dollar rounds up to 1, never down to 0.
    assert usd_to_micro_usd(Decimal("0.0000001")) == 1
    assert calculate_cost_micro_usd(0, Decimal("15.00")) == 0
    assert calculate_cost_micro_usd(1_000_000, Decimal("0.15")) == 150_000
    assert calculate_cost_micro_usd(1, Decimal("0.15")) == 1

    with pytest.raises(ValueError, match="finite and non-negative"):
        usd_to_micro_usd(Decimal("-0.01"))
    with pytest.raises(ValueError, match="finite and non-negative"):
        usd_to_micro_usd(Decimal("NaN"))
    with pytest.raises(ValueError, match="tokens must not be negative"):
        calculate_cost_micro_usd(-1, Decimal("1.00"))


@pytest.mark.asyncio
async def test_concurrent_reservations_never_overspend_budget() -> None:
    ledger = InMemoryBudgetLedger({"org-1": MICRO_USD_PER_USD})

    results = await asyncio.gather(
        *[
            ledger.reserve("org-1", 250_000, idempotency_key=f"req-{idx}")
            for idx in range(50)
        ],
        return_exceptions=True,
    )

    reserved = [item for item in results if not isinstance(item, BaseException)]
    rejected = [item for item in results if isinstance(item, BudgetExceededError)]

    assert len(reserved) == 4
    assert len(rejected) == 46

    snapshot = await ledger.get_snapshot("org-1")
    assert snapshot.reserved_micro_usd == MICRO_USD_PER_USD
    assert snapshot.spent_micro_usd == 0
    assert snapshot.available_micro_usd == 0


@pytest.mark.asyncio
async def test_reserve_is_idempotent_and_detects_conflicting_reuse() -> None:
    ledger = InMemoryBudgetLedger({"org-1": 1_000_000})

    first = await ledger.reserve("org-1", 300_000, idempotency_key="idem-1")
    second = await ledger.reserve("org-1", 300_000, idempotency_key="idem-1")

    assert first == second
    assert (await ledger.get_snapshot("org-1")).reserved_micro_usd == 300_000

    with pytest.raises(IdempotencyConflictError):
        await ledger.reserve("org-1", 400_000, idempotency_key="idem-1")


@pytest.mark.asyncio
async def test_commit_reconciles_actual_cost_and_is_idempotent() -> None:
    ledger = InMemoryBudgetLedger({"org-1": 1_000_000})

    res_under = await ledger.reserve("org-1", 400_000, idempotency_key="under")
    committed = await ledger.commit(res_under.reservation_id, 150_000)
    repeated = await ledger.commit(res_under.reservation_id, 150_000)

    assert committed.status is ReservationStatus.COMMITTED
    assert repeated == committed

    snap = await ledger.get_snapshot("org-1")
    assert snap.spent_micro_usd == 150_000
    assert snap.reserved_micro_usd == 0
    assert snap.available_micro_usd == 850_000

    # If actual spend exceeds estimate, ledger still records true spend.
    res_over = await ledger.reserve("org-1", 200_000, idempotency_key="over")
    await ledger.commit(res_over.reservation_id, 350_000)
    snap_after = await ledger.get_snapshot("org-1")
    assert snap_after.spent_micro_usd == 500_000
    assert snap_after.reserved_micro_usd == 0

    with pytest.raises(InvalidReservationStateError):
        await ledger.commit(res_under.reservation_id, 999_999)


@pytest.mark.asyncio
async def test_release_frees_reservation_on_known_failure_and_is_idempotent() -> None:
    ledger = InMemoryBudgetLedger({"org-1": 500_000})

    res = await ledger.reserve("org-1", 500_000, idempotency_key="failed-429")
    released = await ledger.release(res.reservation_id)
    repeated = await ledger.release(res.reservation_id)

    assert released.status is ReservationStatus.RELEASED
    assert repeated == released
    snap = await ledger.get_snapshot("org-1")
    assert snap.reserved_micro_usd == 0
    assert snap.available_micro_usd == 500_000

    with pytest.raises(InvalidReservationStateError):
        await ledger.commit(res.reservation_id, 100)


@pytest.mark.asyncio
async def test_pending_reconciliation_holds_funds_and_blocks_auto_release() -> None:
    ledger = InMemoryBudgetLedger({"org-1": 500_000})

    res = await ledger.reserve("org-1", 500_000, idempotency_key="timeout-1")
    pending = await ledger.mark_pending_reconciliation(
        res.reservation_id,
        reason="provider timeout",
    )

    assert pending.status is ReservationStatus.PENDING_RECONCILIATION
    assert pending.reason == "provider timeout"

    # Funds remain held so retries/timeouts cannot bypass the budget.
    with pytest.raises(BudgetExceededError):
        await ledger.reserve("org-1", 1, idempotency_key="retry-bypass")

    # Automatic release is refused on unknown outcomes.
    with pytest.raises(InvalidReservationStateError, match="pending reconciliation"):
        await ledger.release(res.reservation_id)

    # Later reconciliation can explicitly settle (commit or forced release).
    settled = await ledger.commit(res.reservation_id, 300_000)
    assert settled.status is ReservationStatus.COMMITTED
    snap = await ledger.get_snapshot("org-1")
    assert snap.spent_micro_usd == 300_000
    assert snap.reserved_micro_usd == 0

    # Forced release path after confirming unbilled.
    res2 = await ledger.reserve("org-1", 100_000, idempotency_key="timeout-2")
    await ledger.mark_pending_reconciliation(
        res2.reservation_id,
        reason="missing usage",
    )
    released = await ledger.release(res2.reservation_id, allow_pending=True)
    assert released.status is ReservationStatus.RELEASED


@pytest.mark.asyncio
async def test_unknown_account_and_reservation_raise_not_found() -> None:
    ledger = InMemoryBudgetLedger()

    with pytest.raises(BudgetNotFoundError):
        await ledger.reserve("missing", 100, idempotency_key="k1")

    with pytest.raises(BudgetNotFoundError):
        await ledger.commit("missing-res", 100)
