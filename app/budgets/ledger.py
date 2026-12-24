import asyncio
import uuid
from dataclasses import dataclass
from typing import Protocol

from app.budgets.exceptions import (
    BudgetExceededError,
    BudgetNotFoundError,
    IdempotencyConflictError,
    InvalidReservationStateError,
)
from app.budgets.schemas import (
    BudgetReservation,
    BudgetSnapshot,
    ReservationStatus,
)


class BudgetLedger(Protocol):
    """Atomic two-phase budget reservation contract."""

    async def reserve(
        self,
        account_id: str,
        estimated_micro_usd: int,
        *,
        idempotency_key: str,
    ) -> BudgetReservation:
        """Atomically hold ``estimated_micro_usd`` against ``account_id``."""
        ...

    async def commit(
        self,
        reservation_id: str,
        actual_micro_usd: int,
    ) -> BudgetReservation:
        """Settle a reservation against actual provider usage."""
        ...

    async def release(
        self,
        reservation_id: str,
        *,
        allow_pending: bool = False,
    ) -> BudgetReservation:
        """Release a reservation after a known non-billed failure."""
        ...

    async def mark_pending_reconciliation(
        self,
        reservation_id: str,
        *,
        reason: str,
    ) -> BudgetReservation:
        """Keep funds reserved when the provider outcome is unknown."""
        ...


@dataclass(slots=True)
class _AccountState:
    limit_micro_usd: int
    spent_micro_usd: int = 0
    reserved_micro_usd: int = 0


@dataclass(slots=True)
class _ReservationState:
    reservation_id: str
    account_id: str
    idempotency_key: str
    estimated_micro_usd: int
    status: ReservationStatus = ReservationStatus.RESERVED
    actual_micro_usd: int | None = None
    reason: str | None = None

    def to_schema(self) -> BudgetReservation:
        return BudgetReservation(
            reservation_id=self.reservation_id,
            account_id=self.account_id,
            idempotency_key=self.idempotency_key,
            estimated_micro_usd=self.estimated_micro_usd,
            actual_micro_usd=self.actual_micro_usd,
            status=self.status,
            reason=self.reason,
        )


class InMemoryBudgetLedger:
    """Process-local atomic budget ledger for testing and single-node dev."""

    def __init__(self, initial_limits: dict[str, int] | None = None) -> None:
        self._lock = asyncio.Lock()
        self._accounts: dict[str, _AccountState] = {}
        self._reservations: dict[str, _ReservationState] = {}
        self._by_idempotency_key: dict[str, str] = {}

        if initial_limits is not None:
            for account_id, limit_micro_usd in initial_limits.items():
                if not account_id.strip():
                    raise ValueError("account_id must not be empty.")
                if limit_micro_usd < 0:
                    raise ValueError("limit_micro_usd must not be negative.")
                self._accounts[account_id] = _AccountState(
                    limit_micro_usd=limit_micro_usd
                )

    async def set_limit(self, account_id: str, limit_micro_usd: int) -> BudgetSnapshot:
        """Create or update an account's budget limit."""

        if not account_id.strip():
            raise ValueError("account_id must not be empty.")
        if limit_micro_usd < 0:
            raise ValueError("limit_micro_usd must not be negative.")

        async with self._lock:
            account = self._accounts.get(account_id)
            if account is None:
                account = _AccountState(limit_micro_usd=limit_micro_usd)
                self._accounts[account_id] = account
            else:
                account.limit_micro_usd = limit_micro_usd
            return self._snapshot(account_id, account)

    async def get_snapshot(self, account_id: str) -> BudgetSnapshot:
        """Return the current budget snapshot for ``account_id``."""

        async with self._lock:
            account = self._require_account(account_id)
            return self._snapshot(account_id, account)

    async def reserve(
        self,
        account_id: str,
        estimated_micro_usd: int,
        *,
        idempotency_key: str,
    ) -> BudgetReservation:
        if not account_id.strip():
            raise ValueError("account_id must not be empty.")
        if not idempotency_key.strip():
            raise ValueError("idempotency_key must not be empty.")
        if estimated_micro_usd < 0:
            raise ValueError("estimated_micro_usd must not be negative.")

        async with self._lock:
            existing_id = self._by_idempotency_key.get(idempotency_key)
            if existing_id is not None:
                existing = self._reservations[existing_id]
                if (
                    existing.account_id != account_id
                    or existing.estimated_micro_usd != estimated_micro_usd
                ):
                    raise IdempotencyConflictError(
                        "idempotency_key was already used with different parameters."
                    )
                return existing.to_schema()

            account = self._require_account(account_id)
            projected = (
                account.spent_micro_usd
                + account.reserved_micro_usd
                + estimated_micro_usd
            )
            if projected > account.limit_micro_usd:
                raise BudgetExceededError(
                    f"Insufficient budget for account '{account_id}'."
                )

            account.reserved_micro_usd += estimated_micro_usd
            reservation = _ReservationState(
                reservation_id=uuid.uuid4().hex,
                account_id=account_id,
                idempotency_key=idempotency_key,
                estimated_micro_usd=estimated_micro_usd,
            )
            self._reservations[reservation.reservation_id] = reservation
            self._by_idempotency_key[idempotency_key] = reservation.reservation_id
            return reservation.to_schema()

    async def commit(
        self,
        reservation_id: str,
        actual_micro_usd: int,
    ) -> BudgetReservation:
        if actual_micro_usd < 0:
            raise ValueError("actual_micro_usd must not be negative.")

        async with self._lock:
            reservation = self._require_reservation(reservation_id)
            if reservation.status is ReservationStatus.COMMITTED:
                if reservation.actual_micro_usd != actual_micro_usd:
                    raise InvalidReservationStateError(
                        "Reservation already committed with a different actual amount."
                    )
                return reservation.to_schema()

            if reservation.status not in (
                ReservationStatus.RESERVED,
                ReservationStatus.PENDING_RECONCILIATION,
            ):
                raise InvalidReservationStateError(
                    f"Cannot commit reservation in state '{reservation.status.value}'."
                )

            account = self._require_account(reservation.account_id)
            account.reserved_micro_usd -= reservation.estimated_micro_usd
            account.spent_micro_usd += actual_micro_usd
            reservation.actual_micro_usd = actual_micro_usd
            reservation.status = ReservationStatus.COMMITTED
            return reservation.to_schema()

    async def release(
        self,
        reservation_id: str,
        *,
        allow_pending: bool = False,
    ) -> BudgetReservation:
        async with self._lock:
            reservation = self._require_reservation(reservation_id)
            if reservation.status is ReservationStatus.RELEASED:
                return reservation.to_schema()

            if reservation.status is ReservationStatus.PENDING_RECONCILIATION:
                if not allow_pending:
                    raise InvalidReservationStateError(
                        "Cannot auto-release a reservation pending reconciliation."
                    )
            elif reservation.status is not ReservationStatus.RESERVED:
                raise InvalidReservationStateError(
                    f"Cannot release reservation in state '{reservation.status.value}'."
                )

            account = self._require_account(reservation.account_id)
            account.reserved_micro_usd -= reservation.estimated_micro_usd
            reservation.status = ReservationStatus.RELEASED
            return reservation.to_schema()

    async def mark_pending_reconciliation(
        self,
        reservation_id: str,
        *,
        reason: str,
    ) -> BudgetReservation:
        if not reason.strip():
            raise ValueError("reason must not be empty.")

        async with self._lock:
            reservation = self._require_reservation(reservation_id)
            if reservation.status is ReservationStatus.PENDING_RECONCILIATION:
                return reservation.to_schema()

            if reservation.status is not ReservationStatus.RESERVED:
                raise InvalidReservationStateError(
                    "Cannot mark reservation pending reconciliation from state "
                    f"'{reservation.status.value}'."
                )

            reservation.status = ReservationStatus.PENDING_RECONCILIATION
            reservation.reason = reason.strip()
            return reservation.to_schema()

    def _require_account(self, account_id: str) -> _AccountState:
        account = self._accounts.get(account_id)
        if account is None:
            raise BudgetNotFoundError(f"Budget account '{account_id}' not found.")
        return account

    def _require_reservation(self, reservation_id: str) -> _ReservationState:
        reservation = self._reservations.get(reservation_id)
        if reservation is None:
            raise BudgetNotFoundError(f"Reservation '{reservation_id}' not found.")
        return reservation

    @staticmethod
    def _snapshot(account_id: str, account: _AccountState) -> BudgetSnapshot:
        return BudgetSnapshot(
            account_id=account_id,
            limit_micro_usd=account.limit_micro_usd,
            spent_micro_usd=account.spent_micro_usd,
            reserved_micro_usd=account.reserved_micro_usd,
        )
