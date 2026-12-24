import uuid
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.budgets.exceptions import (
    BudgetExceededError,
    BudgetNotFoundError,
    IdempotencyConflictError,
    InvalidReservationStateError,
)
from app.budgets.models import BudgetAccount, BudgetReservationRecord
from app.budgets.schemas import BudgetReservation, ReservationStatus


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _to_schema(record: BudgetReservationRecord) -> BudgetReservation:
    return BudgetReservation(
        reservation_id=record.reservation_id,
        account_id=record.account_id,
        idempotency_key=record.idempotency_key,
        estimated_micro_usd=record.estimated_micro_usd,
        actual_micro_usd=record.actual_micro_usd,
        status=ReservationStatus(record.status),
        reason=record.reason,
    )


def _validate_idempotent_match(
    record: BudgetReservationRecord,
    account_id: str,
    estimated_micro_usd: int,
) -> BudgetReservation:
    if (
        record.account_id != account_id
        or record.estimated_micro_usd != estimated_micro_usd
    ):
        raise IdempotencyConflictError(
            "idempotency_key was already used with different parameters."
        )
    return _to_schema(record)


class SqlAlchemyBudgetLedger:
    """PostgreSQL-backed atomic two-phase budget ledger.

    Uses a single conditional ``UPDATE`` for reservations and ``SELECT ... FOR
    UPDATE`` row locks during settlement so concurrent gateway replicas can
    never overspend or double-settle a reservation.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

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

        async with self._session_factory() as session:
            existing = await self._get_by_idempotency_key(session, idempotency_key)
            if existing is not None:
                return _validate_idempotent_match(
                    existing,
                    account_id,
                    estimated_micro_usd,
                )

            now = _utc_now()
            update_stmt = (
                update(BudgetAccount)
                .where(
                    BudgetAccount.account_id == account_id,
                    BudgetAccount.spent_micro_usd
                    + BudgetAccount.reserved_micro_usd
                    + estimated_micro_usd
                    <= BudgetAccount.limit_micro_usd,
                )
                .values(
                    reserved_micro_usd=(
                        BudgetAccount.reserved_micro_usd + estimated_micro_usd
                    ),
                    updated_at=now,
                )
                .returning(BudgetAccount.account_id)
            )
            updated_id = (await session.execute(update_stmt)).scalar_one_or_none()
            if updated_id is None:
                exists_stmt = select(BudgetAccount.account_id).where(
                    BudgetAccount.account_id == account_id
                )
                exists = (await session.execute(exists_stmt)).scalar_one_or_none()
                if exists is None:
                    raise BudgetNotFoundError(
                        f"Budget account '{account_id}' not found."
                    )
                raise BudgetExceededError(
                    f"Insufficient budget for account '{account_id}'."
                )

            record = BudgetReservationRecord(
                reservation_id=uuid.uuid4().hex,
                account_id=account_id,
                idempotency_key=idempotency_key,
                estimated_micro_usd=estimated_micro_usd,
                status=ReservationStatus.RESERVED.value,
                created_at=now,
                updated_at=now,
            )
            session.add(record)

            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                concurrent = await self._get_by_idempotency_key(
                    session,
                    idempotency_key,
                )
                if concurrent is None:
                    raise
                return _validate_idempotent_match(
                    concurrent,
                    account_id,
                    estimated_micro_usd,
                )

            return _to_schema(record)

    async def commit(
        self,
        reservation_id: str,
        actual_micro_usd: int,
    ) -> BudgetReservation:
        if actual_micro_usd < 0:
            raise ValueError("actual_micro_usd must not be negative.")

        async with self._session_factory() as session:
            record = await self._lock_reservation(session, reservation_id)
            status = ReservationStatus(record.status)

            if status is ReservationStatus.COMMITTED:
                if record.actual_micro_usd != actual_micro_usd:
                    raise InvalidReservationStateError(
                        "Reservation already committed with a different actual amount."
                    )
                return _to_schema(record)

            if status not in (
                ReservationStatus.RESERVED,
                ReservationStatus.PENDING_RECONCILIATION,
            ):
                raise InvalidReservationStateError(
                    f"Cannot commit reservation in state '{status.value}'."
                )

            now = _utc_now()
            await session.execute(
                update(BudgetAccount)
                .where(BudgetAccount.account_id == record.account_id)
                .values(
                    reserved_micro_usd=(
                        BudgetAccount.reserved_micro_usd - record.estimated_micro_usd
                    ),
                    spent_micro_usd=BudgetAccount.spent_micro_usd + actual_micro_usd,
                    updated_at=now,
                )
            )
            record.actual_micro_usd = actual_micro_usd
            record.status = ReservationStatus.COMMITTED.value
            record.updated_at = now
            await session.commit()
            return _to_schema(record)

    async def release(
        self,
        reservation_id: str,
        *,
        allow_pending: bool = False,
    ) -> BudgetReservation:
        async with self._session_factory() as session:
            record = await self._lock_reservation(session, reservation_id)
            status = ReservationStatus(record.status)

            if status is ReservationStatus.RELEASED:
                return _to_schema(record)

            if status is ReservationStatus.PENDING_RECONCILIATION:
                if not allow_pending:
                    raise InvalidReservationStateError(
                        "Cannot auto-release a reservation pending reconciliation."
                    )
            elif status is not ReservationStatus.RESERVED:
                raise InvalidReservationStateError(
                    f"Cannot release reservation in state '{status.value}'."
                )

            now = _utc_now()
            await session.execute(
                update(BudgetAccount)
                .where(BudgetAccount.account_id == record.account_id)
                .values(
                    reserved_micro_usd=(
                        BudgetAccount.reserved_micro_usd - record.estimated_micro_usd
                    ),
                    updated_at=now,
                )
            )
            record.status = ReservationStatus.RELEASED.value
            record.updated_at = now
            await session.commit()
            return _to_schema(record)

    async def mark_pending_reconciliation(
        self,
        reservation_id: str,
        *,
        reason: str,
    ) -> BudgetReservation:
        if not reason.strip():
            raise ValueError("reason must not be empty.")

        async with self._session_factory() as session:
            record = await self._lock_reservation(session, reservation_id)
            status = ReservationStatus(record.status)

            if status is ReservationStatus.PENDING_RECONCILIATION:
                return _to_schema(record)

            if status is not ReservationStatus.RESERVED:
                raise InvalidReservationStateError(
                    "Cannot mark reservation pending reconciliation from state "
                    f"'{status.value}'."
                )

            record.status = ReservationStatus.PENDING_RECONCILIATION.value
            record.reason = reason.strip()[:255]
            record.updated_at = _utc_now()
            await session.commit()
            return _to_schema(record)

    @staticmethod
    async def _get_by_idempotency_key(
        session: AsyncSession,
        idempotency_key: str,
    ) -> BudgetReservationRecord | None:
        statement = select(BudgetReservationRecord).where(
            BudgetReservationRecord.idempotency_key == idempotency_key
        )
        return (await session.execute(statement)).scalar_one_or_none()

    @staticmethod
    async def _lock_reservation(
        session: AsyncSession,
        reservation_id: str,
    ) -> BudgetReservationRecord:
        statement = (
            select(BudgetReservationRecord)
            .where(BudgetReservationRecord.reservation_id == reservation_id)
            .with_for_update()
        )
        record = (await session.execute(statement)).scalar_one_or_none()
        if record is None:
            raise BudgetNotFoundError(f"Reservation '{reservation_id}' not found.")
        return record
