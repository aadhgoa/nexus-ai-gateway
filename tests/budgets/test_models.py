from sqlalchemy import BigInteger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.budgets.ledger import BudgetLedger
from app.budgets.models import BudgetAccount, BudgetReservationRecord
from app.budgets.postgres_ledger import SqlAlchemyBudgetLedger
from app.db.base import Base


def test_budget_tables_use_bigint_and_register_in_metadata() -> None:
    assert "budget_accounts" in Base.metadata.tables
    assert "budget_reservations" in Base.metadata.tables
    assert isinstance(BudgetAccount.__table__.c.limit_micro_usd.type, BigInteger)
    assert isinstance(BudgetAccount.__table__.c.spent_micro_usd.type, BigInteger)
    assert isinstance(BudgetAccount.__table__.c.reserved_micro_usd.type, BigInteger)
    assert isinstance(
        BudgetReservationRecord.__table__.c.estimated_micro_usd.type,
        BigInteger,
    )
    assert isinstance(
        BudgetReservationRecord.__table__.c.actual_micro_usd.type,
        BigInteger,
    )


def test_sqlalchemy_budget_ledger_satisfies_protocol() -> None:
    def _check(factory: async_sessionmaker[AsyncSession]) -> BudgetLedger:
        return SqlAlchemyBudgetLedger(factory)

    assert callable(_check)
