"""Create budget_accounts and budget_reservations tables.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-24 20:50:00+05:30
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "budget_accounts",
        sa.Column("account_id", sa.String(length=120), nullable=False),
        sa.Column("limit_micro_usd", sa.BigInteger(), nullable=False),
        sa.Column("spent_micro_usd", sa.BigInteger(), nullable=False),
        sa.Column("reserved_micro_usd", sa.BigInteger(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("limit_micro_usd >= 0", name="limit_non_negative"),
        sa.CheckConstraint("spent_micro_usd >= 0", name="spent_non_negative"),
        sa.CheckConstraint("reserved_micro_usd >= 0", name="reserved_non_negative"),
        sa.PrimaryKeyConstraint("account_id", name="pk_budget_accounts"),
    )

    op.create_table(
        "budget_reservations",
        sa.Column("reservation_id", sa.String(length=64), nullable=False),
        sa.Column("account_id", sa.String(length=120), nullable=False),
        sa.Column("idempotency_key", sa.String(length=255), nullable=False),
        sa.Column("estimated_micro_usd", sa.BigInteger(), nullable=False),
        sa.Column("actual_micro_usd", sa.BigInteger(), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("reason", sa.String(length=255), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "estimated_micro_usd >= 0",
            name="estimated_non_negative",
        ),
        sa.CheckConstraint(
            "actual_micro_usd IS NULL OR actual_micro_usd >= 0",
            name="actual_non_negative",
        ),
        sa.CheckConstraint(
            "status IN ('reserved', 'committed', 'released', 'pending_reconciliation')",
            name="status_valid",
        ),
        sa.ForeignKeyConstraint(
            ["account_id"],
            ["budget_accounts.account_id"],
            name="fk_budget_reservations_account_id_budget_accounts",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("reservation_id", name="pk_budget_reservations"),
    )
    op.create_index(
        "ix_budget_reservations_account_id",
        "budget_reservations",
        ["account_id"],
        unique=False,
    )
    op.create_index(
        "ix_budget_reservations_idempotency_key",
        "budget_reservations",
        ["idempotency_key"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_budget_reservations_idempotency_key",
        table_name="budget_reservations",
    )
    op.drop_index(
        "ix_budget_reservations_account_id",
        table_name="budget_reservations",
    )
    op.drop_table("budget_reservations")
    op.drop_table("budget_accounts")
