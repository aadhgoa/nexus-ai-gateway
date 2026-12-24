import asyncio
from logging.config import fileConfig

from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

from alembic import context
from app.auth import models as auth_models  # noqa: F401
from app.budgets import models as budget_models  # noqa: F401
from app.core.config import get_settings
from app.db.base import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_database_url(*, required: bool) -> str | None:
    configured = config.get_main_option("sqlalchemy.url")
    if configured:
        return configured

    url = get_settings().DATABASE_URL
    if required and not url:
        raise RuntimeError(
            "DATABASE_URL must be configured before running online migrations."
        )
    return url


def run_migrations_offline() -> None:
    """Emit SQL migrations without opening a live database connection."""

    url = _get_database_url(required=False) or "postgresql+asyncpg://"
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
        compare_server_default=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    """Run migrations against an async PostgreSQL connection."""

    database_url = _get_database_url(required=True)
    if database_url is None:
        raise RuntimeError("DATABASE_URL is required.")

    connectable = create_async_engine(
        database_url,
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
