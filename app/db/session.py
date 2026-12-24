from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def create_engine_and_sessionmaker(
    database_url: str,
    *,
    echo: bool = False,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create an async SQLAlchemy engine and session factory.

    Built via a factory rather than at module import time so tests and CLI
    tools can configure connections explicitly.
    """

    if not database_url or not database_url.strip():
        raise ValueError("database_url must not be empty.")

    engine = create_async_engine(
        database_url,
        echo=echo,
        pool_pre_ping=True,
    )
    session_factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    return engine, session_factory
