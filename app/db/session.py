"""Async engine + session factory and the ``DbSession`` FastAPI dependency."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import Depends
from sqlalchemy import event, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings, get_settings

# One engine (= connection pool) and one session factory per process. init_engine() creates
# them from the app lifespan; get_engine()/get_sessionmaker() create them on first use in
# scripts and tests that never run the lifespan.
_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def build_engine(url: str, *, echo: bool = False, pool_size: int = 10, max_overflow: int = 20) -> AsyncEngine:
    """Backend-aware engine factory (PostgreSQL/asyncpg in production, SQLite for tests)."""
    parsed = make_url(url)
    if parsed.get_backend_name() == "sqlite":
        engine = create_async_engine(parsed, echo=echo)

        @event.listens_for(engine.sync_engine, "connect")
        def _sqlite_on_connect(dbapi_connection: Any, _record: Any) -> None:
            # Let SQLAlchemy emit BEGIN itself (fixes SAVEPOINTs) and enforce foreign keys.
            dbapi_connection.isolation_level = None
            cursor = dbapi_connection.cursor()
            # Off by default in SQLite: ON DELETE CASCADE / SET NULL would silently do nothing.
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        @event.listens_for(engine.sync_engine, "begin")
        def _sqlite_on_begin(conn: Any) -> None:
            # The driver no longer starts transactions (isolation_level = None above).
            conn.exec_driver_sql("BEGIN")

        return engine

    return create_async_engine(
        parsed,
        echo=echo,
        pool_pre_ping=True,  # transparently replaces connections killed server-side
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_recycle=1800,  # replace connections after 30 min (proxies/firewalls may drop long-lived ones)
        pool_timeout=30,  # seconds to wait for a free pooled connection before raising
        # asyncpg-specific options (another PostgreSQL driver would need different ones):
        # application_name shows up in pg_stat_activity; JIT compilation only pays off for
        # long analytical queries and adds latency to short ones; command_timeout is the
        # per-query limit in seconds.
        connect_args={
            "server_settings": {"application_name": "fastapi-jinja-boilerplate", "jit": "off"},
            "command_timeout": 60,
        },
    )


def init_engine(settings: Settings | None = None) -> AsyncEngine:
    """(Re)create the global engine from ``DATABASE_URL``."""
    global _engine, _sessionmaker
    settings = settings or get_settings()
    _engine = build_engine(settings.DATABASE_URL, echo=settings.DB_ECHO,
                           pool_size=settings.DB_POOL_SIZE, max_overflow=settings.DB_MAX_OVERFLOW)
    # expire_on_commit=False: objects stay readable after commit (reloading an expired
    # attribute would need implicit I/O, which async code cannot do: MissingGreenlet).
    # autoflush=False: pending changes reach the database on flush()/commit() only, not
    # automatically before every query.
    _sessionmaker = async_sessionmaker(_engine, expire_on_commit=False, autoflush=False)
    return _engine


def get_engine() -> AsyncEngine:
    """The process-wide engine, created from the settings on first use if needed."""
    return _engine if _engine is not None else init_engine()


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """The process-wide session factory: ``get_sessionmaker()()`` opens a new ``AsyncSession``."""
    if _sessionmaker is None:
        init_engine()
    assert _sessionmaker is not None
    return _sessionmaker


async def dispose_engine() -> None:
    """Close every pooled connection and forget the engine (app shutdown, tests, manage.py).
    The next ``get_engine()`` builds a new one."""
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _sessionmaker = None


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: one session per request, rolled back on errors.

    Endpoints commit explicitly (``await db.commit()``); changes that were never committed
    are discarded when the session closes.
    """
    async with get_sessionmaker()() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


#: ``async def endpoint(db: DbSession): ...`` - scope="function" closes the session right
#: after the endpoint returns (before the response is sent), so a failing commit is a 500
#: instead of a silently lost write. FastAPI caches dependencies per request, so the endpoint and
#: the global user dependency (app/decorators/auth.py) share this one session.
DbSession = Annotated[AsyncSession, Depends(get_db, scope="function")]
