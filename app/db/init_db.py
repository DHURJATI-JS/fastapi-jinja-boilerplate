"""Database bootstrap helpers (extension + optional create_all) and health check."""

from __future__ import annotations

import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from app.core.autoload import autoload
from app.db.base import Base
from app.db.session import get_engine

logger = logging.getLogger(__name__)


def load_models() -> None:
    """Import every module in app/models so Base.metadata knows every table."""
    autoload(["app.models"])


async def ensure_extensions(conn: AsyncConnection) -> None:
    """Install pgvector on PostgreSQL (the ``documents.embedding`` column needs it); a no-op on
    other databases. The first run needs a superuser (see the initial migration)."""
    if conn.dialect.name == "postgresql":
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))


async def create_all(engine: AsyncEngine | None = None) -> None:
    """Create the pgvector extension and any missing tables (no migrations needed).

    Existing tables are never altered: schema changes need an Alembic migration. Used by
    ``DB_AUTO_CREATE`` (app lifespan) and ``python manage.py init-db --create-all``.
    """
    load_models()  # callers such as manage.py may not have imported the models yet
    engine = engine or get_engine()
    async with engine.begin() as conn:
        await ensure_extensions(conn)
        await conn.run_sync(Base.metadata.create_all)
    logger.info("database tables ensured (%d tables)", len(Base.metadata.tables))


async def check_database(engine: AsyncEngine | None = None) -> bool:
    """True when the database answers ``SELECT 1``. Never raises (used by app/services/health.py)."""
    engine = engine or get_engine()
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:  # noqa: BLE001 - health checks must not raise
        logger.warning("database check failed: %s", exc)
        return False
