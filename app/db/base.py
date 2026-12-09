"""Declarative base for all SQLAlchemy models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar

from sqlalchemy import DateTime, MetaData, func
from sqlalchemy.ext.asyncio import AsyncAttrs
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Deterministic constraint names make Alembic migrations reproducible.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(AsyncAttrs, DeclarativeBase):
    """Parent class of every model (``class Thing(Base)``); all tables share ``Base.metadata``,
    which ``create_all`` and Alembic autogenerate read.

    ``AsyncAttrs`` adds ``await obj.awaitable_attrs.<name>`` to load a lazy relationship or a
    deferred column in async code (plain attribute access cannot do I/O there).
    """

    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    # Fetch server-generated values (created_at/updated_at...) with RETURNING after INSERT
    # and UPDATE. Without it they are expired, and reading them in async code would need an
    # implicit lazy load, which raises MissingGreenlet.
    __mapper_args__: ClassVar[dict[str, Any]] = {"eager_defaults": True}


class TimestampMixin:
    """Adds timezone-aware ``created_at``/``updated_at`` columns: ``class Thing(TimestampMixin, Base)``.

    The database fills both on INSERT (``server_default``). ``updated_at`` is refreshed by
    SQLAlchemy on every ORM/Core UPDATE (``onupdate``); raw SQL updates leave it unchanged.
    """

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )
