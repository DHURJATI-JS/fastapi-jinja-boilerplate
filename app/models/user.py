"""User accounts (table ``users``).

Accounts are created and passwords checked in ``app/services/users.py``; logins become
server-side sessions (``app/models/user_session.py``, ``app/services/auth_sessions.py``).
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, String, true
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin

__all__ = ["User"]


class User(TimestampMixin, Base):
    """One registered account: an e-mail address and a bcrypt password hash."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Stored normalised (normalize_email in app/services/users.py), so a lookup is a plain
    # equality on the unique index.
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    # bcrypt hash (app/core/security.py), never the password itself.
    password_hash: Mapped[str] = mapped_column(String(255))
    # False blocks the account: no new logins, and existing sessions stop working on the next
    # request. default= is used by ORM inserts, server_default= gives the column a database DEFAULT.
    is_active: Mapped[bool] = mapped_column(default=True, server_default=true())
    # Set by authenticate() on each password login; None until then (sign-up does not set it).
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=None)

    # Not a column (no annotation, so SQLAlchemy ignores it): authenticate() puts the login
    # before the current one here, so the dashboard can show "previous login".
    previous_login_at = None

    def __repr__(self) -> str:
        return f"<User id={self.id} email={self.email!r}>"
