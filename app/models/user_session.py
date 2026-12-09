"""Server-side login sessions.

The session cookie (signed by Starlette's SessionMiddleware) only carries a random token;
this table holds its SHA-256 hash, the owner and an absolute expiry. Deleting a row
revokes that login immediately - logout, "log out everywhere", deactivation - which a
cookie-only session cannot do.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base

__all__ = ["UserSession"]


class UserSession(Base):
    """One login of a user (one browser). Created by ``login_user``, checked on every request
    by ``get_current_user_optional`` (both in app/decorators/auth.py), deleted on logout.
    Expired rows are removed the next time the same user logs in (app/services/auth_sessions.py)."""

    __tablename__ = "user_sessions"

    # SHA-256 (hex) of the token in the cookie: a database leak reveals no usable tokens.
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    # CASCADE: deleting a user deletes all their sessions, which logs them out everywhere.
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    # No TimestampMixin: rows are never updated, so there is no updated_at.
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    # Absolute lifetime: re-signing the cookie never extends it.
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    # Browser User-Agent at login, cut to 255 characters. Informational only.
    user_agent: Mapped[str | None] = mapped_column(String(255), default=None)

    def __repr__(self) -> str:
        return f"<UserSession user_id={self.user_id} expires_at={self.expires_at:%Y-%m-%d %H:%M}>"
