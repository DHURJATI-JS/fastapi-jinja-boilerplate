"""Server-side sessions: created on login, validated on every request, revoked on logout.

Only a random token travels in the (signed) cookie; the database stores its SHA-256 hash
with an absolute expiry (``SESSION_MAX_AGE``). See ``app/models/user_session.py``.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.models.user import User
from app.models.user_session import UserSession

__all__ = ["SESSION_TOKEN_KEY", "create_session", "load_session_user", "revoke_all_sessions", "revoke_session"]

#: Key of the token inside the cookie session dict.
SESSION_TOKEN_KEY = "sid"  # noqa: S105 - the name of a dict key, not a secret


def _digest(token: str) -> str:
    """SHA-256 hex of a token: the only form the database stores (``UserSession.id``).

    A fast hash is enough here, unlike for passwords: the token is 32 random bytes, so there is
    nothing to brute-force.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _aware(value: datetime) -> datetime:
    # SQLite gives naive datetimes back (stored as UTC); PostgreSQL gives aware ones.
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


async def create_session(db: AsyncSession, user: User, *, user_agent: str | None = None) -> str:
    """Store a new session for ``user`` and return the token to put in the cookie.

    Called by ``login_user()`` in app/decorators/auth.py (log-in and sign-up).
    """
    now = datetime.now(UTC)
    # Housekeeping: drop every expired session (all users) while we are here, so rows of users
    # who never come back do not pile up. Cheap: expires_at is indexed.
    await db.execute(delete(UserSession).where(UserSession.expires_at < now))
    token = secrets.token_urlsafe(32)  # 32 random bytes (256 bits) as URL-safe text
    db.add(UserSession(
        id=_digest(token),
        user_id=user.id,
        expires_at=now + timedelta(seconds=get_settings().SESSION_MAX_AGE),
        user_agent=(user_agent or "")[:255] or None,  # fits the String(255) column; "" is stored as NULL
    ))
    await db.commit()
    return token


async def load_session_user(db: AsyncSession, token: str) -> User | None:
    """The active user owning ``token``, or ``None`` (unknown, revoked or expired).

    Runs on every request, via ``get_current_user_optional()`` in app/decorators/auth.py.
    """
    row = (await db.execute(
        select(UserSession, User).join(User, User.id == UserSession.user_id).where(UserSession.id == _digest(token))
    )).first()
    if row is None:
        return None
    session_row, user = row
    # Expired rows are only ignored here; create_session() deletes them at the user's next login.
    if _aware(session_row.expires_at) <= datetime.now(UTC) or not user.is_active:
        return None
    return user


async def revoke_session(db: AsyncSession, token: str) -> None:
    """Delete the session of ``token`` (logout, via ``logout_user()``); unknown tokens are ignored."""
    await db.execute(delete(UserSession).where(UserSession.id == _digest(token)))
    await db.commit()


async def revoke_all_sessions(db: AsyncSession, user_id: int) -> int:
    """Log a user out everywhere (e.g. after a password change); returns the count."""
    result = await db.execute(delete(UserSession).where(UserSession.user_id == user_id))
    await db.commit()
    return result.rowcount or 0
