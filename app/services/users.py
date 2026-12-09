"""User accounts: registration and authentication (bcrypt)."""

from __future__ import annotations

import contextlib
import unicodedata
from datetime import UTC, datetime

from email_validator import EmailNotValidError, validate_email
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_password, needs_rehash, password_problems, verify_password
from app.models.user import User

__all__ = ["UserError", "authenticate", "create_user", "get_user", "get_user_by_email", "normalize_email"]


class UserError(ValueError):
    """Registration/authentication problem with a user-facing message."""


def normalize_email(email: str) -> str:
    """The one canonical form used for storing AND looking up e-mail addresses.

    NFC-normalised, IDNA domains decoded to Unicode (as email-validator does), lower-cased.
    Using the same function on both paths means "what you typed at sign-up" always logs in.
    """
    text = unicodedata.normalize("NFC", email.strip())
    with contextlib.suppress(EmailNotValidError):  # invalid addresses simply never match
        text = validate_email(text, check_deliverability=False).normalized
    return text.lower()


async def get_user(db: AsyncSession, user_id: int) -> User | None:
    return await db.get(User, user_id)


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    # Stored values are already normalised, so a plain equality uses the unique index.
    result = await db.execute(select(User).where(User.email == normalize_email(email)))
    return result.scalar_one_or_none()


async def create_user(db: AsyncSession, email: str, password: str) -> User:
    """Register an account (sign-up page, ``manage.py create-user``); raises :class:`UserError`.

    The e-mail is normalised, the password checked against the policy and bcrypt-hashed.
    """
    email = normalize_email(email)
    problems = password_problems(password)
    if problems:
        raise UserError(" ".join(problems))
    # A friendly early answer; the unique index (IntegrityError below) is what really prevents duplicates.
    if await get_user_by_email(db, email) is not None:
        raise UserError("An account with this e-mail already exists.")
    user = User(email=email, password_hash=await hash_password(password))
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:  # concurrent registration with the same e-mail
        await db.rollback()
        raise UserError("An account with this e-mail already exists.") from exc
    await db.refresh(user)
    return user


async def authenticate(db: AsyncSession, email: str, password: str) -> User | None:
    """Return the user when the credentials are valid (constant-ish time either way)."""
    user = await get_user_by_email(db, email)
    # Always run bcrypt, even for unknown e-mails (a dummy hash), so timing does not reveal accounts.
    ok = await verify_password(password, user.password_hash if user else None)
    if not ok or user is None or not user.is_active:
        return None
    if needs_rehash(user.password_hash):  # cost factor changed since the hash was made
        user.password_hash = await hash_password(password)
    user.previous_login_at = user.last_login_at  # shown on the dashboard (a surprise = check your account)
    user.last_login_at = datetime.now(UTC)
    await db.commit()
    return user
