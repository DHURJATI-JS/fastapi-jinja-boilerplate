"""Password hashing with bcrypt.

* Hashing/verification runs in a worker thread (bcrypt is deliberately slow and would
  otherwise block the event loop for ~0.2s per call at the default 12 rounds).
* bcrypt only uses the first 72 bytes of a password (and bcrypt>=5 raises for longer
  input), so passwords are validated to be <= 72 UTF-8 bytes instead of being silently
  truncated.
* :func:`verify_password` performs a dummy check when the user does not exist so the
  response time does not reveal which e-mail addresses are registered.

Used by ``app/services/users.py`` (sign-up, login, re-hashing when BCRYPT_ROUNDS changes)
and by the sign-up form in ``app/routers/auth.py`` (:func:`password_problems`).
"""

from __future__ import annotations

import re
from functools import lru_cache

import bcrypt
from starlette.concurrency import run_in_threadpool

from app.core.config import get_settings

BCRYPT_MAX_BYTES = 72
# A bcrypt hash such as "$2b$12$<53 chars of salt + hash>"; group 1 captures the cost (12).
_HASH_RE = re.compile(r"^\$2[abxy]?\$(\d{2})\$[./A-Za-z0-9]{53}$")


class PasswordPolicyError(ValueError):
    """The password does not satisfy the password policy."""


def password_problems(password: str, *, min_length: int | None = None) -> list[str]:
    """Human readable reasons why ``password`` is not acceptable (empty list = OK)."""
    min_length = min_length if min_length is not None else get_settings().PASSWORD_MIN_LENGTH
    problems: list[str] = []
    if len(password) < min_length:
        problems.append(f"Password must be at least {min_length} characters long.")
    if len(password.encode("utf-8")) > BCRYPT_MAX_BYTES:
        problems.append(f"Password must be at most {BCRYPT_MAX_BYTES} bytes long.")
    if "\x00" in password:
        problems.append("Password must not contain NUL characters.")
    if password and password.strip() == "":
        problems.append("Password must not be only whitespace.")
    return problems


def _encode(password: str) -> bytes:
    """UTF-8 bytes for bcrypt. Enforces the byte rules of :func:`password_problems` (at most 72
    bytes, no NUL) once more, as a last line of defence."""
    data = password.encode("utf-8")
    if len(data) > BCRYPT_MAX_BYTES:
        raise PasswordPolicyError(f"password longer than {BCRYPT_MAX_BYTES} bytes")
    if b"\x00" in data:
        raise PasswordPolicyError("password contains a NUL byte")
    return data


def hash_password_sync(password: str, rounds: int | None = None) -> str:
    """Blocking bcrypt hash (async code uses :func:`hash_password`)."""
    rounds = rounds or get_settings().BCRYPT_ROUNDS
    return bcrypt.hashpw(_encode(password), bcrypt.gensalt(rounds=rounds)).decode("ascii")


def verify_password_sync(password: str, hashed: str) -> bool:
    """Blocking check; returns False (never raises) for a wrong password or a malformed hash."""
    try:
        data = _encode(password)
        return bcrypt.checkpw(data, hashed.encode("ascii"))
    except (ValueError, TypeError, UnicodeEncodeError):
        return False


def hash_rounds(hashed: str) -> int | None:
    """The cost factor stored in a bcrypt hash, or ``None`` if ``hashed`` is not a bcrypt hash."""
    match = _HASH_RE.match(hashed or "")
    return int(match.group(1)) if match else None


def needs_rehash(hashed: str, rounds: int | None = None) -> bool:
    """True when ``hashed`` was made with a different cost than configured now."""
    return hash_rounds(hashed) != (rounds or get_settings().BCRYPT_ROUNDS)


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    """A real hash at the configured cost, made once on first use, to check against when the
    account does not exist."""
    return hash_password_sync("dummy-password-for-timing", get_settings().BCRYPT_ROUNDS)


async def hash_password(password: str) -> str:
    """Hash ``password`` in a worker thread (bcrypt blocks for ~0.2 s at 12 rounds)."""
    return await run_in_threadpool(hash_password_sync, password)


async def verify_password(password: str, hashed: str | None) -> bool:
    """Check ``password`` against ``hashed`` in a worker thread. ``hashed=None`` (unknown
    account) still costs one bcrypt check, then returns False."""
    if not hashed:
        # Same cost as a real check, so response time does not reveal unknown accounts.
        # The dummy hash itself is computed inside the worker thread (not on the event loop).
        await run_in_threadpool(lambda: verify_password_sync(password, _dummy_hash()))
        return False
    return await run_in_threadpool(verify_password_sync, password, hashed)
