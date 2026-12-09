"""Authentication: ``CurrentUser``/``OptionalUser`` dependencies and ``@login_required``.

Either style works::

    @router.get("/dashboard")
    async def dashboard(user: CurrentUser): ...

    @router.get("/settings")
    @login_required
    async def settings_page(): ...

Browsers that are not logged in are redirected to ``/auth/login?next=<path>``; API clients
(``Accept: application/json``) get a 401 JSON response.

Sessions are server-side (``app/services/auth_sessions.py``): the cookie carries a random
token, the database decides whether it is still valid, so logging out really ends the
session even if somebody copied the cookie.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable
from typing import Annotated, Any, TypeVar
from urllib.parse import urlsplit

from fastapi import Depends, Request
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException

from app.db.session import DbSession
from app.decorators._utils import with_extra_dependency
from app.models.user import User
from app.services.auth_sessions import SESSION_TOKEN_KEY, create_session, load_session_user, revoke_session

logger = logging.getLogger(__name__)

__all__ = ["CurrentUser", "LoginRequired", "OptionalUser", "get_current_user_optional",
           "login_required", "login_user", "logout_user", "require_user"]

F = TypeVar("F", bound=Callable[..., Any])


class LoginRequired(HTTPException):
    """401 that the error handler turns into a redirect to the login page for browsers."""

    def __init__(self, next_url: str = "/") -> None:
        super().__init__(status_code=401, detail="Authentication required")
        self.next_url = next_url


async def get_current_user_optional(request: Request, db: DbSession) -> User | None:
    """The logged-in user or ``None``. Runs once per request (it is also a global
    dependency, so templates can show who is logged in on every page)."""
    # scope["state"] is what request.state reads. The result is stored there for the rest of
    # the request: templates (current_user) and @login_required (request.state.user) use it.
    state = request.scope.setdefault("state", {})
    if "user" in state:
        return state["user"]
    session = request.scope.get("session")
    token = session.get(SESSION_TOKEN_KEY) if session else None
    user = None
    if token:
        try:
            user = await load_session_user(db, token)
            if user is None:
                session.clear()  # revoked, expired or deactivated
            # End the read transaction now: the endpoint may wait seconds on the LLM, ClamAV or
            # the embedding model, and must not hold a pooled DB connection meanwhile.
            await db.commit()
        except (SQLAlchemyError, OSError) as exc:
            # Database unreachable: serve this request as anonymous instead of a 500 on every
            # page, but keep the session - the user is logged in again once the database is back.
            logger.warning("could not check the session (%s); treating the request as anonymous", exc)
            with contextlib.suppress(SQLAlchemyError, OSError):
                await db.rollback()
            user = None
    elif session and session.get("user_id"):
        session.clear()  # cookie from before server-side sessions: start over
    state["user"] = user
    return user


async def require_user(request: Request,
                       user: Annotated[User | None, Depends(get_current_user_optional)]) -> User:
    """Dependency behind ``CurrentUser``: the logged-in user, or ``LoginRequired`` for
    anonymous visitors (handled in app/core/errors.py: redirect to the login page or 401 JSON)."""
    if user is None:
        if request.method in ("GET", "HEAD"):
            # Path + query only (never a full URL): the login page sends the user back here.
            target = request.url.path + (f"?{request.url.query}" if request.url.query else "")
        else:
            # A form post (e.g. "Delete" after the session expired) cannot be replayed by a
            # redirect - that would be a GET to a POST-only URL (405). Return to the page the
            # form was on instead.
            target = _same_site_referer(request)
        raise LoginRequired(next_url=target)
    return user


def _same_site_referer(request: Request) -> str:
    """Path + query of the ``Referer`` when it is a page of this site, else ``"/"``."""
    try:
        referer = urlsplit(request.headers.get("referer", ""))
    except ValueError:
        return "/"
    if referer.netloc and referer.netloc.lower() != request.headers.get("host", "").lower():
        return "/"
    path = referer.path or "/"
    return path + (f"?{referer.query}" if referer.query else "")


#: ``user: CurrentUser`` - the logged-in ``User``; anonymous visitors never reach the endpoint.
CurrentUser = Annotated[User, Depends(require_user)]
#: ``user: OptionalUser`` - the ``User`` or ``None``; the endpoint runs for everybody.
OptionalUser = Annotated[User | None, Depends(get_current_user_optional)]


def login_required(fn: F) -> F:
    """Decorator form of ``CurrentUser`` (the user is available as ``request.state.user``)."""
    # Adds a hidden keyword-only parameter so FastAPI runs require_user first (app/decorators/_utils.py).
    return with_extra_dependency(fn, "_login_required_user", Depends(require_user))  # type: ignore[return-value]


async def login_user(request: Request, db: Any, user: User) -> None:
    """Start a fresh, server-side session for ``user``.

    The old session contents (including the CSRF secret) are discarded, which prevents
    session fixation. ``user_id``/``user_email`` are kept in the cookie for display and
    per-user rate limits only - authorization always checks the server-side session.
    """
    token = await create_session(db, user, user_agent=request.headers.get("user-agent"))
    request.session.clear()
    request.session[SESSION_TOKEN_KEY] = token
    request.session["user_id"] = user.id
    request.session["user_email"] = user.email
    request.scope.setdefault("state", {})["user"] = user  # the rest of this request sees the new user


async def logout_user(request: Request, db: Any) -> None:
    """Revoke the server-side session and clear the cookie."""
    token = request.session.get(SESSION_TOKEN_KEY)
    if token:
        await revoke_session(db, token)
    request.session.clear()
    request.scope.setdefault("state", {})["user"] = None  # the rest of this request is anonymous
