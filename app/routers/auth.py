"""Register / log in / log out (bcrypt, server-side sessions, CSRF, rate limits).

All URLs are open to anyone (anonymous visitors and logged-in users):

* ``GET  /auth/login``     login form (``templates/auth/login.html``); logged-in users are sent on
* ``POST /auth/login``     check e-mail + password, start a session, redirect to ``next`` or /dashboard
* ``GET  /auth/register``  sign-up form (``templates/auth/register.html``)
* ``POST /auth/register``  create the account and log it in
* ``POST /auth/logout``    end the session (the logout button in ``templates/base.html``)

Accounts and passwords: app/services/users.py. Sessions: ``login_user``/``logout_user`` in
app/decorators/auth.py, stored by app/services/auth_sessions.py.
"""

from __future__ import annotations

from typing import Annotated

from email_validator import EmailNotValidError, validate_email
from fastapi import APIRouter, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from app.core.config import get_settings
from app.core.errors import error_response
from app.core.rate_limit import hit_limit, limiter
from app.core.security import password_problems
from app.core.templating import render
from app.core.url_params import is_safe_redirect
from app.db.session import DbSession
from app.decorators.auth import OptionalUser, login_user, logout_user
from app.services.flash_messages import flash
from app.services.users import UserError, authenticate, create_user, normalize_email

router = APIRouter(prefix="/auth", tags=["auth"])


def _safe_next(target: str | None) -> str:
    """Only same-site relative paths are followed after login (no open redirects)."""
    return target if is_safe_redirect(target) else ""


@router.get("/login", response_class=HTMLResponse, name="login_page")
async def login_page(request: Request, user: OptionalUser, next: str | None = None) -> Response:
    """Login form. Users who are already logged in go straight to ``next`` or the dashboard."""
    if user is not None:
        return RedirectResponse(_safe_next(next) or request.app.url_path_for("dashboard"), status_code=303)
    return render("auth/login.html", {"title": "Log in", "next_url": _safe_next(next), "email": "", "errors": []})


@router.post("/login", response_class=HTMLResponse, name="login")
@limiter.limit(get_settings().RATE_LIMIT_LOGIN)  # per client IP
async def login(
    request: Request,
    db: DbSession,
    email: Annotated[str, Form(max_length=320)],
    password: Annotated[str, Form(max_length=1024)],
    next: Annotated[str, Form(max_length=2048)] = "",
) -> Response:
    """Log in with e-mail and password, then go to ``next`` or the dashboard."""
    # Second, independent limit per e-mail address: stops password guessing spread over
    # many IP addresses (botnets, IPv6 address rotation).
    if not hit_limit(get_settings().RATE_LIMIT_LOGIN_ACCOUNT, "login-account", normalize_email(email)):
        return error_response(request, 429, "Too many login attempts for this account. Try again later.",
                              headers={"Retry-After": "300"}, retry_after=300)
    user = await authenticate(db, email, password)
    if user is None:
        # One message for "unknown e-mail" and "wrong password": do not reveal which accounts exist.
        return render(
            "auth/login.html",
            {"title": "Log in", "next_url": _safe_next(next), "email": email,
             "errors": ["Invalid e-mail or password."]},
            status_code=400,
        )
    await login_user(request, db, user)
    # For the dashboard's "previous login" line (login_user() has just emptied the session).
    if user.previous_login_at is not None:
        request.session["previous_login_at"] = user.previous_login_at.isoformat()
    flash(request, "Welcome back!", "success")
    # 303 makes the browser follow with a GET (Post/Redirect/Get): reloading the next page
    # does not submit the form again. Every successful form post in this app ends like this.
    return RedirectResponse(_safe_next(next) or request.app.url_path_for("dashboard"), status_code=303)


@router.get("/register", response_class=HTMLResponse, name="register_page")
async def register_page() -> HTMLResponse:
    """Sign-up form."""
    return render("auth/register.html", {"title": "Sign up", "email": "", "errors": [],
                                         "min_length": get_settings().PASSWORD_MIN_LENGTH})


@router.post("/register", response_class=HTMLResponse, name="register")
@limiter.limit("10/hour")  # per client IP: slows down mass account creation
async def register(
    request: Request,
    db: DbSession,
    email: Annotated[str, Form(max_length=320)],
    password: Annotated[str, Form(max_length=1024)],
    password_confirm: Annotated[str, Form(max_length=1024)],
) -> Response:
    """Create an account and log it in."""
    # Collect every problem first, so the form is shown once with all of them.
    errors: list[str] = []
    try:
        validate_email(email, check_deliverability=False)  # friendly error message only
    except EmailNotValidError as exc:
        errors.append(str(exc))
    if password != password_confirm:
        errors.append("Passwords do not match.")
    errors.extend(password_problems(password))

    user = None
    if not errors:
        try:
            user = await create_user(db, email, password)  # normalises the address itself
        except UserError as exc:
            # Trade-off: "already exists" tells a visitor that the address has an account (the
            # login form hides that). Sign-up is limited to 10/hour per IP; hiding it completely
            # needs an e-mail confirmation flow that answers "check your inbox" either way.
            errors.append(str(exc))
    if errors or user is None:
        return render("auth/register.html", {"title": "Sign up", "email": email, "errors": errors,
                                             "min_length": get_settings().PASSWORD_MIN_LENGTH}, status_code=400)
    await login_user(request, db, user)
    flash(request, "Your account has been created.", "success")
    return RedirectResponse(request.app.url_path_for("dashboard"), status_code=303)


@router.post("/logout", name="logout")
async def logout(request: Request, db: DbSession) -> RedirectResponse:
    """Log out (the session is also ended on the server)."""
    # POST with a CSRF token (not a GET link): other websites cannot log users out.
    await logout_user(request, db)  # revokes the server-side session
    flash(request, "You have been logged out.", "info")
    return RedirectResponse(request.app.url_path_for("home"), status_code=303)
