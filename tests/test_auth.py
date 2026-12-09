"""Authentication end to end: registration, login, logout, sessions and password hashing.

Every test drives the real app (``client`` fixture) through its HTML forms, including the
CSRF token, and inspects the database through the app's own session factory on the
app's event loop (``client.portal``).

Speed note: ``/dashboard`` pings the LLM gateway (a dead port in tests, ~2 s on Windows),
so logged-in state is checked with the cheap protected page ``/ai/chat`` instead.
"""

from __future__ import annotations

import html
import re
import unicodedata
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import bcrypt
import pytest
from fastapi.testclient import TestClient
from markupsafe import escape
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import security
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.models.user import User
from tests.conftest import CSRF_FIELD_RE, get_csrf, register

T = TypeVar("T")

PASSWORD = "correct horse battery"  # the conftest register() default
LOGOUT_FORM = 'action="/auth/logout"'
PROTECTED_PAGE = "/ai/chat"  # cheap page behind CurrentUser
INVALID_CREDENTIALS = "Invalid e-mail or password."
GRINNING = "\N{GRINNING FACE}"  # 4 UTF-8 bytes

_ERRORS_RE = re.compile(r'role="alert">\s*<ul class="plain">(.*?)</ul>', re.S)
_ITEM_RE = re.compile(r"<li>(.*?)</li>", re.S)


# ------------------------------------------------------------------ helpers
def unique_email(tag: str = "auth") -> str:
    return f"{tag}-{uuid.uuid4().hex[:12]}@example.com"


def form_errors(page: str) -> list[str]:
    """The (unescaped) messages of the form error box, ``[]`` when there is none."""
    match = _ERRORS_RE.search(page)
    return [html.unescape(item) for item in _ITEM_RE.findall(match.group(1))] if match else []


def session_cookie_name() -> str:
    return get_settings().session_cookie_name


def run_db(client: TestClient, fn: Callable[[AsyncSession], Awaitable[T]]) -> T:
    """Run ``fn(session)`` on the app's event loop with the app's session factory."""
    assert client.portal is not None, "use the client inside its `with` block (lifespan running)"

    async def runner() -> T:
        async with get_sessionmaker()() as session:
            return await fn(session)

    return client.portal.call(runner)


def fetch_user(client: TestClient, email: str) -> User | None:
    async def query(session: AsyncSession) -> User | None:
        result = await session.execute(select(User).where(func.lower(User.email) == email.strip().lower()))
        return result.scalar_one_or_none()

    return run_db(client, query)


def count_users(client: TestClient, email: str) -> int:
    async def query(session: AsyncSession) -> int:
        return await session.scalar(
            select(func.count()).select_from(User).where(func.lower(User.email) == email.strip().lower()))

    return run_db(client, query)


def update_user(client: TestClient, email: str, **values: Any) -> None:
    async def query(session: AsyncSession) -> None:
        await session.execute(update(User).where(func.lower(User.email) == email.lower()).values(**values))
        await session.commit()

    run_db(client, query)


def is_logged_in(client: TestClient) -> bool:
    response = client.get(PROTECTED_PAGE, follow_redirects=False)
    assert response.status_code in (200, 303), response.text[:300]
    return response.status_code == 200


def post_register(client: TestClient, email: str, password: str = PASSWORD, confirm: str | None = None):
    token = get_csrf(client, "/auth/register")
    return client.post("/auth/register", data={
        "email": email,
        "password": password,
        "password_confirm": password if confirm is None else confirm,
        "csrf_token": token,
    }, follow_redirects=False)


def post_login(client: TestClient, email: str, password: str, *, next_url: str | None = None,
               token: str | None = None, headers: dict[str, str] | None = None):
    """POST the login form (anonymous clients only: GET /auth/login redirects logged-in users)."""
    token = token if token is not None else get_csrf(client, "/auth/login")
    data = {"email": email, "password": password, "csrf_token": token}
    if next_url is not None:
        data["next"] = next_url
    return client.post("/auth/login", data=data, headers=headers, follow_redirects=False)


def post_logout(client: TestClient, token: str):
    return client.post("/auth/logout", data={"csrf_token": token}, follow_redirects=False)


@pytest.fixture
def account(client: TestClient) -> tuple[str, str]:
    """A registered user and its password; the client is anonymous again afterwards."""
    email = register(client, unique_email("acct"), PASSWORD)
    client.cookies.clear()
    return email, PASSWORD


# ------------------------------------------------------------- registration
def test_register_success_logs_in_and_stores_a_bcrypt_hash(client):
    email = unique_email("Reg-Mixed").replace("example.com", "Example.COM")
    token = get_csrf(client, "/auth/register")
    pre_login_cookie = client.cookies.get(session_cookie_name())

    response = client.post("/auth/register", data={
        "email": email, "password": PASSWORD, "password_confirm": PASSWORD, "csrf_token": token,
    }, follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard"
    set_cookie = response.headers.get("set-cookie", "")
    assert set_cookie.startswith(f"{session_cookie_name()}=")
    assert "httponly" in set_cookie.lower()
    assert "samesite=lax" in set_cookie.lower()
    session_cookie = client.cookies.get(session_cookie_name())
    assert session_cookie and session_cookie != pre_login_cookie  # fresh session after sign-up

    user = fetch_user(client, email)
    assert user is not None
    assert user.email == email.lower()  # normalised: domain and local part lower-cased
    assert user.is_active is True
    rounds = get_settings().BCRYPT_ROUNDS
    assert user.password_hash.startswith(f"$2b${rounds:02d}$")
    assert security.hash_rounds(user.password_hash) == rounds
    assert PASSWORD not in user.password_hash
    assert bcrypt.checkpw(PASSWORD.encode(), user.password_hash.encode())

    page = client.get(PROTECTED_PAGE, follow_redirects=False)
    assert page.status_code == 200
    assert "Your account has been created." in page.text
    assert LOGOUT_FORM in page.text


def test_register_duplicate_email_is_rejected_case_insensitively(client):
    email = unique_email("dup")
    assert post_register(client, email).status_code == 303
    client.cookies.clear()

    shouting = email.upper()
    response = post_register(client, shouting)

    assert response.status_code == 400
    assert form_errors(response.text) == ["An account with this e-mail already exists."]
    assert f'value="{escape(shouting)}"' in response.text
    assert count_users(client, email) == 1
    assert not is_logged_in(client)


XSS_EMAIL = '"><script>alert(1)</script>@example.com'


@pytest.mark.parametrize("bad_email", ["not-an-email", "missing-domain@", "@example.com", XSS_EMAIL],
                         ids=["no-at", "no-domain", "no-local-part", "xss-payload"])
def test_register_rejects_invalid_email_and_echoes_it_escaped(client, bad_email):
    response = post_register(client, bad_email)

    assert response.status_code == 400
    assert len(form_errors(response.text)) == 1
    assert f'value="{escape(bad_email)}"' in response.text
    assert "<script>alert(1)</script>" not in response.text
    assert count_users(client, bad_email) == 0
    assert not is_logged_in(client)


@pytest.mark.parametrize(("password", "confirm", "message"), [
    (PASSWORD, PASSWORD + "!", "Passwords do not match."),
    ("short", None, "Password must be at least 8 characters long."),
    (GRINNING * 20, None, "Password must be at most 72 bytes long."),  # 20 chars, 80 bytes
    ("p" * 73, None, "Password must be at most 72 bytes long."),
    (" " * 12, None, "Password must not be only whitespace."),
    ("\t 　\n" * 3, None, "Password must not be only whitespace."),
    ("nul\x00in-the-middle", None, "Password must not contain NUL characters."),
], ids=["mismatch", "too-short", "emoji-over-72-bytes", "ascii-over-72-bytes", "spaces-only",
        "unicode-whitespace-only", "nul-byte"])
def test_register_rejects_bad_passwords_and_keeps_the_email_escaped(client, password, confirm, message):
    # ' and & are legal in the local part and must come back HTML-escaped in the form.
    email = f"o'neil&co-{uuid.uuid4().hex[:10]}@example.com"

    response = post_register(client, email, password, confirm)

    assert response.status_code == 400
    assert form_errors(response.text) == [message]
    assert f'value="{escape(email)}"' in response.text
    assert "o'neil&co" not in response.text  # never echoed raw
    assert fetch_user(client, email) is None
    assert not is_logged_in(client)


def test_register_reports_every_problem_at_once(client):
    response = post_register(client, "not-an-email", "short", "shorter")

    assert response.status_code == 400
    problems = form_errors(response.text)
    assert len(problems) == 3
    assert "Passwords do not match." in problems
    assert "Password must be at least 8 characters long." in problems


def test_password_byte_limit_counts_utf8_bytes_not_characters():
    euro = "\N{EURO SIGN}"  # 3 UTF-8 bytes
    assert security.password_problems(euro * 24) == []  # 24 chars = 72 bytes: allowed
    assert security.password_problems(euro * 24 + "x") == ["Password must be at most 72 bytes long."]
    assert security.password_problems(GRINNING * 18) == []  # 72 bytes
    assert security.password_problems(GRINNING * 19) == ["Password must be at most 72 bytes long."]


# -------------------------------------------------------------------- login
def test_login_success_redirects_to_dashboard_flashes_and_records_login(client, account):
    email, password = account
    assert fetch_user(client, email).last_login_at is None

    response = post_login(client, email, password)

    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard"
    home = client.get("/")
    assert "Welcome back!" in home.text
    assert LOGOUT_FORM in home.text
    assert "Welcome back!" not in client.get("/").text  # flashed exactly once
    assert is_logged_in(client)
    assert fetch_user(client, email).last_login_at is not None


def test_login_email_is_case_and_whitespace_insensitive(client, account):
    email, password = account

    response = post_login(client, f"  {email.upper()}  ", password)

    assert response.status_code == 303
    assert is_logged_in(client)


@pytest.mark.parametrize("case", ["wrong-password", "unknown-user"])
def test_failed_login_shows_one_generic_message(client, account, case):
    email, password = account
    attempted = email if case == "wrong-password" else unique_email("ghost")

    response = post_login(client, attempted, password + "!" if case == "wrong-password" else password)

    assert response.status_code == 400
    assert form_errors(response.text) == [INVALID_CREDENTIALS]  # no hint which part was wrong
    assert f'value="{escape(attempted)}"' in response.text
    assert not is_logged_in(client)


async def test_verify_password_without_a_hash_is_false_but_still_runs_bcrypt(monkeypatch):
    compared: list[str] = []
    real = security.verify_password_sync

    def spy(password: str, hashed: str) -> bool:
        compared.append(hashed)
        return real(password, hashed)

    monkeypatch.setattr(security, "verify_password_sync", spy)

    assert await security.verify_password("any password at all", None) is False
    assert await security.verify_password("any password at all", "") is False
    # A dummy hash is still checked so unknown users cost the same bcrypt time.
    assert compared == [security._dummy_hash(), security._dummy_hash()]
    assert security.hash_rounds(security._dummy_hash()) is not None


def test_unknown_user_login_still_performs_a_bcrypt_check(client, monkeypatch):
    compared: list[str] = []
    real = security.verify_password_sync

    def spy(password: str, hashed: str) -> bool:
        compared.append(hashed)
        return real(password, hashed)

    monkeypatch.setattr(security, "verify_password_sync", spy)

    response = post_login(client, unique_email("nobody"), "some password")

    assert response.status_code == 400
    assert compared == [security._dummy_hash()]


def test_inactive_user_cannot_log_in(client, account):
    email, password = account
    update_user(client, email, is_active=False)

    response = post_login(client, email, password)

    assert response.status_code == 400
    assert form_errors(response.text) == [INVALID_CREDENTIALS]
    assert not is_logged_in(client)


@pytest.mark.parametrize("password", [
    "a" * 73,
    GRINNING * 20,
    PASSWORD + "x" * 60,
    "x" * 1024,  # the form's max_length
    PASSWORD + "\x00",
], ids=["ascii-73-bytes", "emoji-80-bytes", "real-password-plus-suffix", "1024-chars", "nul-byte"])
def test_overlong_or_nul_password_on_login_is_invalid_not_500(client, account, password):
    email, _ = account

    response = post_login(client, email, password)

    assert response.status_code == 400
    assert form_errors(response.text) == [INVALID_CREDENTIALS]
    assert not is_logged_in(client)


def test_password_is_never_silently_truncated_at_72_bytes(client):
    email = unique_email("trunc")
    password = "p" * 72  # exactly bcrypt's limit: accepted
    assert post_register(client, email, password).status_code == 303
    client.cookies.clear()

    # bcrypt itself ignores everything after byte 72 - the app must not.
    assert post_login(client, email, password + "-and-more").status_code == 400
    assert not is_logged_in(client)
    assert post_login(client, email, password).status_code == 303


@pytest.mark.parametrize("stored", [
    "",
    "not-a-bcrypt-hash",
    "$2b$04$tooshort",
    "$2b$04$" + "!" * 53,
    "$2b$99$" + "a" * 53,
    "$3b$04$" + "a" * 53,
    "ünicode-hash",
], ids=["empty", "garbage", "truncated", "bad-alphabet", "bad-cost", "bad-prefix", "non-ascii"])
def test_verify_password_sync_returns_false_for_malformed_hashes(stored):
    assert security.verify_password_sync(PASSWORD, stored) is False


def test_login_with_a_malformed_stored_hash_fails_cleanly(client, account):
    email, password = account
    update_user(client, email, password_hash="not-a-bcrypt-hash")

    response = post_login(client, email, password)

    assert response.status_code == 400
    assert form_errors(response.text) == [INVALID_CREDENTIALS]


def test_needs_rehash_compares_the_cost_factor():
    hashed = security.hash_password_sync(PASSWORD, rounds=4)

    assert hashed.startswith("$2b$04$")
    assert security.hash_rounds(hashed) == 4
    assert security.needs_rehash(hashed, rounds=4) is False
    assert security.needs_rehash(hashed, rounds=5) is True
    assert security.hash_rounds("garbage") is None
    assert security.needs_rehash("garbage", rounds=4) is True


def test_login_rehashes_the_password_when_bcrypt_rounds_change(client, account, monkeypatch):
    email, password = account
    settings = get_settings()
    old_hash = fetch_user(client, email).password_hash
    assert security.hash_rounds(old_hash) == settings.BCRYPT_ROUNDS
    new_rounds = settings.BCRYPT_ROUNDS + 1
    monkeypatch.setattr(settings, "BCRYPT_ROUNDS", new_rounds)

    # A failed attempt must not touch the stored hash.
    assert post_login(client, email, password + "!").status_code == 400
    assert fetch_user(client, email).password_hash == old_hash

    assert post_login(client, email, password).status_code == 303
    new_hash = fetch_user(client, email).password_hash
    assert new_hash != old_hash
    assert new_hash.startswith(f"$2b${new_rounds:02d}$")
    assert bcrypt.checkpw(password.encode(), new_hash.encode())

    # Already at the configured cost: the next login keeps the hash as it is.
    client.cookies.clear()
    assert post_login(client, email, password).status_code == 303
    assert fetch_user(client, email).password_hash == new_hash


def test_login_rotates_the_session_and_invalidates_the_pre_login_csrf_token(client, account):
    email, password = account
    name = session_cookie_name()
    pre_login_token = get_csrf(client, "/auth/login")
    pre_login_cookie = client.cookies.get(name)
    assert pre_login_cookie

    response = post_login(client, email, password, token=pre_login_token)

    assert response.status_code == 303
    post_login_cookie = client.cookies.get(name)
    assert post_login_cookie and post_login_cookie != pre_login_cookie

    # A cookie planted/known before the login never becomes an authenticated session.
    planted = client.get(PROTECTED_PAGE, headers={"Cookie": f"{name}={pre_login_cookie}"}, follow_redirects=False)
    assert planted.status_code == 303

    fresh_token = get_csrf(client, "/")
    assert fresh_token != pre_login_token
    stale = post_logout(client, pre_login_token)
    assert stale.status_code == 403  # the old token died with the old session
    assert is_logged_in(client)
    assert post_logout(client, fresh_token).status_code == 303
    assert not is_logged_in(client)


UNSAFE_NEXT = [
    "//evil.com",
    "https://evil.com",
    "/\\evil.com",
    "\\\\evil.com",
    "///evil.com",
    "/\t/evil.com",
    "  //evil.com",
    "http:evil.com",
    "javascript:alert(1)",
]


@pytest.mark.parametrize("target", UNSAFE_NEXT)
def test_login_ignores_unsafe_next_targets(client, account, target):
    email, password = account

    response = post_login(client, email, password, next_url=target)

    assert response.status_code == 303
    assert response.headers["location"] == "/dashboard"


@pytest.mark.parametrize("target", ["/search", "/search?q=hello+world", "/uploads"])
def test_login_honours_a_safe_next_target(client, account, target):
    email, password = account

    response = post_login(client, email, password, next_url=target)

    assert response.status_code == 303
    assert response.headers["location"] == target


@pytest.mark.parametrize(("target", "kept"), [
    ("//evil.com", ""),
    ("https://evil.com", ""),
    ("/\\evil.com", ""),
    ("/search", "/search"),
])
def test_login_page_only_carries_a_safe_next_into_the_form(client, target, kept):
    response = client.get("/auth/login", params={"next": target})

    assert response.status_code == 200
    assert f'name="next" value="{kept}"' in response.text


@pytest.mark.parametrize(("target", "location"), [
    ("https://evil.com", "/dashboard"),
    ("//evil.com", "/dashboard"),
    ("/search", "/search"),
])
def test_logged_in_user_on_the_login_page_is_redirected_safely(logged_in_client, target, location):
    response = logged_in_client.get("/auth/login", params={"next": target}, follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == location


def test_protected_page_round_trip_through_the_login_form(client, account):
    email, password = account

    bounced = client.get("/uploads", follow_redirects=False)
    assert bounced.status_code == 303
    assert bounced.headers["location"] == "/auth/login?next=%2Fuploads"

    login_page = client.get(bounced.headers["location"])
    assert 'name="next" value="/uploads"' in login_page.text
    token = CSRF_FIELD_RE.search(login_page.text).group(1)

    response = post_login(client, email, password, next_url="/uploads", token=token)
    assert response.headers["location"] == "/uploads"
    assert client.get("/uploads", follow_redirects=False).status_code == 200


# ------------------------------------------------------------------- logout
def test_logout_rejects_get(logged_in_client):
    response = logged_in_client.get("/auth/logout", follow_redirects=False)

    assert response.status_code == 405
    assert is_logged_in(logged_in_client)


@pytest.mark.parametrize("data", [{}, {"csrf_token": ""}, {"csrf_token": "forged-token"}],
                         ids=["no-token", "empty-token", "forged-token"])
def test_logout_requires_a_valid_csrf_token(logged_in_client, data):
    response = logged_in_client.post("/auth/logout", data=data, follow_redirects=False)

    assert response.status_code == 403
    assert is_logged_in(logged_in_client)


def test_logout_clears_the_session_and_flashes_a_message(logged_in_client):
    client = logged_in_client
    token = get_csrf(client, "/")

    response = post_logout(client, token)

    assert response.status_code == 303
    assert response.headers["location"] == "/"
    home = client.get("/")
    assert "You have been logged out." in home.text
    assert LOGOUT_FORM not in home.text
    assert "You have been logged out." not in client.get("/").text  # shown once

    dashboard = client.get("/dashboard", follow_redirects=False)
    assert dashboard.status_code == 303
    assert dashboard.headers["location"] == "/auth/login?next=%2Fdashboard"


def test_logout_accepts_the_csrf_header_used_by_fetch(logged_in_client):
    token = get_csrf(logged_in_client, "/")

    response = logged_in_client.post("/auth/logout", headers={get_settings().CSRF_HEADER_NAME: token},
                                     follow_redirects=False)

    assert response.status_code == 303
    assert not is_logged_in(logged_in_client)


def test_login_redirect_keeps_the_query_string_in_next(client):
    response = client.get("/dashboard?tab=uploads&page=2", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/auth/login?next=%2Fdashboard%3Ftab%3Duploads%26page%3D2"


@pytest.mark.parametrize("path", ["/dashboard", "/uploads", "/ai/chat"])
def test_api_clients_get_401_json_instead_of_a_redirect(client, path):
    response = client.get(path, headers={"Accept": "application/json"}, follow_redirects=False)

    assert response.status_code == 401
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"detail": "Authentication required"}
    assert "location" not in response.headers


def test_browsers_that_also_accept_json_are_still_redirected(client):
    response = client.get("/dashboard", headers={"Accept": "text/html,application/json;q=0.9"},
                          follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"].startswith("/auth/login?next=")


# ---------------------------------------------------------- confirmed bugs
def test_session_cookie_captured_before_logout_is_rejected_afterwards(logged_in_client):
    client = logged_in_client
    name = session_cookie_name()
    token = get_csrf(client, "/")
    captured = client.cookies.get(name)  # e.g. stolen from a shared computer
    assert captured and is_logged_in(client)

    assert post_logout(client, token).status_code == 303
    assert not is_logged_in(client)

    replay = client.get(PROTECTED_PAGE, headers={"Cookie": f"{name}={captured}"}, follow_redirects=False)
    assert replay.status_code == 303  # expected: the logged-out session is dead


@pytest.mark.parametrize("raw_email", [
    unicodedata.normalize("NFD", "üser-nfd-{}@example.com"),  # decomposed u + combining diaeresis
    "user-idna-{}@xn--bcher-kva.de",  # punycode domain; stored as user@bücher.de
], ids=["nfd-local-part", "punycode-domain"])
def test_login_accepts_the_exact_email_string_used_at_registration(client, raw_email):
    email = raw_email.format(uuid.uuid4().hex[:8])
    assert post_register(client, email).status_code == 303
    client.cookies.clear()

    response = post_login(client, email, PASSWORD)

    assert response.status_code == 303
