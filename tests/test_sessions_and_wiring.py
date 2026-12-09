"""Server-side sessions, the per-account login limit and app wiring details.

* Sessions: only a random token travels in the signed cookie; the database keeps its
  SHA-256 with an expiry, so logout, expiry, deactivation and "log out everywhere" work.
* The per-account login limit stops password guessing spread over many IP addresses.
* Wiring: ``has_route`` in templates, CSRF + ``request.body()``, ``get_current_request``,
  server timestamps after UPDATE (``eager_defaults``), static-folder safety checks, /readyz.
"""

from __future__ import annotations

import base64
import hashlib
import json
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from app.core.config import Settings, get_settings
from app.core.minify import AssetMinifier
from app.core.static import setup_static
from app.db.session import get_sessionmaker
from app.middleware.request_context import get_current_request
from app.models.user import User
from app.models.user_session import UserSession
from app.services.auth_sessions import SESSION_TOKEN_KEY, revoke_all_sessions
from tests.conftest import get_csrf, register

PASSWORD = "correct horse battery"
PROTECTED_PAGE = "/dashboard"


# ------------------------------------------------------------------ helpers
def unique_email(tag: str) -> str:
    return f"{tag}-{uuid.uuid4().hex[:12]}@example.com"


def run_db(client: TestClient, fn):
    """Run ``await fn(db)`` on the app's event loop with the app's session factory."""

    async def runner():
        async with get_sessionmaker()() as db:
            return await fn(db)

    return client.portal.call(runner)


def cookie_payload(client: TestClient) -> dict:
    """Decode (not verify) Starlette's signed session cookie: base64(JSON).timestamp.signature."""
    raw = client.cookies.get(get_settings().session_cookie_name)
    if raw is None:  # an emptied session deletes the cookie
        return {}
    data = raw.split(".", 1)[0]
    return json.loads(base64.b64decode(data + "=" * (-len(data) % 4)))


def logged_in_with(client: TestClient, cookie: str) -> bool:
    """Is a request carrying exactly this session cookie logged in?"""
    name = get_settings().session_cookie_name
    response = client.get(PROTECTED_PAGE, headers={"Cookie": f"{name}={cookie}"}, follow_redirects=False)
    assert response.status_code in (200, 303)
    return response.status_code == 200


def post_login(client: TestClient, email: str, password: str):
    token = get_csrf(client, "/auth/login")
    return client.post("/auth/login", data={"email": email, "password": password, "csrf_token": token},
                       follow_redirects=False)


def user_id_of(client: TestClient, email: str) -> int:
    return run_db(client, lambda db: db.scalar(select(User.id).where(User.email == email)))


# --------------------------------------------------------- server-side sessions
def test_cookie_holds_a_token_and_the_database_only_its_hash(client):
    email = register(client, unique_email("hash"))
    token = cookie_payload(client)[SESSION_TOKEN_KEY]
    assert len(token) >= 40

    user_id = user_id_of(client, email)

    async def sessions(db):
        return (await db.scalars(select(UserSession).where(UserSession.user_id == user_id))).all()

    rows = run_db(client, sessions)
    assert [row.id for row in rows] == [hashlib.sha256(token.encode()).hexdigest()]
    assert token not in {row.id for row in rows}  # a database leak does not leak live sessions
    assert rows[0].expires_at is not None


def test_expired_session_is_rejected_and_cleared(client):
    email = register(client, unique_email("expiry"))
    assert logged_in_with(client, client.cookies.get(get_settings().session_cookie_name))
    user_id = user_id_of(client, email)

    async def expire(db):
        await db.execute(update(UserSession)
                         .where(UserSession.user_id == user_id)
                         .values(expires_at=datetime.now(UTC) - timedelta(seconds=1)))
        await db.commit()

    run_db(client, expire)
    response = client.get(PROTECTED_PAGE, follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"].startswith("/auth/login")
    assert SESSION_TOKEN_KEY not in cookie_payload(client)  # the dead session was wiped


def test_deactivated_user_is_logged_out_on_the_next_request(client):
    email = register(client, unique_email("deactivate"))
    assert client.get(PROTECTED_PAGE, follow_redirects=False).status_code == 200

    async def deactivate(db):
        await db.execute(update(User).where(User.email == email).values(is_active=False))
        await db.commit()

    run_db(client, deactivate)
    assert client.get(PROTECTED_PAGE, follow_redirects=False).status_code == 303


def test_revoking_all_sessions_logs_the_user_out_everywhere(client):
    name = get_settings().session_cookie_name
    email = register(client, unique_email("everywhere"), PASSWORD)  # session 1
    client.cookies.clear()
    assert post_login(client, email, PASSWORD).status_code == 303  # session 2 ("laptop")
    laptop = client.cookies.get(name)
    client.cookies.clear()
    assert post_login(client, email, PASSWORD).status_code == 303  # session 3 ("phone")
    phone = client.cookies.get(name)
    assert laptop != phone
    assert logged_in_with(client, laptop) and logged_in_with(client, phone)

    user_id = user_id_of(client, email)
    assert run_db(client, lambda db: revoke_all_sessions(db, user_id)) == 3
    assert not logged_in_with(client, laptop) and not logged_in_with(client, phone)


def test_logout_revokes_only_the_current_session(client):
    name = get_settings().session_cookie_name
    email = register(client, unique_email("one-device"), PASSWORD)
    other_device = client.cookies.get(name)
    client.cookies.clear()
    assert post_login(client, email, PASSWORD).status_code == 303
    token = get_csrf(client, "/")
    assert client.post("/auth/logout", data={"csrf_token": token}, follow_redirects=False).status_code == 303
    assert client.get(PROTECTED_PAGE, follow_redirects=False).status_code == 303
    assert logged_in_with(client, other_device)  # still logged in on the other device


# ------------------------------------------------------ per-account login limit
def test_per_account_login_limit_blocks_the_account_not_the_client(client, monkeypatch):
    victim = register(client, unique_email("victim"), PASSWORD)
    bystander = register(client, unique_email("bystander"), PASSWORD)
    client.cookies.clear()
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_LOGIN_ACCOUNT", "2/hour")

    assert post_login(client, victim, "wrong guess 1").status_code == 400
    assert post_login(client, victim.upper(), "wrong guess 2").status_code == 400  # same account
    blocked = post_login(client, victim, "wrong guess 3")
    assert blocked.status_code == 429
    assert blocked.headers["retry-after"] == "300"
    assert "Too many login attempts for this account." in blocked.text
    # Even the right password is refused while the account is locked ...
    assert post_login(client, victim, PASSWORD).status_code == 429
    # ... but other accounts are not affected (5 requests: still under the per-IP limit).
    assert post_login(client, bystander, "wrong").status_code == 400


# -------------------------------------------------------------- app wiring
@pytest.fixture
def wired_app() -> FastAPI:
    """The real factory plus a few probe routes (added after create_app, like user code)."""
    from app.main import create_app

    application = create_app(get_settings())

    async def dependency_view(request: Request) -> bool:
        return get_current_request() is request

    @application.post("/__probe/echo")
    async def echo(request: Request) -> dict[str, object]:
        body = await request.body()  # works although the CSRF check parsed the form first
        form = await request.form()
        return {"bytes": len(body), "x": form.get("x")}

    @application.get("/__probe/current")
    async def current(request: Request, same_in_dependency: bool = Depends(dependency_view)) -> dict[str, bool]:
        request.state.marker = "set-in-route"
        found = get_current_request()
        return {"same": found is request, "dependency": same_in_dependency,
                "state": getattr(found.state, "marker", None) == "set-in-route"}

    return application


def test_csrf_check_keeps_the_raw_body_readable(wired_app):
    with TestClient(wired_app) as browser:
        assert browser.post("/__probe/echo", data={"x": "1"}).status_code == 403  # still protected
        token = get_csrf(browser, "/")
        response = browser.post("/__probe/echo", data={"x": "hello", "csrf_token": token})
    assert response.status_code == 200, response.text
    assert response.json()["x"] == "hello"
    assert response.json()["bytes"] == len(f"x=hello&csrf_token={token}")


def test_get_current_request_returns_fastapis_own_request_object(wired_app):
    with TestClient(wired_app) as browser:
        response = browser.get("/__probe/current")
    assert response.json() == {"same": True, "dependency": True, "state": True}
    assert get_current_request() is None  # outside a request


def test_navigation_hides_links_of_excluded_routers():
    from app.main import create_app

    application = create_app(Settings(AUTOLOAD_EXCLUDE=["app.routers.uploads", "app.routers.ai"]))
    with TestClient(application) as browser:
        page = browser.get("/")
        assert page.status_code == 200  # no url_path() error for the missing routes
        assert 'href="/uploads"' not in page.text and 'href="/ai/chat"' not in page.text
        assert 'href="/search"' in page.text
        assert browser.get("/uploads", follow_redirects=False).status_code == 404


def test_server_timestamps_are_readable_after_insert_and_update(client):
    """``eager_defaults``: values set by the database come back with RETURNING, so reading
    ``updated_at`` after an UPDATE needs no lazy load (which would fail in async code)."""

    async def scenario(db):
        user = User(email=unique_email("stamps"), password_hash="x")
        db.add(user)
        await db.commit()
        created = user.created_at
        user.is_active = False
        await db.commit()
        return created, user.updated_at

    created, updated = run_db(client, scenario)
    assert isinstance(created, datetime) and isinstance(updated, datetime)


# ------------------------------------------------------- static folder safety
def test_upload_dir_inside_a_static_folder_is_refused(tmp_path):
    settings = Settings(STATIC_DIR=str(tmp_path / "st"), EXTRA_STATIC_DIRS=[],
                        UPLOAD_DIR=str(tmp_path / "st" / "uploads"))
    with pytest.raises(ValueError, match=r"UPLOAD_DIR .* is inside the public static folder 'static'"):
        setup_static(FastAPI(), settings, None)


def test_minify_cache_inside_a_static_folder_is_refused(tmp_path):
    settings = Settings(STATIC_DIR=str(tmp_path / "st"), EXTRA_STATIC_DIRS=[], UPLOAD_DIR=str(tmp_path / "up"))
    with pytest.raises(ValueError, match="MINIFY_CACHE_DIR"):
        setup_static(FastAPI(), settings, AssetMinifier(tmp_path / "st" / ".cache"))


def test_static_prefix_colliding_with_a_route_is_refused(tmp_path):
    asgi = FastAPI()

    @asgi.get("/auth/login")
    async def login() -> dict[str, str]:
        return {}

    settings = Settings(STATIC_DIR=str(tmp_path / "st"), UPLOAD_DIR=str(tmp_path / "up"),
                        EXTRA_STATIC_DIRS=[f"files=/auth|{tmp_path / 'files'}"])
    with pytest.raises(ValueError, match="collides with the route '/auth/login'"):
        setup_static(asgi, settings, None)


# ---------------------------------------------------------------- /readyz
def test_readyz_only_checks_the_database(client, monkeypatch):
    import app.routers.health as health_router
    import app.services.health as health_service

    async def must_not_be_called(*args, **kwargs):
        raise AssertionError("/readyz must not probe Redis, ClamAV or the LLM")

    monkeypatch.setattr(health_service, "service_status", must_not_be_called)
    assert client.get("/readyz").json() == {"ready": True}

    async def database_down() -> bool:
        return False

    monkeypatch.setattr(health_router, "database_ready", database_down)
    response = client.get("/readyz")
    assert response.status_code == 503 and response.json() == {"ready": False}


def test_logging_in_removes_every_users_expired_sessions(client):
    """Expired rows of users who never return are cleaned up by anybody's next login."""
    gone = register(client, unique_email("gone"))
    gone_id = user_id_of(client, gone)
    client.cookies.clear()

    async def expire(db):
        await db.execute(update(UserSession).where(UserSession.user_id == gone_id)
                         .values(expires_at=datetime.now(UTC) - timedelta(days=1)))
        await db.commit()

    async def count(db):
        return len((await db.scalars(select(UserSession).where(UserSession.user_id == gone_id))).all())

    run_db(client, expire)
    assert run_db(client, count) == 1
    register(client, unique_email("someone-else"))  # any login does the housekeeping
    assert run_db(client, count) == 0


def test_database_outage_serves_pages_as_anonymous_without_logging_out(client, monkeypatch):
    from sqlalchemy.exc import OperationalError

    import app.decorators.auth as auth_module

    register(client, unique_email("outage"))
    logged_in_marker = 'action="/auth/logout"'  # the navigation's "Log out" form
    assert logged_in_marker in client.get("/").text

    async def database_down(db, token):
        raise OperationalError("SELECT ...", {}, ConnectionRefusedError("database is down"))

    real_loader = auth_module.load_session_user
    monkeypatch.setattr(auth_module, "load_session_user", database_down)
    home = client.get("/")
    assert home.status_code == 200 and logged_in_marker not in home.text  # a page, as anonymous - not a 500
    assert SESSION_TOKEN_KEY in cookie_payload(client)  # the session was kept ...
    assert client.get(PROTECTED_PAGE, follow_redirects=False).status_code == 303

    monkeypatch.setattr(auth_module, "load_session_user", real_loader)
    assert client.get(PROTECTED_PAGE, follow_redirects=False).status_code == 200  # ... logged in again


@pytest.mark.parametrize(("referer", "expected_next"), [
    ("http://testserver/uploads?page=2", "/uploads?page=2"),  # back to the page the form was on
    (None, "/"),
])
def test_form_post_with_an_expired_session_returns_to_the_form_page(client, referer, expected_next):
    from urllib.parse import parse_qs, urlsplit

    email = register(client, unique_email("post-next"))
    token = get_csrf(client, "/uploads")
    user_id = user_id_of(client, email)

    async def expire(db):
        await db.execute(update(UserSession).where(UserSession.user_id == user_id)
                         .values(expires_at=datetime.now(UTC) - timedelta(seconds=1)))
        await db.commit()

    run_db(client, expire)
    headers = {"Referer": referer} if referer else {}
    response = client.post("/uploads/1/delete", data={"csrf_token": token}, headers=headers,
                           follow_redirects=False)
    assert response.status_code == 303
    location = urlsplit(response.headers["location"])
    assert location.path == "/auth/login"
    # Not "/uploads/1/delete": after logging in the browser would GET a POST-only URL (405).
    assert parse_qs(location.query)["next"] == [expected_next]


@pytest.mark.parametrize(("referer", "expected"), [
    ("http://testserver/search?q=a", "/search?q=a"),
    ("/relative/path", "/relative/path"),
    ("https://evil.example/phish", "/"),  # another site: never a redirect target
    ("http://[::1/broken", "/"),
    ("", "/"),
])
def test_same_site_referer_only_returns_paths_of_this_site(referer, expected):
    from starlette.requests import Request as StarletteRequest

    from app.decorators.auth import _same_site_referer

    headers = [(b"host", b"testserver")] + ([(b"referer", referer.encode())] if referer else [])
    request = StarletteRequest({"type": "http", "method": "POST", "path": "/x", "headers": headers,
                                "query_string": b""})
    assert _same_site_referer(request) == expected


def test_has_route_sees_routes_added_after_the_first_page():
    from app.main import create_app

    application = create_app(get_settings())
    with TestClient(application) as browser:
        assert browser.get("/").status_code == 200  # first render: route names get cached

        @application.get("/__probe/late", name="late_page")
        async def late() -> dict[str, str]:
            return {}

        from app.core.templating import _route_names

        assert "late_page" in _route_names(application)


def test_dashboard_shows_the_previous_login_not_the_current_one(client):
    email = register(client, unique_email("previous"), PASSWORD)
    assert "previous login" not in client.get(PROTECTED_PAGE).text  # just signed up

    client.cookies.clear()
    assert post_login(client, email, PASSWORD).status_code == 303  # first password login
    assert "previous login" not in client.get(PROTECTED_PAGE).text  # nothing before it

    async def first_login_time(db):
        return await db.scalar(select(User.last_login_at).where(User.email == email))

    first = run_db(client, first_login_time)
    client.cookies.clear()
    assert post_login(client, email, PASSWORD).status_code == 303  # second login
    page = client.get(PROTECTED_PAGE).text
    assert f"previous login {first.strftime('%Y-%m-%d %H:%M')} UTC" in page
