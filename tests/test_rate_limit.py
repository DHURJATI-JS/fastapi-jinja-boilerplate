"""Rate limiting (slowapi): the login limit, default limits on auto-included routers,
exemptions, per-route limits, the on/off switch and Redis outages.

Three kinds of apps are used:

* the shared test app (``client`` fixture) with the real, shared ``limiter``;
* a NEW app from ``create_app()`` whose ``app.state.limiter`` is replaced by a fresh
  ``Limiter`` with tiny limits (FastAPI 0.166 keeps included routers lazily, so slowapi's
  middleware never saw those routes - the app applies default limits in a global
  dependency instead, and these tests guard that);
* a minimal FastAPI app with only ``Depends(enforce_default_limits)``, an included (and a
  nested) ``APIRouter`` and the app's 429 handler - cheap enough to build per test and to
  talk to from several client IP addresses.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from typing import Any

import pytest
from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.testclient import TestClient
from limits import parse
from limits.storage import MemoryStorage, RedisStorage
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded

import app.core.rate_limit as rate_limit_module
import app.main as main_module
import app.routers.api.v1.status as status_module
from app.core.config import Settings, get_settings
from app.core.rate_limit import client_key, enforce_default_limits, limiter, rate_limit_exceeded_handler
from app.core.templating import get_templates
from tests.conftest import NONCE_ATTR_RE, NONCE_HEADER_RE, get_csrf, register

HTML = {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"}
JSON = {"Accept": "application/json"}
DEAD_REDIS = "redis://127.0.0.1:9/0"  # discard port: nothing ever listens there
FAST_FAIL = {"socket_connect_timeout": 0.2, "socket_timeout": 0.2}


# ------------------------------------------------------------------ helpers
def fresh_limiter(default: str | None = "3/minute", **kwargs: Any) -> Limiter:
    """A new limiter shielded from any ./.env (like the app's own one)."""
    kwargs.setdefault("storage_uri", "memory://")
    return Limiter(key_func=client_key, default_limits=[default] if default else [],
                   config_filename=str(rate_limit_module._EMPTY_CONFIG), **kwargs)


def default_limits_of(lim: Limiter) -> list[str]:
    return [str(item.limit) for group in lim._default_limits for item in group]


def statuses(client: TestClient, path: str, count: int, headers: dict[str, str] = JSON) -> list[int]:
    return [client.get(path, headers=headers).status_code for _ in range(count)]


def retry_after(response: Any, maximum: int = 60) -> int:
    value = int(response.headers["retry-after"])
    assert 1 <= value <= maximum, value
    return value


def login_limit() -> int:
    return parse(get_settings().RATE_LIMIT_LOGIN).amount


def login_attempts(client: TestClient, count: int, *, email: str = "nobody@example.com",
                   password: str = "definitely wrong", headers: dict[str, str] | None = None) -> list[Any]:
    token = get_csrf(client, "/auth/login")  # one token: failed logins keep the session secret
    return [client.post("/auth/login", data={"email": email, "password": password, "csrf_token": token},
                        headers=headers, follow_redirects=False) for _ in range(count)]


async def fake_service_status() -> dict[str, bool]:
    return {"database": True}  # the real one pings a dead LLM port (~2 s on Windows)


def build_minimal_app(lim: Limiter) -> FastAPI:
    router = APIRouter(prefix="/r")
    nested = APIRouter(prefix="/nested")

    @router.get("/plain")
    async def plain() -> dict[str, str]:
        return {"route": "plain"}

    @router.get("/sync")
    def sync_route() -> dict[str, str]:
        return {"route": "sync"}

    @router.get("/exempt")
    @lim.exempt
    async def exempt(request: Request) -> dict[str, str]:
        return {"route": "exempt"}

    @router.get("/own-low")
    @lim.limit("2/minute")
    async def own_low(request: Request) -> dict[str, str]:
        return {"route": "own-low"}

    @router.get("/own-high")
    @lim.limit("5/minute")
    async def own_high(request: Request) -> dict[str, str]:
        return {"route": "own-high"}

    @router.get("/own-sync")
    @lim.limit("2/minute")
    def own_sync(request: Request) -> dict[str, str]:
        return {"route": "own-sync"}

    @router.get("/dynamic")
    @lim.limit(lambda: "4/minute")
    async def dynamic(request: Request) -> dict[str, str]:
        return {"route": "dynamic"}

    @router.get("/plus-defaults")
    @lim.limit("5/minute", override_defaults=False)
    async def plus_defaults(request: Request) -> dict[str, str]:
        return {"route": "plus-defaults"}

    @nested.get("/deep")
    async def deep() -> dict[str, str]:
        return {"route": "deep"}

    router.include_router(nested)
    application = FastAPI(dependencies=[Depends(enforce_default_limits)])
    application.state.limiter = lim
    application.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)
    application.include_router(router)
    return application


@pytest.fixture
def new_app(monkeypatch) -> FastAPI:
    """A brand-new app from create_app() (same settings as the shared test app).

    create_app() would also rebuild the process-wide Jinja environment; the existing,
    identically configured one is kept so other test modules are not affected.
    """
    templates = get_templates()
    monkeypatch.setattr(main_module, "init_templates", lambda settings=None: templates)
    monkeypatch.setattr(status_module, "service_status", fake_service_status)
    return main_module.create_app()


# ---------------------------------------------------------- the login limit
def test_login_limit_setting_defaults_to_five_per_minute():
    assert Settings.model_fields["RATE_LIMIT_LOGIN"].default == "5/minute"


def test_login_is_limited_and_the_browser_gets_an_html_429_with_retry_after(client):
    allowed = login_limit()

    responses = login_attempts(client, allowed + 1, headers=HTML)

    assert [r.status_code for r in responses] == [400] * allowed + [429]
    blocked = responses[-1]
    assert blocked.headers["content-type"].startswith("text/html")
    seconds = retry_after(blocked)
    assert "Too many requests" in blocked.text
    assert f"{allowed} per 1 minute" in blocked.text
    assert f"You can try again in {seconds} seconds." in blocked.text
    # the 429 page is a normal page: security headers and a matching CSP nonce
    assert blocked.headers["x-content-type-options"] == "nosniff"
    header_nonces = NONCE_HEADER_RE.findall(blocked.headers["content-security-policy"])
    assert header_nonces and set(NONCE_ATTR_RE.findall(blocked.text)) == {header_nonces[0]}


def test_login_limit_returns_json_to_api_clients(client):
    allowed = login_limit()

    responses = login_attempts(client, allowed + 1, headers=JSON)

    assert [r.status_code for r in responses] == [400] * allowed + [429]
    blocked = responses[-1]
    assert blocked.headers["content-type"].startswith("application/json")
    retry_after(blocked)
    assert blocked.json() == {"detail": f"Too many requests ({allowed} per 1 minute). Please slow down."}


def test_login_limit_blocks_even_correct_credentials_until_reset(client):
    email = register(client)
    client.cookies.clear()
    login_attempts(client, login_limit(), email=email)
    token = get_csrf(client, "/auth/login")
    credentials = {"email": email, "password": "correct horse battery", "csrf_token": token}

    blocked = client.post("/auth/login", data=credentials, follow_redirects=False)

    assert blocked.status_code == 429
    assert client.get("/ai/chat", follow_redirects=False).status_code == 303  # not logged in
    # only POST /auth/login is throttled: the login page and other pages still work
    assert client.get("/auth/login").status_code == 200
    assert client.get("/").status_code == 200

    limiter.reset()
    allowed = client.post("/auth/login", data=credentials, follow_redirects=False)
    assert allowed.status_code == 303


def test_registration_has_its_own_hourly_limit(client):
    token = get_csrf(client, "/auth/register")
    data = {"email": "someone@example.com", "password": "abc", "password_confirm": "abcd", "csrf_token": token}

    codes = [client.post("/auth/register", data=data, follow_redirects=False) for _ in range(11)]

    assert [r.status_code for r in codes] == [400] * 10 + [429]
    retry_after(codes[-1], maximum=3600)


def test_disabled_limiter_never_returns_429(client, monkeypatch):
    monkeypatch.setattr(limiter, "enabled", False)
    attempts = login_limit() + 3

    codes = [r.status_code for r in login_attempts(client, attempts)]

    assert codes == [400] * attempts


def test_shared_limiter_applies_its_default_to_pages_but_not_to_exempt_or_decorated_routes(client, monkeypatch):
    strict = fresh_limiter("2/minute")
    monkeypatch.setattr(limiter, "_default_limits", strict._default_limits)

    assert statuses(client, "/", 3, HTML) == [200, 200, 429]  # auto-included router route
    assert statuses(client, "/healthz", 6) == [200] * 6  # @limiter.exempt
    # POST /auth/login keeps its own (looser) limit instead of the 2/minute default
    allowed = login_limit()
    assert [r.status_code for r in login_attempts(client, allowed + 1)] == [400] * allowed + [429]


# ------------------------------------------- default limits on a NEW app
def test_default_limit_applies_to_auto_included_router_routes(new_app):
    new_app.state.limiter = fresh_limiter("3/minute")

    with TestClient(new_app) as browser:
        assert statuses(browser, "/", 3, HTML) == [200, 200, 200]
        blocked = browser.get("/", headers=HTML)
        assert blocked.status_code == 429
        assert blocked.headers["content-type"].startswith("text/html")
        seconds = retry_after(blocked)
        assert "3 per 1 minute" in blocked.text
        assert f"You can try again in {seconds} seconds." in blocked.text

        # a router auto-included from a nested package (/api + /v1 via ROUTER_PREFIX):
        # API paths always answer in JSON, even to a browser. The limit is checked before
        # authentication, so anonymous requests (401: login required) count too.
        assert statuses(browser, "/api/v1/status", 3, HTML) == [401, 401, 401]
        blocked = browser.get("/api/v1/status", headers=HTML)
        assert blocked.status_code == 429
        assert blocked.json() == {"detail": "Too many requests (3 per 1 minute). Please slow down."}
        retry_after(blocked)


def test_default_limit_is_counted_per_path(new_app):
    new_app.state.limiter = fresh_limiter("2/minute")

    with TestClient(new_app) as browser:
        assert statuses(browser, "/", 3, HTML) == [200, 200, 429]
        assert statuses(browser, "/auth/register", 2, HTML) == [200, 200]  # its own counter


def test_redis_outage_keeps_the_app_up_and_limits_in_memory(new_app):
    lim = fresh_limiter("3/minute", storage_uri=DEAD_REDIS, in_memory_fallback_enabled=True,
                        swallow_errors=True, storage_options=dict(FAST_FAIL))
    assert isinstance(lim._storage, RedisStorage)
    new_app.state.limiter = lim

    with TestClient(new_app, raise_server_exceptions=False) as browser:
        started = time.monotonic()
        assert statuses(browser, "/", 3, HTML) == [200, 200, 200]
        blocked = browser.get("/", headers=HTML)
        elapsed = time.monotonic() - started

    assert blocked.status_code == 429  # still enforced, from per-process memory
    retry_after(blocked)
    assert lim._storage_dead is True
    assert elapsed < 10  # short socket timeouts: a dead Redis does not hang requests


# ----------------------------------------------------- minimal app checks
@pytest.fixture
def minimal() -> Iterator[tuple[Limiter, TestClient]]:
    lim = fresh_limiter("3/minute")
    with TestClient(build_minimal_app(lim)) as test_client:
        yield lim, test_client


def test_default_limit_applies_to_included_and_nested_router_routes(minimal):
    _lim, c = minimal

    assert statuses(c, "/r/plain", 4) == [200, 200, 200, 429]
    assert statuses(c, "/r/sync", 4) == [200, 200, 200, 429]
    assert statuses(c, "/r/nested/deep", 4) == [200, 200, 200, 429]


def test_429_json_body_and_retry_after_header(minimal):
    _lim, c = minimal
    statuses(c, "/r/plain", 3)

    blocked = c.get("/r/plain", headers=JSON)

    assert blocked.status_code == 429
    assert blocked.json() == {"detail": "Too many requests (3 per 1 minute). Please slow down."}
    retry_after(blocked)


def test_exempt_route_is_never_limited(minimal):
    _lim, c = minimal

    assert statuses(c, "/r/exempt", 10) == [200] * 10


def test_decorated_route_uses_its_own_stricter_limit(minimal):
    _lim, c = minimal

    assert statuses(c, "/r/own-low", 3) == [200, 200, 429]
    assert statuses(c, "/r/own-sync", 3) == [200, 200, 429]


def test_decorated_route_uses_its_own_limit_instead_of_the_default(minimal):
    _lim, c = minimal

    # the 3/minute default would have blocked the 4th request
    assert statuses(c, "/r/own-high", 6) == [200] * 5 + [429]


def test_callable_limit_is_not_combined_with_the_default(minimal):
    _lim, c = minimal

    assert statuses(c, "/r/dynamic", 5) == [200] * 4 + [429]


def test_override_defaults_false_adds_the_default_limit(minimal):
    _lim, c = minimal

    assert statuses(c, "/r/plus-defaults", 4) == [200, 200, 200, 429]


def test_limits_are_counted_per_client_ip():
    application = build_minimal_app(fresh_limiter("3/minute"))

    with TestClient(application, client=("203.0.113.10", 50000)) as first, \
            TestClient(application, client=("203.0.113.20", 50000)) as second:
        assert statuses(first, "/r/plain", 4) == [200, 200, 200, 429]
        assert statuses(second, "/r/plain", 3) == [200, 200, 200]
        assert statuses(first, "/r/plain", 1) == [429]


def test_disabled_limiter_never_limits_anything():
    lim = fresh_limiter("1/minute", enabled=False)

    with TestClient(build_minimal_app(lim)) as c:
        for path in ("/r/plain", "/r/sync", "/r/own-low", "/r/dynamic", "/r/nested/deep"):
            assert statuses(c, path, 5) == [200] * 5, path


def test_limiter_can_be_switched_off_and_on_at_runtime(minimal):
    lim, c = minimal

    lim.enabled = False
    assert statuses(c, "/r/plain", 5) == [200] * 5
    lim.enabled = True
    assert statuses(c, "/r/plain", 4) == [200, 200, 200, 429]


def test_redis_outage_on_decorated_and_default_routes_falls_back_to_memory():
    lim = fresh_limiter("3/minute", storage_uri=DEAD_REDIS, in_memory_fallback_enabled=True,
                        swallow_errors=True, storage_options=dict(FAST_FAIL))

    with TestClient(build_minimal_app(lim), raise_server_exceptions=False) as c:
        assert statuses(c, "/r/plain", 4) == [200, 200, 200, 429]
        assert statuses(c, "/r/own-low", 3) == [200, 200, 429]
        assert statuses(c, "/r/exempt", 5) == [200] * 5

    assert lim._storage_dead is True


def test_redis_outage_without_fallback_fails_open_instead_of_500():
    # swallow_errors alone used to crash slowapi (request.state.view_rate_limit unset);
    # enforce_default_limits pre-sets it, so requests just go through unlimited.
    lim = fresh_limiter("2/minute", storage_uri=DEAD_REDIS, swallow_errors=True,
                        storage_options=dict(FAST_FAIL))

    with TestClient(build_minimal_app(lim), raise_server_exceptions=False) as c:
        assert statuses(c, "/r/plain", 3) == [200, 200, 200]
        assert statuses(c, "/r/own-low", 3) == [200, 200, 200]

    assert lim._storage_dead is False


# ------------------------------------------------ the shared limiter itself
def test_shared_limiter_is_built_from_settings():
    settings = get_settings()

    assert main_module.app.state.limiter is limiter  # what slowapi's decorators and the 429 handler use
    assert limiter.enabled == settings.RATE_LIMIT_ENABLED
    assert isinstance(limiter._storage, MemoryStorage)  # REDIS_ENABLED=false in tests
    assert default_limits_of(limiter) == [str(parse(settings.RATE_LIMIT_DEFAULT))]
    assert limiter._in_memory_fallback_enabled is True
    assert limiter._swallow_errors is True
    assert limiter._headers_enabled is False
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", limiter._key_prefix)


def test_build_limiter_uses_redis_with_short_socket_timeouts(monkeypatch):
    monkeypatch.setattr(get_settings(), "RATE_LIMIT_STORAGE_URI", DEAD_REDIS)

    built = rate_limit_module._build_limiter()  # must not connect

    assert isinstance(built._storage, RedisStorage)
    assert built._storage_options == {"socket_connect_timeout": 0.5, "socket_timeout": 0.5}
    assert built._in_memory_fallback_enabled is True
    assert built._swallow_errors is True


def test_build_limiter_follows_settings_and_ignores_a_dotenv_in_the_cwd(monkeypatch, tmp_path):
    # slowapi reads RATELIMIT_* from ./.env on its own; the app points it at an empty file.
    (tmp_path / ".env").write_text("RATELIMIT_ENABLED=false\nRATELIMIT_DEFAULT=1/minute\n"
                                   "RATELIMIT_KEY_PREFIX=fromdotenv\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    settings = get_settings()
    monkeypatch.setattr(settings, "RATE_LIMIT_DEFAULT", "7/minute")
    monkeypatch.setattr(settings, "APP_NAME", "My  Shiny App!!")

    built = rate_limit_module._build_limiter()

    assert built.enabled is True
    assert default_limits_of(built) == ["7 per 1 minute"]
    assert built._key_prefix == "my-shiny-app"


def test_build_limiter_can_be_disabled_and_have_no_default(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "RATE_LIMIT_ENABLED", False)
    monkeypatch.setattr(settings, "RATE_LIMIT_DEFAULT", "")
    monkeypatch.setattr(settings, "APP_NAME", "!!!")

    built = rate_limit_module._build_limiter()

    assert built.enabled is False
    assert built._default_limits == []
    assert built._key_prefix == "app"


def test_stray_ratelimit_environment_variables_are_reported(monkeypatch, caplog):
    monkeypatch.setenv("RATELIMIT_SOMETHING_UNUSED", "1")

    with caplog.at_level(logging.WARNING, logger=rate_limit_module.__name__):
        rate_limit_module._build_limiter()

    assert "RATELIMIT_SOMETHING_UNUSED" in caplog.text


def test_retry_after_falls_back_to_the_full_window_when_storage_fails():
    """Regression: the fallback used to hit an UnboundLocalError and always answer 60 s."""
    from types import SimpleNamespace

    class BrokenStorageLimiter:
        def get_window_stats(self, *args: Any) -> Any:
            raise ConnectionError("redis went away")

    hourly = parse("1/hour")
    request = SimpleNamespace(
        state=SimpleNamespace(view_rate_limit=(hourly, ["127.0.0.1", "/x"])),
        app=SimpleNamespace(state=SimpleNamespace(limiter=SimpleNamespace(limiter=BrokenStorageLimiter()))),
    )
    exc = SimpleNamespace(limit=SimpleNamespace(limit=hourly))
    assert rate_limit_module._retry_after(request, exc) == 3600


def test_rate_limit_keys_use_the_apps_redis_namespace(monkeypatch):
    """Counters live under CACHE_KEY_PREFIX (default: from APP_NAME), like the cache entries."""
    settings = get_settings()
    monkeypatch.setattr(settings, "CACHE_KEY_PREFIX", "Shop Frontend")
    assert rate_limit_module._build_limiter()._key_prefix == "shop-frontend"
    monkeypatch.setattr(settings, "CACHE_KEY_PREFIX", None)
    monkeypatch.setattr(settings, "APP_NAME", "My App")
    assert rate_limit_module._build_limiter()._key_prefix == "my-app"
