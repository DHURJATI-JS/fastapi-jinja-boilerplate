"""End-to-end tests of the REAL app over TCP, with real PostgreSQL, Redis and ClamAV (opt-in).

All three variables must be set, e.g. after ``docker compose up -d db redis clamav``::

    TEST_DATABASE_URL=postgresql+asyncpg://app:app@127.0.0.1:5432/app
    TEST_REDIS_URL=redis://127.0.0.1:6379/0
    TEST_CLAMAV=127.0.0.1:3310
    pytest tests/test_integration_live.py

What the module fixture does:

1. creates a throwaway database next to the one in ``TEST_DATABASE_URL`` (or uses that
   database itself when the role may not CREATE DATABASE) and runs ``manage.py init-db``
   (CREATE EXTENSION vector + ``alembic upgrade head``) against it;
2. starts two app processes with ``manage.py run --no-reload``: A on port 58765
   (``LIVE_APP_PORT``) and B on a port picked by the OS. They share the database, Redis and
   SECRET_KEY, like two workers behind a load balancer;
3. afterwards both processes are always stopped, and the run's Redis keys, database and
   temp folder are removed.

Each run has its own APP_NAME, hence its own rate-limit key prefix in Redis, so runs never
see each other's counters; tests that need their own client IP send ``X-Forwarded-For``
(trusted from 127.0.0.1, see FORWARDED_ALLOW_IPS). The server logs written while a test
ran are printed when it fails. The EICAR test string is only assembled in memory.
"""

from __future__ import annotations

import asyncio
import atexit
import gzip
import hashlib
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
import warnings
from collections.abc import Awaitable, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import httpx2
import pytest
import redis
from sqlalchemy import URL, make_url, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from tests.conftest import CSRF_FIELD_RE, CSRF_META_RE, NONCE_ATTR_RE, NONCE_HEADER_RE

ROOT = Path(__file__).resolve().parents[1]
TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL", "").strip()
TEST_REDIS_URL = os.environ.get("TEST_REDIS_URL", "").strip()
TEST_CLAMAV = os.environ.get("TEST_CLAMAV", "").strip()
APP_PORT = int(os.environ.get("LIVE_APP_PORT", "58765"))
STARTUP_TIMEOUT = 120.0
PASSWORD = "correct horse battery"
SERVICES_UP = {"database": True, "redis": True, "clamav": True, "embeddings": True}  # LLM disabled

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.redis,
    pytest.mark.clamav,
    pytest.mark.skipif(not (TEST_DATABASE_URL and TEST_REDIS_URL and TEST_CLAMAV),
                       reason="set TEST_DATABASE_URL, TEST_REDIS_URL and TEST_CLAMAV=host:port"),
]

T = TypeVar("T")


def _eicar() -> bytes:
    """The EICAR anti-virus test file, assembled at runtime (never stored whole on disk)."""
    return b"".join((
        b"X5O!P%@AP[4\\PZX5",
        b"4(P^)7CC)7}$EICAR",
        b"-STANDARD-ANTIVIR",
        b"US-TEST-FILE!$H+H*",
    ))


# ----------------------------------------------------------------------- database
def _run(coroutine_fn: Callable[[], Awaitable[T]]) -> T:
    """Run ``coroutine_fn()`` on a private event loop in a worker thread."""

    async def main() -> T:
        return await coroutine_fn()

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, main()).result()


def _server_url() -> URL:
    return make_url(TEST_DATABASE_URL).set(drivername="postgresql+asyncpg")


async def _admin(statement: str) -> None:
    engine = create_async_engine(_server_url(), isolation_level="AUTOCOMMIT", poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            await conn.execute(text(statement))
    finally:
        await engine.dispose()


async def _query(url: str, sql: str, params: dict[str, Any]) -> list[tuple[Any, ...]]:
    engine = create_async_engine(url, poolclass=NullPool)
    try:
        async with engine.connect() as conn:
            return [tuple(row) for row in (await conn.execute(text(sql), params)).all()]
    finally:
        await engine.dispose()


def _create_database(run_id: str) -> tuple[str | None, str]:
    """(name of a new database or None, URL the app should use)."""
    name = f"fjb_live_{run_id}"
    try:
        _run(lambda: _admin(f'CREATE DATABASE "{name}"'))
    except DBAPIError as exc:
        if getattr(exc.orig, "sqlstate", None) != "42501":  # anything but insufficient_privilege
            raise
        return None, _server_url().render_as_string(hide_password=False)
    return name, _server_url().set(database=name).render_as_string(hide_password=False)


def _drop_database(name: str) -> None:
    try:
        _run(lambda: _admin(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    except DBAPIError:  # PostgreSQL < 13
        _run(lambda: _admin(f'DROP DATABASE IF EXISTS "{name}"'))


# ------------------------------------------------------------------------ servers
@dataclass
class Server:
    name: str
    process: subprocess.Popen[bytes]
    log_path: Path
    base_url: str = ""

    def log(self, start: int = 0) -> str:
        try:
            with self.log_path.open("rb") as fh:
                fh.seek(start)
                return fh.read().decode("utf-8", "replace")
        except OSError:
            return ""

    def log_size(self) -> int:
        try:
            return self.log_path.stat().st_size
        except OSError:
            return 0


def _start_server(name: str, env: dict[str, str], log_path: Path, port: int | None) -> Server:
    """``manage.py run --no-reload``; ``port=None`` lets the OS pick one (read from the log)."""
    args = [sys.executable, "manage.py", "run", "--no-reload", "--host", "127.0.0.1"]
    if port is None:
        env = {**env, "PORT": "0"}  # manage.py treats "--port 0" as unset; PORT=0 reaches uvicorn
    else:
        args += ["--port", str(port)]
    with log_path.open("wb") as log_file:
        process = subprocess.Popen(  # noqa: S603 - fixed arguments, our own interpreter
            args, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log_file, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    server = Server(name, process, log_path)
    atexit.register(_stop_server, server)  # safety net if pytest is killed before teardown
    return server


def _wait_until_serving(server: Server, client: httpx2.Client) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if server.process.poll() is not None:
            raise RuntimeError(f"app {server.name} exited with {server.process.returncode}:\n{server.log()[-6000:]}")
        if not server.base_url:  # the URL uvicorn really bound (also proves the port was free)
            match = re.search(r"Uvicorn running on (http://127\.0\.0\.1:\d+)", server.log())
            server.base_url = match.group(1) if match else ""
        if server.base_url:
            try:
                if client.get(f"{server.base_url}/healthz").status_code == 200:
                    return
            except httpx2.TransportError:
                pass
        time.sleep(0.25)
    raise RuntimeError(f"app {server.name} did not start within {STARTUP_TIMEOUT}s:\n{server.log()[-6000:]}")


def _stop_server(server: Server) -> None:
    process = server.process
    if process.poll() is None:
        try:  # graceful first: uvicorn runs the lifespan shutdown (closes DB/Redis pools)
            process.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGTERM)
            process.wait(timeout=15)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    if process.poll() is None:
        process.kill()
        process.wait(timeout=15)


# ---------------------------------------------------------------- module fixture
@dataclass
class Live:
    run_id: str
    env: dict[str, str]  # the app processes' environment
    tmp: Path
    database_url: str
    upload_dir: Path
    limiter_prefix: str
    redis: redis.Redis
    a: Server
    b: Server
    servers: list[Server] = field(default_factory=list)

    def query(self, sql: str, **params: Any) -> list[tuple[Any, ...]]:
        return _run(lambda: _query(self.database_url, sql, params))


def _app_env(*, tmp: Path, database_url: str, app_name: str) -> dict[str, str]:
    clamav_host, _, clamav_port = TEST_CLAMAV.rpartition(":")
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("RATELIMIT_", "RATE_LIMIT_"))}
    env.update({
        "ENV_FILE": str(tmp / "missing.env"),  # never read the developer's .env
        "APP_ENV": "development",
        "APP_NAME": app_name,
        "DEBUG": "false",
        "LOG_LEVEL": "INFO",  # uvicorn's "running on" line tells us the OS-assigned port
        "SECRET_KEY": secrets.token_urlsafe(48),
        "ALLOWED_HOSTS": "127.0.0.1,localhost",
        "FORWARDED_ALLOW_IPS": "127.0.0.1",
        "DATABASE_URL": database_url,
        "DB_AUTO_CREATE": "false",  # the schema comes from manage.py init-db (Alembic)
        "REDIS_ENABLED": "true",
        "REDIS_URL": TEST_REDIS_URL,
        "RATE_LIMIT_ENABLED": "true",
        "RATE_LIMIT_DEFAULT": "1000/minute",
        "RATE_LIMIT_LOGIN": "5/minute",
        "CLAMAV_ENABLED": "true",
        "CLAMAV_HOST": clamav_host or "127.0.0.1",
        "CLAMAV_PORT": clamav_port or "3310",
        "CLAMAV_FAIL_OPEN": "false",
        "EMBEDDINGS_ENABLED": "true",
        "EMBEDDINGS_BACKEND": "hash",
        "EMBEDDINGS_PRELOAD": "false",
        "EMBEDDING_DIM": "768",  # what the initial migration creates
        "LLM_ENABLED": "false",
        "BCRYPT_ROUNDS": "4",
        "MINIFY_CACHE_DIR": str(tmp / "minified"),
        "UPLOAD_DIR": str(tmp / "uploads"),
        "WORKERS": "1",
        "RELOAD": "false",
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
    })
    return env


def _cleanup(what: str, action: Callable[[], object]) -> None:
    """Teardown step that must not stop the remaining steps (nor hide the test's own error)."""
    try:
        action()
    except Exception as exc:
        warnings.warn(f"live test cleanup failed ({what}): {exc!r}", stacklevel=2)


@pytest.fixture(scope="module")
def live() -> Iterator[Live]:
    run_id = uuid.uuid4().hex[:10]
    app_name = f"FJB Live {run_id}"
    prefix = re.sub(r"[^a-z0-9]+", "-", app_name.lower()).strip("-")  # as in app/core/rate_limit.py
    tmp = Path(tempfile.mkdtemp(prefix="fjb-live-"))
    redis_client = redis.Redis.from_url(TEST_REDIS_URL, decode_responses=True, socket_timeout=5)
    database: str | None = None
    servers: list[Server] = []
    try:
        database, database_url = _create_database(run_id)
        env = _app_env(tmp=tmp, database_url=database_url, app_name=app_name)
        init = subprocess.run(
            [sys.executable, "manage.py", "init-db"], cwd=ROOT, env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=300, check=False)
        if init.returncode != 0 or "Database is up to date" not in init.stdout:
            pytest.fail(f"manage.py init-db failed ({init.returncode}):\n{init.stdout}\n{init.stderr}")

        with httpx2.Client(timeout=5, trust_env=False) as probe:
            for name, port in (("A", APP_PORT), ("B", None)):
                servers.append(_start_server(name, env, tmp / f"app-{name}.log", port))
                _wait_until_serving(servers[-1], probe)

        yield Live(run_id=run_id, env=env, tmp=tmp, database_url=database_url, upload_dir=tmp / "uploads",
                   limiter_prefix=prefix, redis=redis_client, a=servers[0], b=servers[1], servers=servers)
    finally:
        for server in servers:  # always: never leave an app process behind
            _cleanup(f"stop app {server.name}", lambda server=server: _stop_server(server))

        def delete_rate_limit_keys() -> None:
            keys = list(redis_client.scan_iter(match=f"LIMITS:LIMITER/{prefix}/*", count=500))
            if keys:
                redis_client.delete(*keys)

        _cleanup("redis keys", delete_rate_limit_keys)
        _cleanup("redis client", redis_client.close)
        if database:
            _cleanup(f"drop database {database}", lambda: _drop_database(database))
        shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture(autouse=True)
def _print_server_logs_on_failure(live: Live) -> Iterator[None]:
    """pytest shows captured output only for failing tests: there, these are the server logs."""
    offsets = {server.name: server.log_size() for server in live.servers}
    yield
    for server in live.servers:
        print(f"----- app {server.name} ({server.base_url}) log -----\n{server.log(offsets[server.name])}")


@pytest.fixture
def browser(live: Live) -> Iterator[httpx2.Client]:
    """A browser-like client (own cookie jar) talking to app A over real HTTP."""
    with httpx2.Client(base_url=live.a.base_url, timeout=60, trust_env=False, follow_redirects=False,
                       headers={"Accept": "text/html,application/xhtml+xml"}) as client:
        yield client


def _csrf(client: httpx2.Client, path: str, **kwargs: Any) -> str:
    response = client.get(path, **kwargs)
    assert response.status_code == 200, (path, response.status_code, response.text[:500])
    match = CSRF_FIELD_RE.search(response.text) or CSRF_META_RE.search(response.text)
    assert match, f"no CSRF token on {path}"
    return match.group(1)


def _register(client: httpx2.Client, live: Live) -> str:
    email = f"live-{live.run_id}-{uuid.uuid4().hex[:8]}@example.com"
    token = _csrf(client, "/auth/register")
    response = client.post("/auth/register", data={
        "email": email, "password": PASSWORD, "password_confirm": PASSWORD, "csrf_token": token})
    assert response.status_code == 303, response.text[:500]
    assert response.headers["location"] == "/dashboard"
    return email


# --------------------------------------------------------------------------- tests
def test_readyz_and_status_on_both_processes(live: Live, browser: httpx2.Client) -> None:
    for server in live.servers:  # /readyz: anonymous, database only
        response = browser.get(f"{server.base_url}/readyz")
        assert response.status_code == 200 and response.json() == {"ready": True}

    assert browser.get("/api/v1/status").status_code == 401  # the full report needs a login
    _register(browser, live)
    for server in live.servers:  # one login works on both processes (shared server-side sessions)
        deadline = time.monotonic() + 120  # clamd may still be loading its signatures
        while True:
            response = browser.get(f"{server.base_url}/api/v1/status")
            if response.json().get("services") == SERVICES_UP or time.monotonic() > deadline:
                break
            time.sleep(2)
        assert response.status_code == 200
        assert response.json()["services"] == SERVICES_UP


def test_security_headers_and_request_id_over_real_http(live: Live, browser: httpx2.Client) -> None:
    first, second = browser.get("/"), browser.get("/")
    assert first.status_code == second.status_code == 200
    csp = first.headers["content-security-policy"]
    header_nonces = set(NONCE_HEADER_RE.findall(csp))
    assert len(header_nonces) == 1
    assert set(NONCE_ATTR_RE.findall(first.text)) == header_nonces  # every tag carries this request's nonce
    assert set(NONCE_HEADER_RE.findall(second.headers["content-security-policy"])) != header_nonces
    for directive in ("default-src 'self'", "'strict-dynamic'", "object-src 'none'", "base-uri 'none'",
                      "frame-ancestors 'none'", "form-action 'self'"):
        assert directive in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp

    expected = {
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "referrer-policy": "strict-origin-when-cross-origin",
        "cross-origin-opener-policy": "same-origin",
        "cross-origin-resource-policy": "same-origin",
        "x-xss-protection": "0",
        "cache-control": "no-store",  # HTML is never cached
    }
    assert {name: first.headers.get(name) for name in expected} == expected
    assert "camera=()" in first.headers["permissions-policy"]
    assert "server" not in first.headers  # uvicorn's banner is off
    assert "strict-transport-security" not in first.headers  # HSTS only in production / over HTTPS

    # Not only pages: static files, 404s and rejected hosts carry the headers too.
    static = browser.get("/static/css/app.css")
    missing = browser.get("/no-such-page")
    bad_host = browser.get("/", headers={"Host": "evil.example"})
    assert (static.status_code, missing.status_code, bad_host.status_code) == (200, 404, 400)
    assert static.headers["content-type"].startswith("text/css")
    for response in (static, missing, bad_host):
        assert response.headers["x-content-type-options"] == "nosniff"
        assert "content-security-policy" in response.headers

    # X-Request-ID: generated, unique, echoed when well formed, replaced when not.
    generated = {first.headers["x-request-id"], second.headers["x-request-id"]}
    assert len(generated) == 2 and all(re.fullmatch(r"[0-9a-f]{32}", value) for value in generated)
    assert browser.get("/healthz", headers={"X-Request-ID": "live-test-0001"}).headers["x-request-id"] == (
        "live-test-0001")
    replaced = browser.get("/healthz", headers={"X-Request-ID": "bad id!"}).headers["x-request-id"]
    assert re.fullmatch(r"[0-9a-f]{32}", replaced)


def test_gzip_compresses_large_html_pages(live: Live, browser: httpx2.Client) -> None:
    with browser.stream("GET", "/", headers={"Accept-Encoding": "gzip"}) as response:
        raw = b"".join(response.iter_raw())  # bytes exactly as they came over the wire
    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"
    assert "accept-encoding" in response.headers.get("vary", "").lower()
    html = gzip.decompress(raw)
    assert len(html) > 1024 and len(raw) < len(html)
    assert html.rstrip().endswith(b"</html>")

    plain = browser.get("/", headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in plain.headers and plain.text.rstrip().endswith("</html>")
    small = browser.get("/healthz", headers={"Accept-Encoding": "gzip"})
    assert "content-encoding" not in small.headers  # below GZipMiddleware's minimum_size


def test_register_logout_login_with_csrf_and_shared_sessions(live: Live, browser: httpx2.Client) -> None:
    email = _register(browser, live)
    dashboard = browser.get("/dashboard")
    assert dashboard.status_code == 200 and email in dashboard.text

    token = _csrf(browser, "/dashboard")
    assert browser.post("/auth/logout", data={}).status_code == 403  # token missing
    assert browser.post("/auth/logout", data={"csrf_token": "forged"}).status_code == 403
    cross_site = browser.post("/auth/logout", data={"csrf_token": token}, headers={"Origin": "http://evil.example"})
    assert cross_site.status_code == 403
    logout = browser.post("/auth/logout", data={"csrf_token": token})
    assert logout.status_code == 303 and logout.headers["location"] == "/"
    redirect = browser.get("/dashboard")
    assert redirect.status_code == 303 and redirect.headers["location"].startswith("/auth/login?next=")

    token = _csrf(browser, "/auth/login")
    wrong = browser.post("/auth/login", data={"email": email, "password": "not the password", "csrf_token": token})
    assert wrong.status_code == 400 and "Invalid e-mail or password." in wrong.text
    login = browser.post("/auth/login", data={"email": email, "password": PASSWORD, "csrf_token": token})
    assert login.status_code == 303 and login.headers["location"] == "/dashboard"
    assert email in browser.get("/dashboard").text

    # Same SECRET_KEY + database: the session cookie works on the other process too.
    other = browser.get(f"{live.b.base_url}/dashboard")
    assert other.status_code == 200 and email in other.text


def test_clean_upload_is_scanned_and_stored(live: Live, browser: httpx2.Client) -> None:
    _register(browser, live)
    token = _csrf(browser, "/uploads")
    content = f"hello from the live test {live.run_id}\n".encode()
    sha256 = hashlib.sha256(content).hexdigest()
    before = set(live.upload_dir.iterdir()) if live.upload_dir.exists() else set()

    response = browser.post("/uploads", data={"csrf_token": token},
                            files={"file": ("notes.txt", content, "text/plain")})
    assert response.status_code == 303, response.text[:500]
    assert response.headers["location"] == "/uploads"
    page = browser.get("/uploads")
    assert "Uploaded notes.txt (clean)." in page.text and sha256[:12] in page.text

    [stored] = set(live.upload_dir.iterdir()) - before  # random name, original kept as metadata
    assert re.fullmatch(r"[0-9a-f]{32}\.txt", stored.name)
    assert stored.read_bytes() == content
    assert not list(live.upload_dir.glob(".upload-*"))  # no temp files left behind
    rows = live.query("SELECT original_name, stored_name, content_type, size_bytes, scan_result "
                      "FROM uploads WHERE sha256 = :sha256", sha256=sha256)
    assert rows == [("notes.txt", stored.name, "text/plain", len(content), "clean")]


def test_eicar_upload_is_rejected_with_its_signature(live: Live, browser: httpx2.Client) -> None:
    payload = _eicar()
    assert hashlib.sha256(payload).hexdigest() == "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"
    _register(browser, live)
    token = _csrf(browser, "/uploads")
    before = set(live.upload_dir.iterdir()) if live.upload_dir.exists() else set()

    response = browser.post("/uploads", data={"csrf_token": token},
                            files={"file": ("eicar.txt", payload, "text/plain")})
    assert response.status_code == 422, response.text[:500]
    found = re.search(r"Malware detected \(([^)]+)\)", response.text)
    assert found and "eicar" in found.group(1).lower(), response.text[:2000]
    assert response.headers["x-content-type-options"] == "nosniff"

    after = set(live.upload_dir.iterdir()) if live.upload_dir.exists() else set()
    assert after == before  # scanned before anything is written
    assert live.query("SELECT count(*) FROM uploads WHERE original_name = 'eicar.txt'") == [(0,)]


def test_rate_limits_live_in_redis_and_are_shared_by_both_processes(live: Live, browser: httpx2.Client) -> None:
    client_ip = "198.51.100.23"  # documentation range; the per-run key prefix keeps runs apart
    as_client = {"X-Forwarded-For": client_ip}
    token = _csrf(browser, "/auth/login", headers=as_client)
    form = {"email": f"nobody-{live.run_id}@example.com", "password": "wrong password", "csrf_token": token}
    a, b = live.a.base_url, live.b.base_url

    # RATE_LIMIT_LOGIN=5/minute: 3 attempts on A + 2 on B use up ONE shared budget ...
    statuses = [browser.post(f"{base}/auth/login", data=form, headers=as_client).status_code
                for base in (a, a, a, b, b)]
    assert statuses == [400] * 5
    # ... so A refuses the 6th (HTML page for browsers) and B the 7th (JSON for API clients).
    blocked = browser.post(f"{a}/auth/login", data=form, headers=as_client)
    assert blocked.status_code == 429
    assert 1 <= int(blocked.headers["retry-after"]) <= 60
    assert "Too many requests" in blocked.text and blocked.headers["content-type"].startswith("text/html")
    assert blocked.headers["x-content-type-options"] == "nosniff"
    api = browser.post(f"{b}/auth/login", data=form, headers={**as_client, "Accept": "application/json"})
    assert api.status_code == 429 and "retry-after" in api.headers
    assert "Too many requests" in api.json()["detail"]

    # Key layout (limits + slowapi): LIMITS:LIMITER/<APP_NAME slug>/<client ip>/<path>/<amount>/<n>/<unit>
    keys = set(live.redis.scan_iter(match=f"LIMITS:LIMITER/{live.limiter_prefix}/{client_ip}/*", count=500))
    [login_key] = [key for key in keys if key.endswith("/auth/login/5/1/minute")]  # @limiter.limit(login)
    assert int(live.redis.get(login_key) or 0) == 7  # every hit of both processes
    assert 0 < live.redis.ttl(login_key) <= 60
    [page_key] = [key for key in keys if key.endswith("/auth/login/1000/1/minute")]  # RATE_LIMIT_DEFAULT
    assert int(live.redis.get(page_key) or 0) == 1  # the GET of the login page
    assert keys == {login_key, page_key}, keys

    other_client = {"X-Forwarded-For": "203.0.113.7"}  # limits are per client IP
    assert browser.post(f"{a}/auth/login", data=form, headers=other_client).status_code == 400


def test_cached_results_live_in_redis_namespaced_per_application(live: Live) -> None:
    """``@cached`` against the real Redis: entries expire, and two applications sharing one
    Redis server (different ``CACHE_KEY_PREFIX``) never read each other's entries."""
    from redis.asyncio import Redis as AsyncRedis

    from app.core.config import get_settings
    from app.decorators.cache import cached
    from app.services import redis_client

    calls: list[int] = []

    @cached(ttl=30)
    async def square(x: int) -> int:
        calls.append(x)
        return x * x

    settings = get_settings()
    saved = (redis_client._client, redis_client._down_until, settings.CACHE_KEY_PREFIX)

    async def scenario() -> list[int]:
        client = AsyncRedis.from_url(TEST_REDIS_URL, decode_responses=True)
        redis_client._client, redis_client._down_until = client, 0.0
        try:
            settings.CACHE_KEY_PREFIX = f"live-a-{live.run_id}"
            first, again = await square(7), await square(7)  # computed once, then from Redis
            settings.CACHE_KEY_PREFIX = f"live-b-{live.run_id}"
            other_app = await square(7)  # another application: computes its own entry
            return [first, again, other_app]
        finally:
            await client.aclose()

    try:
        assert _run(scenario) == [49, 49, 49]
    finally:
        redis_client._client, redis_client._down_until, settings.CACHE_KEY_PREFIX = saved
    assert calls == [7, 7]
    keys = sorted(live.redis.scan_iter(match=f"live-*-{live.run_id}:cache:*", count=500))
    try:
        assert [key.split(":", 1)[0] for key in keys] == [f"live-a-{live.run_id}", f"live-b-{live.run_id}"]
        assert all(0 < live.redis.ttl(key) <= 30 for key in keys)
    finally:
        if keys:
            live.redis.delete(*keys)


def test_documents_are_embedded_and_found_by_pgvector_search(live: Live, browser: httpx2.Client) -> None:
    _register(browser, live)
    token = _csrf(browser, "/search")
    tag = f"run{live.run_id}"
    documents = {
        f"{tag} rockets": "rockets launch satellites into orbit around the earth",
        f"{tag} bread": "sourdough bread needs flour water salt and patience",
        f"{tag} cats": "cats purr and sleep on warm sunny windowsills",
    }
    for title, content in documents.items():
        response = browser.post("/search/documents", data={"title": title, "content": content, "csrf_token": token})
        assert response.status_code == 303 and response.headers["location"] == "/search"
    assert "Document embedded and saved." in browser.get("/search").text

    rows = live.query("SELECT title, vector_dims(embedding) FROM documents WHERE title LIKE :tag ORDER BY id",
                      tag=f"{tag} %")
    assert rows == [(title, 768) for title in documents]

    query = {"q": "rockets launch satellites into orbit", "limit": 50}
    for base in (live.a.base_url, live.b.base_url):  # both processes search the same pgvector data
        hits = browser.get(f"{base}/api/v1/search", params=query, headers={"Accept": "application/json"}).json()
        ours = [hit for hit in hits if hit["title"].startswith(tag)]
        assert len(ours) == 3 and ours[0]["title"] == f"{tag} rockets"
        scores = [hit["score"] for hit in hits]
        assert scores == sorted(scores, reverse=True) and ours[0]["score"] > 0.5

    page = browser.get("/search", params={"q": query["q"]})
    assert page.status_code == 200 and f"{tag} rockets" in page.text
