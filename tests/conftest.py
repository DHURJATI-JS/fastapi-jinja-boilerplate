"""Shared test fixtures.

The environment is configured *before* the app is imported: SQLite in a temp folder,
no Redis/ClamAV/LLM network calls, hash embeddings, fast bcrypt, in-memory rate limits,
and the developer's own ``.env`` is ignored (ENV_FILE points to a missing file).

Integration tests against real services are opt-in via environment variables:
``TEST_DATABASE_URL`` (PostgreSQL + pgvector), ``TEST_REDIS_URL``, ``TEST_CLAMAV``
(host:port) and ``TEST_EMBEDDING_MODEL``.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="fjb-tests-"))
os.environ.update({
    "ENV_FILE": str(_TMP / "no.env"),  # never read the developer's .env in tests
    "APP_ENV": "test",
    "DEBUG": "false",
    "SECRET_KEY": "test-secret-key-for-the-test-suite-0123456789",
    "DATABASE_URL": f"sqlite+aiosqlite:///{(_TMP / 'test.db').as_posix()}",
    "DB_AUTO_CREATE": "true",
    "REDIS_ENABLED": "false",
    "CLAMAV_ENABLED": "false",
    "EMBEDDINGS_BACKEND": "hash",
    "EMBEDDINGS_PRELOAD": "false",
    "LLM_ENABLED": "true",
    "LLM_BASE_URL": "http://127.0.0.1:9/v1",  # discard port: nothing ever listens there
    "LLM_MAX_RETRIES": "0",
    "BCRYPT_ROUNDS": "4",
    "RATE_LIMIT_ENABLED": "true",
    "RATE_LIMIT_DEFAULT": "1000/minute",
    "MINIFY_CACHE_DIR": str(_TMP / "minified"),
    "UPLOAD_DIR": str(_TMP / "uploads"),
    "ALLOWED_HOSTS": "*",
    "LOG_LEVEL": "WARNING",
})
for _key in [k for k in os.environ if k.upper().startswith("RATELIMIT_")]:
    del os.environ[_key]

from fastapi.testclient import TestClient  # noqa: E402

from app.core import config as _config  # noqa: E402
from app.core.rate_limit import limiter  # noqa: E402
from app.main import app as _app  # noqa: E402

_BASELINE_SETTINGS = _config._override  # None: settings come from the environment above

CSRF_FIELD_RE = re.compile(r'name="csrf_token" value="([^"]+)"')
CSRF_META_RE = re.compile(r'<meta name="csrf-token" content="([^"]+)"')
NONCE_ATTR_RE = re.compile(r'nonce="([^"]*)"')
NONCE_HEADER_RE = re.compile(r"'nonce-([^']+)'")


@pytest.fixture(scope="session")
def tmp_root() -> Path:
    return _TMP


@pytest.fixture(scope="session")
def app():
    return _app


@pytest.fixture
def client(app) -> Iterator[TestClient]:
    """A fresh browser-like client (own cookie jar) with the app lifespan running."""
    with TestClient(app, base_url="http://testserver") as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _restore_global_settings() -> Iterator[None]:
    """``create_app(custom_settings)`` makes those settings global (``set_settings``);
    put the suite's own settings back after every test so nothing leaks into the next one.

    Restores the value captured at import time, not one saved per test: module-scoped
    fixtures run *before* this fixture, so a per-test snapshot could already be "leaked"."""
    yield
    _config.set_settings(_BASELINE_SETTINGS)


@pytest.fixture(autouse=True)
def _reset_rate_limits() -> Iterator[None]:
    limiter.reset()
    yield
    limiter.reset()


def get_csrf(client: TestClient, path: str = "/auth/login") -> str:
    """GET ``path`` and return the CSRF token rendered into the page."""
    response = client.get(path)
    match = CSRF_FIELD_RE.search(response.text) or CSRF_META_RE.search(response.text)
    assert match, f"no CSRF token found on {path} ({response.status_code})"
    return match.group(1)


_counter = {"n": 0}


def register(client: TestClient, email: str | None = None, password: str = "correct horse battery") -> str:
    """Register (and thereby log in) a new user; returns the e-mail."""
    _counter["n"] += 1
    email = email or f"user{_counter['n']}-{os.getpid()}@example.com"
    token = get_csrf(client, "/auth/register")
    response = client.post("/auth/register", data={
        "email": email, "password": password, "password_confirm": password, "csrf_token": token,
    }, follow_redirects=False)
    assert response.status_code == 303, response.text[:500]
    return email


@pytest.fixture
def logged_in_client(client: TestClient) -> TestClient:
    register(client)
    return client
