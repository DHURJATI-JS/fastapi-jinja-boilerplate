"""Security headers + the strict per-request CSP nonce, on every kind of response.

Covered: HTML pages, JSON, 404, 405, static files, 413, 429 and unhandled 500s; exactly one
``content-security-policy`` header whose nonce equals every ``nonce="..."`` in the body and
changes on every request (also under concurrency); lowercase header names; HSTS and
``upgrade-insecure-requests`` only in production; headers set by a route win; ``no-store``
for HTML vs ``public, max-age`` for static files; ``/docs`` + ``/redoc`` exempt from the CSP
while the API docs are enabled.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator

import httpx2
import pytest
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.routing import Route

from app.core.config import Settings, get_settings
from app.core.security_headers import (
    NONCE_PLACEHOLDER,
    PERMISSIONS_POLICY,
    SecureFastAPI,
    SecurityHeadersMiddleware,
    build_csp,
    get_csp_nonce,
    render_policy,
    security_headers_options,
    secweb_headers,
)
from app.core.templating import init_templates, render
from app.main import create_app
from tests.conftest import NONCE_ATTR_RE, NONCE_HEADER_RE, get_csrf, register

EXPECTED_HEADERS = {
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "strict-origin-when-cross-origin",
    "cross-origin-opener-policy": "same-origin",
    "cross-origin-resource-policy": "same-origin",
    "cross-origin-embedder-policy": "unsafe-none",
    "origin-agent-cluster": "?1",
    "x-permitted-cross-domain-policies": "none",
    "x-dns-prefetch-control": "off",
    "x-download-options": "noopen",
    "x-xss-protection": "0",
}
NONCE_VALUE_RE = re.compile(r"^[A-Za-z0-9_-]{22}$")  # secrets.token_urlsafe(16)
SCRIPT_TAG_RE = re.compile(r"<script\b[^>]*>", re.IGNORECASE)
STYLE_TAG_RE = re.compile(r"<style\b[^>]*>", re.IGNORECASE)
INLINE_HANDLER_RE = re.compile(r"<[a-z][^>]*\son[a-z]+\s*=", re.IGNORECASE)
STYLE_ATTR_RE = re.compile(r"<[a-z][^>]*\sstyle\s*=", re.IGNORECASE)
JS_URL_RE = re.compile(r"""\b(?:href|src|action|formaction)\s*=\s*["']?\s*javascript:""", re.IGNORECASE)
PROD_SECRET = "production-secret-key-0123456789-abcdefghijkl"


# --------------------------------------------------------------------- helpers
def parse_csp(value: str) -> dict[str, list[str]]:
    directives: dict[str, list[str]] = {}
    for part in value.split(";"):
        tokens = part.split()
        if tokens:
            assert tokens[0] not in directives, f"duplicate CSP directive {tokens[0]!r}"
            directives[tokens[0]] = tokens[1:]
    return directives


def assert_security_headers(response, *, csp: bool = True) -> str | None:
    """Assert the complete header set of ``response``; returns the CSP nonce."""
    headers = response.headers
    for name, value in EXPECTED_HEADERS.items():
        assert headers.get_list(name) == [value], f"{name}: {headers.get_list(name)!r}"
    assert headers.get_list("permissions-policy") == [PERMISSIONS_POLICY]
    for feature in ("camera=()", "microphone=()", "geolocation=()", "payment=()", "usb=()"):
        assert feature in headers["permissions-policy"]
    assert "strict-transport-security" not in headers, "HSTS must only be sent in production"

    raw_names = [name for name, _value in headers.raw]
    assert raw_names == [name.lower() for name in raw_names], f"mixed-case header names: {raw_names}"

    policies = headers.get_list("content-security-policy")
    if not csp:
        assert policies == []
        return None
    assert len(policies) == 1, f"expected exactly one CSP header, got {policies!r}"
    assert "content-security-policy-report-only" not in headers
    policy = policies[0]
    assert NONCE_PLACEHOLDER not in policy
    nonces = set(NONCE_HEADER_RE.findall(policy))
    assert len(nonces) == 1, policy
    nonce = nonces.pop()
    assert NONCE_VALUE_RE.match(nonce), nonce

    directives = parse_csp(policy)
    assert directives["default-src"] == ["'self'"]
    assert directives["script-src"] == [f"'nonce-{nonce}'", "'strict-dynamic'"]
    assert directives["style-src"] == ["'self'", f"'nonce-{nonce}'"]
    assert directives["img-src"] == ["'self'", "data:"]
    assert directives["object-src"] == ["'none'"]
    assert directives["base-uri"] == ["'none'"]
    assert directives["frame-ancestors"] == ["'none'"]
    assert directives["frame-src"] == ["'none'"]
    assert directives["form-action"] == ["'self'"]
    assert "upgrade-insecure-requests" not in directives  # production only
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy
    return nonce


def assert_body_nonces(response, nonce: str) -> None:
    """Every nonce attribute in the HTML equals the header nonce, and every <script> has one."""
    body_nonces = NONCE_ATTR_RE.findall(response.text)
    assert body_nonces, "the page has no nonce attribute at all"
    assert set(body_nonces) == {nonce}
    for tag in SCRIPT_TAG_RE.findall(response.text):
        assert f'nonce="{nonce}"' in tag, f"script tag without the request nonce: {tag}"


# --------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def fresh_app() -> Iterator[FastAPI]:
    """A second app from the real factory with a few extra routes for edge cases."""
    application = create_app()

    @application.get("/boom")
    async def boom() -> None:
        raise RuntimeError("kaboom - internal detail that must never reach the client")

    @application.get("/route-headers")
    async def route_headers() -> HTMLResponse:
        return HTMLResponse("<p>own headers</p>", headers={
            "Content-Security-Policy": "default-src 'none'",
            "X-Frame-Options": "SAMEORIGIN",
            "Cache-Control": "private, max-age=60",
        })

    @application.get("/route-csp-render")
    async def route_csp_render() -> HTMLResponse:
        return render("index.html", {"title": "x", "features": []},
                      headers={"content-security-policy": "default-src 'none'"})

    shared = PlainTextResponse("the same Response object every time")

    @application.get("/shared-response")
    async def shared_response() -> PlainTextResponse:
        return shared

    @application.get("/docs-public", response_class=HTMLResponse)
    async def docs_public() -> HTMLResponse:
        return HTMLResponse("<h1>user-facing docs page</h1>")

    @application.get("/redocument", response_class=HTMLResponse)
    async def redocument() -> HTMLResponse:
        return HTMLResponse("<h1>an ordinary page</h1>")

    yield application
    init_templates(get_settings())  # create_app() re-initialised the shared Jinja environment


@pytest.fixture
def fresh_client(fresh_app: FastAPI) -> TestClient:
    # No lifespan needed for these routes; unhandled errors become real 500 responses.
    return TestClient(fresh_app, raise_server_exceptions=False)


@pytest.fixture
def fast_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """/api/v1/status and /dashboard ping the (unreachable) LLM gateway: stub the checks."""
    async def _status() -> dict[str, bool]:
        return {"database": True}

    monkeypatch.setattr("app.routers.api.v1.status.service_status", _status)
    monkeypatch.setattr("app.routers.dashboard.service_status", _status)


def _tiny_app(options: dict) -> SecurityHeadersMiddleware:
    async def page(request: Request) -> HTMLResponse:
        nonce = get_csp_nonce(request)
        return HTMLResponse(f'<html><script nonce="{nonce}">1</script></html>')

    return SecurityHeadersMiddleware(Starlette(routes=[Route("/", page)]), **options)


# ------------------------------------------------------------------ HTML pages
def test_html_page_has_full_header_set_and_matching_nonce(client):
    response = client.get("/")
    assert response.status_code == 200
    nonce = assert_security_headers(response)
    assert_body_nonces(response, nonce)
    assert response.headers.get_list("cache-control") == ["no-store"]
    assert response.headers["x-request-id"]


@pytest.mark.parametrize("path", ["/auth/login", "/auth/register"])
def test_form_pages_have_headers_and_nonce(client, path):
    response = client.get(path)
    assert response.status_code == 200
    nonce = assert_security_headers(response)
    assert_body_nonces(response, nonce)
    assert response.headers.get_list("cache-control") == ["no-store"]


def assert_strict_csp_compatible(response) -> None:
    """Markup a nonce + 'strict-dynamic' policy would silently block must not be present."""
    nonce = assert_security_headers(response)
    assert_body_nonces(response, nonce)
    assert not INLINE_HANDLER_RE.search(response.text), INLINE_HANDLER_RE.search(response.text)
    assert not STYLE_ATTR_RE.search(response.text), STYLE_ATTR_RE.search(response.text)
    assert not JS_URL_RE.search(response.text), JS_URL_RE.search(response.text)
    for tag in STYLE_TAG_RE.findall(response.text):
        assert f'nonce="{nonce}"' in tag, tag


@pytest.mark.parametrize("path", ["/", "/auth/login", "/auth/register", "/search"])
def test_anonymous_pages_are_strict_csp_compatible(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert_strict_csp_compatible(response)


@pytest.mark.parametrize("path", ["/", "/search", "/ai/chat", "/uploads", "/dashboard"])
def test_logged_in_pages_are_strict_csp_compatible(logged_in_client, fast_status, path):
    response = logged_in_client.get(path)
    assert response.status_code == 200
    assert_strict_csp_compatible(response)
    assert "Log out" in response.text  # really rendered for the logged-in user


def test_nonce_is_fresh_for_every_request(client):
    nonces = []
    for _ in range(6):
        response = client.get("/")
        nonce = assert_security_headers(response)
        assert_body_nonces(response, nonce)
        nonces.append(nonce)
    assert len(set(nonces)) == len(nonces)


async def test_concurrent_requests_each_get_their_own_nonce(app):
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://testserver") as async_client:
        responses = await asyncio.gather(*(async_client.get("/", params={"n": str(i)}) for i in range(25)))
    nonces = []
    for response in responses:
        assert response.status_code == 200
        nonce = assert_security_headers(response)
        assert_body_nonces(response, nonce)
        nonces.append(nonce)
    assert len(set(nonces)) == len(responses)


# ------------------------------------------------------------------------ JSON
@pytest.mark.parametrize("path", ["/healthz", "/readyz", "/openapi.json"])
def test_json_responses_have_headers_and_csp(client, fast_status, path):
    first = client.get(path)
    second = client.get(path)
    for response in (first, second):
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("application/json")
    assert assert_security_headers(first) != assert_security_headers(second)
    assert "no-store" not in first.headers.get("cache-control", "")  # no-store is for HTML only


def test_json_401_and_logged_in_api_responses_have_headers(client, fast_status):
    denied = client.get("/api/v1/status")  # login required
    assert denied.status_code == 401 and denied.json() == {"detail": "Authentication required"}
    assert_security_headers(denied)

    register(client)  # logs the same client in
    allowed = client.get("/api/v1/status")
    assert allowed.status_code == 200 and allowed.headers["content-type"].startswith("application/json")
    assert_security_headers(allowed)


# -------------------------------------------------------------------- 404/405
def test_404_html_and_json_have_headers(client):
    html = client.get("/definitely-not-here", headers={"accept": "text/html"})
    assert html.status_code == 404 and html.headers["content-type"].startswith("text/html")
    assert_body_nonces(html, assert_security_headers(html))
    assert html.headers.get_list("cache-control") == ["no-store"]

    api = client.get("/api/v1/definitely-not-here")
    assert api.status_code == 404 and api.headers["content-type"].startswith("application/json")
    assert_security_headers(api)


@pytest.mark.parametrize(("method", "path", "kind"), [
    ("DELETE", "/", "text/html"),
    ("PUT", "/healthz", "text/html"),
    ("POST", "/api/v1/status", "application/json"),
])
def test_405_has_headers(client, method, path, kind):
    response = client.request(method, path)
    assert response.status_code == 405
    assert response.headers["content-type"].startswith(kind)
    assert response.headers["allow"] == "GET"
    nonce = assert_security_headers(response)
    if kind == "text/html":
        assert_body_nonces(response, nonce)


# ---------------------------------------------------------------------- static
@pytest.mark.parametrize(("path", "content_type"), [
    ("/static/css/app.css", "text/css"),
    ("/static/js/app.js", "text/javascript"),
    ("/static/img/favicon.svg", "image/svg+xml"),
])
def test_static_files_have_headers_and_public_cache(client, path, content_type):
    response = client.get(path)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith(content_type)  # correct MIME matters under nosniff
    assert_security_headers(response)
    assert response.headers.get_list("cache-control") == [f"public, max-age={get_settings().STATIC_CACHE_MAX_AGE}"]


def test_static_head_and_304_keep_headers(client):
    head = client.head("/static/js/app.js")
    assert head.status_code == 200 and head.content == b""
    assert_security_headers(head)

    etag = client.get("/static/js/app.js").headers["etag"]
    not_modified = client.get("/static/js/app.js", headers={"if-none-match": etag})
    assert not_modified.status_code == 304
    assert_security_headers(not_modified)
    assert not_modified.headers.get_list("cache-control") == [f"public, max-age={get_settings().STATIC_CACHE_MAX_AGE}"]


def test_missing_static_file_is_a_404_with_headers(client):
    response = client.get("/static/css/nope.css")
    assert response.status_code == 404
    assert_security_headers(response)


# ------------------------------------------------------------------ 413 / 429
def test_413_from_body_limit_has_headers(client):
    too_big = get_settings().max_request_bytes + 1
    response = client.post("/auth/login", content=b"x", headers={
        "content-length": str(too_big),
        "content-type": "application/x-www-form-urlencoded",
        "accept": "text/html",
    })
    assert response.status_code == 413
    assert response.headers["content-type"].startswith("text/html")
    nonce = assert_security_headers(response)
    assert_body_nonces(response, nonce)  # rendered outside the session, still with the nonce
    assert response.headers.get_list("cache-control") == ["no-store"]
    assert response.headers["x-request-id"]


def test_429_has_headers(client):
    token = get_csrf(client)
    statuses = []
    response = None
    for _ in range(6):  # RATE_LIMIT_LOGIN = 5/minute
        response = client.post("/auth/login", data={
            "email": "nobody@example.com", "password": "wrong password", "csrf_token": token,
        }, headers={"accept": "text/html"})
        statuses.append(response.status_code)
    assert statuses == [400] * 5 + [429]
    assert response is not None
    assert int(response.headers["retry-after"]) >= 1
    nonce = assert_security_headers(response)
    assert_body_nonces(response, nonce)


# ------------------------------------------------------------------------- 500
def test_unhandled_500_html_has_headers(fresh_client):
    response = fresh_client.get("/boom", headers={"accept": "text/html"})
    assert response.status_code == 500
    assert response.headers["content-type"].startswith("text/html")
    nonce = assert_security_headers(response)
    assert_body_nonces(response, nonce)  # the nonce reaches the 500 handler through scope state
    assert response.headers.get_list("cache-control") == ["no-store"]
    assert "kaboom" not in response.text


def test_unhandled_500_json_has_headers(fresh_client):
    response = fresh_client.get("/boom", headers={"accept": "application/json"})
    assert response.status_code == 500
    assert response.json() == {"detail": "Something went wrong on our side. The error has been logged."}
    assert_security_headers(response)


# ------------------------------------------------------------- route overrides
def test_headers_set_by_the_route_win_without_duplicates(fresh_client):
    response = fresh_client.get("/route-headers")
    assert response.status_code == 200
    assert response.headers.get_list("content-security-policy") == ["default-src 'none'"]
    assert response.headers.get_list("x-frame-options") == ["SAMEORIGIN"]
    assert response.headers.get_list("cache-control") == ["private, max-age=60"]  # no extra no-store
    assert response.headers.get_list("x-content-type-options") == ["nosniff"]  # the rest is still added


def test_route_set_csp_wins_for_rendered_templates(fresh_client):
    response = fresh_client.get("/route-csp-render")
    assert response.status_code == 200
    assert response.headers.get_list("content-security-policy") == ["default-src 'none'"]
    assert response.headers.get_list("x-frame-options") == ["DENY"]


def test_reused_response_object_does_not_accumulate_headers(fresh_client):
    counts = []
    for _ in range(3):
        response = fresh_client.get("/shared-response")
        assert response.status_code == 200
        assert_security_headers(response)
        counts.append(len(response.headers.raw))
    assert len(set(counts)) == 1


# ------------------------------------------------------------------- API docs
@pytest.mark.parametrize("path", ["/docs", "/redoc", "/docs/oauth2-redirect"])
def test_docs_pages_are_exempt_from_csp_while_docs_are_enabled(client, path):
    assert get_settings().docs_enabled
    response = client.get(path)
    assert response.status_code == 200
    assert_security_headers(response, csp=False)  # everything except the CSP
    assert response.headers.get_list("cache-control") == ["no-store"]


def test_openapi_schema_keeps_the_csp(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert_security_headers(response)


@pytest.mark.parametrize("path", ["/docs-public", "/redocument"])
def test_csp_exemption_is_limited_to_the_docs_pages(fresh_client, path):
    response = fresh_client.get(path)
    assert response.status_code == 200
    assert len(response.headers.get_list("content-security-policy")) == 1


# ------------------------------------------------------- production settings
def _production_settings(**overrides) -> Settings:
    return Settings(APP_ENV="production", SECRET_KEY=PROD_SECRET, ALLOWED_HOSTS=["example.com"], **overrides)


def test_production_options_add_hsts_and_upgrade_insecure_requests():
    prod = _production_settings()
    assert prod.is_production and prod.hsts_enabled and not prod.docs_enabled
    options = security_headers_options(prod)
    assert options is not None
    headers = dict(options["static_headers"])
    assert headers[b"strict-transport-security"] == f"max-age={prod.HSTS_MAX_AGE}; includeSubDomains".encode()
    assert b"preload" not in headers[b"strict-transport-security"]
    assert all(name == name.lower() for name in headers)
    assert options["csp_skip_paths"] == ()  # docs are off in production: nothing is exempt
    assert options["csp_report_only"] is False

    csp = build_csp(prod)
    assert csp["upgrade-insecure-requests"] == []
    assert csp["script-src"] == [f"'nonce-{NONCE_PLACEHOLDER}'", "'strict-dynamic'"]
    assert render_policy(csp).endswith("; upgrade-insecure-requests")


def test_production_headers_are_applied_to_responses():
    prod = _production_settings(HSTS_PRELOAD=True)
    with TestClient(_tiny_app(security_headers_options(prod))) as tiny:
        response = tiny.get("/")
    assert response.headers["strict-transport-security"] == f"max-age={prod.HSTS_MAX_AGE}; includeSubDomains; preload"
    policy = response.headers["content-security-policy"]
    directives = parse_csp(policy)
    assert directives["upgrade-insecure-requests"] == []
    nonce = NONCE_HEADER_RE.findall(policy)[0]
    assert NONCE_ATTR_RE.findall(response.text) == [nonce]


def test_no_hsts_or_upgrade_outside_production():
    current = get_settings()
    assert current.APP_ENV == "test" and not current.hsts_enabled
    assert all(name != b"strict-transport-security" for name, _value in secweb_headers(current))
    assert "upgrade-insecure-requests" not in build_csp(current)
    development = Settings(APP_ENV="development")
    assert all(name != b"strict-transport-security" for name, _value in secweb_headers(development))


def test_hsts_can_be_forced_on_outside_production():
    development = Settings(APP_ENV="development", HSTS_ENABLED=True, HSTS_MAX_AGE=31536000)
    headers = dict(secweb_headers(development))
    assert headers[b"strict-transport-security"] == b"max-age=31536000; includeSubDomains"


def test_hsts_can_be_disabled_in_production():
    headers = dict(secweb_headers(_production_settings(HSTS_ENABLED=False)))
    assert b"strict-transport-security" not in headers


# -------------------------------------------------------- policy construction
def test_build_csp_extras_and_report_uri():
    settings = Settings(
        CSP_EXTRA_IMG_SRC="https://img.example.com",
        CSP_EXTRA_CONNECT_SRC="https://api.example.com,wss://ws.example.com",
        CSP_EXTRA_FONT_SRC="https://fonts.example.com",
        CSP_EXTRA_STYLE_SRC="https://css.example.com",
        CSP_EXTRA_FRAME_SRC="https://www.youtube-nocookie.com",
        CSP_REPORT_URI="/csp-report",
    )
    csp = build_csp(settings)
    assert csp["img-src"] == ["'self'", "data:", "https://img.example.com"]
    assert csp["connect-src"] == ["'self'", "https://api.example.com", "wss://ws.example.com"]
    assert csp["font-src"] == ["'self'", "https://fonts.example.com"]
    assert csp["style-src"] == ["'self'", f"'nonce-{NONCE_PLACEHOLDER}'", "https://css.example.com"]
    assert csp["frame-src"] == ["https://www.youtube-nocookie.com"]  # replaces 'none'
    assert csp["report-uri"] == ["/csp-report"]
    assert csp["script-src"] == [f"'nonce-{NONCE_PLACEHOLDER}'", "'strict-dynamic'"]  # never widened


def test_render_policy_format():
    assert render_policy({"default-src": ["'self'"], "upgrade-insecure-requests": [],
                          "img-src": ["'self'", "data:"]}) == (
        "default-src 'self'; upgrade-insecure-requests; img-src 'self' data:")


def test_report_only_mode_uses_the_report_only_header():
    settings = Settings(CSP_REPORT_ONLY=True, CSP_REPORT_URI="/csp-report")
    options = security_headers_options(settings)
    assert options is not None and options["csp_report_only"] is True
    with TestClient(_tiny_app(options)) as tiny:
        response = tiny.get("/")
    assert "content-security-policy" not in response.headers
    policy = response.headers["content-security-policy-report-only"]
    assert "report-uri /csp-report" in policy
    assert NONCE_ATTR_RE.findall(response.text) == NONCE_HEADER_RE.findall(policy)[:1]


def test_csp_can_be_disabled_while_other_headers_stay():
    options = security_headers_options(Settings(CSP_ENABLED=False))
    assert options is not None and options["csp"] is None
    with TestClient(_tiny_app(options)) as tiny:
        response = tiny.get("/")
    assert "content-security-policy" not in response.headers
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"


def test_security_headers_can_be_disabled_entirely():
    assert security_headers_options(Settings(SECURITY_HEADERS_ENABLED=False)) is None
    plain = SecureFastAPI()  # security_headers stays None -> the stack is not wrapped

    @plain.get("/x")
    async def x() -> dict[str, bool]:
        return {"ok": True}

    response = TestClient(plain).get("/x")
    assert response.status_code == 200
    assert "content-security-policy" not in response.headers
    assert "x-content-type-options" not in response.headers


def test_app_is_wrapped_by_the_security_middleware(app):
    assert isinstance(app, SecureFastAPI)
    assert app.security_headers is not None
    # Swagger UI / ReDoc load inline scripts from a CDN; only these exact pages skip the CSP.
    assert app.security_headers["csp_skip_paths"] == ("/docs", "/docs/oauth2-redirect", "/redoc")


def test_get_csp_nonce_without_middleware_is_empty():
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": [], "query_string": b""})
    assert get_csp_nonce(request) == ""


async def test_non_http_scopes_pass_through_untouched():
    seen: dict[str, object] = {}

    async def inner(scope, receive, send):
        seen["scope"], seen["receive"], seen["send"] = scope, receive, send

    async def receive():
        return {"type": "lifespan.startup"}

    async def send(message):
        return None

    middleware = SecurityHeadersMiddleware(inner, csp=build_csp(get_settings()))
    scope = {"type": "lifespan", "state": {}}
    await middleware(scope, receive, send)
    assert seen["receive"] is receive and seen["send"] is send  # send is not wrapped
    assert "csp_nonce" not in scope["state"]
