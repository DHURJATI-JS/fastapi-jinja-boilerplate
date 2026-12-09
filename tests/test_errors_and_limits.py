"""Error responses (HTML pages for browsers, JSON for API clients) and request size limits.

* negotiation: ``/api/`` prefix, ``Accept`` header, JSON request bodies;
* 401 (login redirect vs JSON), 404, 405, 422, 429 and unhandled 500s - no internal
  details leak and everything user-controlled is escaped on the HTML pages;
* ``BodySizeLimitMiddleware``: declared ``Content-Length`` over the limit -> 413, invalid
  ``Content-Length`` -> 400, streamed/chunked bodies counted byte by byte -> 413; through
  the real app (``create_app`` with a tiny ``MAX_REQUEST_SIZE_MB``) and as raw ASGI.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from typing import Annotated, Any

import pytest
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config import Settings, get_settings
from app.core.errors import error_response, wants_json
from app.core.templating import init_templates
from app.decorators.csrf import csrf_exempt
from app.main import create_app
from app.middleware.body_limit import BodySizeLimitMiddleware
from app.middleware.request_context import RequestIdLogFilter
from tests.conftest import NONCE_ATTR_RE, NONCE_HEADER_RE, get_csrf

LIMIT_MB = 0.01
LIMIT = int(LIMIT_MB * 1024 * 1024)  # 10485 bytes for the custom app
TOO_LARGE = "The request is too large."
GENERIC_500 = "Something went wrong on our side. The error has been logged."
GENERIC_404 = "The page you are looking for does not exist."
ERROR_PAGE_RE = re.compile(r'<p class="error-code">(\d+)</p>\s*<h1>([^<]*)</h1>\s*<p>([^<]*)</p>')


# ======================================================================= helpers
def html_error(response) -> tuple[int, str, str]:
    """(status code, title, message) as rendered on the HTML error page."""
    assert response.headers["content-type"].startswith("text/html"), response.headers["content-type"]
    match = ERROR_PAGE_RE.search(response.text)
    assert match, response.text[:500]
    code, title, message = match.groups()
    assert int(code) == response.status_code
    # The error page is a normal page: same nonce in the header and on every script tag.
    nonce = NONCE_HEADER_RE.findall(response.headers["content-security-policy"])[0]
    assert set(NONCE_ATTR_RE.findall(response.text)) == {nonce}
    return int(code), title, message


def bare_request(path: str = "/", headers: list[tuple[str, str]] | None = None) -> Request:
    return Request({
        "type": "http", "method": "GET", "path": path, "raw_path": path.encode(), "root_path": "",
        "scheme": "http", "query_string": b"", "server": ("testserver", 80), "client": ("testclient", 1),
        "headers": [(name.encode(), value.encode()) for name, value in headers or []],
    })


@pytest.fixture(scope="module")
def custom_app() -> Iterator[FastAPI]:
    """The real factory with a tiny body limit and routes that fail in specific ways."""
    application = create_app(Settings(MAX_REQUEST_SIZE_MB=LIMIT_MB))
    assert application.state.settings.max_request_bytes == LIMIT

    @application.post("/api/echo")
    @csrf_exempt
    async def api_echo(request: Request) -> dict[str, int]:
        return {"n": len(await request.body())}

    @application.post("/echo")
    @csrf_exempt
    async def echo(request: Request) -> dict[str, int]:
        return {"n": len(await request.body())}

    @application.post("/scores")
    @csrf_exempt
    async def scores(payload: Annotated[dict[str, int], Body()]) -> dict[str, int]:
        return payload

    @application.get("/boom")
    async def boom() -> None:
        raise RuntimeError("kaboom: db password is hunter2")

    @application.get("/http-error/{status_code}")
    async def http_error(status_code: int, detail: str | None = None) -> None:
        raise HTTPException(status_code=status_code, detail=detail)

    yield application
    init_templates(get_settings())  # create_app() re-initialised the shared Jinja environment


@pytest.fixture
def custom(custom_app: FastAPI) -> TestClient:
    return TestClient(custom_app, raise_server_exceptions=False)


# =================================================================== negotiation
@pytest.mark.parametrize(("path", "headers", "expected"), [
    ("/api/v1/x", [("accept", "text/html")], True),  # the /api/ prefix always wins
    ("/api/", [], True),
    ("/apiary", [], False),
    ("/page", [], False),
    ("/page", [("accept", "*/*")], False),
    ("/page", [("accept", "text/html,application/xhtml+xml,*/*;q=0.8")], False),
    ("/page", [("accept", "application/json")], True),
    ("/page", [("accept", "application/json, text/plain, */*")], True),
    ("/page", [("accept", "text/event-stream")], True),
    ("/page", [("accept", "*/*"), ("content-type", "application/json")], True),
    ("/page", [("content-type", "application/json; charset=utf-8")], True),
    ("/page", [("accept", "text/html"), ("content-type", "application/json")], False),
    ("/page", [("content-type", "application/x-www-form-urlencoded")], False),
])
def test_wants_json(path, headers, expected):
    assert wants_json(bare_request(path, headers)) is expected


def test_404_html_for_browsers_json_for_api_clients(client):
    page = client.get("/no/such/page")
    assert page.status_code == 404
    assert html_error(page) == (404, "Page not found", GENERIC_404)
    assert page.headers.get_list("cache-control") == ["no-store"]

    as_json = client.get("/no/such/page", headers={"accept": "application/json"})
    assert as_json.status_code == 404 and as_json.json() == {"detail": GENERIC_404}

    api = client.get("/api/v1/no-such-endpoint", headers={"accept": "text/html"})
    assert api.status_code == 404 and api.json() == {"detail": GENERIC_404}


def test_404_page_never_reflects_the_requested_path(client):
    response = client.get("/%3Cscript%3Ealert(1)%3C/script%3E")
    assert response.status_code == 404
    html_error(response)
    assert "alert(1)" not in response.text


def test_405_keeps_the_allow_header_in_both_formats(client):
    page = client.delete("/")
    assert page.status_code == 405 and page.headers["allow"] == "GET"
    assert html_error(page) == (405, "Method not allowed", "This action is not allowed here.")

    api = client.post("/api/v1/status")
    assert api.status_code == 405 and api.headers["allow"] == "GET"
    assert api.json() == {"detail": "This action is not allowed here."}


def test_login_required_redirects_browsers_and_401s_api_clients(client):
    redirect = client.get("/uploads?tab=recent", follow_redirects=False)
    assert redirect.status_code == 303
    assert redirect.headers["location"] == "/auth/login?next=%2Fuploads%3Ftab%3Drecent"

    api = client.get("/uploads", headers={"accept": "application/json"})
    assert api.status_code == 401
    assert api.json() == {"detail": "Authentication required"}


# ========================================================================== 422
def test_validation_error_html_for_browsers(logged_in_client):
    # /search requires login; logged in, the over-long query is the only problem left.
    response = logged_in_client.get("/search", params={"q": "x" * 501}, headers={"accept": "text/html"})
    assert response.status_code == 422
    assert html_error(response) == (422, "Invalid input", "Please check these fields: q")


def test_validation_error_json_for_api(logged_in_client):
    response = logged_in_client.get("/api/v1/search", params={"q": ""})
    assert response.status_code == 422
    errors = response.json()["detail"]
    assert errors[0]["loc"] == ["query", "q"] and errors[0]["type"] == "string_too_short"

    # /api/ is JSON even when the client asks for HTML.
    other = logged_in_client.get("/api/v1/search", params={"q": "x", "limit": "999"},
                                 headers={"accept": "text/html"})
    assert other.status_code == 422 and other.json()["detail"][0]["loc"] == ["query", "limit"]


def test_validation_error_on_a_form_html_vs_json(client):
    token = get_csrf(client)
    page = client.post("/auth/login", data={"csrf_token": token}, headers={"accept": "text/html"})
    assert page.status_code == 422
    assert html_error(page)[2] == "Please check these fields: email, password"

    as_json = client.post("/auth/login", data={"csrf_token": token}, headers={"accept": "application/json"})
    assert as_json.status_code == 422
    assert sorted(tuple(err["loc"]) for err in as_json.json()["detail"]) == [("body", "email"), ("body", "password")]


def test_validation_error_page_escapes_user_controlled_field_names(custom):
    hostile = "<script>alert(1)</script>"
    page = custom.post("/scores", json={hostile: "not-a-number"}, headers={"accept": "text/html"})
    assert page.status_code == 422
    assert "<script>alert(1)" not in page.text
    assert html_error(page)[2] == "Please check these fields: &lt;script&gt;alert(1)&lt;/script&gt;"

    as_json = custom.post("/scores", json={hostile: "not-a-number"})  # JSON body -> JSON errors
    assert as_json.status_code == 422 and as_json.json()["detail"][0]["loc"] == ["body", hostile]


# ================================================================ HTTPException
def test_http_exception_detail_is_escaped_on_html_pages(custom):
    detail = '<script>alert("x")</script> & <b>bold</b>'
    page = custom.get("/http-error/400", params={"detail": detail}, headers={"accept": "text/html"})
    assert page.status_code == 400
    assert "<script>alert" not in page.text and "<b>bold</b>" not in page.text
    code, title, message = html_error(page)
    assert (code, title) == (400, "Bad request")
    assert message == "&lt;script&gt;alert(&#34;x&#34;)&lt;/script&gt; &amp; &lt;b&gt;bold&lt;/b&gt;"

    as_json = custom.get("/http-error/400", params={"detail": detail}, headers={"accept": "application/json"})
    assert as_json.json() == {"detail": detail}


@pytest.mark.parametrize(("status_code", "detail", "message"), [
    (404, "Document 42 belongs to user 7", GENERIC_404),  # generic: no information leak
    (405, "internal routing detail", "This action is not allowed here."),
    (500, "db password is hunter2", GENERIC_500),
    (501, "stack trace here", "Server error"),
    (503, "Search is temporarily unavailable.", "Search is temporarily unavailable."),  # user-safe 5xx
    (502, "The AI service is unreachable.", "The AI service is unreachable."),
    (409, "Already exists", "Already exists"),
    (418, None, "I'm a Teapot"),
])
def test_http_exception_messages(custom, status_code, detail, message):
    params = {"detail": detail} if detail is not None else {}
    as_json = custom.get(f"/http-error/{status_code}", params=params, headers={"accept": "application/json"})
    assert as_json.status_code == status_code
    assert as_json.json() == {"detail": message}

    page = custom.get(f"/http-error/{status_code}", params=params, headers={"accept": "text/html"})
    assert page.status_code == status_code
    assert html_error(page)[2] == message.replace("'", "&#39;")
    if detail and message != detail:
        assert detail not in page.text


# ========================================================================== 500
def test_unhandled_exception_is_a_generic_500(custom):
    page = custom.get("/boom", headers={"accept": "text/html"})
    assert page.status_code == 500
    assert html_error(page) == (500, "Server error", GENERIC_500)
    for leak in ("kaboom", "hunter2", "Traceback", "RuntimeError"):
        assert leak not in page.text

    as_json = custom.get("/boom", headers={"accept": "application/json"})
    assert as_json.status_code == 500
    assert as_json.json() == {"detail": GENERIC_500}


def test_unhandled_exception_is_logged(custom, caplog):
    with caplog.at_level(logging.ERROR, logger="app.core.errors"):
        assert custom.get("/boom").status_code == 500
    records = [r for r in caplog.records if r.name == "app.core.errors"]
    assert records and records[0].getMessage() == "unhandled error on GET /boom"
    assert records[0].exc_info and "kaboom" in str(records[0].exc_info[1])


def test_500_response_carries_the_request_id(custom):
    response = custom.get("/boom", headers={"X-Request-ID": "req-0123456789"})
    assert response.status_code == 500
    assert response.headers.get("x-request-id") == "req-0123456789"


def test_500_log_line_carries_the_request_id(custom):
    seen: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append(getattr(record, "request_id", "?"))

    handler = Capture(level=logging.ERROR)
    handler.addFilter(RequestIdLogFilter())  # the same filter the console handler uses
    errors_logger = logging.getLogger("app.core.errors")
    errors_logger.addHandler(handler)
    try:
        assert custom.get("/boom", headers={"X-Request-ID": "req-abcdef012345"}).status_code == 500
    finally:
        errors_logger.removeHandler(handler)
    assert seen == ["req-abcdef012345"]


def test_ordinary_errors_carry_the_request_id(client):
    response = client.get("/no/such/page", headers={"X-Request-ID": "req-0123456789"})
    assert response.status_code == 404
    assert response.headers["x-request-id"] == "req-0123456789"


# ========================================================================== 429
def test_429_html_and_json_with_retry_after(client):
    token = get_csrf(client)
    form = {"email": "nobody@example.com", "password": "wrong password", "csrf_token": token}
    statuses = [client.post("/auth/login", data=form).status_code for _ in range(5)]
    assert statuses == [400] * 5

    page = client.post("/auth/login", data=form, headers={"accept": "text/html"})
    assert page.status_code == 429
    retry_after = int(page.headers["retry-after"])
    assert 1 <= retry_after <= 60
    code, title, message = html_error(page)
    assert (code, title) == (429, "Too many requests")
    assert message == "Too many requests (5 per 1 minute). Please slow down."
    assert re.search(r"You can try again in \d+ seconds\.", page.text)

    as_json = client.post("/auth/login", data=form, headers={"accept": "application/json"})
    assert as_json.status_code == 429
    assert 1 <= int(as_json.headers["retry-after"]) <= 60
    assert as_json.json() == {"detail": "Too many requests (5 per 1 minute). Please slow down."}


# ======================================================== body limit: real app
def test_declared_content_length_over_limit_is_413(client):
    too_big = str(get_settings().max_request_bytes + 1)
    page = client.post("/auth/login", content=b"x", headers={
        "content-length": too_big, "content-type": "application/x-www-form-urlencoded", "accept": "text/html"})
    assert page.status_code == 413
    assert html_error(page) == (413, "Too large", TOO_LARGE)

    api = client.post("/api/v1/anything", content=b"x", headers={"content-length": too_big})
    assert api.status_code == 413 and api.json() == {"detail": TOO_LARGE}

    as_json = client.post("/auth/login", content=b"x", headers={
        "content-length": too_big, "accept": "application/json"})
    assert as_json.status_code == 413 and as_json.json() == {"detail": TOO_LARGE}


@pytest.mark.parametrize("bad_length", ["abc", "1e9", "", "12abc"])
def test_invalid_content_length_is_400(client, bad_length):
    page = client.post("/auth/login", content=b"x", headers={"content-length": bad_length, "accept": "text/html"})
    assert page.status_code == 400
    assert html_error(page) == (400, "Bad request", "Invalid Content-Length header.")

    api = client.post("/api/v1/anything", content=b"x", headers={"content-length": bad_length})
    assert api.status_code == 400 and api.json() == {"detail": "Invalid Content-Length header."}


def test_requests_within_the_limit_are_untouched(custom):
    assert custom.post("/api/echo", content=b"x" * 100).json() == {"n": 100}
    assert custom.post("/api/echo", content=b"x" * LIMIT).json() == {"n": LIMIT}  # exactly the limit
    over = custom.post("/api/echo", content=b"x" * (LIMIT + 1))
    assert over.status_code == 413 and over.json() == {"detail": TOO_LARGE}


def test_chunked_body_over_limit_is_413_json(custom):
    request = custom.build_request("POST", "/api/echo", content=iter([b"a" * 6000, b"b" * 6000]))
    assert "content-length" not in request.headers  # nothing declared: the bytes must be counted
    assert request.headers["transfer-encoding"] == "chunked"
    response = custom.send(request)
    assert response.status_code == 413
    assert response.json() == {"detail": TOO_LARGE}
    assert response.headers["x-content-type-options"] == "nosniff"
    assert len(response.headers.get_list("content-security-policy")) == 1


def test_chunked_body_over_limit_is_413_html_for_browsers(custom):
    response = custom.post("/echo", content=iter([b"a" * 6000, b"b" * 6000]), headers={"accept": "text/html"})
    assert response.status_code == 413
    assert html_error(response) == (413, "Too large", TOO_LARGE)


def test_chunked_body_within_limit_passes(custom):
    response = custom.post("/api/echo", content=iter([b"a" * 4000, b"b" * 4000, b"c" * 2000]))
    assert response.status_code == 200 and response.json() == {"n": 10000}


def test_lying_content_length_cannot_bypass_the_limit(custom):
    response = custom.post("/api/echo", content=b"x" * (LIMIT * 2), headers={"content-length": "100"})
    assert response.status_code == 413
    assert response.json() == {"detail": TOO_LARGE}


def test_chunked_form_post_over_limit_is_413(custom):
    token = get_csrf(custom, "/auth/login")
    body = f"csrf_token={token}&email=a%40b.c&password={'p' * (LIMIT + 10)}".encode()
    response = custom.post("/auth/login", content=iter([body]), headers={
        "content-type": "application/x-www-form-urlencoded", "accept": "text/html"})
    assert response.status_code == 413
    assert html_error(response)[0] == 413


def test_chunked_multipart_upload_over_limit_is_413(custom):
    token = get_csrf(custom, "/auth/login")
    built = custom.build_request("POST", "/uploads", data={"csrf_token": token},
                                 files={"file": ("big.txt", b"z" * (LIMIT + 1), "text/plain")})
    body, content_type = built.read(), built.headers["content-type"]
    response = custom.post("/uploads", content=iter([body[: len(body) // 2], body[len(body) // 2:]]),
                           headers={"content-type": content_type, "accept": "application/json"})
    assert response.status_code == 413
    assert response.json() == {"detail": TOO_LARGE}


# ======================================================== body limit: raw ASGI
class Recorder:
    """Inner ASGI app that reads the whole body and answers with its length."""

    def __init__(self) -> None:
        self.called = False
        self.seen = b""

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        self.called = True
        while True:
            message = await receive()
            self.seen += message.get("body", b"")
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": str(len(self.seen)).encode()})


async def run_asgi(app: Any, *, path: str = "/api/upload", headers: list[tuple[str, str]] | None = None,
                   chunks: list[bytes] | None = None, sent: list[dict] | None = None) -> list[dict]:
    """Drive ``app`` with one POST; every sent message is appended to ``sent`` (also on errors)."""
    chunks = chunks if chunks is not None else [b""]
    pending = [{"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1}
               for i, chunk in enumerate(chunks)]
    sent = sent if sent is not None else []

    async def receive() -> dict:
        return pending.pop(0) if pending else {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
        "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"",
        "headers": [(b"host", b"testserver")] + [(k.lower().encode(), v.encode()) for k, v in headers or []],
        "client": ("testclient", 50000), "server": ("testserver", 80),
    }
    await app(scope, receive, send)
    return sent


def response_of(sent: list[dict]) -> tuple[int, dict[str, str], bytes]:
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert len(starts) == 1, sent
    headers = {k.decode().lower(): v.decode() for k, v in starts[0].get("headers", [])}
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return starts[0]["status"], headers, body


async def test_middleware_counts_streamed_chunks():
    inner = Recorder()
    sent = await run_asgi(BodySizeLimitMiddleware(inner, max_bytes=10), chunks=[b"a" * 4, b"b" * 4, b"c" * 4, b"d"])
    status, headers, body = response_of(sent)
    assert status == 413
    assert headers["content-type"] == "application/json"
    assert json.loads(body) == {"detail": TOO_LARGE}
    assert inner.seen == b"a" * 4 + b"b" * 4  # the chunk that crossed the limit never reached the app


async def test_middleware_allows_exactly_the_limit():
    inner = Recorder()
    status, _headers, body = response_of(
        await run_asgi(BodySizeLimitMiddleware(inner, max_bytes=8), chunks=[b"a" * 4, b"b" * 4]))
    assert (status, body) == (200, b"8")

    declared = Recorder()
    status, _headers, body = response_of(await run_asgi(
        BodySizeLimitMiddleware(declared, max_bytes=8), headers=[("content-length", "8")], chunks=[b"x" * 8]))
    assert (status, body) == (200, b"8")


async def test_middleware_rejects_declared_length_without_calling_the_app():
    inner = Recorder()
    sent = await run_asgi(BodySizeLimitMiddleware(inner, max_bytes=10),
                          headers=[("content-length", "11")], chunks=[b"x" * 11])
    status, _headers, body = response_of(sent)
    assert status == 413 and json.loads(body) == {"detail": TOO_LARGE}
    assert inner.called is False


@pytest.mark.parametrize("value", ["ten", "0x10", "1.5", "-", "١٢"])
async def test_middleware_rejects_invalid_content_length(value):
    inner = Recorder()
    status, _headers, body = response_of(await run_asgi(
        BodySizeLimitMiddleware(inner, max_bytes=10), headers=[("content-length", value)]))
    assert status == 400 and json.loads(body) == {"detail": "Invalid Content-Length header."}
    assert inner.called is False


async def test_middleware_disabled_with_zero_limit():
    inner = Recorder()
    sent = await run_asgi(BodySizeLimitMiddleware(inner, max_bytes=0),
                          headers=[("content-length", str(10**12))], chunks=[b"x" * 5000, b"y" * 5000])
    status, _headers, body = response_of(sent)
    assert (status, body) == (200, b"10000")


async def test_middleware_passes_non_http_scopes_through():
    seen: dict[str, Any] = {}

    async def inner(scope: dict, receive: Any, send: Any) -> None:
        seen["receive"] = receive

    async def receive() -> dict:
        return {"type": "lifespan.startup"}

    async def send(message: dict) -> None:
        return None

    await BodySizeLimitMiddleware(inner, max_bytes=1)({"type": "lifespan"}, receive, send)
    assert seen["receive"] is receive


async def test_middleware_reraises_other_http_errors():
    async def inner(scope: dict, receive: Any, send: Any) -> None:
        raise StarletteHTTPException(status_code=400, detail="bad")

    with pytest.raises(StarletteHTTPException) as excinfo:
        await run_asgi(BodySizeLimitMiddleware(inner, max_bytes=10), chunks=[b"x"])
    assert excinfo.value.status_code == 400


async def test_middleware_never_starts_a_second_response():
    async def streaming(scope: dict, receive: Any, send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        while (await receive()).get("more_body"):
            pass
        await send({"type": "http.response.body", "body": b"done"})

    sent: list[dict] = []
    with pytest.raises(StarletteHTTPException) as excinfo:
        await run_asgi(BodySizeLimitMiddleware(streaming, max_bytes=5), chunks=[b"abc", b"def"], sent=sent)
    assert excinfo.value.status_code == 413  # re-raised: the 200 was already on the wire
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert [m["status"] for m in starts] == [200]  # no second (413) response.start


async def test_middleware_html_rejection_falls_back_to_plain_text_outside_an_app():
    inner = Recorder()
    sent = await run_asgi(BodySizeLimitMiddleware(inner, max_bytes=3), path="/upload",
                          headers=[("accept", "text/html")], chunks=[b"abcd"])
    status, headers, body = response_of(sent)
    assert status == 413
    assert headers["content-type"].startswith("text/plain")
    assert body == f"413 {TOO_LARGE}".encode()


def test_error_response_never_fails_while_reporting_a_failure():
    html_like = error_response(bare_request("/x", [("accept", "text/html")]), 418, "I'm a teapot")
    assert html_like.status_code == 418
    assert html_like.body == b"418 I'm a teapot"  # templates unusable without an app -> plain text

    as_json = error_response(bare_request("/api/x"), 503, "down", headers={"Retry-After": "5"})
    assert as_json.status_code == 503
    assert json.loads(as_json.body) == {"detail": "down"}
    assert as_json.headers["retry-after"] == "5"
