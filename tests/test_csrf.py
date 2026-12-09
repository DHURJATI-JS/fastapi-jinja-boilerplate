"""CSRF protection: session-bound, per-render masked synchronizer token + Origin/Referer check.

Three layers are tested:

* the token primitives (``mask_secret`` / ``unmask_token`` / ``token_is_valid`` / rotation);
* ``csrf_protect`` on a tiny FastAPI app (SessionMiddleware + the global dependency), which
  makes it easy to cover ``@csrf_exempt``, ``CSRF_EXEMPT_PATHS``, trusted origins, safe
  methods and multipart bodies in isolation;
* the real application (login/logout/search/uploads/ai chat).
"""

from __future__ import annotations

import base64
import re
from collections.abc import Iterator
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException
from starlette.middleware.sessions import SessionMiddleware

import app.core.csrf as csrf_module
from app.core.config import get_settings
from app.core.csrf import (
    SAFE_METHODS,
    SESSION_KEY,
    CSRFError,
    csrf_protect,
    generate_csrf_token,
    mask_secret,
    rotate_csrf_secret,
    token_is_valid,
    unmask_token,
)
from app.decorators.csrf import csrf_exempt
from tests.conftest import CSRF_FIELD_RE, CSRF_META_RE, get_csrf

TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]+$")  # URL-safe base64 without padding
SECRET = "s3cr3t-value-for-the-unit-tests-0123456789AB"
OTHER_SECRET = "an0ther-secret-value-for-unit-tests-ZYXWVUT"
EVIL = "https://evil.example"


# ======================================================================= helpers
def make_request(method: str = "POST", *, headers: list[tuple[str, str]] | None = None,
                 session: dict | None = None, path: str = "/submit", body: bytes = b"") -> Request:
    """A bare ASGI request; ``session=None`` means *no* SessionMiddleware at all."""
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "scheme": "http",
        "query_string": b"",
        "server": ("testserver", 80),
        "client": ("testclient", 50000),
        "headers": [(b"host", b"testserver")] + [
            (name.lower().encode("latin-1"), value.encode("latin-1")) for name, value in headers or []
        ],
    }
    if session is not None:
        scope["session"] = session

    async def receive() -> dict:
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


def b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def tamper(token: str, index: int = 10) -> str:
    """Change one base64 character in the middle of ``token``.

    (Not the last one: in unpadded base64 the final character may only carry discarded
    padding bits, so changing it can decode to the very same bytes.)
    """
    replacement = "A" if token[index] != "A" else "B"
    return token[:index] + replacement + token[index + 1:]


@pytest.fixture
def csrf_settings(monkeypatch: pytest.MonkeyPatch):
    """Override CSRF settings for one test (``csrf_protect`` reads ``get_settings()`` per request)."""
    def apply(**overrides):
        patched = get_settings().model_copy(update=overrides)
        monkeypatch.setattr(csrf_module, "get_settings", lambda: patched)
        return patched

    return apply


# ================================================================ token primitives
def test_mask_secret_round_trips_and_differs_every_time():
    tokens = {mask_secret(SECRET) for _ in range(50)}
    assert len(tokens) == 50  # BREACH: a fresh random pad per render
    for token in tokens:
        assert TOKEN_RE.match(token), token
        assert SECRET not in token
        assert unmask_token(token) == SECRET
    # pad + (secret XOR pad), base64 without padding
    assert len(next(iter(tokens))) == len(b64(b"\0" * (2 * len(SECRET))))


def test_mask_secret_of_empty_secret_is_empty_and_never_valid():
    assert mask_secret("") == ""
    assert token_is_valid(make_request(session={SESSION_KEY: ""}), mask_secret("")) is False


@pytest.mark.parametrize("token", [
    "",
    "   ",
    "a",            # 1 base64 char -> binascii.Error
    "!!!!",         # nothing decodable -> empty data
    "%%%%%%%%",
    "é" * 8,        # non-ASCII -> ValueError
    b64(b"abc"),    # odd number of bytes
    b64(b"\x00\xff"),  # XOR result is not ASCII
    b64(b"\x01" * 64 + b"\x80" * 64),
])
def test_unmask_token_rejects_garbage(token):
    assert unmask_token(token) is None


def test_unmask_token_tolerates_surrounding_whitespace_and_padding():
    token = mask_secret(SECRET)
    assert unmask_token(f"  {token}\n") == SECRET
    padded = token + "=" * (-len(token) % 4)
    assert unmask_token(padded) == SECRET


def test_unmask_token_of_hand_built_token():
    pad = bytes(range(1, 9))
    secret = b"abcdefgh"
    token = b64(pad + bytes(a ^ b for a, b in zip(pad, secret, strict=True)))
    assert unmask_token(token) == "abcdefgh"


def test_token_is_valid_matrix():
    session = {SESSION_KEY: SECRET}
    request = make_request(session=session)
    good = mask_secret(SECRET)
    assert token_is_valid(request, good) is True
    assert token_is_valid(request, mask_secret(SECRET)) is True  # any masking of the same secret
    assert token_is_valid(request, f" {good} ") is True
    assert token_is_valid(request, None) is False
    assert token_is_valid(request, "") is False
    assert token_is_valid(request, "garbage") is False
    assert token_is_valid(request, SECRET) is False  # the raw (unmasked) secret is not a token
    assert token_is_valid(request, mask_secret(OTHER_SECRET)) is False
    assert token_is_valid(request, mask_secret(SECRET[:-1])) is False
    assert token_is_valid(request, mask_secret(SECRET + "x")) is False
    assert token_is_valid(request, tamper(good)) is False
    assert token_is_valid(request, good[: len(good) // 2]) is False


def test_token_is_valid_without_secret_does_not_create_one():
    session: dict = {}
    assert token_is_valid(make_request(session=session), mask_secret(SECRET)) is False
    assert session == {}


def test_generate_token_creates_the_secret_once_and_rotation_invalidates_old_tokens():
    session: dict = {}
    request = make_request(session=session)
    first = generate_csrf_token(request)
    secret = session[SESSION_KEY]
    assert TOKEN_RE.match(secret) and len(secret) >= 43  # token_urlsafe(32)
    second = generate_csrf_token(request)
    assert first != second
    assert session[SESSION_KEY] == secret  # reused, not regenerated
    assert token_is_valid(request, first) and token_is_valid(request, second)

    rotate_csrf_secret(request)
    assert SESSION_KEY not in session
    assert not token_is_valid(request, first)
    third = generate_csrf_token(request)
    assert session[SESSION_KEY] != secret
    assert token_is_valid(request, third) and not token_is_valid(request, second)


def test_csrf_error_is_a_403_http_exception():
    error = CSRFError("token missing")
    assert isinstance(error, HTTPException)
    assert error.status_code == 403
    assert error.reason == "token missing"
    assert error.detail == "CSRF verification failed: token missing"


# ==================================================== csrf_protect called directly
@pytest.mark.parametrize("method", sorted(SAFE_METHODS))
async def test_safe_methods_are_never_checked(method):
    assert {"GET", "HEAD", "OPTIONS", "TRACE"} <= SAFE_METHODS
    # No session at all, a hostile Origin and no token: still nothing to check.
    request = make_request(method, headers=[("origin", EVIL), ("referer", EVIL + "/x")])
    assert await csrf_protect(request) is None


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
async def test_unsafe_methods_require_a_token(method):
    with pytest.raises(CSRFError) as excinfo:
        await csrf_protect(make_request(method, session={SESSION_KEY: SECRET}))
    assert excinfo.value.reason == "token missing"

    ok = make_request(method, session={SESSION_KEY: SECRET},
                      headers=[("x-csrf-token", mask_secret(SECRET))])
    assert await csrf_protect(ok) is None


async def test_direct_form_token_and_origin_checks():
    form = f"csrf_token={mask_secret(SECRET)}&x=1".encode()
    ok = make_request(session={SESSION_KEY: SECRET}, body=form,
                      headers=[("content-type", "application/x-www-form-urlencoded")])
    assert await csrf_protect(ok) is None

    cross = make_request(session={SESSION_KEY: SECRET}, headers=[
        ("origin", EVIL), ("x-csrf-token", mask_secret(SECRET))])
    with pytest.raises(CSRFError) as excinfo:
        await csrf_protect(cross)
    assert excinfo.value.reason == "cross-origin request"


async def test_non_ascii_header_token_is_rejected_not_crashing():
    request = make_request(session={SESSION_KEY: SECRET}, headers=[("x-csrf-token", "éèê")])
    with pytest.raises(CSRFError):
        await csrf_protect(request)


# ======================================================= the dependency on a tiny app
@pytest.fixture(scope="module")
def mini_app() -> FastAPI:
    holder: dict = {}
    application = FastAPI(dependencies=[Depends(csrf_protect)])
    application.add_middleware(SessionMiddleware, secret_key="mini-app-secret-key-0123456789abcdef")
    application.state.holder = holder

    @application.get("/token")
    async def token(request: Request) -> dict[str, str]:
        return {"token": generate_csrf_token(request)}

    @application.api_route("/submit", methods=["POST", "PUT", "PATCH", "DELETE"])
    async def submit() -> dict[str, bool]:
        return {"ok": True}

    @application.api_route("/safe", methods=["GET", "HEAD", "OPTIONS"])
    async def safe() -> dict[str, bool]:
        return {"ok": True}

    @application.post("/exempt")
    @csrf_exempt
    async def exempt() -> dict[str, bool]:
        return {"ok": True}

    from app.decorators import csrf_exempt as lazily_exported_exempt

    @application.post("/exempt-lazy")
    @lazily_exported_exempt
    async def exempt_lazy() -> dict[str, bool]:
        return {"ok": True}

    for path in ("/webhooks", "/webhooks/stripe", "/webhooks-evil", "/public-api-v2/items", "/other"):
        application.add_api_route(path, submit, methods=["POST"], name=f"route{path}")

    @application.post("/upload")
    async def upload(file: Annotated[UploadFile, File()], note: Annotated[str, Form()]) -> dict:
        data = await file.read()
        return {"name": file.filename, "size": len(data), "note": note}

    @application.post("/raw-form")
    async def raw_form(request: Request) -> dict:
        form = await request.form()  # the same (cached) FormData the CSRF check parsed
        holder["form"] = form
        upload_part = form.get("file")
        data = await upload_part.read() if upload_part is not None and not isinstance(upload_part, str) else b""
        return {"keys": sorted(form.keys()), "size": len(data), "note": form.get("note")}

    return application


@pytest.fixture
def mini(mini_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(mini_app) as test_client:
        yield test_client


def mini_token(test_client: TestClient) -> str:
    return test_client.get("/token").json()["token"]


def detail(response) -> str:
    return response.json()["detail"]


def test_no_token_is_403(mini):
    mini_token(mini)  # session exists
    response = mini.post("/submit")
    assert response.status_code == 403
    assert detail(response) == "CSRF verification failed: token missing"
    assert mini.post("/submit", data={"other": "x"}).status_code == 403
    assert mini.post("/submit", json={"csrf_token": mini_token(mini)}).status_code == 403  # JSON body is not read


@pytest.mark.parametrize("bad", [
    "garbage",
    "x" * 200,
    b64(b"\x00" * 86),
    "' OR 1=1 --",
])
def test_wrong_or_garbage_token_is_403(mini, bad):
    mini_token(mini)
    for response in (mini.post("/submit", data={"csrf_token": bad}),
                     mini.post("/submit", headers={"X-CSRF-Token": bad})):
        assert response.status_code == 403
        assert "token invalid" in detail(response)


def test_forged_tokens_are_403(mini):
    real = mini_token(mini)
    forged = [
        tamper(real),
        tamper(real, index=len(real) // 2 + 3),  # inside the XOR half
        mask_secret("guessed-secret-value-guessed-secret-value-x"),
        real[: len(real) // 2],
        b64(base64.urlsafe_b64decode(real + "=" * (-len(real) % 4))[::-1]),
    ]
    for token in forged:
        response = mini.post("/submit", data={"csrf_token": token})
        assert response.status_code == 403, token


def test_valid_form_and_header_tokens_pass(mini):
    token = mini_token(mini)
    assert mini.post("/submit", data={"csrf_token": token}).json() == {"ok": True}
    assert mini.post("/submit", headers={"X-CSRF-Token": token}).status_code == 200
    assert mini.post("/submit", headers={"x-csrf-token": token}).status_code == 200  # case-insensitive
    assert mini.post("/submit", headers={"X-CSRF-Token": token}, json={"a": 1}).status_code == 200
    for method in ("PUT", "PATCH", "DELETE"):
        assert mini.request(method, "/submit").status_code == 403
        assert mini.request(method, "/submit", headers={"X-CSRF-Token": token}).status_code == 200


def test_header_token_wins_over_form_token(mini):
    token = mini_token(mini)
    response = mini.post("/submit", data={"csrf_token": token}, headers={"X-CSRF-Token": "garbage"})
    assert response.status_code == 403


def test_masked_tokens_differ_per_render_but_all_validate(mini):
    tokens = [mini_token(mini) for _ in range(10)]
    assert len(set(tokens)) == 10
    for token in tokens:  # reusable, not single-use, in any order
        assert mini.post("/submit", data={"csrf_token": token}).status_code == 200
    assert mini.post("/submit", data={"csrf_token": tokens[0]}).status_code == 200


def test_token_from_another_session_fails(mini_app):
    with TestClient(mini_app) as alice, TestClient(mini_app) as bob, TestClient(mini_app) as anonymous:
        alice_token = mini_token(alice)
        mini_token(bob)  # bob has his own secret
        assert bob.post("/submit", data={"csrf_token": alice_token}).status_code == 403
        assert anonymous.post("/submit", data={"csrf_token": alice_token}).status_code == 403  # no session
        assert alice.post("/submit", data={"csrf_token": alice_token}).status_code == 200


@pytest.mark.parametrize(("headers", "allowed"), [
    ({}, True),  # no Origin / Referer (non-browser client): the token alone decides
    ({"Origin": "http://testserver"}, True),
    ({"Origin": "http://TESTSERVER"}, True),
    ({"Origin": EVIL}, False),
    ({"Origin": "http://testserver.evil.example"}, False),
    ({"Origin": "http://evil.example:80"}, False),
    ({"Origin": "null"}, False),  # sandboxed iframes, data: URLs...
    ({"Origin": ""}, False),
    ({"Referer": "http://testserver/some/page?x=1"}, True),  # Referer fallback
    ({"Referer": EVIL + "/page"}, False),
    ({"Referer": "http://testserver.evil.example/"}, False),
    ({"Referer": "not a url"}, False),
    ({"Origin": "http://testserver", "Referer": EVIL + "/x"}, True),  # Origin takes precedence
    ({"Origin": EVIL, "Referer": "http://testserver/x"}, False),
])
def test_origin_and_referer_checks(mini, headers, allowed):
    token = mini_token(mini)
    response = mini.post("/submit", data={"csrf_token": token}, headers=headers)
    if allowed:
        assert response.status_code == 200, response.text
    else:
        assert response.status_code == 403
        assert detail(response) == "CSRF verification failed: cross-origin request"


def test_trusted_origins_from_settings(mini, csrf_settings):
    token = mini_token(mini)
    partner = "https://partner.example.com"
    assert mini.post("/submit", data={"csrf_token": token}, headers={"Origin": partner}).status_code == 403

    csrf_settings(CSRF_TRUSTED_ORIGINS=[partner + "/", "Admin.Example.com"])
    assert mini.post("/submit", data={"csrf_token": token}, headers={"Origin": partner}).status_code == 200
    assert mini.post("/submit", data={"csrf_token": token},
                     headers={"Origin": "https://admin.example.com"}).status_code == 200  # host-only entry
    assert mini.post("/submit", data={"csrf_token": token},
                     headers={"Referer": partner + "/form"}).status_code == 200
    assert mini.post("/submit", data={"csrf_token": token},
                     headers={"Origin": "https://partner.example.com.evil.example"}).status_code == 403
    assert mini.post("/submit", data={"csrf_token": token}, headers={"Origin": "null"}).status_code == 403
    # A trusted origin never replaces the token.
    response = mini.post("/submit", data={"csrf_token": "garbage"}, headers={"Origin": partner})
    assert response.status_code == 403 and "token invalid" in detail(response)


def test_get_head_options_are_never_checked(mini):
    hostile = {"Origin": EVIL, "X-CSRF-Token": "garbage"}
    assert mini.get("/safe", headers=hostile).status_code == 200
    assert mini.head("/safe", headers=hostile).status_code == 200
    assert mini.options("/safe", headers=hostile).status_code == 200
    with TestClient(mini.app) as no_session:  # never visited a page, no cookie
        assert no_session.get("/safe", headers={"Origin": EVIL}).status_code == 200
        assert no_session.head("/safe").status_code == 200


def test_csrf_exempt_decorator(mini):
    assert getattr(csrf_exempt(lambda: None), "__csrf_exempt__", False) is True
    for path in ("/exempt", "/exempt-lazy"):
        assert mini.post(path).status_code == 200
        assert mini.post(path, headers={"Origin": EVIL}).status_code == 200  # no origin check either
        assert mini.post(path, data={"csrf_token": "garbage"}).status_code == 200
    assert mini.post("/submit").status_code == 403  # the rest stays protected


@pytest.mark.parametrize(("path", "exempt"), [
    ("/webhooks", True),
    ("/webhooks/stripe", True),
    ("/webhooks-evil", False),  # prefix boundary is respected
    ("/public-api-v2/items", True),  # "/public-api*" wildcard
    ("/other", False),
    ("/submit", False),
])
def test_csrf_exempt_paths_from_settings(mini, csrf_settings, path, exempt):
    csrf_settings(CSRF_EXEMPT_PATHS=["/webhooks/", "/public-api*", "  "])
    response = mini.post(path, headers={"Origin": EVIL})
    assert response.status_code == (200 if exempt else 403)


def test_csrf_can_be_disabled(mini, csrf_settings):
    assert mini.post("/submit").status_code == 403
    csrf_settings(CSRF_ENABLED=False)
    assert mini.post("/submit").status_code == 200
    assert mini.post("/submit", headers={"Origin": EVIL}).status_code == 200


def test_custom_field_and_header_names(mini, csrf_settings):
    token = mini_token(mini)
    csrf_settings(CSRF_FIELD_NAME="_token", CSRF_HEADER_NAME="X-XSRF")
    assert mini.post("/submit", data={"_token": token}).status_code == 200
    assert mini.post("/submit", headers={"X-XSRF": token}).status_code == 200
    assert mini.post("/submit", data={"csrf_token": token}).status_code == 403
    assert mini.post("/submit", headers={"X-CSRF-Token": token}).status_code == 403


def test_multipart_with_token_and_file_is_still_readable_by_the_endpoint(mini):
    token = mini_token(mini)
    payload = b"\x00\x01binary\xff" * 50
    response = mini.post("/upload", data={"csrf_token": token, "note": "hello"},
                         files={"file": ("data.bin", payload, "application/octet-stream")})
    assert response.status_code == 200, response.text
    assert response.json() == {"name": "data.bin", "size": len(payload), "note": "hello"}

    rejected = mini.post("/upload", data={"note": "hello"},
                         files={"file": ("data.bin", payload, "application/octet-stream")})
    assert rejected.status_code == 403


def test_form_parsed_by_the_csrf_check_is_shared_and_closed(mini, mini_app):
    token = mini_token(mini)
    response = mini.post("/raw-form", data={"csrf_token": token, "note": "n"},
                         files={"file": ("a.txt", b"x" * 1234, "text/plain")})
    assert response.status_code == 200, response.text
    assert response.json() == {"keys": ["csrf_token", "file", "note"], "size": 1234, "note": "n"}
    upload_part = mini_app.state.holder["form"]["file"]
    assert upload_part.file.closed  # spooled temp file closed after the request


def test_multipart_with_header_token_only(mini):
    token = mini_token(mini)
    response = mini.post("/upload", data={"note": "n"}, headers={"X-CSRF-Token": token},
                         files={"file": ("a.txt", b"abc", "text/plain")})
    assert response.status_code == 200 and response.json()["size"] == 3


def test_token_sent_as_a_file_part_is_not_accepted(mini):
    token = mini_token(mini)
    response = mini.post("/submit", files={"csrf_token": ("token.txt", token.encode(), "text/plain")})
    assert response.status_code == 403
    assert detail(response) == "CSRF verification failed: token missing"


def test_text_plain_cross_site_form_post_is_rejected(mini):
    token = mini_token(mini)
    response = mini.post("/submit", content=f"csrf_token={token}", headers={"content-type": "text/plain"})
    assert response.status_code == 403  # enctype=text/plain bodies are never parsed for the token


def test_malformed_multipart_is_a_client_error_not_a_500(mini):
    mini_token(mini)
    for content_type in ("multipart/form-data", "multipart/form-data; boundary=xyz"):
        response = mini.post("/submit", content=b"garbage", headers={"content-type": content_type})
        assert response.status_code in (400, 403), (content_type, response.status_code)


# ============================================================== the real application
def _probe(test_client: TestClient, token: str | None = None, **kwargs):
    """POST /search/documents: 403 when CSRF fails, otherwise the login redirect (anonymous)."""
    data = {"title": "t", "content": "c"}
    if token is not None:
        data["csrf_token"] = token
    return test_client.post("/search/documents", data=data, follow_redirects=False, **kwargs)


def test_app_post_without_token_is_403_html_for_browsers(client):
    get_csrf(client)
    response = client.post("/auth/login", data={"email": "a@b.c", "password": "x"},
                           headers={"accept": "text/html"})
    assert response.status_code == 403
    assert response.headers["content-type"].startswith("text/html")
    assert "CSRF verification failed: token missing" in response.text
    # The 403 page itself carries a fresh, valid token so the user can simply retry.
    assert CSRF_META_RE.search(response.text)


def test_app_post_without_token_is_403_json_for_api_clients(client):
    get_csrf(client)
    response = client.post("/auth/login", data={"email": "a@b.c", "password": "x"},
                           headers={"accept": "application/json"})
    assert response.status_code == 403
    assert response.json() == {"detail": "CSRF verification failed: token missing"}


def test_app_valid_tokens_from_any_rendered_page_pass(client):
    tokens = [get_csrf(client, path) for path in ("/auth/login", "/auth/register", "/", "/auth/login")]
    assert len(set(tokens)) == len(tokens)  # masked differently on every render
    for token in tokens:
        response = _probe(client, token)
        assert response.status_code == 303, response.text
        assert response.headers["location"].startswith("/auth/login?next=")


def test_app_meta_tag_and_form_field_carry_the_same_token_per_render(client):
    page = client.get("/auth/login").text
    assert CSRF_FIELD_RE.search(page).group(1) == CSRF_META_RE.search(page).group(1)
    assert 'name="csrf-header" content="X-CSRF-Token"' in page


@pytest.mark.parametrize("bad", [None, "", "garbage", "A" * 115])
def test_app_bad_tokens_are_403(client, bad):
    get_csrf(client)
    response = _probe(client, bad)
    assert response.status_code == 403


def test_app_token_from_another_session_fails(app):
    with TestClient(app) as alice, TestClient(app) as bob:
        alice_token = get_csrf(alice)
        get_csrf(bob)
        assert _probe(bob, alice_token).status_code == 403
        assert _probe(alice, alice_token).status_code == 303


def test_app_cross_origin_requests_are_rejected_even_with_a_valid_token(client):
    token = get_csrf(client)
    assert _probe(client, token, headers={"Origin": EVIL}).status_code == 403
    assert _probe(client, token, headers={"Origin": "null"}).status_code == 403
    assert _probe(client, token, headers={"Referer": EVIL + "/attack.html"}).status_code == 403
    assert _probe(client, token, headers={"Referer": "http://testserver/auth/login"}).status_code == 303
    assert _probe(client, token, headers={"Origin": "http://testserver"}).status_code == 303


def test_app_trusted_origin_via_settings(client, csrf_settings):
    token = get_csrf(client)
    csrf_settings(CSRF_TRUSTED_ORIGINS=["https://app.example.com"])
    assert _probe(client, token, headers={"Origin": "https://app.example.com"}).status_code == 303
    assert _probe(client, token, headers={"Origin": EVIL}).status_code == 403


def test_app_get_requests_are_never_checked(client):
    hostile = {"Origin": EVIL, "X-CSRF-Token": "garbage"}
    assert client.get("/", headers=hostile).status_code == 200
    assert client.get("/auth/login", headers=hostile).status_code == 200
    assert client.head("/static/css/app.css", headers=hostile).status_code == 200


def test_login_rotates_the_secret_and_logout_needs_a_token(client):
    old_token = get_csrf(client)
    assert _probe(client, old_token).status_code == 303
    from tests.conftest import register

    register(client)  # logs in: session cleared -> new CSRF secret
    assert _probe(client, old_token).status_code == 403

    assert client.post("/auth/logout", follow_redirects=False).status_code == 403
    new_token = get_csrf(client, "/uploads")
    response = client.post("/auth/logout", data={"csrf_token": new_token}, follow_redirects=False)
    assert response.status_code == 303
    # After logout the session is gone, so the token of the logged-in session is dead too.
    assert client.post("/auth/logout", data={"csrf_token": new_token}, follow_redirects=False).status_code == 403


class _StubLLM:
    model = "stub-model"

    async def chat(self, messages: list[dict[str, str]]) -> str:
        return "pong: " + messages[-1]["content"]


def test_json_post_with_header_token(logged_in_client, monkeypatch):
    monkeypatch.setattr("app.routers.ai.get_llm", lambda: _StubLLM())  # no network
    token = get_csrf(logged_in_client, "/uploads")

    missing = logged_in_client.post("/ai/chat", json={"message": "hi"})
    assert missing.status_code == 403
    assert missing.json() == {"detail": "CSRF verification failed: token missing"}

    garbage = logged_in_client.post("/ai/chat", json={"message": "hi"}, headers={"X-CSRF-Token": "garbage"})
    assert garbage.status_code == 403

    response = logged_in_client.post("/ai/chat", json={"message": "hi"}, headers={"X-CSRF-Token": token})
    assert response.status_code == 200, response.text
    assert response.json() == {"reply": "pong: hi", "model": "stub-model"}

    # CSRF runs before body validation: a valid token + bad payload is a 422, not a 403.
    invalid = logged_in_client.post("/ai/chat", json={}, headers={"X-CSRF-Token": token})
    assert invalid.status_code == 422


def test_app_multipart_upload_with_form_token(logged_in_client):
    token = get_csrf(logged_in_client, "/uploads")
    response = logged_in_client.post(
        "/uploads", data={"csrf_token": token},
        files={"file": ("csrf-upload.txt", b"hello from the csrf test\n", "text/plain")},
        follow_redirects=False,
    )
    assert response.status_code == 303, response.text[:500]
    assert response.headers["location"] == "/uploads"
    assert "csrf-upload.txt" in logged_in_client.get("/uploads").text

    rejected = logged_in_client.post(
        "/uploads", files={"file": ("csrf-upload-2.txt", b"no token\n", "text/plain")}, follow_redirects=False)
    assert rejected.status_code == 403


# ====================================================== origin check: edge cases
@pytest.mark.parametrize("header", [("referer", "http://[::1/broken"), ("origin", "http://[::1")])
def test_malformed_origin_or_referer_is_rejected_not_a_crash(header):
    request = make_request(headers=[header])
    assert csrf_module._origin_allowed(request, []) is False  # a 403, never a 500


@pytest.mark.parametrize(("origin", "https_only", "allowed"), [
    ("https://testserver", True, True),
    ("http://testserver", True, False),  # a plain-http page on an HTTPS-only site: not ours
    ("http://testserver", False, True),  # development over http
    ("https://testserver", False, True),
])
def test_same_host_origin_and_the_https_only_rule(origin, https_only, allowed):
    request = make_request(headers=[("origin", origin)])
    assert csrf_module._origin_allowed(request, [], https_only=https_only) is allowed


def test_malformed_referer_on_a_real_form_post_is_403(client):
    token = get_csrf(client, "/auth/login")
    response = client.post("/auth/login", data={"email": "a@example.com", "password": "x", "csrf_token": token},
                           headers={"Referer": "http://[::1/broken"})
    assert response.status_code == 403
