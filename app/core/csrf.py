"""CSRF protection - session-bound synchronizer token, masked per render (BREACH-safe).

How it works

* A random secret is stored in the (signed) session the first time a token is needed.
* Templates get a *masked* token (``{{ csrf_input() }}`` / ``{{ csrf_token }}``): the
  secret XOR a fresh random pad, so the value differs on every page even under gzip.
* Every unsafe request (POST/PUT/PATCH/DELETE) must send the token either in the form
  field ``CSRF_FIELD_NAME`` (default ``csrf_token``) or the header ``CSRF_HEADER_NAME``
  (default ``X-CSRF-Token``; ``static/js/app.js`` adds it to ``fetch`` automatically from
  ``<meta name="csrf-token">``). The ``Origin`` header, when present, must match the host
  or ``CSRF_TRUSTED_ORIGINS``.
* :func:`csrf_protect` is installed as a *global* FastAPI dependency, so every route is
  protected by default. Opt out per route with ``@csrf_exempt`` (``app.decorators``) or
  per path prefix with ``CSRF_EXEMPT_PATHS``.

Wiring: ``create_app()`` (``app/main.py``) lists ``csrf_protect`` in the global
``dependencies`` (after the default rate limit). Templates get the token from
``base_context()`` in ``app/core/templating.py``. A failed check raises :class:`CSRFError`,
which ``app/core/errors.py`` turns into a 403 page or JSON.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import secrets
from urllib.parse import urlsplit

from fastapi import Request
from starlette.exceptions import HTTPException

from app.core.config import get_settings

# Methods that must not change anything, so they are never checked. Keep GET routes read-only!
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})
SESSION_KEY = "_csrf"  # where the per-session secret is kept in the session
_SECRET_BYTES = 32
# Bodies the token may be read from; any other content type (e.g. JSON) must send the header.
_FORM_TYPES = ("application/x-www-form-urlencoded", "multipart/form-data")


class CSRFError(HTTPException):
    """Raised when a request fails the CSRF check (rendered as a 403 page / JSON)."""

    def __init__(self, reason: str) -> None:
        super().__init__(status_code=403, detail=f"CSRF verification failed: {reason}")
        self.reason = reason


# ------------------------------------------------------------------- tokens
def _b64encode(data: bytes) -> str:
    """URL-safe base64 without ``=`` padding (safe in HTML attributes and headers)."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    """Reverse of :func:`_b64encode` (adds the padding back)."""
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _session_secret(request: Request, *, create: bool) -> str | None:
    """This session's CSRF secret. ``create=True`` makes one if missing (stored in the signed
    session cookie); validation uses ``create=False``, so a session without a secret just fails."""
    session = request.session
    secret = session.get(SESSION_KEY)
    if not secret and create:
        secret = secrets.token_urlsafe(_SECRET_BYTES)
        session[SESSION_KEY] = secret
    return secret


def mask_secret(secret: str) -> str:
    """``base64(pad + (secret XOR pad))`` with a fresh random pad: a different token on every
    render for the same secret, so compression attacks (BREACH) cannot recover it from pages."""
    raw = secret.encode("ascii")
    pad = secrets.token_bytes(len(raw))
    return _b64encode(pad + bytes(a ^ b for a, b in zip(pad, raw, strict=True)))


def unmask_token(token: str) -> str | None:
    """Reverse of :func:`mask_secret`: the secret inside ``token``, or ``None`` if it is malformed."""
    try:
        data = _b64decode(token.strip())
    except (binascii.Error, ValueError):
        return None
    if not data or len(data) % 2:
        return None
    half = len(data) // 2
    try:
        return bytes(a ^ b for a, b in zip(data[:half], data[half:], strict=True)).decode("ascii")
    except UnicodeDecodeError:
        return None


def generate_csrf_token(request: Request) -> str:
    """A fresh masked token for ``request``'s session (creates the session secret).

    Called by ``base_context()`` for every rendered template (``{{ csrf_token }}``).
    """
    secret = _session_secret(request, create=True)
    assert secret is not None
    return mask_secret(secret)


def rotate_csrf_secret(request: Request) -> None:
    """Forget the secret (call on login/logout); a new one is created on next render.

    ``login_user()`` / ``logout_user()`` (``app/decorators/auth.py``) already clear the whole
    session, which drops the secret too.
    """
    request.session.pop(SESSION_KEY, None)


def token_is_valid(request: Request, token: str | None) -> bool:
    """Does the masked ``token`` contain this session's secret? (constant-time comparison)"""
    secret = _session_secret(request, create=False)
    if not secret or not token:
        return False
    candidate = unmask_token(token)
    return candidate is not None and hmac.compare_digest(candidate.encode(), secret.encode())


# ------------------------------------------------------------------- origin
def _origin_allowed(request: Request, trusted: list[str], *, https_only: bool = False) -> bool:
    """Did the request come from one of our own pages? Compares the ``Origin`` (or ``Referer``)
    header with ``Host`` and the ``trusted`` origins. Defence in depth on top of the token.

    ``https_only`` (the site only works over HTTPS): a plain-http page on our own host is not
    ours either - only a network attacker could have served it."""
    origin = request.headers.get("origin")
    try:
        if origin is None:
            referer = request.headers.get("referer")
            if not referer:
                return True  # non-browser client or privacy setting: rely on the token alone
            origin = "{0.scheme}://{0.netloc}".format(urlsplit(referer))
        if origin == "null":
            return False  # browsers send "null" from sandboxed iframes, file:// pages, etc.
        parts = urlsplit(origin)
    except ValueError:  # malformed header (e.g. "http://[::1"): a 403, not a 500
        return False
    # Behind a reverse proxy the original Host header must be passed through (nginx:
    # proxy_set_header Host $host), or every browser form post fails here unless the public
    # origin is listed in CSRF_TRUSTED_ORIGINS.
    host = request.headers.get("host", "")
    if parts.netloc and parts.netloc.lower() == host.lower():
        return not (https_only and parts.scheme == "http")
    for entry in trusted:
        entry = entry.strip().rstrip("/").lower()
        if entry and (origin.lower() == entry or parts.netloc.lower() == entry):
            return True
    return False


def _path_exempt(path: str, prefixes: list[str]) -> bool:
    """Is ``path`` covered by ``CSRF_EXEMPT_PATHS``? ``/hooks`` matches ``/hooks`` and ``/hooks/...``
    (not ``/hooks2``); a trailing ``*`` (``/hooks*``) is a plain string-prefix match."""
    for prefix in prefixes:
        prefix = prefix.strip()
        if not prefix:
            continue
        base = prefix.rstrip("/")
        if path == base or path.startswith(base + "/") or (prefix.endswith("*") and path.startswith(prefix[:-1])):
            return True
    return False


# --------------------------------------------------------------- dependency
async def csrf_protect(request: Request) -> None:
    """Global dependency: validate the CSRF token of unsafe requests."""
    settings = get_settings()
    if not settings.CSRF_ENABLED or request.method in SAFE_METHODS:
        return
    # The matched endpoint (set by routing); @csrf_exempt (app/decorators/csrf.py) marks it.
    endpoint = request.scope.get("endpoint")
    if endpoint is not None and getattr(endpoint, "__csrf_exempt__", False):
        return
    if _path_exempt(request.url.path, settings.CSRF_EXEMPT_PATHS):
        return
    # Origins explicitly allowed for credentialed CORS are trusted for writes as well.
    trusted = [*settings.CSRF_TRUSTED_ORIGINS, *(o for o in settings.CORS_ORIGINS if o != "*")]
    if not _origin_allowed(request, trusted, https_only=settings.session_https_only):
        raise CSRFError("cross-origin request")

    # The header (sent by fetch, see static/js/app.js) first, else the form field.
    token = request.headers.get(settings.CSRF_HEADER_NAME)
    if not token:
        content_type = request.headers.get("content-type", "").lower()
        if content_type.startswith(_FORM_TYPES):
            if getattr(request, "_form", None) is None:
                # FastAPI has not parsed this body (the route declares no Form/File params):
                # buffer it first so the endpoint can still call `await request.body()`.
                await request.body()
            form = await request.form()  # cached on the request: the endpoint can still read it
            stack = request.scope.get("fastapi_middleware_astack")
            if stack is not None:  # close spooled upload files even if the endpoint has no File()
                stack.push_async_callback(form.close)
            value = form.get(settings.CSRF_FIELD_NAME)
            token = value if isinstance(value, str) else None  # an uploaded file is not a token
    if not token:
        raise CSRFError("token missing")
    if not token_is_valid(request, token):
        raise CSRFError("token invalid or expired - reload the page and try again")
