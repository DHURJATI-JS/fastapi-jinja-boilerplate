"""Security headers: Secweb-built headers + a strict, per-request nonce CSP.

Every response (pages, JSON, static files, 404/413/429 and even unhandled 500s) gets:

* the Secweb set, built and validated by Secweb's header builders: ``X-Content-Type-Options:
  nosniff``, ``X-Frame-Options: DENY``, ``Referrer-Policy``, ``Cross-Origin-Opener/Resource/
  Embedder-Policy``, ``X-Permitted-Cross-Domain-Policies``, ``X-DNS-Prefetch-Control``,
  ``X-Download-Options``, ``Origin-Agent-Cluster``, ``X-XSS-Protection: 0`` and - in
  production - ``Strict-Transport-Security``;
* ``Permissions-Policy`` (Secweb 2.0 has no builder for it);
* a strict ``Content-Security-Policy`` with a fresh nonce for every request::

      default-src 'self'; script-src 'nonce-…' 'strict-dynamic'; style-src 'self' 'nonce-…';
      object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'; …

  Templates get the nonce as ``{{ csp_nonce }}``; every ``<script>`` (inline *or* ``src=``)
  and inline ``<style>`` must carry ``nonce="{{ csp_nonce }}"``. Inline event handlers
  (``onclick=``), ``javascript:`` URLs and ``style=""`` attributes are blocked by design.

Why not ``SecWeb(app)`` directly? Its built-in nonce lives in module globals (concurrent
requests receive each other's nonce) and its middleware appends duplicates and does not
reach 500 responses. So Secweb's builders provide the header values and the pure-ASGI
:class:`SecurityHeadersMiddleware` below applies them - installed *outside* FastAPI's
error middleware by :class:`SecureFastAPI`. A header set explicitly by a route always wins.

Wiring (``app/main.py``): the app is created as a :class:`SecureFastAPI` and configured with
``app.security_headers = security_headers_options(settings)``.
"""

from __future__ import annotations

import secrets
from collections.abc import Iterable, Mapping
from typing import Any

from fastapi import FastAPI
from Secweb.headers import (
    HSTS,
    Cross_Origin_Embedder_Policy,
    Cross_Origin_Opener_Policy,
    Cross_Origin_Resource_Policy,
    Origin_Agent_Cluster,
    Referrer_Policy,
    X_Content_Type_Options,
    X_DNS_Prefetch_Control,
    X_Download_Options,
    X_Frame,
    X_Permitted_Cross_Domain_Policies,
    X_XSS_Protection,
)
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import Settings, get_settings

# Stands for the nonce in the policy text built at startup; replaced on every request.
NONCE_PLACEHOLDER = "{nonce}"
# Browser features these pages never use; "=()" denies them to this site and to every iframe.
PERMISSIONS_POLICY = (
    "accelerometer=(), camera=(), geolocation=(), gyroscope=(), magnetometer=(), "
    "microphone=(), payment=(), usb=()"
)
# Header names as lower-case bytes, the form ASGI uses.
_CSP = b"content-security-policy"
_CSP_REPORT_ONLY = b"content-security-policy-report-only"
_CACHE_CONTROL = b"cache-control"


def build_csp(settings: Settings) -> dict[str, list[str]]:
    """The strict CSP as ``{directive: [sources]}`` (``{nonce}`` is filled per request)."""
    nonce = f"'nonce-{NONCE_PLACEHOLDER}'"
    csp: dict[str, list[str]] = {
        "default-src": ["'self'"],
        # Only scripts carrying this request's nonce run; 'strict-dynamic' lets them load more.
        "script-src": [nonce, "'strict-dynamic'"],
        "style-src": ["'self'", nonce, *settings.CSP_EXTRA_STYLE_SRC],
        "img-src": ["'self'", "data:", *settings.CSP_EXTRA_IMG_SRC],
        "font-src": ["'self'", *settings.CSP_EXTRA_FONT_SRC],
        "connect-src": ["'self'", *settings.CSP_EXTRA_CONNECT_SRC],
        "frame-src": settings.CSP_EXTRA_FRAME_SRC or ["'none'"],
        "object-src": ["'none'"],
        # An injected <base> tag cannot redirect relative URLs, and no site may frame these
        # pages (clickjacking).
        "base-uri": ["'none'"],
        "frame-ancestors": ["'none'"],
        "form-action": ["'self'"],
    }
    if settings.is_production:
        csp["upgrade-insecure-requests"] = []  # fetch any http:// sub-resource over https
    if settings.CSP_REPORT_URI:
        csp["report-uri"] = [settings.CSP_REPORT_URI]
    return csp


def render_policy(directives: Mapping[str, Iterable[str]]) -> str:
    """``{"default-src": ["'self'"], ...}`` -> ``"default-src 'self'; ..."`` (the header value)."""
    return "; ".join(" ".join([name, *values]) for name, values in directives.items())


def secweb_headers(settings: Settings) -> list[tuple[bytes, bytes]]:
    """Header tuples produced (and validated) by Secweb's builders, names lower-cased."""
    headers: list[tuple[Any, Any]] = [
        X_Content_Type_Options(),  # nosniff
        X_Frame(option="DENY"),
        Referrer_Policy(option=["strict-origin-when-cross-origin"]),
        Cross_Origin_Opener_Policy(option="same-origin"),
        Cross_Origin_Resource_Policy(option="same-origin"),  # other sites cannot embed our responses
        # COEP not enforced: "require-corp" would block third-party images/fonts without CORP headers.
        Cross_Origin_Embedder_Policy(option={"unsafe-none": True}),
        X_Permitted_Cross_Domain_Policies(option="none"),
        X_DNS_Prefetch_Control(option="off"),
        X_Download_Options(),
        Origin_Agent_Cluster(),
        X_XSS_Protection(),  # "0" - the legacy auditor is disabled on purpose
        (b"permissions-policy", PERMISSIONS_POLICY.encode()),
    ]
    if settings.hsts_enabled:
        # includeSubDomains: once a browser has seen this, every subdomain of this host must
        # serve HTTPS too.
        headers.append(HSTS(options={
            "max-age": settings.HSTS_MAX_AGE,
            "includeSubDomains": True,
            "preload": settings.HSTS_PRELOAD,
        }))
    # Secweb returns names like b"X-Frame-Options"; the middleware compares lower-case names.
    return [(_bytes(name).lower(), _bytes(value)) for name, value in headers]


def _bytes(value: str | bytes) -> bytes:
    """Header names/values as bytes (HTTP headers are latin-1 encoded)."""
    return value if isinstance(value, bytes) else value.encode("latin-1")


class SecurityHeadersMiddleware:
    """Pure ASGI: per-request CSP nonce + static security headers on every response."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        static_headers: Iterable[tuple[str | bytes, str | bytes]] = (),
        csp: Mapping[str, Iterable[str]] | None = None,
        csp_report_only: bool = False,
        csp_skip_paths: Iterable[str] = (),
        html_cache_control: str | None = "no-store",
        nonce_bytes: int = 16,
    ) -> None:
        """Options come from :func:`security_headers_options`.

        * ``static_headers`` - added to every response (unless the response already has them);
        * ``csp`` - rendered to text once here; only the nonce changes per request;
        * ``csp_skip_paths`` - exact paths served without CSP (Swagger UI / ReDoc);
        * ``html_cache_control`` - added to HTML responses without their own Cache-Control:
          pages contain a one-time nonce, a CSRF token and user data, so they must not be cached;
        * ``nonce_bytes`` - random bytes per nonce (16 = 128 bits).
        """
        self.app = app
        self.static_headers = [(_bytes(k).lower(), _bytes(v)) for k, v in static_headers]
        self.csp_template = render_policy(csp) if csp else None
        self.csp_name = _CSP_REPORT_ONLY if csp_report_only else _CSP
        self.csp_skip_paths = tuple(csp_skip_paths)
        self.html_cache_control = _bytes(html_cache_control) if html_cache_control else None
        self.nonce_bytes = nonce_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        nonce = secrets.token_urlsafe(self.nonce_bytes)
        scope.setdefault("state", {})["csp_nonce"] = nonce  # -> request.state.csp_nonce

        extra = list(self.static_headers)
        path = scope.get("path", "")
        # Exact pages only (a prefix match would also strip the CSP from e.g. /docs-public).
        if self.csp_template and path not in self.csp_skip_paths:
            extra.append((self.csp_name, self.csp_template.replace(NONCE_PLACEHOLDER, nonce).encode("latin-1")))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", ()))  # copy: never mutate Response.raw_headers
                present = {name.lower() for name, _ in headers}
                headers.extend((name, value) for name, value in extra if name not in present)
                if self.html_cache_control and _CACHE_CONTROL not in present:
                    content_type = next((v for k, v in headers if k.lower() == b"content-type"), b"")
                    if content_type.startswith(b"text/html"):
                        headers.append((_CACHE_CONTROL, self.html_cache_control))
                message["headers"] = headers
            await send(message)

        await self.app(scope, receive, send_with_headers)


class SecureFastAPI(FastAPI):
    """``FastAPI`` whose whole middleware stack is wrapped by two outer layers::

        SecurityHeadersMiddleware -> RequestContextMiddleware -> (FastAPI's own stack)

    Being outside ServerErrorMiddleware means even unhandled 500s and body-limit 413s get
    the security headers and an ``X-Request-ID`` (and their log lines show the request id).
    ``security_headers`` holds the SecurityHeadersMiddleware kwargs (``None`` = disabled).
    """

    security_headers: dict[str, Any] | None = None

    def build_middleware_stack(self) -> ASGIApp:
        """Starlette calls this once, on the first request: wrap FastAPI's usual stack (which
        ends with ServerErrorMiddleware on the outside) in our two outer layers."""
        from app.middleware.request_context import RequestContextMiddleware

        stack: ASGIApp = RequestContextMiddleware(super().build_middleware_stack())
        if self.security_headers is None:
            return stack
        return SecurityHeadersMiddleware(stack, **self.security_headers)


def security_headers_options(settings: Settings | None = None) -> dict[str, Any] | None:
    """``SecurityHeadersMiddleware`` options from the settings (``None`` = SECURITY_HEADERS_ENABLED
    is off). ``create_app()`` assigns the result to ``app.security_headers``."""
    settings = settings or get_settings()
    if not settings.SECURITY_HEADERS_ENABLED:
        return None
    skip: tuple[str, ...] = ()
    if settings.docs_enabled:  # Swagger UI / ReDoc use CDN + inline scripts without nonce
        skip = ("/docs", "/docs/oauth2-redirect", "/redoc")
    return {
        "static_headers": secweb_headers(settings),
        "csp": build_csp(settings) if settings.CSP_ENABLED else None,
        "csp_report_only": settings.CSP_REPORT_ONLY,
        "csp_skip_paths": skip,
    }


def get_csp_nonce(request: Request) -> str:
    """The nonce of the current request (``""`` when the middleware is disabled).

    ``base_context()`` in ``app/core/templating.py`` passes it to templates as ``{{ csp_nonce }}``.
    """
    return request.scope.get("state", {}).get("csp_nonce", "")
