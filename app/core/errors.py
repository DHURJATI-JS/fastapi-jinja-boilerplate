"""Exception handlers: HTML error pages for browsers, JSON for API clients.

Wiring: ``create_app()`` (``app/main.py``) calls :func:`register_exception_handlers`.
:func:`error_response` is also called directly by the 429 handler (``app/core/rate_limit.py``),
``BodySizeLimitMiddleware`` (413) and routers. The page is ``app/templates/errors/error.html``.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response

logger = logging.getLogger(__name__)

# Page title per status code (other codes show "Error").
TITLES = {
    400: "Bad request",
    401: "Login required",
    403: "Forbidden",
    404: "Page not found",
    405: "Method not allowed",
    413: "Too large",
    415: "Unsupported media type",
    422: "Invalid input",
    429: "Too many requests",
    500: "Server error",
    502: "Upstream error",
    503: "Service unavailable",
    504: "Upstream timeout",
}
# Fixed messages for these codes: they replace exc.detail (also in JSON), so a custom detail
# on a 404/405/500 is never shown to the user.
_GENERIC = {
    404: "The page you are looking for does not exist.",
    405: "This action is not allowed here.",
    500: "Something went wrong on our side. The error has been logged.",
}


def wants_json(request: Request) -> bool:
    """Should the error be JSON? Checked in this order: ``/api/`` paths -> JSON; ``Accept:
    text/html`` -> HTML; ``Accept: application/json`` or ``text/event-stream`` -> JSON;
    otherwise JSON only when the request body was JSON."""
    if request.url.path.startswith("/api/"):
        return True
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        return False
    if "application/json" in accept or "text/event-stream" in accept:
        return True
    return request.headers.get("content-type", "").startswith("application/json")


def error_response(request: Request, status_code: int, message: str, *,
                   headers: dict[str, str] | None = None, retry_after: Any = None) -> Response:
    """The error as ``{"detail": message}`` JSON or as the ``errors/error.html`` page.

    If the page itself fails to render, plain text is returned instead (and the failure is
    logged), so a broken template never hides the original error.
    """
    if wants_json(request):
        return JSONResponse({"detail": message}, status_code=status_code, headers=headers)
    from app.core.templating import render

    try:
        return render("errors/error.html", {
            "title": TITLES.get(status_code, "Error"),
            "status_code": status_code,
            "message": message,
            "retry_after": retry_after,
        }, request=request, status_code=status_code, headers=headers)
    except Exception:
        logger.exception("could not render the error page")
        return PlainTextResponse(f"{status_code} {message}", status_code=status_code, headers=headers)


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> Response:
    """Any ``HTTPException`` (404, 403 from CSRF, 413...) -> error page or JSON.

    For ``LoginRequired`` (``app/decorators/auth.py``) browsers are redirected to the login
    page instead, with ``?next=`` so they come back after logging in.
    """
    from app.decorators.auth import LoginRequired

    if isinstance(exc, LoginRequired) and not wants_json(request):
        from urllib.parse import urlencode

        from starlette.routing import NoMatchFound

        try:
            login = request.app.url_path_for("login_page")
        except NoMatchFound:  # auth router excluded: fall back to a plain 401 page
            return error_response(request, 401, "Please log in to continue.")
        # 303: the browser follows with a GET. The login route only follows a same-site next=.
        return RedirectResponse(f"{login}?{urlencode({'next': exc.next_url})}", status_code=303)
    # 5xx: never show exc.detail (it may contain internals), except our own 502/503/504 texts.
    if exc.status_code >= 500:
        message = _GENERIC.get(exc.status_code, TITLES.get(exc.status_code, "Server error"))
        if isinstance(exc.detail, str) and exc.status_code in (502, 503, 504):
            message = exc.detail  # our own user-safe messages (LLM/scanner/redis unavailable)
    elif exc.status_code in _GENERIC:
        message = _GENERIC[exc.status_code]
    else:
        message = exc.detail if isinstance(exc.detail, str) else TITLES.get(exc.status_code, "Error")
    return error_response(request, exc.status_code, message, headers=getattr(exc, "headers", None))


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> Response:
    """422 for invalid input: FastAPI's full error list for API clients, the field names for browsers."""
    if wants_json(request):
        return JSONResponse({"detail": jsonable_encoder(exc.errors())}, status_code=422)
    # "loc" is like ("body", "email"): drop the first part (body/query/path/header).
    fields = sorted({".".join(str(p) for p in err.get("loc", ())[1:]) or "request" for err in exc.errors()})
    return error_response(request, 422, "Please check these fields: " + ", ".join(fields))


async def unhandled_exception_handler(request: Request, exc: Exception) -> Response:
    """Last resort. Runs in ServerErrorMiddleware; SecureFastAPI still adds the headers."""
    logger.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return error_response(request, 500, _GENERIC[500])


def register_exception_handlers(app: FastAPI) -> None:
    """Called by ``create_app()``.

    Handlers are looked up by exception class, most specific first: ``CSRFError`` and
    ``LoginRequired`` end up in :func:`http_exception_handler`, while ``RateLimitExceeded``
    has its own handler (``app/core/rate_limit.py``). The ``Exception`` handler is run by
    Starlette's ServerErrorMiddleware.
    """
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, validation_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, unhandled_exception_handler)
