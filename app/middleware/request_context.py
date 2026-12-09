"""Request id + "current request" context variable.

* Every response carries an ``X-Request-ID`` header (an incoming one is reused when it is
  well formed, so ids can be correlated across a proxy).
* :func:`get_current_request` returns the request being handled from anywhere (services,
  ``render()``...) without threading it through every call.
* :class:`RequestIdLogFilter` adds ``%(request_id)s`` to log records.
"""

from __future__ import annotations

import logging
import re
import uuid
from contextvars import ContextVar

from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Per-request values. Each request runs in its own asyncio task with its own copy of the
# context, so concurrent requests never see each other's values. The middleware below sets
# scope/receive/request id; bind_request() sets FastAPI's Request once routing has happened.
_current_scope: ContextVar[Scope | None] = ContextVar("current_scope", default=None)
_current_receive: ContextVar[Receive | None] = ContextVar("current_receive", default=None)
_bound_request: ContextVar[Request | None] = ContextVar("bound_request", default=None)
_request_id: ContextVar[str] = ContextVar("request_id", default="-")

# An incoming X-Request-ID is reused only if it looks like an id: no spaces or newlines that
# could forge log lines, and a bounded length.
_VALID_ID = re.compile(r"^[A-Za-z0-9._:-]{8,128}$")


async def bind_request(request: Request) -> None:
    """Global FastAPI dependency: remember the exact ``Request`` object FastAPI created.

    That object carries the parsed body/form caches, so code that uses
    :func:`get_current_request` can safely call ``await request.form()`` again.

    Must stay ``async``: FastAPI runs plain ``def`` dependencies in a worker thread with a
    *copy* of the context, so a ``ContextVar.set()`` there would never reach the endpoint.
    """
    _bound_request.set(request)


def get_current_request() -> Request | None:
    """The request currently being handled, or ``None`` outside a request.

    Inside a route (and its dependencies/templates) this is FastAPI's own ``Request``.
    Outside routes (e.g. error pages rendered by middleware) it is a lightweight view of
    the same scope: headers, session and state work, but do not read the body from it.
    """
    scope = _current_scope.get()
    if scope is None:
        return None
    bound = _bound_request.get()
    if bound is not None and bound.scope is scope:  # FastAPI's Request for this very request
        return bound
    receive = _current_receive.get()
    return Request(scope, receive) if receive is not None else Request(scope)


def get_request_id() -> str:
    """The id of the request being handled (``"-"`` outside a request)."""
    return _request_id.get()


class RequestIdLogFilter(logging.Filter):
    """Sets ``record.request_id`` for the ``%(request_id)s`` log format. Installed on the console
    handler by app/core/logging_config.py; never filters anything out."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


class RequestContextMiddleware:
    """Pure ASGI middleware (keeps streaming responses and contextvars intact).

    Installed by ``SecureFastAPI`` (app/core/security_headers.py) outside FastAPI's error
    middleware, so even 500 pages get an ``X-Request-ID`` and can be rendered with ``render()``.
    """

    def __init__(self, app: ASGIApp, header_name: str = "X-Request-ID") -> None:
        self.app = app
        self.header_name = header_name

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        incoming = Headers(scope=scope).get(self.header_name, "")
        request_id = incoming if _VALID_ID.match(incoming) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id  # also request.state.request_id

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[self.header_name] = request_id
            await send(message)

        # _bound_request starts empty: bind_request() fills it once FastAPI has routed the
        # request. The tokens restore the previous values afterwards, so nothing leaks into
        # whatever runs next in this context.
        tokens = (_current_scope.set(scope), _current_receive.set(receive), _request_id.set(request_id),
                  _bound_request.set(None))
        try:
            await self.app(scope, receive, send_with_id)
        finally:
            _bound_request.reset(tokens[3])
            _request_id.reset(tokens[2])
            _current_receive.reset(tokens[1])
            _current_scope.reset(tokens[0])
