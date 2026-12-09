"""Reject request bodies larger than ``MAX_REQUEST_SIZE_MB`` with 413 (pure ASGI).

Checks the ``Content-Length`` header up front and also counts streamed bytes, so chunked
uploads cannot bypass the limit. Browsers get the HTML error page, API clients JSON.
"""

from __future__ import annotations

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_MESSAGE = "The request is too large."


async def _reject(scope: Scope, receive: Receive, send: Send, status_code: int, message: str) -> None:
    """Answer right here with the app's error page (HTML) or JSON (app/core/errors.py)."""
    from app.core.errors import error_response

    response = error_response(Request(scope, receive), status_code, message)
    await response(scope, receive, send)


class BodySizeLimitMiddleware:
    """413 for request bodies over ``max_bytes`` (``<= 0`` = no limit). Added in app/main.py
    with ``MAX_REQUEST_SIZE_MB``; keep ``MAX_UPLOAD_SIZE_MB`` below it (multipart overhead)."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Websocket/lifespan events and a disabled limit pass straight through.
        if scope["type"] != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return

        # Fast path: a declared Content-Length that is too big is refused before the app runs.
        declared = Headers(scope=scope).get("content-length")
        if declared is not None:
            try:
                too_big = int(declared) > self.max_bytes
            except ValueError:
                await _reject(scope, receive, send, 400, "Invalid Content-Length header.")
                return
            if too_big:
                await _reject(scope, receive, send, 413, _MESSAGE)
                return

        # Slow path: count the bytes while the app reads the body (chunked requests have no
        # Content-Length).
        received = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # FastAPI re-raises HTTPException from body parsing unchanged, so the
                    # app's exception handlers turn this into a proper 413 page.
                    raise HTTPException(status_code=413, detail=_MESSAGE)
            return message

        # Remembers whether the response has started: after that no 413 page can be sent.
        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except HTTPException as exc:
            # Fallback for a 413 that no exception handler turned into a response. Anything
            # else, or a response that has already started, cannot be fixed here: re-raise.
            if exc.status_code != 413 or started:
                raise
            await _reject(scope, receive, send, 413, _MESSAGE)
