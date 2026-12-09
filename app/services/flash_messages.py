"""One-time "flash" messages stored in the session (shown on the next rendered page)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from starlette.requests import Request

__all__ = ["flash", "get_flashed_messages", "get_flashed_messages_factory"]

#: Also the CSS class suffix in app/templates/base.html (``flash-<category>``).
Category = Literal["info", "success", "warning", "error"]
_KEY = "_flashes"  # session key holding the pending messages
_MAX = 10  # the session lives in a signed cookie (about 4 KB at most): keep it small


def flash(request: Request, message: str, category: Category = "info") -> None:
    """Queue ``message`` for the next rendered page (shown by app/templates/base.html).

    Typical use: flash, then redirect. Only the newest ``_MAX`` messages, each cut to 500
    characters, are kept, because they travel in the session cookie.
    """
    flashes = list(request.session.get(_KEY, []))[-(_MAX - 1):]  # room for this one
    flashes.append({"message": str(message)[:500], "category": category})
    request.session[_KEY] = flashes


def get_flashed_messages(request: Request) -> list[dict[str, str]]:
    """Return and remove the pending messages (``[]`` when the request has no session)."""
    # No session: e.g. an error page produced by a middleware outside SessionMiddleware (see app/main.py).
    if "session" not in request.scope:
        return []
    return list(request.session.pop(_KEY, []))


def get_flashed_messages_factory(request: Request) -> Callable[[], list[dict[str, str]]]:
    """Lazy accessor for templates: messages are only consumed if the template asks.

    ``base_context()`` in app/core/templating.py puts it into every template context.
    """
    # get_flashed_messages() pops the messages: remember the first result for repeated calls.
    cache: list[list[dict[str, str]]] = []

    def _get() -> list[dict[str, str]]:
        if not cache:
            cache.append(get_flashed_messages(request))
        return cache[0]

    return _get
