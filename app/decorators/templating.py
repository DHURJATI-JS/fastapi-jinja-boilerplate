"""``@template("page.html")`` - return a dict from an endpoint, get an HTML page.

    @router.get("/about", response_class=HTMLResponse)
    @template("pages/about.html")
    async def about():
        return {"title": "About"}

Returning a ``Response`` (e.g. a redirect) bypasses the template.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any

from starlette.concurrency import run_in_threadpool
from starlette.responses import Response

from app.core.templating import render

__all__ = ["template"]


def template(name: str, *, status_code: int = 200) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Render ``name`` (path inside the templates folder) with the dict the endpoint returns,
    using ``render()`` from app/core/templating.py; ``None`` renders with an empty context."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        # wraps() sets __wrapped__, so FastAPI still sees the endpoint's own parameters.
        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            # The wrapper is always async: a sync endpoint body goes to the threadpool, as
            # FastAPI would have done, so it never blocks the event loop.
            if inspect.iscoroutinefunction(fn):
                result = await fn(*args, **kwargs)
            else:
                result = await run_in_threadpool(fn, *args, **kwargs)
            if isinstance(result, Response):
                return result
            return render(name, result or {}, status_code=status_code)

        return wrapper

    return decorator
