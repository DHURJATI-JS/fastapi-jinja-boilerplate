"""Rate-limit decorators (thin aliases of the shared slowapi limiter).

    @router.post("/login")
    @rate_limit("5/minute")          # below the route decorator; needs `request: Request`
    async def login(request: Request, ...): ...

    @router.get("/healthz")
    @rate_limit_exempt
    async def healthz(request: Request): ...
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from app.core.rate_limit import limiter

__all__ = ["rate_limit", "rate_limit_exempt"]


def rate_limit(limit_value: str, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """``"5/minute"``, ``"100/hour;1000/day"``... see the ``limits`` notation.

    Counted per client IP; pass ``key_func=user_or_ip_key`` (app/core/rate_limit.py) to count
    per logged-in account instead.
    """
    return limiter.limit(limit_value, **kwargs)


def rate_limit_exempt(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Remove the route from every limit, including ``RATE_LIMIT_DEFAULT`` (e.g. health checks)."""
    return limiter.exempt(fn)
