"""``@csrf_exempt`` - skip the global CSRF check for one route (webhooks, token APIs).

Put it directly above the function (below ``@router.post``)::

    @router.post("/webhooks/stripe")
    @csrf_exempt
    async def stripe_webhook(request: Request): ...
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar

__all__ = ["csrf_exempt"]

F = TypeVar("F", bound=Callable[..., Any])


def csrf_exempt(fn: F) -> F:
    """Mark ``fn`` so the global ``csrf_protect`` dependency (app/core/csrf.py) skips it.

    Only sets an attribute; the function is returned unchanged. An exempt route must protect
    itself another way (e.g. verify a webhook signature or require a token header).
    """
    fn.__csrf_exempt__ = True  # type: ignore[attr-defined]
    return fn
