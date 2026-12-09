"""Rate limiting with slowapi (+ ``limits``), stored in Redis, falling back to memory.

* ``RATE_LIMIT_DEFAULT`` (e.g. ``200/minute``) applies to every route per client IP.
* Tighter limits per route: ``@limiter.limit("5/minute")`` placed *below* the route
  decorator; the endpoint must have a parameter named exactly ``request``.
* ``@limiter.exempt`` (below the route decorator) removes a route from all limits.
* Storage: ``RATE_LIMIT_STORAGE_URI`` or ``REDIS_URL`` (shared across workers/servers).
  If Redis goes down, limits keep being enforced with per-process memory counters and
  the app never returns a 500 because of the limiter.
* Over the limit: HTML "429 Too many requests" page for browsers, JSON for API clients,
  always with a ``Retry-After`` header.

Notes on slowapi 0.1.10 with FastAPI >= 0.166 (all verified):

* ``SlowAPIMiddleware``/``SlowAPIASGIMiddleware`` find the endpoint by scanning
  ``app.routes``; FastAPI now keeps included routers lazily there, so the middleware
  never matched an auto-included route and *no default limit was ever applied*. The
  default limit is therefore enforced by :func:`enforce_default_limits`, a global
  dependency that runs after routing and knows the exact endpoint.
* slowapi calls Redis synchronously on the event loop, so short socket timeouts are set:
  a hung Redis costs < 0.5 s before falling back to memory.
* ``swallow_errors`` needs ``request.state.view_rate_limit`` pre-set to not crash.
* slowapi reads ``RATELIMIT_*`` keys from ``./.env``; it is pointed at an empty file
  instead, and our settings are named ``RATE_LIMIT_*`` so they never collide.

Wiring (``app/main.py``): :func:`enforce_default_limits` is the first global dependency and
:func:`setup_rate_limiting` registers the 429 handler. ``app/decorators/rate_limiting.py``
offers the same limiter as ``@rate_limit(...)`` / ``@rate_limit_exempt``.
"""

from __future__ import annotations

import logging
import math
import os
import time
from pathlib import Path

from fastapi import FastAPI, Request
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.responses import Response

from app.core.config import get_settings

logger = logging.getLogger(__name__)

__all__ = ["enforce_default_limits", "hit_limit", "limiter", "rate_limit_exceeded_handler", "setup_rate_limiting",
           "user_or_ip_key"]

_EMPTY_CONFIG = Path(__file__).with_name("slowapi.env")  # intentionally empty, see module doc


def client_key(request: Request) -> str:
    """Rate-limit key: the client IP. Behind a reverse proxy, set FORWARDED_ALLOW_IPS to the
    proxy's address so uvicorn's proxy headers make this the real client IP."""
    return get_remote_address(request) or "unknown"


def user_or_ip_key(request: Request) -> str:
    """Per-user key for logged-in requests (each account gets its own budget, and users
    behind one NAT/proxy do not share it), per-IP otherwise. Use for expensive routes:
    ``@limiter.limit("30/minute", key_func=user_or_ip_key)``."""
    session = request.scope.get("session") or {}
    user_id = session.get("user_id")
    return f"user:{user_id}" if user_id else f"ip:{client_key(request)}"


def hit_limit(limit_value: str, *identifiers: str) -> bool:
    """Count one hit against ``limit_value`` (e.g. "10/hour") for ``identifiers``.

    Returns False when the limit is exceeded. Fails open (True) if the storage errors.
    Used for limits keyed on data from the request body, e.g. the e-mail on login.
    """
    if not limiter.enabled:
        return True
    from limits import parse

    try:
        # limiter.limiter is slowapi's counter backend: Redis, or its in-memory fallback while
        # slowapi considers Redis down. Keys get the same app prefix as slowapi's own counters.
        return limiter.limiter.hit(parse(limit_value), limiter._key_prefix or "app", *identifiers)  # noqa: SLF001
    except Exception as exc:  # noqa: BLE001 - a storage problem must not lock everybody out
        logger.warning("rate-limit storage error (%s); allowing the request", exc)
        return True


def _build_limiter() -> Limiter:
    """Create the shared Limiter from the settings (runs once, when this module is imported)."""
    s = get_settings()
    # slowapi reads this file when the Limiter is created (a missing file only causes a warning).
    if not _EMPTY_CONFIG.exists():
        _EMPTY_CONFIG.write_text("", encoding="utf-8")
    # slowapi's config reader lets real environment variables win over that file.
    stray = sorted(k for k in os.environ if k.upper().startswith("RATELIMIT_"))
    if stray:
        logger.warning("slowapi will read %s from the environment and they override RATE_LIMIT_* "
                       "settings - remove them", ", ".join(stray))
    storage_options: dict[str, float] = {}
    if s.rate_limit_storage_uri.startswith(("redis://", "rediss://", "redis+", "valkey")):
        # Fail fast: slowapi calls Redis synchronously on the event loop (see module docstring).
        storage_options = {"socket_connect_timeout": 0.5, "socket_timeout": 0.5}
    # Key prefix = the app's Redis namespace (CACHE_KEY_PREFIX, default a slug of APP_NAME),
    # the same one the @cached entries use, so apps sharing one Redis keep separate counters.
    prefix = s.cache_prefix
    return Limiter(
        key_func=client_key,
        default_limits=[s.RATE_LIMIT_DEFAULT] if s.RATE_LIMIT_DEFAULT else [],
        storage_uri=s.rate_limit_storage_uri,
        storage_options=storage_options,
        strategy="fixed-window",
        in_memory_fallback_enabled=True,  # Redis down -> per-process memory counters
        swallow_errors=True,  # never turn a storage hiccup into a 500
        enabled=s.RATE_LIMIT_ENABLED,
        key_prefix=prefix,
        headers_enabled=False,  # True would require a `response` param on every limited route
        config_filename=str(_EMPTY_CONFIG),
    )


#: The shared limiter - in routers: ``from app.core.rate_limit import limiter``.
#: Built at import time, so ``set_settings()`` does not change it (use the environment).
limiter: Limiter = _build_limiter()


async def enforce_default_limits(request: Request) -> None:
    """Global dependency: apply the default limits to routes without their own limit."""
    # Lets slowapi fail open (instead of AttributeError -> 500) if the storage errors.
    request.scope.setdefault("state", {}).setdefault("view_rate_limit", None)
    # The limiter setup_rate_limiting() put on app.state (normally the module-level one).
    active: Limiter = getattr(request.app.state, "limiter", limiter)
    if not active.enabled:
        return
    endpoint = request.scope.get("endpoint")  # the matched route function, set by routing
    if endpoint is None:
        return
    # slowapi registers limits by "<module>.<function name>".
    name = f"{endpoint.__module__}.{endpoint.__name__}"
    if (name in active._route_limits or name in active._dynamic_route_limits  # noqa: SLF001
            or name in active._exempt_routes):  # noqa: SLF001
        return  # @limiter.limit / @limiter.exempt routes handle themselves
    # in_middleware=True: check the default limits, exactly as slowapi's middleware would.
    active._check_request_limit(request, endpoint, True)  # noqa: SLF001 - raises RateLimitExceeded


def _retry_after(request: Request, exc: RateLimitExceeded) -> int:
    """Seconds until the exceeded window resets, for the ``Retry-After`` header (a fallback
    value is used when the window cannot be read from the storage)."""
    current = getattr(request.state, "view_rate_limit", None)  # (RateLimitItem, [key parts])
    if current:
        try:
            reset_at, _remaining = request.app.state.limiter.limiter.get_window_stats(current[0], *current[1])
            return max(1, math.ceil(reset_at - time.time()))
        except Exception as error:  # noqa: BLE001 - storage down while building the error page
            # (not "as exc": Python deletes that name after the block, and `exc` is needed below)
            logger.debug("could not read the rate-limit window (%s); using the full window", error)
    try:
        return int(exc.limit.limit.get_expiry())
    except Exception:  # noqa: BLE001
        return 60


def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> Response:
    """429 error page (browsers) or JSON (API clients), always with a ``Retry-After`` header."""
    from app.core.errors import error_response

    retry_after = _retry_after(request, exc)
    logger.info("rate limit hit: %s %s (%s)", request.method, request.url.path, exc.detail)
    return error_response(
        request, 429, f"Too many requests ({exc.detail}). Please slow down.",
        headers={"Retry-After": str(retry_after)}, retry_after=retry_after,
    )


def setup_rate_limiting(app: FastAPI) -> None:
    """Called by ``create_app()``: expose the limiter and register the 429 handler."""
    app.state.limiter = limiter  # required by slowapi's decorator path
    # Registered for the exact type, so it wins over the generic HTTPException handler in
    # app/core/errors.py (RateLimitExceeded is an HTTPException subclass).
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)  # exact type
