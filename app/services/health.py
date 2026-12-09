"""Dependency checks for the dashboard and ``/api/v1/status`` (and the cheap ``/readyz``).

``service_status()`` probes every backing service (DB, Redis, ClamAV, embeddings, LLM
gateway) in parallel with a timeout. Results are cached in-process for a few seconds and
concurrent callers share one probe, so page views never fan out into a storm of outbound
requests (the LLM probe can even hit a paid API).
"""

from __future__ import annotations

import asyncio
import time
import weakref
from collections.abc import Awaitable

from app.core.config import get_settings
from app.db.init_db import check_database

__all__ = ["database_ready", "service_status"]

CACHE_SECONDS = 15.0

_cache: tuple[float, dict[str, bool]] | None = None  # (monotonic time, results) of the last probe
# One lock per event loop (tests and CLI commands use several loops). Weak keys: a closed
# loop's entry disappears with it, so a new loop can never get a lock bound to a dead one.
_locks: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()


async def _check(awaitable: Awaitable[bool], timeout: float) -> bool:
    """Await one check with a time limit; an exception or a timeout counts as down (False)."""
    try:
        return bool(await asyncio.wait_for(awaitable, timeout=timeout))
    except Exception:  # noqa: BLE001 - a failing check is simply "down"
        return False


async def _probe(timeout: float) -> dict[str, bool]:
    """Run the checks of every enabled service at once; disabled services are left out of the result."""
    from app.services.clamav import get_clamav
    from app.services.embeddings import get_embedder
    from app.services.llm import get_llm
    from app.services.redis_client import redis_ping

    settings = get_settings()
    checks: dict[str, Awaitable[bool]] = {"database": check_database()}
    if settings.REDIS_ENABLED:
        checks["redis"] = redis_ping()
    if settings.CLAMAV_ENABLED:
        checks["clamav"] = get_clamav().ping()
    if settings.EMBEDDINGS_ENABLED:
        checks["embeddings"] = get_embedder().available()
    if settings.LLM_ENABLED:
        checks["llm_gateway"] = get_llm().ping()
    results = await asyncio.gather(*(_check(c, timeout) for c in checks.values()))
    return dict(zip(checks, results, strict=True))


async def service_status(timeout: float = 2.5, *, fresh: bool = False) -> dict[str, bool]:
    """``{"database": True, "redis": False, ...}`` - cached for ``CACHE_SECONDS``.

    ``fresh=True`` skips the cache. Used by the dashboard, ``/api/v1/status`` and ``manage.py check``.
    """
    global _cache
    if not fresh and _cache is not None and time.monotonic() - _cache[0] < CACHE_SECONDS:
        return dict(_cache[1])  # a copy, so callers cannot change the cached results
    loop = asyncio.get_running_loop()
    lock = _locks.get(loop)
    if lock is None:
        lock = _locks[loop] = asyncio.Lock()
    async with lock:  # single flight: concurrent callers wait for one probe
        # Check again: the caller we waited for has most likely just refreshed the cache.
        if not fresh and _cache is not None and time.monotonic() - _cache[0] < CACHE_SECONDS:
            return dict(_cache[1])
        result = await _probe(timeout)
        _cache = (time.monotonic(), result)
        return dict(result)


async def database_ready(timeout: float = 2.5) -> bool:
    """Readiness = can we talk to the database? (cheap; used by /readyz)."""
    return await _check(check_database(), timeout)
