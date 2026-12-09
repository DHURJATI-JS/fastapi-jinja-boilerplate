"""Shared async Redis client (``@cached`` in app/decorators/cache.py, anything else).

The rate limiter (app/core/rate_limit.py) does not use this client: slowapi keeps its own
connection to the same Redis (``RATE_LIMIT_STORAGE_URI``, default ``REDIS_URL``).

``init_redis()``/``close_redis()`` run in the app lifespan (app/main.py). Use ``get_redis()`` anywhere
(``None`` when ``REDIS_ENABLED=false``) or the ``RedisDep`` dependency in routes.

The app keeps working when Redis is down: caching is skipped and rate limiting falls back
to in-memory counters. After a failure :func:`redis_usable` returns ``None`` for a few
seconds (a small circuit breaker), so a dead Redis does not add a connect timeout to
every request.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Annotated

from fastapi import Depends, HTTPException
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialWithJitterBackoff
from redis.exceptions import RedisError

from app.core.config import Settings, get_settings

__all__ = ["RedisDep", "close_redis", "get_redis", "init_redis", "mark_redis_failure", "mark_redis_success",
           "redis_ping", "redis_usable", "require_redis"]

logger = logging.getLogger(__name__)

_client: Redis | None = None  # created by init_redis() at startup
_down_until = 0.0  # circuit breaker: Redis is skipped until this monotonic time
_probe_started = 0.0  # after the window, one caller at a time (per 5 s) tries Redis again
_BREAKER_SECONDS = 15.0
_PROBE_SECONDS = 5.0


async def init_redis(settings: Settings | None = None) -> Redis | None:
    """Create the shared client (app lifespan, ``manage.py check``) and ping it once.

    Returns ``None`` when ``REDIS_ENABLED=false``. An unreachable Redis is not fatal: the
    breaker opens and the app starts without it.
    """
    global _client
    settings = settings or get_settings()
    if not settings.REDIS_ENABLED:
        return None
    _client = Redis.from_url(
        settings.REDIS_URL,  # passwords in the URL must be URL-encoded
        decode_responses=True,  # str instead of bytes (cached values are JSON text)
        socket_connect_timeout=2,  # short timeouts: a hung Redis must not stall requests for long
        socket_timeout=3,
        health_check_interval=30,  # PING a connection idle for 30 s before reusing it (replaces dead ones)
        max_connections=50,  # per process; when all are busy, commands fail with MaxConnectionsError
        retry=Retry(ExponentialWithJitterBackoff(cap=0.5, base=0.05), retries=1),  # one quick retry
    )
    if not await redis_ping():
        logger.warning("Redis is not reachable at startup (%s); continuing without it for now",
                       settings.REDIS_URL.split("@")[-1])  # host part only: never log the password
        mark_redis_failure()  # do not make the first requests wait for connect timeouts
    else:
        mark_redis_success()
    return _client


async def close_redis() -> None:
    """Close the shared client (app shutdown); safe to call when there is none."""
    global _client
    if _client is not None:
        await _client.aclose()  # close() is deprecated in redis-py >= 5
    _client = None


def get_redis() -> Redis | None:
    """The shared client, or ``None`` (disabled / not initialised).

    It ignores the circuit breaker: in request code prefer :func:`redis_usable`.
    """
    return _client


def mark_redis_failure(exc: BaseException | None = None) -> None:
    """Open the circuit breaker: skip Redis for a few seconds.

    Call it after a Redis error (app/decorators/cache.py does).
    """
    global _down_until, _probe_started
    if time.monotonic() >= _down_until:  # only the failure that (re)opens the breaker is logged
        logger.warning("Redis unavailable (%s); skipping it for %.0fs", exc, _BREAKER_SECONDS)
    _down_until = time.monotonic() + _BREAKER_SECONDS
    _probe_started = 0.0  # any probe is over; the next one may start after the new window


def mark_redis_success() -> None:
    """Close the circuit breaker (a command just succeeded)."""
    global _down_until, _probe_started
    _down_until = 0.0
    _probe_started = 0.0


def redis_usable() -> Redis | None:
    """The client, or ``None`` if Redis is disabled or recently failed.

    When the breaker window ends, only one caller gets the client (as a probe) and the
    others keep skipping Redis until it reports success/failure - or for at most 5 s, in
    case the prober never reports back.
    """
    global _probe_started
    now = time.monotonic()
    if _client is None or now < _down_until:
        return None
    if _down_until:  # the breaker was open
        if now - _probe_started < _PROBE_SECONDS:
            return None  # another caller is probing right now
        _probe_started = now  # this caller is the probe: it must report success/failure
    return _client


async def redis_ping(timeout: float = 3.0) -> bool:
    """True when Redis answers PING within ``timeout`` seconds. Never raises; leaves the breaker alone.

    Used at startup (:func:`init_redis`) and by the status checks (app/services/health.py).
    """
    if _client is None:
        return False
    try:
        return bool(await asyncio.wait_for(_client.ping(), timeout=timeout))
    except (RedisError, OSError, TimeoutError) as exc:  # redis errors don't subclass OSError
        logger.debug("redis ping failed: %s", exc)
        return False


async def require_redis() -> Redis:
    """FastAPI dependency behind ``RedisDep``: the usable client, or HTTP 503.

    After an outage, the one request that :func:`redis_usable` picks as the probe PINGs
    Redis first and reports the result, so the breaker closes as soon as Redis is back
    (instead of waiting for some other code, e.g. ``@cached``, to report a success).
    """
    client = redis_usable()
    if client is None:
        raise HTTPException(status_code=503, detail="Redis is unavailable")
    if _down_until:  # the breaker was open and this request is the probe
        if not await redis_ping(timeout=1.0):
            mark_redis_failure()
            raise HTTPException(status_code=503, detail="Redis is unavailable")
        mark_redis_success()
    return client


#: In a route: ``async def view(redis: RedisDep): ...`` (answers 503 while Redis is unusable).
RedisDep = Annotated[Redis, Depends(require_redis)]
