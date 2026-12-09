"""``@cached(ttl=60)`` - cache an async function's result in Redis.

    @cached(ttl=300)
    async def exchange_rate(currency: str) -> float: ...

    @cached(ttl=60, ignore=("db",))                  # leave the session out of the key
    async def plan_price(db: AsyncSession, plan: str) -> dict: ...

    @cached(ttl=60, key=lambda user, **_: str(user.id))   # per-user results: say how
    async def dashboard_stats(user: User) -> dict: ...

    await exchange_rate.invalidate("EUR")

Rules (each one prevents a real bug):

* The key is ``<CACHE_KEY_PREFIX or app name>:cache:<module>.<function>:<hash of arguments>``,
  so two apps sharing one Redis never read each other's entries.
* Every argument must be part of the key. Simple values (str, int, float, bool, None and
  lists/tuples/dicts of them) are used automatically; anything else (a User, a Request, a
  DB session) raises ``TypeError`` unless you list it in ``ignore=`` or pass ``key=``.
  Silently ignoring it would serve one user's cached data to another.
* Only results that survive a JSON round trip unchanged are cached (``{1: "a"}`` would
  come back as ``{"1": "a"}``); others are returned uncached.
* When Redis is disabled or down the function simply runs (and Redis is skipped for a few
  seconds after a failure).
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from typing import Any, TypeVar

from redis.exceptions import MaxConnectionsError, RedisError

from app.core.config import get_settings
from app.services.redis_client import get_redis, mark_redis_failure, mark_redis_success, redis_usable

__all__ = ["cached"]

logger = logging.getLogger(__name__)
T = TypeVar("T")
_SIMPLE = (str, int, float, bool, type(None))
# Errors that mean "Redis is down": they open the circuit breaker (app/services/redis_client.py).
_REDIS_ERRORS = (RedisError, OSError, TimeoutError)


def _simple(value: Any) -> bool:
    """True for values that can go into a cache key: ``_SIMPLE`` types and lists, tuples and
    str-keyed dicts of them."""
    if isinstance(value, _SIMPLE):
        return True
    if isinstance(value, (list, tuple)):
        return all(_simple(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _simple(v) for k, v in value.items())
    return False


def _key_material(fn_name: str, sig: inspect.Signature, args: tuple, kwargs: dict,
                  ignore: frozenset[str]) -> dict[str, Any]:
    """``{argument name: value}`` used for the key; ``TypeError`` for values that cannot be keyed safely."""
    # Maps positional and keyword arguments to parameter names and fills in defaults, so
    # f("EUR"), f(currency="EUR") and f() (with currency="EUR" as the default) share one key,
    # and invalidate() works however the original call was written.
    bound = sig.bind_partial(*args, **kwargs)
    bound.apply_defaults()
    material: dict[str, Any] = {}
    for name, value in bound.arguments.items():
        if name in ignore:
            continue
        if not _simple(value):
            raise TypeError(f"@cached {fn_name}: argument {name!r} ({type(value).__name__}) cannot be part of "
                            f"the cache key - add it to ignore=(...) or pass key=...")
        material[name] = value
    return material


def cached(ttl: int | None = None, *, key_prefix: str | None = None, ignore: Iterable[str] = (),
           key: Callable[..., str] | None = None,
           ) -> Callable[[Callable[..., Awaitable[T]]], Callable[..., Awaitable[T]]]:
    """Cache an async function's result in Redis (the rules are in the module docstring).

    ``ttl``: seconds (default ``CACHE_DEFAULT_TTL``). ``key_prefix``: replaces
    ``cache:<module>.<function>`` in the key. ``ignore``: argument names left out of the key.
    ``key``: ``key(*args, **kwargs) -> str`` builds the argument part of the key yourself.
    """
    ignored = frozenset(ignore)

    def decorator(fn: Callable[..., Awaitable[T]]) -> Callable[..., Awaitable[T]]:
        if not inspect.iscoroutinefunction(fn):
            raise TypeError("@cached can only decorate async functions")
        name = f"{fn.__module__}.{fn.__qualname__}"
        sig = inspect.signature(fn)

        def make_key(args: tuple, kwargs: dict) -> str:
            if key is not None:
                part = str(key(*args, **kwargs))
            else:
                part = json.dumps(_key_material(name, sig, args, kwargs, ignored), sort_keys=True)
            digest = hashlib.sha256(part.encode()).hexdigest()[:32]
            # Computed per call: the app namespace comes from the active settings.
            return f"{get_settings().cache_prefix}:{key_prefix or 'cache:' + name}:{digest}"

        @functools.wraps(fn)
        async def wrapper(*args: Any, **kwargs: Any) -> T:
            cache_key = make_key(args, kwargs)  # validates the arguments even without Redis
            client = redis_usable()  # None: Redis disabled, or it failed a moment ago
            if client is None:
                return await fn(*args, **kwargs)
            try:
                hit = await client.get(cache_key)
            except MaxConnectionsError:
                return await fn(*args, **kwargs)  # busy, not down: just skip the cache
            except _REDIS_ERRORS as exc:
                mark_redis_failure(exc)
                return await fn(*args, **kwargs)
            mark_redis_success()
            if hit is not None:
                return json.loads(hit)
            result = await fn(*args, **kwargs)
            # Rule 3 of the module docstring: cache only results that JSON gives back unchanged.
            try:
                payload = json.dumps(result)
                round_trips = json.loads(payload) == result
            except (TypeError, ValueError):
                round_trips = False
            if not round_trips:
                logger.debug("result of %s does not survive JSON unchanged; not cached", name)
                return result
            try:
                await client.set(cache_key, payload, ex=ttl or get_settings().CACHE_DEFAULT_TTL)
            except MaxConnectionsError:
                pass  # pool busy, not down: just do not cache this result
            except _REDIS_ERRORS as exc:
                mark_redis_failure(exc)
            return result

        async def invalidate(*args: Any, **kwargs: Any) -> None:
            """Delete the cached result for these arguments (pass them exactly as in the call)."""
            cache_key = make_key(args, kwargs)
            client = redis_usable()
            if client is None:
                if get_redis() is not None:  # Redis is configured but failing right now
                    logger.warning("could not invalidate %s: Redis is unavailable; a cached result may be "
                                   "served until its TTL ends", name)
                return
            try:
                await client.delete(cache_key)
            except MaxConnectionsError:  # pool busy, not down: keep the breaker closed
                logger.warning("could not invalidate %s: Redis connection pool busy; a cached result may be "
                               "served until its TTL ends", name)
            except _REDIS_ERRORS as exc:
                mark_redis_failure(exc)
                logger.warning("could not invalidate %s (%s); a cached result may be served until its TTL ends",
                               name, exc)
            else:
                mark_redis_success()

        wrapper.invalidate = invalidate  # type: ignore[attr-defined]
        return wrapper

    return decorator
