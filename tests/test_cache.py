"""``@cached`` (``app/decorators/cache.py``) and the Redis helpers (``app/services/redis_client.py``).

Redis is emulated with fakeredis: ``FakeAsyncRedis(decode_responses=True)`` behaves like the
app's real client and ``FakeAsyncRedis(connected=False)`` emulates an outage. The module-level
client and circuit-breaker state are monkeypatched, so every test restores them.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fakeredis import FakeAsyncRedis, FakeRedis, FakeServer
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import MaxConnectionsError

import app.routers.api.v1.status as status_module
import app.services.redis_client as redis_client
from app.core.config import Settings, get_settings
from app.decorators.cache import cached
from app.services.redis_client import (
    RedisDep,
    close_redis,
    get_redis,
    init_redis,
    mark_redis_failure,
    redis_ping,
    redis_usable,
    require_redis,
)

REDIS_LOGGER = "app.services.redis_client"


@pytest.fixture(autouse=True)
def _isolated_redis_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start with no client and a closed breaker; both are restored after the test."""
    monkeypatch.setattr(redis_client, "_client", None)
    monkeypatch.setattr(redis_client, "_down_until", 0.0)
    monkeypatch.setattr(redis_client, "_probe_started", 0.0)


@pytest.fixture
async def fake_redis(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeAsyncRedis]:
    client = FakeAsyncRedis(decode_responses=True)
    monkeypatch.setattr(redis_client, "_client", client)
    yield client
    await client.aclose()


@pytest.fixture
async def broken_redis(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeAsyncRedis]:
    client = FakeAsyncRedis(connected=False, decode_responses=True)
    monkeypatch.setattr(redis_client, "_client", client)
    yield client
    await client.aclose()


def breaker_remaining() -> float:
    return redis_client._down_until - time.monotonic()


# =============================================================== cache hits
async def test_miss_then_hit_runs_the_function_once(fake_redis):
    calls = []

    @cached(ttl=30)
    async def square(x: int) -> dict[str, int]:
        calls.append(x)
        return {"x": x, "square": x * x}

    assert await square(4) == {"x": 4, "square": 16}
    assert await square(4) == {"x": 4, "square": 16}
    assert calls == [4]

    [key] = await fake_redis.keys("*")
    # "<app namespace>:cache:<module>.<function>:<hash>" - apps sharing a Redis never collide.
    namespace = get_settings().cache_prefix
    assert key.startswith(f"{namespace}:cache:{__name__}.test_miss_then_hit_runs_the_function_once.<locals>.square:")
    assert json.loads(await fake_redis.get(key)) == {"x": 4, "square": 16}
    assert 0 < await fake_redis.ttl(key) <= 30


async def test_default_ttl_comes_from_settings(fake_redis):
    @cached()
    async def answer() -> int:
        return 42

    await answer()
    [key] = await fake_redis.keys("*")
    default = get_settings().CACHE_DEFAULT_TTL
    assert default - 5 < await fake_redis.ttl(key) <= default


async def test_custom_key_prefix(fake_redis):
    @cached(ttl=60, key_prefix="rates")
    async def rate(currency: str) -> float:
        return 1.1

    await rate("EUR")
    [key] = await fake_redis.keys("*")
    prefix = f"{get_settings().cache_prefix}:rates:"
    assert key.startswith(prefix) and len(key) > len(prefix)


async def test_cache_key_prefix_setting_namespaces_every_key(fake_redis, monkeypatch):
    monkeypatch.setattr(get_settings(), "CACHE_KEY_PREFIX", "Other App")

    @cached(ttl=60)
    async def value() -> int:
        return 1

    await value()
    [key] = await fake_redis.keys("*")
    assert key.startswith("other-app:cache:")


async def test_arguments_are_part_of_the_key(fake_redis):
    calls = []

    @cached(ttl=60)
    async def greet(name: str, punctuation: str = "!") -> str:
        calls.append((name, punctuation))
        return f"hello {name}{punctuation}"

    assert await greet("ada") == "hello ada!"
    assert await greet("bob") == "hello bob!"
    assert await greet("ada", "?") == "hello ada?"
    assert await greet("ada") == "hello ada!"  # hit
    assert await greet(name="ada") == "hello ada!"  # keyword == positional: same key
    assert calls == [("ada", "!"), ("bob", "!"), ("ada", "?")]
    assert len(await fake_redis.keys("*")) == 3


async def test_containers_of_simple_values_are_part_of_the_key(fake_redis):
    calls = []

    @cached(ttl=60)
    async def total(numbers: list[int], options: dict[str, Any]) -> int:
        calls.append((numbers, options))
        return sum(numbers)

    assert await total([1, 2], {"round": True}) == 3
    assert await total([1, 2], {"round": True}) == 3  # hit
    assert await total([1, 3], {"round": True}) == 4
    assert await total([1, 2], {"round": False}) == 3
    assert len(calls) == 3


async def test_non_simple_arguments_must_be_ignored_explicitly(fake_redis):
    calls = []

    class Session:
        """Stands in for a DB session / Request: not part of the cache key."""

    @cached(ttl=60)
    async def unsafe(session: Session, slug: str) -> str:
        return slug

    # Silently leaving `session` out of the key could serve one user's data to another.
    with pytest.raises(TypeError, match=r"argument 'session'.*ignore="):
        await unsafe(Session(), "abc")

    @cached(ttl=60, ignore=("session",))
    async def lookup(session: Session, slug: str) -> str:
        calls.append(session)
        return slug.upper()

    first, second = Session(), Session()
    assert await lookup(first, "abc") == "ABC"
    assert await lookup(second, "abc") == "ABC"  # served from the cache
    assert calls == [first]
    assert await lookup(second, "xyz") == "XYZ"
    assert calls == [first, second]


async def test_explicit_key_function_for_object_arguments(fake_redis):
    calls = []

    class User:
        def __init__(self, user_id: int) -> None:
            self.id = user_id

    @cached(ttl=60, key=lambda user: str(user.id))
    async def stats(user: User) -> dict[str, int]:
        calls.append(user.id)
        return {"user": user.id}

    assert await stats(User(1)) == {"user": 1}
    assert await stats(User(1)) == {"user": 1}  # same id: hit
    assert await stats(User(2)) == {"user": 2}  # different user: own entry
    assert calls == [1, 2]


async def test_none_results_are_cached(fake_redis):
    calls = []

    @cached(ttl=60)
    async def maybe(key: str) -> None:
        calls.append(key)

    assert await maybe("k") is None
    assert await maybe("k") is None
    assert calls == ["k"]


async def test_invalidate_drops_only_the_matching_entry(fake_redis):
    calls = []

    @cached(ttl=60)
    async def price(currency: str) -> float:
        calls.append(currency)
        return 1.5

    await price("EUR")
    await price("USD")
    await price.invalidate("EUR")
    await price("EUR")
    await price("USD")
    assert calls == ["EUR", "USD", "EUR"]

    await price.invalidate(currency="EUR")  # keyword form builds the same key
    await price("EUR")
    assert calls == ["EUR", "USD", "EUR", "EUR"]
    await price.invalidate("GBP")  # never cached: no error


async def test_unserialisable_results_are_returned_but_not_cached(fake_redis):
    calls = []
    marker = object()

    @cached(ttl=60)
    async def build(kind: str) -> Any:
        calls.append(kind)
        return {"ids": {1, 2}} if kind == "set" else marker

    assert await build("object") is marker
    assert await build("object") is marker
    assert await build("set") == {"ids": {1, 2}}
    assert calls == ["object", "object", "set"]
    assert await fake_redis.keys("*") == []


async def test_exceptions_propagate_and_are_not_cached(fake_redis):
    calls = []

    @cached(ttl=60)
    async def flaky(n: int) -> int:
        calls.append(n)
        if len(calls) == 1:
            raise RuntimeError("first call fails")
        return n

    with pytest.raises(RuntimeError, match="first call fails"):
        await flaky(1)
    assert await fake_redis.keys("*") == []
    assert await flaky(1) == 1
    assert await flaky(1) == 1
    assert calls == [1, 1]


async def test_a_hit_returns_the_same_value_as_the_miss(fake_redis):
    @cached(ttl=60)
    async def labels() -> dict[int, str]:
        return {1: "one", 2: "two"}

    miss = await labels()
    hit = await labels()
    assert hit == miss


def test_sync_functions_are_rejected():
    with pytest.raises(TypeError, match="async functions"):
        @cached(ttl=5)
        def not_async() -> int:
            return 1

    with pytest.raises(TypeError):
        cached()(lambda: 1)


def test_the_wrapper_keeps_the_function_metadata():
    async def documented(x: int) -> int:
        """Docs."""
        return x

    wrapped = cached(ttl=5)(documented)
    assert wrapped.__name__ == "documented"
    assert wrapped.__doc__ == "Docs."
    assert wrapped.__wrapped__ is documented
    assert inspect.iscoroutinefunction(wrapped)
    assert inspect.signature(wrapped) == inspect.signature(documented)  # FastAPI still sees the params
    assert callable(wrapped.invalidate)


# ====================================================== no redis / outages
async def test_without_redis_the_function_simply_runs():
    calls = []

    @cached(ttl=60)
    async def compute(x: int) -> int:
        calls.append(x)
        return x

    assert get_redis() is None and redis_usable() is None
    assert await compute(1) == 1
    assert await compute(1) == 1
    assert calls == [1, 1]
    await compute.invalidate(1)  # no-op


async def test_redis_outage_falls_back_and_opens_the_breaker(broken_redis, monkeypatch, caplog):
    attempts = []
    original_get = broken_redis.get

    async def counting_get(*args: Any, **kwargs: Any) -> Any:
        attempts.append(args)
        return await original_get(*args, **kwargs)

    monkeypatch.setattr(broken_redis, "get", counting_get)
    calls = []

    @cached(ttl=60)
    async def compute(x: int) -> int:
        calls.append(x)
        return x * 2

    with caplog.at_level(logging.WARNING, logger=REDIS_LOGGER):
        assert await compute(21) == 42
        assert await compute(21) == 42
        assert await compute(5) == 10

    assert calls == [21, 21, 5]  # always computed, never an error
    assert len(attempts) == 1  # after the first failure Redis is skipped entirely
    assert redis_usable() is None
    assert get_redis() is broken_redis
    assert redis_client._BREAKER_SECONDS - 5 < breaker_remaining() <= redis_client._BREAKER_SECONDS
    assert caplog.text.count("Redis unavailable") == 1

    # Once the breaker window is over, ONE caller probes Redis again ...
    monkeypatch.setattr(redis_client, "_down_until", time.monotonic() - 0.01)
    assert await compute(21) == 42
    assert len(attempts) == 2
    # ... and since the probe failed, the breaker is open again for everybody.
    assert redis_usable() is None


async def test_only_one_caller_probes_after_the_breaker_window(fake_redis, monkeypatch):
    monkeypatch.setattr(redis_client, "_down_until", time.monotonic() - 0.01)
    assert redis_usable() is fake_redis  # the first caller gets to probe
    assert redis_usable() is None  # everybody else keeps skipping Redis meanwhile
    redis_client.mark_redis_success()  # the probe worked
    assert redis_usable() is fake_redis and redis_usable() is fake_redis


async def test_failed_write_opens_the_breaker_but_returns_the_result(monkeypatch):
    class WriteFails:
        def __init__(self) -> None:
            self.reads = 0

        async def get(self, key: str) -> None:
            self.reads += 1

        async def set(self, *args: Any, **kwargs: Any) -> None:
            raise RedisConnectionError("connection reset while writing")

    stub = WriteFails()
    monkeypatch.setattr(redis_client, "_client", stub)

    @cached(ttl=60)
    async def compute() -> str:
        return "fresh"

    assert await compute() == "fresh"
    assert stub.reads == 1
    assert redis_usable() is None


async def test_builtin_timeouts_count_as_outages(monkeypatch):
    class TimesOut:
        async def get(self, key: str) -> None:
            raise TimeoutError

    monkeypatch.setattr(redis_client, "_client", TimesOut())

    @cached(ttl=60)
    async def compute() -> str:
        return "fresh"

    assert await compute() == "fresh"
    assert redis_usable() is None


async def test_invalidate_during_an_outage_does_not_raise(broken_redis, caplog):
    @cached(ttl=60)
    async def compute(x: int) -> int:
        return x

    with caplog.at_level(logging.WARNING, logger="app.decorators.cache"):
        await compute.invalidate(1)
        assert redis_usable() is None
        await compute.invalidate(1)  # breaker open: still no error ...
    assert caplog.text.count("could not invalidate") == 2  # ... but never silently stale


async def test_invalidate_with_a_busy_pool_keeps_the_breaker_closed(fake_redis, monkeypatch, caplog):
    @cached(ttl=60)
    async def compute(x: int) -> int:
        return x

    async def busy(*keys: str) -> int:
        raise MaxConnectionsError("Too many connections")

    monkeypatch.setattr(fake_redis, "delete", busy)
    with caplog.at_level(logging.WARNING, logger="app.decorators.cache"):
        await compute.invalidate(1)
    assert redis_usable() is fake_redis  # busy is not down
    assert "connection pool busy" in caplog.text


async def test_default_arguments_are_part_of_the_key(fake_redis):
    calls = []

    @cached(ttl=60)
    async def price(item: str, currency: str = "EUR") -> str:
        calls.append((item, currency))
        return f"{item}-{currency}"

    assert await price("tea") == "tea-EUR"
    assert await price("tea", "EUR") == "tea-EUR"  # same arguments, written differently: a hit
    assert await price("tea", currency="EUR") == "tea-EUR"
    assert calls == [("tea", "EUR")]
    await price.invalidate("tea", currency="EUR")  # matches however the call was written
    assert await price("tea") == "tea-EUR"
    assert calls == [("tea", "EUR"), ("tea", "EUR")]


def test_breaker_hides_the_client_only_for_a_while(monkeypatch):
    client = object()
    monkeypatch.setattr(redis_client, "_client", client)
    assert redis_usable() is client

    mark_redis_failure(RuntimeError("down"))
    assert redis_usable() is None
    assert get_redis() is client  # the raw client is still there

    first_deadline = redis_client._down_until
    mark_redis_failure(RuntimeError("still down"))  # repeated failures extend the window
    assert redis_client._down_until >= first_deadline

    monkeypatch.setattr(redis_client, "_down_until", time.monotonic() - 0.01)
    assert redis_usable() is client


# ============================================================== redis_ping
async def test_redis_ping_with_a_working_server(fake_redis):
    assert await redis_ping() is True


async def test_redis_ping_without_a_client():
    assert await redis_ping() is False


async def test_redis_ping_when_redis_is_down(broken_redis):
    assert await redis_ping() is False


async def test_redis_ping_is_bounded_by_its_timeout(monkeypatch):
    class Hangs:
        async def ping(self) -> bool:
            await asyncio.sleep(30)
            return True

    monkeypatch.setattr(redis_client, "_client", Hangs())
    started = time.monotonic()
    assert await redis_ping(timeout=0.05) is False
    assert time.monotonic() - started < 2


# ===================================================== require_redis / RedisDep
async def test_require_redis_is_503_when_redis_is_disabled():
    with pytest.raises(HTTPException) as info:
        await require_redis()
    assert info.value.status_code == 503
    assert info.value.detail == "Redis is unavailable"


async def test_require_redis_probes_and_closes_the_breaker_when_redis_is_back(fake_redis, monkeypatch):
    redis_client.mark_redis_failure(ConnectionError("down"))
    with pytest.raises(HTTPException):
        await require_redis()  # breaker open
    monkeypatch.setattr(redis_client, "_down_until", time.monotonic() - 0.01)  # window over
    assert await require_redis() is fake_redis  # this request probed (PING) and closed the breaker
    assert redis_client._down_until == 0.0
    assert await require_redis() is fake_redis and await require_redis() is fake_redis  # everybody again


async def test_require_redis_probe_reopens_the_breaker_when_redis_is_still_down(broken_redis, monkeypatch):
    monkeypatch.setattr(redis_client, "_down_until", time.monotonic() - 0.01)
    with pytest.raises(HTTPException) as info:
        await require_redis()  # the probe's PING fails
    assert info.value.status_code == 503
    assert redis_client._down_until > time.monotonic()  # open again for the next window


async def test_require_redis_follows_the_breaker(fake_redis):
    assert await require_redis() is fake_redis
    mark_redis_failure()
    with pytest.raises(HTTPException) as info:
        await require_redis()
    assert info.value.status_code == 503


def redis_app() -> FastAPI:
    api = FastAPI()

    @api.post("/hits")
    async def hits(redis: RedisDep) -> dict[str, int]:
        return {"hits": await redis.incr("hits")}

    return api


def test_redis_dependency_answers_503_when_disabled():
    with TestClient(redis_app()) as client:
        response = client.post("/hits")
    assert response.status_code == 503
    assert response.json() == {"detail": "Redis is unavailable"}


def test_redis_dependency_injects_the_shared_client(monkeypatch):
    server = FakeServer()
    fake = FakeAsyncRedis(server=server, decode_responses=True)
    monkeypatch.setattr(redis_client, "_client", fake)
    with TestClient(redis_app()) as client:
        assert client.post("/hits").json() == {"hits": 1}
        assert client.post("/hits").json() == {"hits": 2}
        client.portal.call(fake.aclose)  # close it on the loop that used it
    assert FakeRedis(server=server, decode_responses=True).get("hits") == "2"


# ======================================================= init / close redis
class RedisFactory:
    """Replaces ``redis.asyncio.Redis`` inside redis_client: ``from_url`` returns a fake."""

    def __init__(self, client: Any) -> None:
        self.client = client
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def from_url(self, url: str, **kwargs: Any) -> Any:
        self.calls.append((url, kwargs))
        return self.client


async def test_init_redis_does_nothing_when_disabled(monkeypatch):
    factory = RedisFactory(object())
    monkeypatch.setattr(redis_client, "Redis", factory)
    assert await init_redis(Settings(REDIS_ENABLED=False)) is None
    assert factory.calls == []
    assert get_redis() is None


async def test_init_and_close_redis(monkeypatch, caplog):
    fake = FakeAsyncRedis(decode_responses=True)
    factory = RedisFactory(fake)
    monkeypatch.setattr(redis_client, "Redis", factory)

    with caplog.at_level(logging.WARNING, logger=REDIS_LOGGER):
        client = await init_redis(Settings(REDIS_ENABLED=True, REDIS_URL="redis://cache.internal:6379/2"))

    assert client is fake and get_redis() is fake and redis_usable() is fake
    [(url, kwargs)] = factory.calls
    assert url == "redis://cache.internal:6379/2"
    assert kwargs["decode_responses"] is True
    assert 0 < kwargs["socket_connect_timeout"] <= 5 and 0 < kwargs["socket_timeout"] <= 5
    assert kwargs["retry"] is not None
    assert "not reachable" not in caplog.text

    await close_redis()
    assert get_redis() is None
    await close_redis()  # idempotent


async def test_unreachable_redis_at_startup_is_logged_without_the_password(monkeypatch, caplog):
    broken = FakeAsyncRedis(connected=False, decode_responses=True)
    monkeypatch.setattr(redis_client, "Redis", RedisFactory(broken))

    with caplog.at_level(logging.WARNING, logger=REDIS_LOGGER):
        client = await init_redis(Settings(REDIS_ENABLED=True,
                                           REDIS_URL="redis://:s3cr3t-pass@cache.internal:6379/0"))

    assert client is broken  # startup continues; caching is skipped until Redis is back
    assert "not reachable" in caplog.text
    assert "cache.internal:6379/0" in caplog.text
    assert "s3cr3t-pass" not in caplog.text
    await close_redis()


# ============================================================= through the app
def test_status_endpoint_requires_login(client):
    response = client.get("/api/v1/status")
    assert response.status_code == 401


def test_status_endpoint_works_while_redis_is_down(logged_in_client, monkeypatch):
    monkeypatch.setattr(redis_client, "_client", FakeAsyncRedis(connected=False, decode_responses=True))

    async def fake_service_status() -> dict[str, bool]:
        return {"database": True, "redis": False}

    monkeypatch.setattr(status_module, "service_status", fake_service_status)
    for _ in range(2):
        response = logged_in_client.get("/api/v1/status")
        assert response.status_code == 200
        assert response.json()["services"] == {"database": True, "redis": False}


async def test_service_status_is_cached_and_single_flight(monkeypatch):
    import app.services.health as health

    probes = []

    async def fake_probe(timeout: float) -> dict[str, bool]:
        probes.append(timeout)
        await asyncio.sleep(0.05)
        return {"database": True}

    monkeypatch.setattr(health, "_probe", fake_probe)
    monkeypatch.setattr(health, "_cache", None)
    results = await asyncio.gather(*(health.service_status() for _ in range(10)))
    assert results == [{"database": True}] * 10
    assert len(probes) == 1  # concurrent callers shared one probe
    await health.service_status()
    assert len(probes) == 1  # cached
    await health.service_status(fresh=True)
    assert len(probes) == 2
