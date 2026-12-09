"""ClamAV client (``app/services/clamav.py``) against a fake clamd, plus opt-in live tests.

:class:`FakeClamd` speaks clamd's ``z`` protocol over real TCP (``asyncio.start_server`` on
127.0.0.1, port 0), so framing, early replies, timeouts and the error mapping of the real
:class:`ClamAVClient` are exercised without Docker. ``tests/test_uploads.py`` reuses it.

Live tests (marker ``clamav``) only run when ``TEST_CLAMAV=host:port`` is set::

    docker run -d --name clamav -p 127.0.0.1:3310:3310 clamav/clamav:stable
    TEST_CLAMAV=127.0.0.1:3310 pytest -m clamav tests/test_clamav.py tests/test_uploads.py

The EICAR test string is assembled at runtime by :func:`eicar`, so no file on disk - not
even the compiled ``.pyc`` - contains it and trips the local anti-virus.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import io
import os
import random
import re
import socket
import struct
import sys
import threading
import time
import zipfile
from collections.abc import AsyncIterator, Coroutine
from dataclasses import dataclass, field
from typing import Any

import pytest

from app.core.config import get_settings
from app.services import clamav as clamav_module
from app.services.clamav import (
    CHUNK_SIZE,
    ClamAVClient,
    ClamAVError,
    ClamAVScanError,
    ClamAVSizeLimitExceeded,
    ClamAVUnavailable,
    ScanResult,
    get_clamav,
    parse_reply,
)

SIZE_LIMIT_REPLY = b"INSTREAM size limit exceeded. ERROR\x00"
VERSION = "ClamAV 1.5.4/28206/Wed Dec  9 06:24:59 2026"
TEST_CLAMAV = os.environ.get("TEST_CLAMAV", "").strip()


def eicar() -> bytes:
    """The 68-byte EICAR anti-virus test string.

    Built with a ``join()`` call, which the compiler never constant-folds: neither this
    source file nor its ``.pyc`` holds the string in one piece (Windows Defender would
    quarantine them). Never write the result to disk.
    """
    return b"".join([b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$", b"EICAR-STANDARD-ANTIVIRUS-", b"TEST-FILE!$H+H*"])


def closed_port() -> int:
    """A localhost TCP port that nothing listens on (connections are refused)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def chunks_of(*parts: bytes) -> AsyncIterator[bytes]:
    for part in parts:
        yield part


# --------------------------------------------------------------------- fake clamd
@dataclass
class Session:
    """What the fake clamd saw on one connection."""

    command: bytes = b""
    frames: list[int] = field(default_factory=list)  # lengths of the data frames (terminator excluded)
    data: bytearray = field(default_factory=bytearray)
    terminated: bool = False  # the zero-length frame arrived
    reply: bytes | None = None
    aborted: bool = False  # the client went away in the middle of the command


class FakeClamd:
    """A tiny clamd stand-in on ``127.0.0.1:<random port>``.

    ``mode``:

    * ``"clamd"`` (default) - like clamd 1.5: ``zPING`` -> ``PONG``, ``zVERSION`` -> version,
      ``zINSTREAM`` -> ``stream: OK`` or ``stream: <signature> FOUND`` when the payload starts
      with EICAR. When a frame *header* would push the stream over ``stream_max`` it answers
      ``INSTREAM size limit exceeded. ERROR`` and hangs up at once - while the client is still
      uploading (``reset_on_limit=True`` forces a TCP RST instead of a FIN);
    * ``"raw"`` - reads the command (and a whole INSTREAM stream), answers ``raw_reply`` as-is;
    * ``"blackhole"`` - accepts and reads everything, never answers;
    * ``"deaf"`` - accepts, never reads, never answers;
    * ``"hangup"`` - reads ``hangup_after`` bytes, then closes without a reply.

    ``active``/``peak`` count connections between accept and reply (``reply_delay`` keeps
    them busy), which shows how many scans really ran in parallel.
    """

    MODES = frozenset({"clamd", "raw", "blackhole", "deaf", "hangup"})

    def __init__(self, mode: str = "clamd", *, stream_max: int | None = None,
                 signature: str = "Eicar-Test-Signature", version: str = VERSION, reply_delay: float = 0.0,
                 raw_reply: bytes = b"", reset_on_limit: bool = False, hangup_after: int = 16) -> None:
        assert mode in self.MODES, mode
        self.mode = mode
        self.stream_max = stream_max
        self.signature = signature
        self.version = version
        self.reply_delay = reply_delay
        self.raw_reply = raw_reply
        self.reset_on_limit = reset_on_limit
        self.hangup_after = hangup_after
        self.sessions: list[Session] = []
        self.active = 0
        self.peak = 0
        self.port = 0
        self._server: asyncio.Server | None = None
        self._writers: set[asyncio.StreamWriter] = set()
        self._tasks: set[asyncio.Task[Any]] = set()

    async def start(self) -> FakeClamd:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def settle(self, timeout: float = 5.0) -> None:
        """Wait until every connection handler has finished, so the sessions are final."""
        deadline = time.monotonic() + timeout
        while any(not task.done() for task in self._tasks):
            if time.monotonic() > deadline:
                raise AssertionError("fake clamd: connection handlers did not finish")
            await asyncio.sleep(0.005)

    async def stop(self) -> None:
        if self._server is None:
            return
        self._server.close()
        for writer in list(self._writers):
            writer.close()
        pending = [task for task in self._tasks if not task.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.wait(pending, timeout=5)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._server.wait_closed(), 5)
        self._server = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        assert task is not None
        self._tasks.add(task)
        self._writers.add(writer)
        session = Session()
        self.sessions.append(session)
        self.active += 1
        self.peak = max(self.peak, self.active)
        busy = True

        async def reply(data: bytes) -> None:
            nonlocal busy
            if self.reply_delay:
                await asyncio.sleep(self.reply_delay)
            busy = False
            self.active -= 1  # before answering: the client may start its next scan right away
            session.reply = data
            writer.write(data)
            await writer.drain()

        try:
            if self.mode == "deaf":
                await asyncio.Event().wait()  # until stop() cancels us
            elif self.mode == "blackhole":
                while await reader.read(65536):
                    pass
            elif self.mode == "hangup":
                await reader.read(self.hangup_after)
            else:
                session.command = await reader.readuntil(b"\x00")
                if session.command == b"zINSTREAM\x00" and not await self._read_stream(reader, writer, session, reply):
                    return  # refused (size limit) and hung up
                if self.mode == "raw":
                    await reply(self.raw_reply)
                elif session.command == b"zINSTREAM\x00":
                    infected = bytes(session.data).startswith(eicar())
                    await reply(f"stream: {self.signature} FOUND\x00".encode() if infected else b"stream: OK\x00")
                elif session.command == b"zPING\x00":
                    await reply(b"PONG\x00")
                elif session.command == b"zVERSION\x00":
                    await reply(self.version.encode() + b"\x00")
                else:
                    await reply(b"UNKNOWN COMMAND\x00")
        except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
            session.aborted = True
        finally:
            if busy:
                self.active -= 1
            self._writers.discard(writer)
            writer.close()

    async def _read_stream(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, session: Session,
                           reply: Any) -> bool:
        """Read INSTREAM frames like clamd. False when the stream was refused for its size."""
        total = 0
        while True:
            (length,) = struct.unpack("!I", await reader.readexactly(4))
            if length == 0:
                session.terminated = True
                return True
            if self.stream_max is not None and total + length > self.stream_max:
                # clamd checks the declared length against the quota before reading the data,
                # answers and closes even though the client is still sending.
                await reply(SIZE_LIMIT_REPLY)
                if self.reset_on_limit:
                    linger = struct.pack("HH" if sys.platform == "win32" else "ii", 1, 0)
                    writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)
                return False
            session.data += await reader.readexactly(length)
            session.frames.append(length)
            total += length


class ThreadedFakeClamd:
    """Runs a :class:`FakeClamd` on its own event loop in a daemon thread.

    For sync tests: TestClient runs the app on another thread's loop, and ``asyncio.run``
    creates a new loop per call. ``with ThreadedFakeClamd(...) as server: ...``
    """

    def __init__(self, mode: str = "clamd", **kwargs: Any) -> None:
        self.server = FakeClamd(mode, **kwargs)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="fake-clamd", daemon=True)

    def _call(self, coro: Coroutine[Any, Any, Any], timeout: float = 15.0) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def settle(self) -> None:
        self._call(self.server.settle())

    def __enter__(self) -> FakeClamd:
        self._thread.start()
        self._call(self.server.start())
        return self.server

    def __exit__(self, *exc_info: object) -> None:
        try:
            self._call(self.server.stop())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(10)
            self._loop.close()


@pytest.fixture
async def fake_clamd_factory() -> AsyncIterator[Any]:
    """``await fake_clamd_factory(mode, **options)`` -> a started FakeClamd (stopped afterwards)."""
    servers: list[FakeClamd] = []

    async def factory(mode: str = "clamd", **kwargs: Any) -> FakeClamd:
        server = await FakeClamd(mode, **kwargs).start()
        servers.append(server)
        return server

    yield factory
    for server in servers:
        await server.stop()
    await asyncio.sleep(0.02)  # let client transports finish closing before the loop goes away


@pytest.fixture
async def fake_clamd(fake_clamd_factory: Any) -> FakeClamd:
    return await fake_clamd_factory()


def client_for(server: FakeClamd, **kwargs: Any) -> ClamAVClient:
    kwargs.setdefault("timeout", 5.0)
    kwargs.setdefault("connect_timeout", 5.0)
    return ClamAVClient("127.0.0.1", server.port, **kwargs)


# --------------------------------------------------------------------- parse_reply
@pytest.mark.parametrize("raw", ["stream: OK", "stream: OK\x00", "  stream: OK\r\n", "/srv/upload.bin: OK"])
def test_parse_reply_ok_means_clean(raw: str) -> None:
    result = parse_reply(raw)
    assert result == ScanResult(clean=True, signature=None, raw=raw.strip("\x00\r\n "))
    assert result.infected is False


@pytest.mark.parametrize(("raw", "signature"), [
    ("stream: Eicar-Test-Signature FOUND", "Eicar-Test-Signature"),
    ("stream: Eicar-Test-Signature FOUND\x00", "Eicar-Test-Signature"),
    ("stream: Heuristics.Limits.Exceeded.MaxFileSize FOUND", "Heuristics.Limits.Exceeded.MaxFileSize"),
    ("/srv/upload.bin: Win.Test.EICAR_HDB-1 FOUND", "Win.Test.EICAR_HDB-1"),
    ("stream:  FOUND", "unknown"),
])
def test_parse_reply_found_means_infected_with_signature(raw: str, signature: str) -> None:
    result = parse_reply(raw)
    assert result.clean is False
    assert result.infected is True
    assert result.signature == signature
    assert result.raw == raw.strip("\x00")


@pytest.mark.parametrize("raw", ["INSTREAM size limit exceeded. ERROR", "INSTREAM SIZE LIMIT EXCEEDED. ERROR\x00"])
def test_parse_reply_size_limit_raises_its_own_error(raw: str) -> None:
    with pytest.raises(ClamAVSizeLimitExceeded, match=r"(?i)size limit exceeded"):
        parse_reply(raw)


@pytest.mark.parametrize(("raw", "message"), [
    ("lstat() failed: No such file or directory. ERROR", "lstat() failed"),
    ("UNKNOWN COMMAND", "UNKNOWN COMMAND"),
    ("COMMAND READ TIMED OUT\n", "COMMAND READ TIMED OUT"),
    ("ERROR: OK", "ERROR: OK"),  # ends with " OK" but is an error: never "clean"
    ("PONG", "PONG"),
    ("", "empty reply from clamd"),
    ("\x00", "empty reply from clamd"),
])
def test_parse_reply_other_replies_raise_scan_error(raw: str, message: str) -> None:
    with pytest.raises(ClamAVScanError, match=re.escape(message)) as excinfo:
        parse_reply(raw)
    assert not isinstance(excinfo.value, ClamAVSizeLimitExceeded)


def test_error_hierarchy_lets_callers_fail_closed() -> None:
    # storage.save_upload relies on this order: unavailable / size limit / any other error
    assert issubclass(ClamAVSizeLimitExceeded, ClamAVScanError)
    assert issubclass(ClamAVScanError, ClamAVError)
    assert issubclass(ClamAVUnavailable, ClamAVError)
    assert not issubclass(ClamAVUnavailable, ClamAVScanError)


# --------------------------------------------------------------------- configuration
def test_client_defaults_and_repr() -> None:
    client = ClamAVClient()
    assert (client.host, client.port, client.unix_socket) == ("127.0.0.1", 3310, None)
    assert client.chunk_size == CHUNK_SIZE == 64 * 1024
    assert client.max_stream_size == 100 * 1024 * 1024
    assert client.connect_timeout > 2  # Windows needs ~2 s to report "connection refused"
    assert repr(client) == "<ClamAVClient 127.0.0.1:3310>"
    assert repr(ClamAVClient(unix_socket="/run/clamav/clamd.ctl")) == "<ClamAVClient /run/clamav/clamd.ctl>"
    assert ClamAVClient(max_concurrent=0).max_concurrent == 1


def test_from_settings_uses_every_clamav_setting() -> None:
    settings = get_settings().model_copy(update={
        "CLAMAV_HOST": "clamav", "CLAMAV_PORT": 3311, "CLAMAV_UNIX_SOCKET": "/run/clamd.sock",
        "CLAMAV_TIMEOUT": 12.5, "CLAMAV_MAX_STREAM_MB": 2.5, "CLAMAV_MAX_CONCURRENT_SCANS": 3,
    })
    client = ClamAVClient.from_settings(settings)
    assert (client.host, client.port, client.unix_socket) == ("clamav", 3311, "/run/clamd.sock")
    assert client.timeout == 12.5
    assert client.max_stream_size == int(2.5 * 1024 * 1024)
    assert client.max_concurrent == 3


def test_get_clamav_returns_one_shared_client_built_from_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clamav_module, "_client", None)
    first = get_clamav()
    assert get_clamav() is first
    settings = get_settings()
    assert (first.host, first.port) == (settings.CLAMAV_HOST, settings.CLAMAV_PORT)
    assert first.max_stream_size == int(settings.CLAMAV_MAX_STREAM_MB * 1024 * 1024)


# --------------------------------------------------------------------- protocol with the fake
async def test_ping_and_version_use_one_connection_per_command(fake_clamd: FakeClamd) -> None:
    client = client_for(fake_clamd)
    assert await client.ping() is True
    assert await client.version() == VERSION
    await fake_clamd.settle()
    assert [s.command for s in fake_clamd.sessions] == [b"zPING\x00", b"zVERSION\x00"]


async def test_ping_is_false_when_the_reply_is_not_pong(fake_clamd_factory: Any) -> None:
    server = await fake_clamd_factory("raw", raw_reply=b"UNKNOWN COMMAND\x00")
    assert await client_for(server).ping() is False


async def test_clean_bytes_are_sent_as_one_frame_plus_terminator(fake_clamd: FakeClamd) -> None:
    result = await client_for(fake_clamd).scan_bytes(b"hello world")
    assert result == ScanResult(clean=True, signature=None, raw="stream: OK")
    await fake_clamd.settle()
    (session,) = fake_clamd.sessions
    assert session.command == b"zINSTREAM\x00"
    assert session.frames == [11]
    assert bytes(session.data) == b"hello world"
    assert session.terminated


async def test_eicar_is_reported_as_infected(fake_clamd: FakeClamd) -> None:
    result = await client_for(fake_clamd).scan_bytes(eicar())
    assert result.clean is False
    assert result.infected is True
    assert result.signature == "Eicar-Test-Signature"
    assert result.raw == "stream: Eicar-Test-Signature FOUND"


async def test_eicar_split_into_tiny_and_empty_chunks_still_arrives_intact(fake_clamd: FakeClamd) -> None:
    data = eicar()
    parts: list[bytes] = []
    for start in range(0, len(data), 7):
        parts += [b"", data[start:start + 7]]
    result = await client_for(fake_clamd).scan_stream(chunks_of(*parts, b""))
    assert result.infected
    await fake_clamd.settle()
    (session,) = fake_clamd.sessions
    assert bytes(session.data) == data
    assert session.frames == [len(part) for part in parts if part]


async def test_empty_chunks_are_never_sent_as_frames(fake_clamd: FakeClamd) -> None:
    # a zero-length frame would END the stream early: "abc" would be scanned, "def" not
    result = await client_for(fake_clamd).scan_stream(chunks_of(b"", b"abc", b"", b"", b"def", b""))
    assert result.clean
    await fake_clamd.settle()
    (session,) = fake_clamd.sessions
    assert session.frames == [3, 3]
    assert bytes(session.data) == b"abcdef"
    assert session.terminated


async def test_empty_payload_sends_only_the_terminator(fake_clamd: FakeClamd) -> None:
    assert (await client_for(fake_clamd).scan_bytes(b"")).clean
    await fake_clamd.settle()
    (session,) = fake_clamd.sessions
    assert session.frames == []
    assert session.terminated


@pytest.mark.parametrize(("chunk_size", "parts", "frames"), [
    (4, [b"0123456789"], [4, 4, 2]),
    (4, [b"abcd"], [4]),
    (4, [b"abcdef", b"gh"], [4, 2, 2]),  # split per input chunk, never re-buffered
    (CHUNK_SIZE, [b"x" * 150_000], [65536, 65536, 18928]),
])
async def test_chunks_are_split_at_chunk_size(fake_clamd: FakeClamd, chunk_size: int, parts: list[bytes],
                                              frames: list[int]) -> None:
    client = client_for(fake_clamd, chunk_size=chunk_size)
    assert (await client.scan_stream(chunks_of(*parts))).clean
    await fake_clamd.settle()
    (session,) = fake_clamd.sessions
    assert session.frames == frames
    assert bytes(session.data) == b"".join(parts)


async def test_scan_file_streams_the_file_from_disk(fake_clamd: FakeClamd, tmp_path: Any) -> None:
    payload = bytes(range(256)) * 1000
    path = tmp_path / "payload.bin"
    path.write_bytes(payload)
    assert (await client_for(fake_clamd, chunk_size=100_000).scan_file(path)).clean
    await fake_clamd.settle()
    (session,) = fake_clamd.sessions
    assert session.frames == [100_000, 100_000, 56_000]
    assert bytes(session.data) == payload


# --------------------------------------------------------------------- size limits
async def test_scan_bytes_over_max_stream_size_is_refused_before_connecting(fake_clamd: FakeClamd) -> None:
    client = client_for(fake_clamd, max_stream_size=10)
    with pytest.raises(ClamAVSizeLimitExceeded):
        await client.scan_bytes(b"x" * 11)
    assert fake_clamd.sessions == []  # nothing was uploaded
    assert (await client.scan_bytes(b"x" * 10)).clean  # exactly the limit is fine


async def test_stream_guard_never_sends_more_than_max_stream_size(fake_clamd: FakeClamd) -> None:
    pulled = 0

    async def source() -> AsyncIterator[bytes]:
        nonlocal pulled
        for _ in range(10):
            pulled += 1
            yield b"y" * 30

    with pytest.raises(ClamAVSizeLimitExceeded):
        await client_for(fake_clamd, max_stream_size=100).scan_stream(source())
    assert pulled == 4  # the 4th chunk (120 bytes in total) tripped the guard
    await fake_clamd.settle()
    (session,) = fake_clamd.sessions
    assert session.frames == [30, 30, 30]
    assert not session.terminated  # the incomplete stream was never submitted for scanning
    assert session.reply is None


async def test_server_size_limit_is_reported_as_size_limit(fake_clamd_factory: Any) -> None:
    server = await fake_clamd_factory(stream_max=1000)
    client = client_for(server, max_stream_size=None)
    with pytest.raises(ClamAVSizeLimitExceeded, match="size limit exceeded"):
        await client.scan_bytes(b"z" * 5000)
    assert (await client.scan_bytes(b"z" * 1000)).clean  # a stream of exactly StreamMaxLength is accepted


@pytest.mark.parametrize("reset", [False, True], ids=["fin", "rst"])
async def test_size_limit_reply_mid_upload_is_not_mistaken_for_unavailable(fake_clamd_factory: Any,
                                                                          reset: bool) -> None:
    limit = 100 * 1024
    total = 512 * CHUNK_SIZE  # 32 MiB
    server = await fake_clamd_factory(stream_max=limit, reset_on_limit=reset)
    client = client_for(server, timeout=10, max_stream_size=None)
    for _ in range(10):  # the reply races with the client's writes: repeat to catch flakiness
        produced = 0

        async def source() -> AsyncIterator[bytes]:
            nonlocal produced
            block = bytes(CHUNK_SIZE)
            while produced < total:
                produced += len(block)
                yield block

        with pytest.raises(ClamAVSizeLimitExceeded):
            await client.scan_stream(source())
        assert produced < total // 8, "the client kept uploading after clamd had answered"
    await server.settle()
    assert len(server.sessions) == 10
    for session in server.sessions:
        assert session.reply == SIZE_LIMIT_REPLY
        assert len(session.data) <= limit
        assert not session.terminated


# --------------------------------------------------------------------- unavailable scanner
async def test_black_hole_server_times_out_as_unavailable(fake_clamd_factory: Any) -> None:
    server = await fake_clamd_factory("blackhole")
    client = client_for(server, timeout=0.5)
    started = time.perf_counter()
    with pytest.raises(ClamAVUnavailable, match=r"no reply from clamd within 0\.5s"):
        await client.scan_bytes(b"hello")
    assert 0.4 <= time.perf_counter() - started < 3
    assert await client.ping() is False


async def test_server_that_stops_reading_cannot_block_an_upload_forever(fake_clamd_factory: Any) -> None:
    server = await fake_clamd_factory("deaf")
    pulled = 0

    async def huge() -> AsyncIterator[bytes]:  # 256 MiB, far more than the socket buffers hold
        nonlocal pulled
        block = bytes(1024 * 1024)
        for _ in range(256):
            pulled += 1
            yield block

    started = time.perf_counter()
    with pytest.raises(ClamAVUnavailable):
        await client_for(server, timeout=0.5, max_stream_size=None).scan_stream(huge())
    assert time.perf_counter() - started < 3
    assert pulled < 256


async def test_server_hanging_up_without_a_reply_is_unavailable(fake_clamd_factory: Any) -> None:
    server = await fake_clamd_factory("hangup")
    client = client_for(server)
    assert await client.ping() is False
    with pytest.raises(ClamAVUnavailable):
        await client.version()
    with pytest.raises(ClamAVUnavailable):
        await client.scan_bytes(b"a" * (1024 * 1024))


async def test_reply_without_nul_terminator_is_unavailable(fake_clamd_factory: Any) -> None:
    # what clamd sends after CommandReadTimeout: newline-terminated even for z-commands
    server = await fake_clamd_factory("raw", raw_reply=b"COMMAND READ TIMED OUT\n")
    client = client_for(server)
    with pytest.raises(ClamAVUnavailable, match="COMMAND READ TIMED OUT"):
        await client.scan_bytes(b"data")
    assert await client.ping() is False


async def test_over_long_reply_is_unavailable_not_a_crash(fake_clamd_factory: Any) -> None:
    server = await fake_clamd_factory("raw", raw_reply=b"A" * 100_000)
    with pytest.raises(ClamAVUnavailable):
        await client_for(server).scan_bytes(b"data")


async def test_error_reply_raises_scan_error(fake_clamd_factory: Any) -> None:
    server = await fake_clamd_factory("raw", raw_reply=b"lstat() failed: Permission denied. ERROR\x00")
    with pytest.raises(ClamAVScanError, match="Permission denied") as excinfo:
        await client_for(server).scan_bytes(b"data")
    assert not isinstance(excinfo.value, ClamAVSizeLimitExceeded)


async def test_connection_refused_is_unavailable_and_ping_is_false() -> None:
    client = ClamAVClient("127.0.0.1", closed_port(), connect_timeout=5, timeout=5)
    ping, scan = await asyncio.gather(client.ping(), client.scan_bytes(b"x"), return_exceptions=True)
    assert ping is False
    assert isinstance(scan, ClamAVUnavailable), scan
    assert "cannot connect to clamd" in str(scan)
    assert isinstance(scan.__cause__, OSError)  # ConnectionRefusedError (or a connect timeout)


async def test_unreachable_scanner_fails_within_connect_timeout() -> None:
    client = ClamAVClient("127.0.0.1", closed_port(), connect_timeout=0.3)
    started = time.perf_counter()
    with pytest.raises(ClamAVUnavailable):
        await client.scan_bytes(b"x")
    assert time.perf_counter() - started < 2


async def test_unusable_unix_socket_is_unavailable(tmp_path: Any) -> None:
    # Windows has no asyncio Unix sockets; elsewhere the socket file simply does not exist.
    client = ClamAVClient(unix_socket=str(tmp_path / "missing" / "clamd.sock"), connect_timeout=1)
    with pytest.raises(ClamAVUnavailable):
        await client.scan_bytes(b"x")
    assert await client.ping() is False


@pytest.mark.parametrize("host", ["clamav..local", "x" * 64 + ".example"], ids=["empty-label", "label>63"])
async def test_malformed_host_is_unavailable_not_a_crash(host: str) -> None:
    client = ClamAVClient(host, 3310, connect_timeout=1, timeout=1)  # fails locally, before any DNS lookup
    assert await client.ping() is False
    with pytest.raises(ClamAVUnavailable):
        await client.scan_bytes(b"x")


async def test_stalled_upload_source_is_bounded_by_the_timeout(fake_clamd: FakeClamd) -> None:
    async def stalled() -> AsyncIterator[bytes]:
        yield b"first chunk"
        await asyncio.sleep(30)
        yield b"never sent"

    started = time.perf_counter()
    with pytest.raises(ClamAVUnavailable):
        await client_for(fake_clamd, timeout=0.3).scan_stream(stalled())
    assert time.perf_counter() - started < 3


async def test_upload_source_errors_propagate_unchanged(fake_clamd: FakeClamd) -> None:
    # e.g. storage's own "file too large" (UploadRejected) raised while streaming
    async def failing() -> AsyncIterator[bytes]:
        yield b"some data"
        raise LookupError("the upload source broke")

    with pytest.raises(LookupError, match="the upload source broke"):
        await client_for(fake_clamd).scan_stream(failing())


async def test_failed_scans_leave_no_unretrieved_task_exceptions(fake_clamd_factory: Any) -> None:
    loop = asyncio.get_running_loop()
    problems: list[str] = []
    loop.set_exception_handler(lambda _loop, context: problems.append(str(context.get("message"))))

    async def fails_after_hangup() -> AsyncIterator[bytes]:
        yield b"x" * 10
        await asyncio.sleep(0.1)  # meanwhile clamd hangs up: the pending reply read ends with an error
        raise RuntimeError("upload source failed")

    try:
        hangup = await fake_clamd_factory("hangup")
        limited = await fake_clamd_factory(stream_max=1024)
        blackhole = await fake_clamd_factory("blackhole")
        scenarios = [
            client_for(hangup).scan_bytes(b"a" * 300_000),
            client_for(limited, max_stream_size=None).scan_bytes(b"b" * 300_000),
            client_for(blackhole, timeout=0.2).scan_bytes(b"c"),
            client_for(limited, max_stream_size=10).scan_stream(chunks_of(b"d" * 6, b"e" * 6)),
            client_for(hangup).scan_stream(fails_after_hangup()),  # needs the client's reply.exception()
        ]
        for scenario in scenarios:
            with pytest.raises((ClamAVError, RuntimeError)):
                await scenario
        del scenarios
        for _ in range(3):
            await asyncio.sleep(0.02)
            gc.collect()
    finally:
        loop.set_exception_handler(None)
    assert problems == []


# --------------------------------------------------------------------- concurrency
@pytest.mark.parametrize("max_concurrent", [1, 3, 8])
async def test_twenty_parallel_scans_get_their_own_results(fake_clamd_factory: Any, max_concurrent: int) -> None:
    server = await fake_clamd_factory(reply_delay=0.03)
    client = client_for(server, timeout=10, max_concurrent=max_concurrent)
    payloads = [eicar() + b" #%d" % i if i % 5 == 0 else b"clean document #%d" % i for i in range(20)]
    results = await asyncio.gather(*(client.scan_bytes(payload) for payload in payloads))
    for payload, result in zip(payloads, results, strict=True):
        assert result.infected == payload.startswith(eicar())
    await server.settle()
    assert sorted(bytes(s.data) for s in server.sessions) == sorted(payloads)
    assert server.peak == max_concurrent  # really parallel, but never above the semaphore


def test_one_client_works_from_several_event_loops() -> None:
    # The semaphore is per event loop: asyncio primitives must never cross loops.
    with ThreadedFakeClamd(reply_delay=0.02) as server:
        client = ClamAVClient("127.0.0.1", server.port, timeout=5, max_concurrent=1)

        async def burst() -> list[ScanResult]:
            return await asyncio.gather(*(client.scan_bytes(b"doc %d" % i) for i in range(3)))

        for _ in range(2):  # every asyncio.run() call uses a brand-new loop
            assert all(result.clean for result in asyncio.run(burst()))


# --------------------------------------------------------------------- live clamd (opt-in)
def _live_address() -> tuple[str, int]:
    host, _, port = TEST_CLAMAV.rpartition(":")
    return host or "127.0.0.1", int(port)


@pytest.mark.clamav
@pytest.mark.skipif(not TEST_CLAMAV, reason="set TEST_CLAMAV=host:port to test against a real clamd")
class TestLiveClamd:
    @pytest.fixture
    def live(self) -> ClamAVClient:
        host, port = _live_address()
        return ClamAVClient(host, port, connect_timeout=10, timeout=120)

    async def test_ping(self, live: ClamAVClient) -> None:
        assert await live.ping() is True

    async def test_version(self, live: ClamAVClient) -> None:
        version = await live.version()
        assert re.match(r"ClamAV \d+\.\d+\.\d+/\d+/\w{3} \w{3} [ \d]\d \d\d:\d\d:\d\d \d{4}$", version), version

    async def test_clean_bytes(self, live: ClamAVClient) -> None:
        assert await live.scan_bytes(b"hello world") == ScanResult(clean=True, signature=None, raw="stream: OK")

    async def test_eicar_is_detected(self, live: ClamAVClient) -> None:
        result = await live.scan_bytes(eicar())
        assert result.infected
        assert "eicar" in (result.signature or "").lower()  # 'Eicar-Test-Signature' (docs: 'Eicar-Signature')

    async def test_eicar_in_tiny_and_empty_chunks_is_detected(self, live: ClamAVClient) -> None:
        data = eicar()
        parts = [part for start in range(0, len(data), 7) for part in (b"", data[start:start + 7])]
        assert (await live.scan_stream(chunks_of(*parts))).infected

    async def test_eicar_inside_a_zip_is_detected(self, live: ClamAVClient) -> None:
        buffer = io.BytesIO()  # built in memory only
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("readme.txt", "nothing to see here")
            archive.writestr("tools/eicar.com", eicar())
        result = await live.scan_bytes(buffer.getvalue())
        assert result.infected, result

    async def test_one_mib_of_random_bytes_is_clean(self, live: ClamAVClient) -> None:
        data = random.Random(20261210).randbytes(1024 * 1024)  # deterministic "random" data
        assert (await live.scan_bytes(data)).clean

    async def test_parallel_scans(self, live: ClamAVClient) -> None:
        payloads = [eicar() if i % 4 == 0 else b"clean text %d" % i for i in range(20)]
        results = await asyncio.gather(*(live.scan_bytes(payload) for payload in payloads))
        assert [result.infected for result in results] == [i % 4 == 0 for i in range(20)]

    async def test_stream_over_stream_max_length_is_refused_mid_upload(self, live: ClamAVClient) -> None:
        live.max_stream_size = None  # rely on clamd's own StreamMaxLength (100M by default)
        total = 160 * 1024 * 1024
        sent = 0

        async def zeros() -> AsyncIterator[bytes]:
            nonlocal sent
            block = bytes(1024 * 1024)
            while sent < total:
                sent += len(block)
                yield block

        try:
            result = await live.scan_stream(zeros())
        except ClamAVSizeLimitExceeded:
            assert sent < total  # clamd answered (and hung up) before the upload was finished
        else:
            pytest.skip(f"this clamd accepts streams of {total} bytes (StreamMaxLength > 160M): {result.raw}")
