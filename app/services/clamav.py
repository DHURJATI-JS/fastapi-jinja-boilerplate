"""Async ClamAV (clamd) client - scans uploads over TCP (or a Unix socket on Linux/macOS).

Implements the clamd ``zINSTREAM`` protocol with asyncio only (no blocking third-party
client): data is sent as ``<4-byte big-endian length><chunk>`` frames ended by a
zero-length frame; clamd answers ``stream: OK``, ``stream: <Signature> FOUND`` or
``<reason> ERROR`` (NUL-terminated because of the ``z`` prefix), then closes.

Robustness details (verified against clamd 1.5):

* the reply is read *while* writing: when a stream exceeds ``StreamMaxLength`` clamd
  answers and hangs up mid-upload, and a write-then-read client would lose that reply;
* empty chunks are never sent (a zero-length frame would end the stream early);
* the client refuses streams above ``CLAMAV_MAX_STREAM_MB`` (keep it equal to clamd's
  ``StreamMaxLength``, 100M in docker-compose.yml) before uploading them;
* scans per process are capped by a semaphore (clamd's ``MaxThreads`` defaults to 10);
* every network step has a timeout; "unavailable" is a distinct error so callers can
  fail closed (the default) or open (``CLAMAV_FAIL_OPEN=true``).

``docker compose up -d clamav`` starts clamd on 127.0.0.1:3310 (healthy after ~20s).
"""

from __future__ import annotations

import asyncio
import logging
import struct
import weakref
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings, get_settings

__all__ = ["ClamAVClient", "ClamAVError", "ClamAVScanError", "ClamAVSizeLimitExceeded", "ClamAVUnavailable",
           "ScanResult", "get_clamav"]

logger = logging.getLogger(__name__)

#: Default payload size of one zINSTREAM frame; bigger chunks are split (see ``_send_chunks``).
CHUNK_SIZE = 64 * 1024


class ClamAVError(Exception):
    """Base class for scanner problems."""


class ClamAVUnavailable(ClamAVError):
    """clamd could not be reached, timed out or dropped the connection: NOT scanned.

    ``save_upload()`` (app/services/storage.py) then refuses the upload with a 503, or accepts
    it unscanned when ``CLAMAV_FAIL_OPEN=true``.
    """


class ClamAVScanError(ClamAVError):
    """clamd answered with an error (or something unparsable)."""


class ClamAVSizeLimitExceeded(ClamAVScanError):
    """The stream is larger than the client limit or clamd's StreamMaxLength."""


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Verdict of one scan. Malware is a result, not an exception: check ``clean``/``infected``."""

    clean: bool
    signature: str | None = None  # e.g. "Eicar-Test-Signature" or "Heuristics.Limits.Exceeded..."
    raw: str = ""  # clamd's reply without the NUL terminator, handy in logs

    @property
    def infected(self) -> bool:
        return not self.clean


def parse_reply(raw: str) -> ScanResult:
    """Turn a clamd reply into a :class:`ScanResult`, or raise for error replies.

    ``stream: OK`` -> clean; ``stream: <Signature> FOUND`` -> infected;
    ``INSTREAM size limit exceeded. ERROR`` -> :class:`ClamAVSizeLimitExceeded`;
    anything else (other ``... ERROR`` lines, unknown or empty replies) -> :class:`ClamAVScanError`.
    """
    raw = raw.strip("\x00\r\n ")
    # "<path>: OK" (clamd's answer to path-based scans) is clean too, but never a line mentioning ERROR.
    if raw == "stream: OK" or (raw.endswith(" OK") and "ERROR" not in raw):
        return ScanResult(clean=True, raw=raw)
    if raw.endswith(" FOUND"):
        # Drop the "stream: " (or "<path>: ") prefix; what is left is "<Signature> FOUND".
        body = raw.split(": ", 1)[1] if ": " in raw else raw
        return ScanResult(clean=False, signature=body[: -len(" FOUND")].strip() or "unknown", raw=raw)
    if "size limit exceeded" in raw.lower():
        raise ClamAVSizeLimitExceeded(raw)
    raise ClamAVScanError(raw or "empty reply from clamd")


class ClamAVClient:
    """Stateless client: one TCP connection per command (clamd closes it after replying).

    ``connect_timeout`` bounds connecting, ``timeout`` the rest of a command (upload + reply).
    ``max_stream_size=None`` disables the client-side size check; ``max_concurrent`` caps
    simultaneous commands per event loop. The app uses the shared instance from :func:`get_clamav`.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 3310, *, unix_socket: str | None = None,
                 connect_timeout: float = 5.0, timeout: float = 60.0, chunk_size: int = CHUNK_SIZE,
                 max_stream_size: int | None = 100 * 1024 * 1024, max_concurrent: int = 8) -> None:
        self.host = host
        self.port = port
        self.unix_socket = unix_socket
        self.connect_timeout = connect_timeout  # > 2s: Windows needs ~2s to report "refused"
        self.timeout = timeout
        self.chunk_size = chunk_size
        self.max_stream_size = max_stream_size
        self.max_concurrent = max(1, max_concurrent)  # a 0-slot semaphore would block every scan forever
        # One semaphore per event loop (asyncio primitives must not cross loops). The client is shared
        # process-wide and every asyncio.run() (tests, manage.py) starts a new loop; weak keys let
        # a finished loop's entry disappear with it.
        self._semaphores: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
            weakref.WeakKeyDictionary())

    def _semaphore(self) -> asyncio.Semaphore:
        """The concurrency limiter of the running event loop (created on first use there)."""
        loop = asyncio.get_running_loop()
        semaphore = self._semaphores.get(loop)
        if semaphore is None:
            semaphore = self._semaphores[loop] = asyncio.Semaphore(self.max_concurrent)
        return semaphore

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> ClamAVClient:
        """Build a client from the ``CLAMAV_*`` settings (the active settings by default)."""
        s = settings or get_settings()
        return cls(
            s.CLAMAV_HOST, s.CLAMAV_PORT, unix_socket=s.CLAMAV_UNIX_SOCKET, timeout=s.CLAMAV_TIMEOUT,
            max_stream_size=int(s.CLAMAV_MAX_STREAM_MB * 1024 * 1024), max_concurrent=s.CLAMAV_MAX_CONCURRENT_SCANS,
        )

    def __repr__(self) -> str:
        return f"<ClamAVClient {self.unix_socket or f'{self.host}:{self.port}'}>"

    # ------------------------------------------------------------ transport
    async def _open(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Connect to clamd (Unix socket if configured, else TCP); any failure -> :class:`ClamAVUnavailable`."""
        try:
            async with asyncio.timeout(self.connect_timeout):
                if self.unix_socket:
                    open_unix = getattr(asyncio, "open_unix_connection", None)
                    if open_unix is None:  # Windows
                        raise ClamAVUnavailable("CLAMAV_UNIX_SOCKET is not supported on this platform")
                    return await open_unix(self.unix_socket)
                return await asyncio.open_connection(self.host, self.port)
        except (OSError, TimeoutError, UnicodeError, ValueError) as exc:
            # UnicodeError: a malformed CLAMAV_HOST fails IDNA encoding before any lookup.
            raise ClamAVUnavailable(f"cannot connect to clamd at {self!r}: {exc!r}") from exc

    async def _send_chunks(self, writer: asyncio.StreamWriter, chunks: AsyncIterable[bytes],
                           reply: asyncio.Future[bytes]) -> None:
        """Upload ``chunks`` as zINSTREAM frames, then the zero-length frame that ends the stream.

        Chunks are re-cut into frames of at most ``chunk_size`` bytes. Raises
        :class:`ClamAVSizeLimitExceeded` before the stream would exceed ``max_stream_size``, and
        stops early (without the end frame) once clamd has replied.
        """
        total = 0
        async for chunk in chunks:
            for start in range(0, len(chunk), self.chunk_size):  # empty chunks produce no frame
                part = chunk[start:start + self.chunk_size]
                total += len(part)
                if self.max_stream_size is not None and total > self.max_stream_size:
                    raise ClamAVSizeLimitExceeded(f"stream larger than {self.max_stream_size} bytes")
                # Frame = 4-byte length prefix ("!I": unsigned 32-bit, network/big-endian order) + payload.
                writer.write(struct.pack("!I", len(part)) + part)
                # Back-pressure: wait until the socket takes the data, so a big file is never buffered whole.
                await writer.drain()
                if reply.done():  # clamd answered early (error) -> stop uploading
                    return
        writer.write(struct.pack("!I", 0))  # zero-length frame ends the stream

    async def _roundtrip(self, command: bytes, chunks: AsyncIterable[bytes] | None = None) -> str:
        """Send one NUL-terminated ``z`` command (plus an optional zINSTREAM body); return the reply.

        Each call uses a fresh connection and one slot of the per-loop concurrency limit. The
        reply comes back as text without its NUL. Timeouts, refused connections and hang-ups
        without a reply raise :class:`ClamAVUnavailable`.
        """
        async with self._semaphore():
            reader, writer = await self._open()
            # Reading starts now, as a task: an early answer (size limit, error) is caught mid-upload.
            reply = asyncio.ensure_future(reader.readuntil(b"\x00"))  # read while writing
            try:
                async with asyncio.timeout(self.timeout):
                    try:
                        writer.write(command)
                        if chunks is not None:
                            await self._send_chunks(writer, chunks, reply)
                        await writer.drain()
                    except ConnectionError:
                        pass  # clamd hung up mid-upload; its reply (if any) explains why
                    # [:-1] drops the NUL terminator; "replace" never fails on unexpected bytes.
                    return (await reply)[:-1].decode("utf-8", "replace")
            except TimeoutError as exc:
                raise ClamAVUnavailable(f"no reply from clamd within {self.timeout}s") from exc
            except asyncio.IncompleteReadError as exc:  # EOF without NUL (e.g. "COMMAND READ TIMED OUT\n")
                raise ClamAVUnavailable(f"clamd closed the connection: {exc.partial[:80]!r}") from exc
            # LimitOverrunError: 64 KiB (the StreamReader limit) without a NUL - not a clamd reply.
            except (ConnectionError, asyncio.LimitOverrunError) as exc:
                raise ClamAVUnavailable(f"clamd connection error: {exc!r}") from exc
            finally:
                if not reply.done():
                    reply.cancel()
                elif not reply.cancelled():
                    reply.exception()  # mark as retrieved (no "exception never retrieved" warning)
                writer.close()

    # ------------------------------------------------------------------ api
    async def ping(self) -> bool:
        """True when clamd answers PONG. Never raises."""
        try:
            return await self._roundtrip(b"zPING\x00") == "PONG"
        except ClamAVError:
            return False

    async def version(self) -> str:
        """e.g. ``ClamAV 1.5.4/28206/Wed Dec  9 06:24:59 2026`` (engine/db version/db date)."""
        return await self._roundtrip(b"zVERSION\x00")

    async def scan_stream(self, chunks: AsyncIterable[bytes]) -> ScanResult:
        """Scan data produced by an async iterator of ``bytes`` chunks.

        Used by ``save_upload()`` in app/services/storage.py. Raises :class:`ClamAVUnavailable`
        (not scanned), :class:`ClamAVSizeLimitExceeded` or :class:`ClamAVScanError`; malware is
        reported in the result (``result.infected``), not raised.
        """
        return parse_reply(await self._roundtrip(b"zINSTREAM\x00", chunks))

    async def scan_bytes(self, data: bytes) -> ScanResult:
        """Scan an in-memory buffer (refused before connecting if over ``max_stream_size``)."""
        if self.max_stream_size is not None and len(data) > self.max_stream_size:
            raise ClamAVSizeLimitExceeded(f"{len(data)} bytes > {self.max_stream_size}")

        # scan_stream() takes an async iterator: present the buffer as a one-chunk stream.
        async def _one() -> AsyncIterator[bytes]:
            yield data

        return await self.scan_stream(_one())

    async def scan_file(self, path: str | Path) -> ScanResult:
        """Scan a file on disk, streamed in ``chunk_size`` reads (used by ``manage.py scan``)."""
        # anyio (installed with FastAPI) reads the file in a worker thread, off the event loop.
        import anyio

        async def _chunks() -> AsyncIterator[bytes]:
            async with await anyio.open_file(path, "rb") as fh:
                while chunk := await fh.read(self.chunk_size):
                    yield chunk

        return await self.scan_stream(_chunks())


_client: ClamAVClient | None = None  # created on first use by get_clamav()


def get_clamav() -> ClamAVClient:
    """Process-wide client built from settings (holds no connections).

    Used by app/services/storage.py (upload scans), app/services/health.py (status ping) and
    ``manage.py scan``.
    """
    global _client
    if _client is None:
        _client = ClamAVClient.from_settings()
    return _client
