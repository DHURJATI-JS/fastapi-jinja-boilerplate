"""Safe file uploads: size limit, extension + magic-byte checks, ClamAV scan, random name.

Pipeline for :func:`save_upload`:

1. the extension must be in ``ALLOWED_UPLOAD_EXTENSIONS`` and the first bytes must match
   it (a ``.png`` must really be a PNG, text must be valid UTF-8, ...);
2. the file is streamed once to compute size + SHA-256 (size capped by
   ``MAX_UPLOAD_SIZE_MB``) and, when ``CLAMAV_ENABLED``, scanned by clamd *before* it is
   written to the upload folder;
3. it is written under a random name (``<32 hex characters>.<ext>``) into ``UPLOAD_DIR`` via a temp file
   and an atomic rename. The original file name is only kept as metadata.
"""

from __future__ import annotations

import codecs
import contextlib
import hashlib
import logging
import os
import secrets
import tempfile
import unicodedata
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings
from app.services.clamav import ClamAVError, ClamAVSizeLimitExceeded, ClamAVUnavailable, get_clamav

__all__ = ["StoredFile", "UploadRejected", "save_upload", "sniff_matches_extension"]

logger = logging.getLogger(__name__)
READ_CHUNK = 64 * 1024  # bytes per read while hashing, scanning and copying an upload
HEAD_BYTES = 4096  # bytes inspected for the magic-number / text check

# Content-Type stored with each upload and sent back on download; other extensions get application/octet-stream.
_CONTENT_TYPES = {
    "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif",
    "webp": "image/webp", "pdf": "application/pdf", "txt": "text/plain", "csv": "text/csv",
    "zip": "application/zip", "json": "application/json",
}


class UploadRejected(ValueError):
    """The upload was refused; ``str(exc)`` is safe to show to the user.

    ``status_code`` is the HTTP status app/routers/uploads.py answers with (400, 413, 422 or 503).
    """

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class StoredFile:
    """Result of :func:`save_upload`; app/routers/uploads.py records it as an ``Upload`` row."""

    original_name: str  # cleaned display name (see clean_filename), never used as a path
    stored_name: str  # random "<32 hex chars>.<ext>" file name inside UPLOAD_DIR
    path: Path
    content_type: str
    size_bytes: int
    sha256: str
    scan_result: str  # "clean" | "not-scanned"


def clean_filename(name: str | None) -> str:
    """Display name for an upload: no path, no control or reserved characters, <= 200 chars
    (the extension survives truncation). Only stored as metadata, never used as a path."""
    # Some browsers send the full client path (C:\Users\me\photo.png): keep the last part only.
    # NFKC folds look-alike forms (full-width letters, ligatures) into plain characters.
    name = unicodedata.normalize("NFKC", os.path.basename((name or "").replace("\\", "/")))
    # The name is offered again on download: drop control characters, characters Windows forbids
    # in file names, and leading/trailing dots and spaces.
    name = "".join(ch for ch in name if ch.isprintable() and ch not in '<>:"/\\|?*').strip(" .")
    if len(name) > 200:
        # Keep the extension at the end, unless it is implausibly long (> 16 characters).
        stem, dot, ext = name.rpartition(".")
        name = f"{stem[:200 - len(ext) - 1]}.{ext}" if dot and stem and len(ext) <= 16 else name[:200]
    return name or "file"


def extension_of(name: str) -> str:
    """Lower-cased text after the last dot (``"a.tar.GZ"`` -> ``"gz"``); ``""`` when there is no dot."""
    return name.rsplit(".", 1)[-1].lower() if "." in name else ""


def sniff_matches_extension(head: bytes, ext: str) -> bool:
    """Check the file signature ("magic bytes") against the claimed extension."""
    if ext == "png":
        return head.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in ("jpg", "jpeg"):
        return head.startswith(b"\xff\xd8\xff")
    if ext == "gif":
        return head.startswith((b"GIF87a", b"GIF89a"))
    if ext == "webp":
        # RIFF container: "RIFF", a 4-byte size, then the form type "WEBP".
        return head[:4] == b"RIFF" and head[8:12] == b"WEBP"
    if ext == "pdf":
        return head.startswith(b"%PDF-")
    if ext == "zip":
        # A local file header, or the end-of-archive record that is all an empty zip contains.
        return head.startswith((b"PK\x03\x04", b"PK\x05\x06"))
    if ext in ("txt", "csv", "json", "md"):
        if b"\x00" in head:  # binary data (UTF-16 text is refused too)
            return False
        # Strict UTF-8, except that a multi-byte character cut by the 4 KiB read boundary is
        # fine: the incremental decoder buffers an incomplete tail instead of failing.
        decoder = codecs.getincrementaldecoder("utf-8")()
        try:
            decoder.decode(head, final=len(head) < HEAD_BYTES)
        except UnicodeDecodeError:
            return False
        return True
    return False  # unknown types must be added here explicitly


async def _read_all(upload: UploadFile, limit: int) -> AsyncIterator[bytes]:
    """Yield the whole upload from byte 0; raise a 413 :class:`UploadRejected` past ``limit`` bytes.

    ``upload.size`` is only a hint: counting the bytes actually read is what enforces the limit.
    """
    total = 0
    await upload.seek(0)
    while chunk := await upload.read(READ_CHUNK):
        total += len(chunk)
        if total > limit:
            raise UploadRejected(f"File is larger than {limit / (1024 * 1024):g} MB.", status_code=413)
        yield chunk


async def save_upload(upload: UploadFile, *, settings: Settings | None = None,
                      destination: Path | None = None) -> StoredFile:
    """Check, hash, virus-scan and store ``upload`` (the pipeline is in the module docstring).

    Raises :class:`UploadRejected` for anything the user should see. ``destination`` defaults
    to ``UPLOAD_DIR``. Called by app/routers/uploads.py, which records the result in the database.
    """
    settings = settings or get_settings()
    destination = Path(destination or settings.UPLOAD_DIR)
    original = clean_filename(upload.filename)
    ext = extension_of(original)
    allowed = {e.lower().lstrip(".") for e in settings.ALLOWED_UPLOAD_EXTENSIONS}
    if ext not in allowed:
        raise UploadRejected(f"File type '.{ext or '?'}' is not allowed. Allowed: {', '.join(sorted(allowed))}.")
    limit = settings.max_upload_bytes
    # Early answer from the size the multipart parser saw; _read_all() enforces the limit for real.
    if upload.size is not None and upload.size > limit:
        raise UploadRejected(f"File is larger than {settings.MAX_UPLOAD_SIZE_MB:g} MB.", status_code=413)

    await upload.seek(0)
    head = await upload.read(HEAD_BYTES)
    if not head:
        raise UploadRejected("The file is empty.")
    if not sniff_matches_extension(head, ext):
        raise UploadRejected(f"The file content does not look like a .{ext} file.")

    # Pass 1: size + hash (+ virus scan streamed at the same time).
    hasher = hashlib.sha256()
    size = 0

    async def hashed_chunks() -> AsyncIterator[bytes]:
        nonlocal size
        async for chunk in _read_all(upload, limit):
            hasher.update(chunk)
            size += len(chunk)
            yield chunk

    scan_result = "not-scanned"
    if settings.CLAMAV_ENABLED:
        try:
            result = await get_clamav().scan_stream(hashed_chunks())
        except UploadRejected:
            raise  # our own size limit, raised by _read_all() inside hashed_chunks(): pass it on as is
        except ClamAVUnavailable as exc:
            if not settings.CLAMAV_FAIL_OPEN:
                logger.error("upload refused, virus scanner unavailable: %s", exc)
                raise UploadRejected("The virus scanner is unavailable, please try again later.",
                                     status_code=503) from exc
            logger.warning("virus scanner unavailable, accepting unscanned file (CLAMAV_FAIL_OPEN): %s", exc)
            # The failed scan may have read part of the file: hash again from byte 0
            # (hashed_chunks() reads `hasher` and `size` from this function, so it sees the reset).
            hasher, size = hashlib.sha256(), 0
            async for _ in hashed_chunks():
                pass
        except ClamAVSizeLimitExceeded as exc:  # must come before ClamAVError: it is a subclass
            raise UploadRejected("The file is too large to be virus-scanned.", status_code=413) from exc
        except ClamAVError as exc:
            logger.warning("clamd refused the file: %s", exc)
            raise UploadRejected("The file could not be scanned (too large or unreadable).") from exc
        else:
            if result.infected:
                logger.warning("infected upload rejected: %s (%s)", original, result.signature)
                raise UploadRejected(f"Malware detected ({result.signature}). The file was rejected.",
                                     status_code=422)
            scan_result = "clean"
    else:
        async for _ in hashed_chunks():  # no scanner: still read everything once for size + SHA-256
            pass

    # Pass 2: write to a temp file next to the destination, then atomically rename.
    destination.mkdir(parents=True, exist_ok=True)
    stored_name = f"{secrets.token_hex(16)}.{ext}"
    target = destination / stored_name
    fd, tmp_name = tempfile.mkstemp(dir=destination, prefix=".upload-", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out:
            async for chunk in _read_all(upload, limit):
                await run_in_threadpool(out.write, chunk)  # disk writes block: keep them off the event loop
        await run_in_threadpool(os.replace, tmp_name, target)
    except BaseException:  # also on cancellation (client gone -> CancelledError), not only on errors
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)  # never leave half-written files behind
        raise

    return StoredFile(
        original_name=original,
        stored_name=stored_name,
        path=target,
        content_type=_CONTENT_TYPES.get(ext, "application/octet-stream"),
        size_bytes=size,
        sha256=hasher.hexdigest(),
        scan_result=scan_result,
    )
