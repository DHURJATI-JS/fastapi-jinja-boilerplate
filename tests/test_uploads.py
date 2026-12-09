"""Upload pipeline (``app/services/storage.py``) and the ``/uploads`` routes.

``save_upload`` runs against :class:`tests.test_clamav.FakeClamd` over real TCP, so the
clean / infected / scanner-down / fail-open / size-limit paths all go through the real
ClamAVClient. Route tests drive the app with a logged-in TestClient and real CSRF tokens.
In the test environment ``UPLOAD_DIR`` is a temp folder (see conftest.py). Stored files are
private: they are only reachable through the owner-only ``/uploads/<id>/download`` route.

The EICAR string only ever exists in memory (see ``tests.test_clamav.eicar``); infected
uploads are always rejected before anything is written.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import re
import tempfile
import uuid
import zipfile
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from starlette.datastructures import Headers

from app.core.config import Settings, get_settings
from app.core.rate_limit import limiter
from app.services import storage
from app.services.clamav import ClamAVClient
from app.services.storage import UploadRejected, clean_filename, save_upload, sniff_matches_extension
from tests.conftest import get_csrf, register
from tests.test_clamav import TEST_CLAMAV, FakeClamd, ThreadedFakeClamd, closed_port, eicar

PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + bytes(range(256)) * 4
ALL_TYPES = ["png", "jpg", "jpeg", "gif", "webp", "pdf", "txt", "csv", "zip"]
STORED_NAME_RE = re.compile(r"[0-9a-f]{32}\.[a-z0-9]+")
MIB = 1024 * 1024


def make_settings(**update: Any) -> Settings:
    """Test settings: scanning on, fail closed, 1 MB uploads, the default allowlist."""
    values: dict[str, Any] = {"CLAMAV_ENABLED": True, "CLAMAV_FAIL_OPEN": False, "MAX_UPLOAD_SIZE_MB": 1.0,
                              "ALLOWED_UPLOAD_EXTENSIONS": list(ALL_TYPES)}
    values.update(update)
    return get_settings().model_copy(update=values)


def make_upload(data: bytes, filename: str | None = "notes.txt", *, declared: bool = True) -> UploadFile:
    """An UploadFile like Starlette builds it (``declared=False``: the size is unknown)."""
    return UploadFile(io.BytesIO(data), filename=filename, size=len(data) if declared else None)


def files_in(folder: Path) -> list[Path]:
    """Everything in ``folder``, hidden ``.upload-*.part`` temp files included."""
    return sorted(folder.iterdir()) if folder.exists() else []


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def dest(tmp_path: Path) -> Path:
    return tmp_path / "uploads"  # save_upload only creates it when a file is stored


@pytest.fixture
async def clamd_factory() -> AsyncIterator[Callable[..., Any]]:
    servers: list[FakeClamd] = []

    async def factory(mode: str = "clamd", **kwargs: Any) -> FakeClamd:
        server = await FakeClamd(mode, **kwargs).start()
        servers.append(server)
        return server

    yield factory
    for server in servers:
        await server.stop()
    await asyncio.sleep(0.02)


@pytest.fixture
async def clamd(clamd_factory: Callable[..., Any]) -> FakeClamd:
    return await clamd_factory()


@pytest.fixture
def scanner(monkeypatch: pytest.MonkeyPatch) -> Callable[..., ClamAVClient]:
    """``scanner(fake_server_or_client, **client_options)``: what storage.get_clamav() returns."""

    def use(target: FakeClamd | ClamAVClient, **options: Any) -> ClamAVClient:
        if isinstance(target, FakeClamd):
            options.setdefault("timeout", 5.0)
            target = ClamAVClient("127.0.0.1", target.port, **options)
        monkeypatch.setattr(storage, "get_clamav", lambda: target)
        return target

    return use


@pytest.fixture
def no_scanner(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if storage contacts the virus scanner."""

    def forbidden() -> ClamAVClient:
        raise AssertionError("the virus scanner must not be used here")

    monkeypatch.setattr(storage, "get_clamav", forbidden)


# ============================================================ storage.save_upload
async def test_clean_file_is_scanned_then_stored_under_a_random_name(clamd: FakeClamd, scanner: Any,
                                                                     dest: Path) -> None:
    scanner(clamd)
    stored = await save_upload(make_upload(PNG, "Holiday Photo.PNG"), settings=make_settings(), destination=dest)
    assert stored.original_name == "Holiday Photo.PNG"
    assert STORED_NAME_RE.fullmatch(stored.stored_name) and stored.stored_name.endswith(".png")
    assert stored.path == dest / stored.stored_name
    assert stored.path.read_bytes() == PNG
    assert stored.size_bytes == len(PNG)
    assert stored.sha256 == sha256(PNG)
    assert stored.content_type == "image/png"
    assert stored.scan_result == "clean"
    assert files_in(dest) == [stored.path]  # no temp file left behind
    await clamd.settle()
    (session,) = clamd.sessions
    assert bytes(session.data) == PNG
    assert session.terminated


async def test_multi_chunk_file_is_hashed_and_stored_completely(clamd: FakeClamd, scanner: Any, dest: Path) -> None:
    scanner(clamd)
    data = b"".join(b"row %06d,%s\n" % (i, b"x" * 40) for i in range(6000))  # ~300 KB: several 64 KiB reads
    stored = await save_upload(make_upload(data, "table.csv"), settings=make_settings(), destination=dest)
    assert stored.path.read_bytes() == data
    assert (stored.size_bytes, stored.sha256, stored.content_type) == (len(data), sha256(data), "text/csv")
    await clamd.settle()
    assert bytes(clamd.sessions[0].data) == data


async def test_upload_spooled_to_disk_is_read_through_the_threadpool(clamd: FakeClamd, scanner: Any,
                                                                    dest: Path) -> None:
    scanner(clamd)
    data = PNG * 200  # ~200 KB, over the spool limit below
    spooled = tempfile.SpooledTemporaryFile(max_size=1024)  # noqa: SIM115 - closed by the UploadFile
    spooled.write(data)
    upload = UploadFile(spooled, filename="big.png", size=len(data))
    try:
        stored = await save_upload(upload, settings=make_settings(), destination=dest)
    finally:
        await upload.close()
    assert stored.path.read_bytes() == data
    assert stored.sha256 == sha256(data)


async def test_same_file_twice_gets_two_different_names(clamd: FakeClamd, scanner: Any, dest: Path) -> None:
    scanner(clamd)
    first = await save_upload(make_upload(PNG, "a.png"), settings=make_settings(), destination=dest)
    second = await save_upload(make_upload(PNG, "a.png"), settings=make_settings(), destination=dest)
    assert first.stored_name != second.stored_name
    assert first.sha256 == second.sha256
    assert files_in(dest) == sorted([first.path, second.path])


async def test_content_type_comes_from_the_extension_not_the_client(no_scanner: None, dest: Path) -> None:
    upload = UploadFile(io.BytesIO(b"<b>just text</b>"), filename="notes.txt", size=16,
                        headers=Headers({"content-type": "text/html"}))  # the client may claim anything
    stored = await save_upload(upload, settings=make_settings(CLAMAV_ENABLED=False), destination=dest)
    assert stored.content_type == "text/plain"


async def test_infected_file_is_rejected_with_422_and_nothing_is_written(clamd: FakeClamd, scanner: Any,
                                                                        dest: Path) -> None:
    scanner(clamd)
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(eicar(), "eicar.txt"), settings=make_settings(), destination=dest)
    assert excinfo.value.status_code == 422
    assert str(excinfo.value) == "Malware detected (Eicar-Test-Signature). The file was rejected."
    assert files_in(dest) == []


async def test_infected_file_is_rejected_even_when_failing_open(clamd: FakeClamd, scanner: Any, dest: Path) -> None:
    scanner(clamd)
    settings = make_settings(CLAMAV_FAIL_OPEN=True)  # fail-open is about an unreachable scanner only
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(eicar(), "eicar.txt"), settings=settings, destination=dest)
    assert excinfo.value.status_code == 422
    assert files_in(dest) == []


@pytest.mark.parametrize("failure", ["refused", "hangup", "blackhole"])
async def test_scanner_down_fails_closed_with_503(failure: str, clamd_factory: Any, scanner: Any,
                                                  dest: Path) -> None:
    if failure == "refused":
        scanner(ClamAVClient("127.0.0.1", closed_port(), connect_timeout=0.3, timeout=1))
    else:
        scanner(await clamd_factory(failure), timeout=0.3)
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(PNG, "photo.png"), settings=make_settings(), destination=dest)
    assert excinfo.value.status_code == 503
    assert str(excinfo.value) == "The virus scanner is unavailable, please try again later."
    assert files_in(dest) == []


async def test_fail_open_stores_unscanned_file_with_a_correct_hash(clamd_factory: Any, scanner: Any, dest: Path,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    # The scanner reads ~100 bytes, then drops the connection mid-stream; the partial pass-1
    # hash must be thrown away and recomputed over the whole file.
    scanner(await clamd_factory("hangup", hangup_after=100))
    data = b"line of text\n" * 30_000  # ~390 KB
    stored = await save_upload(make_upload(data, "big.txt"), settings=make_settings(CLAMAV_FAIL_OPEN=True),
                               destination=dest)
    assert stored.scan_result == "not-scanned"
    assert stored.size_bytes == len(data)
    assert stored.sha256 == sha256(data)
    assert stored.path.read_bytes() == data
    assert "CLAMAV_FAIL_OPEN" in caplog.text  # accepted loudly, never silently


async def test_scanning_disabled_stores_file_as_not_scanned(no_scanner: None, dest: Path) -> None:
    stored = await save_upload(make_upload(PNG, "photo.png"), settings=make_settings(CLAMAV_ENABLED=False),
                               destination=dest)
    assert stored.scan_result == "not-scanned"
    assert (stored.size_bytes, stored.sha256) == (len(PNG), sha256(PNG))
    assert stored.path.read_bytes() == PNG


@pytest.mark.parametrize(("filename", "shown"), [
    ("setup.exe", ".exe"),
    ("page.html", ".html"),
    ("logo.svg", ".svg"),
    ("app.js", ".js"),
    ("photo.png.exe", ".exe"),
    ("backup.tar.gz", ".gz"),
    ("evil.png::$DATA", ".png$data"),  # NTFS alternate data stream trick
    ("README", ".?"),
    (".png", ".?"),  # no name, only a dot-file
    ("..", ".?"),
    ("", ".?"),
    (None, ".?"),
])
async def test_disallowed_extension_is_rejected_before_scanning(no_scanner: None, dest: Path,
                                                                filename: str | None, shown: str) -> None:
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(PNG, filename), settings=make_settings(), destination=dest)
    assert excinfo.value.status_code == 400
    assert str(excinfo.value).startswith(f"File type '{shown}' is not allowed. Allowed: csv, gif, jpeg, jpg, pdf,")
    assert files_in(dest) == []


async def test_allowlist_setting_ignores_case_and_leading_dots(no_scanner: None, dest: Path) -> None:
    settings = make_settings(CLAMAV_ENABLED=False, ALLOWED_UPLOAD_EXTENSIONS=[".TXT", "Csv"])
    assert (await save_upload(make_upload(b"a,b\n", "DATA.CSV"), settings=settings, destination=dest)).stored_name
    with pytest.raises(UploadRejected, match=r"Allowed: csv, txt\.$"):
        await save_upload(make_upload(PNG, "photo.png"), settings=settings, destination=dest)


@pytest.mark.parametrize(("filename", "data"), [
    ("image.png", b"just some text, not an image"),
    ("photo.jpg", PNG),
    ("photo.jpeg", b"GIF89a\x01\x00\x01\x00"),
    ("anim.gif", PNG),
    ("pic.webp", b"RIFF\x24\x00\x00\x00WAVEfmt "),
    ("doc.pdf", b"<html><script>alert(1)</script></html>"),
    ("data.zip", b"PK but not a zip archive"),
    ("notes.txt", b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00"),  # a Windows executable
    ("table.csv", b"\x00\x01\x02 binary"),
    ("notes.txt", b"\xff\xfeh\x00i\x00"),  # UTF-16 with a BOM
    ("notes.txt", b"\xc3\x28 broken UTF-8 at the start"),
])
async def test_content_not_matching_the_extension_is_rejected(no_scanner: None, dest: Path, filename: str,
                                                              data: bytes) -> None:
    ext = filename.rsplit(".", 1)[1]
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(data, filename), settings=make_settings(), destination=dest)
    assert excinfo.value.status_code == 400
    assert str(excinfo.value) == f"The file content does not look like a .{ext} file."
    assert files_in(dest) == []


@pytest.mark.parametrize(("ext", "head"), [
    ("png", PNG[:16]),
    ("jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF\x00"),
    ("jpeg", b"\xff\xd8\xff\xdb\x00\x43"),
    ("gif", b"GIF87a\x01\x00"),
    ("gif", b"GIF89a\x01\x00"),
    ("webp", b"RIFF\x1a\x00\x00\x00WEBPVP8 "),
    ("pdf", b"%PDF-1.7\n%\xe2\xe3\xcf\xd3"),
    ("zip", b"PK\x03\x04\x14\x00\x00\x00"),
    ("zip", b"PK\x05\x06" + bytes(18)),  # an empty archive
    ("txt", "na\u00efve caf\u00e9 \u2713 \U0001f600\n".encode()),
    ("csv", b"a,b\n1,2\n"),
    ("json", b'{"a": 1}'),
    ("md", b"# Title\n"),
])
def test_sniffing_accepts_genuine_file_signatures(ext: str, head: bytes) -> None:
    assert sniff_matches_extension(head, ext)


@pytest.mark.parametrize("ext", ["exe", "svg", "html", "docx", ""])
def test_sniffing_rejects_types_without_an_explicit_rule(ext: str) -> None:
    assert not sniff_matches_extension(b"anything at all", ext)


@pytest.mark.parametrize("head", [b"hello\xff", b"\xff", b"\x80\x80", b"short text \xc3\x28"])
def test_sniffing_rejects_invalid_utf8_at_the_end_of_a_text_file(head: bytes) -> None:
    assert not sniff_matches_extension(head, "txt")


@pytest.mark.parametrize(("char", "cut"), [
    ("\u00e9", 1), ("\u20ac", 1), ("\u20ac", 2), ("\U0001f600", 1), ("\U0001f600", 2), ("\U0001f600", 3),
], ids=["2-byte/1", "3-byte/1", "3-byte/2", "4-byte/1", "4-byte/2", "4-byte/3"])
async def test_text_with_a_multibyte_character_across_the_4096_byte_head(no_scanner: None, dest: Path, char: str,
                                                                         cut: int) -> None:
    # ``cut`` bytes of the character fall inside the 4096-byte head that is sniffed
    data = b"a" * (4096 - cut) + char.encode() + " and more text \u2713\n".encode() * 10
    with pytest.raises(UnicodeDecodeError):  # the 4096-byte head really ends mid-character
        data[:4096].decode("utf-8")
    stored = await save_upload(make_upload(data, "notes.txt"), settings=make_settings(CLAMAV_ENABLED=False),
                               destination=dest)
    assert stored.path.read_bytes() == data
    assert stored.sha256 == sha256(data)


async def test_empty_file_is_rejected(no_scanner: None, dest: Path) -> None:
    for declared in (True, False):
        with pytest.raises(UploadRejected) as excinfo:
            await save_upload(make_upload(b"", "empty.txt", declared=declared), settings=make_settings(),
                              destination=dest)
        assert (excinfo.value.status_code, str(excinfo.value)) == (400, "The file is empty.")
    assert files_in(dest) == []


async def test_declared_size_over_the_limit_is_rejected_413_without_reading(no_scanner: None, dest: Path) -> None:
    class Unreadable(io.BytesIO):
        def read(self, *args: Any) -> bytes:
            raise AssertionError("an oversized upload must not be read")

    upload = UploadFile(Unreadable(), filename="huge.txt", size=2 * MIB)
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(upload, settings=make_settings(MAX_UPLOAD_SIZE_MB=1.5), destination=dest)
    assert (excinfo.value.status_code, str(excinfo.value)) == (413, "File is larger than 1.5 MB.")


@pytest.mark.parametrize("scanning", [False, True], ids=["no-scan", "scan"])
async def test_undeclared_size_over_the_limit_is_caught_while_streaming(clamd: FakeClamd, scanner: Any, dest: Path,
                                                                        scanning: bool) -> None:
    scanner(clamd)
    data = b"0123456789abcdef" * (70 * 1024)  # 1.09 MiB > 1 MiB, size not declared
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(data, "big.txt", declared=False),
                          settings=make_settings(CLAMAV_ENABLED=scanning), destination=dest)
    assert (excinfo.value.status_code, str(excinfo.value)) == (413, "File is larger than 1 MB.")
    assert files_in(dest) == []
    await clamd.settle()
    if scanning:
        (session,) = clamd.sessions
        assert not session.terminated  # the stream was abandoned, never submitted as complete
        assert len(session.data) <= MIB
    else:
        assert clamd.sessions == []


async def test_streamed_size_error_shows_a_fractional_limit(no_scanner: None, dest: Path) -> None:
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(b"x" * (600 * 1024), "big.txt", declared=False),
                          settings=make_settings(CLAMAV_ENABLED=False, MAX_UPLOAD_SIZE_MB=0.5), destination=dest)
    assert excinfo.value.status_code == 413
    assert str(excinfo.value) == "File is larger than 0.5 MB."


async def test_file_of_exactly_the_size_limit_is_accepted(clamd: FakeClamd, scanner: Any, dest: Path) -> None:
    scanner(clamd)
    data = b"z" * MIB
    for declared in (True, False):
        stored = await save_upload(make_upload(data, "exact.txt", declared=declared), settings=make_settings(),
                                   destination=dest)
        assert stored.size_bytes == MIB
        assert stored.scan_result == "clean"


async def test_clamd_size_limit_is_rejected_with_413(clamd_factory: Any, scanner: Any, dest: Path) -> None:
    scanner(await clamd_factory(stream_max=1000), max_stream_size=None)  # clamd's StreamMaxLength answers
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(b"t" * 5000, "notes.txt"), settings=make_settings(), destination=dest)
    assert (excinfo.value.status_code, str(excinfo.value)) == (413, "The file is too large to be virus-scanned.")
    assert files_in(dest) == []


async def test_client_side_stream_limit_is_rejected_with_413(clamd: FakeClamd, scanner: Any, dest: Path) -> None:
    scanner(clamd, max_stream_size=1000)  # CLAMAV_MAX_STREAM_MB smaller than MAX_UPLOAD_SIZE_MB
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(b"t" * 5000, "notes.txt"), settings=make_settings(), destination=dest)
    assert excinfo.value.status_code == 413
    assert files_in(dest) == []


async def test_clamd_error_reply_rejects_the_file(clamd_factory: Any, scanner: Any, dest: Path) -> None:
    scanner(await clamd_factory("raw", raw_reply=b"lstat() failed: Permission denied. ERROR\x00"))
    with pytest.raises(UploadRejected) as excinfo:
        await save_upload(make_upload(PNG, "photo.png"), settings=make_settings(), destination=dest)
    assert excinfo.value.status_code == 400
    assert str(excinfo.value) == "The file could not be scanned (too large or unreadable)."
    assert files_in(dest) == []


async def test_failure_while_writing_removes_the_temp_file(no_scanner: None, dest: Path) -> None:
    class FailsOnThirdPass(io.BytesIO):
        """Reads fine for the head and hash passes, then fails half-way through the write pass."""

        passes = 0

        def seek(self, pos: int, whence: int = 0) -> int:
            if (pos, whence) == (0, 0):
                self.passes += 1
            return super().seek(pos, whence)

        def read(self, size: int | None = -1) -> bytes:
            if self.passes >= 3 and self.tell() > 0:
                raise OSError("disk read error")
            return super().read(size)

    data = PNG * 300  # several chunks
    upload = UploadFile(FailsOnThirdPass(data), filename="photo.png", size=len(data))
    with pytest.raises(OSError, match="disk read error"):
        await save_upload(upload, settings=make_settings(CLAMAV_ENABLED=False), destination=dest)
    assert files_in(dest) == []  # neither the final file nor the .upload-*.part temp file


@pytest.mark.parametrize(("filename", "expected"), [
    ("../../evil.png", "evil.png"),
    ("..\\..\\evil.png", "evil.png"),
    ("/etc/cron.d/evil.png", "evil.png"),
    ("C:\\Windows\\System32\\evil.png", "evil.png"),
    ("ev\x00il.png", "evil.png"),
    ("evil\r\n.png", "evil.png"),
    ("a\tb.png", "ab.png"),
    ('e<v>i:l"|?*.png', "evil.png"),
    ("  evil.png. . ", "evil.png"),
    ("\u202eevil.png", "evil.png"),  # right-to-left override
    ("\uff45\uff56\uff49\uff4c\uff0e\uff50\uff4e\uff47", "evil.png"),  # full-width letters, NFKC-normalised
    ("\ufb01le.png", "file.png"),  # "fi" ligature
    ("e\u0301vil.png", "\u00e9vil.png"),  # decomposed accent -> composed
    ("r\u00e9sum\u00e9.pdf", "r\u00e9sum\u00e9.pdf"),
    ("\u0645\u0644\u0641.txt", "\u0645\u0644\u0641.txt"),
    ("\U0001f600.txt", "\U0001f600.txt"),
])
def test_clean_filename(filename: str, expected: str) -> None:
    assert clean_filename(filename) == expected


@pytest.mark.parametrize("filename", ["../../evil.png", "..\\..\\evil.png", "/abs/evil.png", "ev\x00il.png",
                                      "\uff45\uff56\uff49\uff4c\uff0e\uff50\uff4e\uff47"])
async def test_hostile_filenames_are_stored_inside_the_upload_folder(no_scanner: None, tmp_path: Path,
                                                                    filename: str) -> None:
    dest = tmp_path / "deep" / "uploads"
    stored = await save_upload(make_upload(PNG, filename), settings=make_settings(CLAMAV_ENABLED=False),
                               destination=dest)
    assert stored.original_name == "evil.png"
    assert STORED_NAME_RE.fullmatch(stored.stored_name)
    assert stored.path.parent == dest
    assert [p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()] == [
        Path("deep", "uploads", stored.stored_name)]


async def test_long_filename_keeps_its_extension(no_scanner: None, dest: Path) -> None:
    stored = await save_upload(make_upload(PNG, "a" * 240 + ".png"), settings=make_settings(CLAMAV_ENABLED=False),
                               destination=dest)
    assert stored.original_name.endswith(".png")
    assert len(stored.original_name) <= 200


# ============================================================ /uploads routes
def stored_names() -> set[str]:
    folder = get_settings().UPLOAD_DIR
    return {path.name for path in folder.iterdir()} if folder.exists() else set()


def post_upload(client: TestClient, filename: str, data: bytes, content_type: str = "text/plain", *,
                token: str | None = None) -> Any:
    token = token if token is not None else get_csrf(client, "/uploads")
    return client.post("/uploads", data={"csrf_token": token}, files={"file": (filename, data, content_type)},
                       follow_redirects=False)


def enable_scanner(monkeypatch: pytest.MonkeyPatch, client: ClamAVClient, **settings_update: Any) -> None:
    """Turn scanning on for the running app (storage reads get_settings() per call)."""
    settings = get_settings()
    monkeypatch.setattr(settings, "CLAMAV_ENABLED", True)
    for key, value in settings_update.items():
        monkeypatch.setattr(settings, key, value)
    monkeypatch.setattr(storage, "get_clamav", lambda: client)


def unique_name(stem: str, ext: str) -> str:
    return f"{stem}-{uuid.uuid4().hex[:8]}.{ext}"


def upload_id_of(page: str, name: str) -> int:
    """The id in the download link of ``name`` on the /uploads page."""
    match = re.search(rf'<a href="/uploads/(\d+)/download">{re.escape(name)}</a>', page)
    assert match, page
    return int(match.group(1))


def logout(client: TestClient) -> None:
    response = client.post("/auth/logout", data={"csrf_token": get_csrf(client, "/uploads")},
                           follow_redirects=False)
    assert response.status_code == 303


def test_uploads_page_redirects_anonymous_browsers_to_login(client: TestClient) -> None:
    response = client.get("/uploads", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/auth/login?next=%2Fuploads"


def test_uploads_page_answers_401_json_to_anonymous_api_clients(client: TestClient) -> None:
    response = client.get("/uploads", headers={"Accept": "application/json"}, follow_redirects=False)
    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required"}


def test_anonymous_upload_is_redirected_to_login_and_stores_nothing(client: TestClient) -> None:
    before = stored_names()
    token = get_csrf(client, "/auth/login")  # a valid CSRF token, but no user
    response = post_upload(client, "notes.txt", b"hello", token=token)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/auth/login?next=")
    assert stored_names() == before


def test_upload_without_csrf_token_is_forbidden(logged_in_client: TestClient) -> None:
    before = stored_names()
    response = logged_in_client.post("/uploads", files={"file": ("notes.txt", b"hello", "text/plain")},
                                     follow_redirects=False)
    assert response.status_code == 403
    assert stored_names() == before


def test_logged_in_upload_is_stored_listed_and_linked(logged_in_client: TestClient) -> None:
    data = b"hello from the upload test\n"
    name = unique_name("notes", "txt")
    before = stored_names()
    response = post_upload(logged_in_client, name, data)
    assert response.status_code == 303
    assert response.headers["location"] == "/uploads"

    new = stored_names() - before
    assert len(new) == 1
    (stored_name,) = new
    assert STORED_NAME_RE.fullmatch(stored_name) and stored_name.endswith(".txt")
    assert (get_settings().UPLOAD_DIR / stored_name).read_bytes() == data
    assert not any(n.endswith(".part") for n in stored_names())

    page = logged_in_client.get("/uploads")
    assert page.status_code == 200
    assert f"Uploaded {name} (not-scanned)." in page.text  # flash message
    upload_id_of(page.text, name)  # linked through the owner-only download route
    assert f'<code title="{sha256(data)}">{sha256(data)[:12]}' in page.text
    assert "badge-off" in page.text and ">not-scanned<" in page.text
    # Private storage: the random on-disk name is never shown and no static folder serves it.
    assert stored_name not in page.text
    assert logged_in_client.get(f"/media/uploads/{stored_name}").status_code == 404
    assert logged_in_client.get(f"/media/{stored_name}").status_code == 404


def test_upload_accepts_the_csrf_token_from_the_header(logged_in_client: TestClient) -> None:
    token = get_csrf(logged_in_client, "/uploads")
    response = logged_in_client.post("/uploads", headers={"X-CSRF-Token": token},
                                     files={"file": ("notes.txt", b"via header", "text/plain")},
                                     follow_redirects=False)
    assert response.status_code == 303


def test_download_link_serves_the_uploaded_file(logged_in_client: TestClient) -> None:
    data = b"download me\n"
    name = unique_name("dl", "txt")
    assert post_upload(logged_in_client, name, data).status_code == 303
    upload_id = upload_id_of(logged_in_client.get("/uploads").text, name)
    download = logged_in_client.get(f"/uploads/{upload_id}/download")
    assert download.status_code == 200
    assert download.content == data
    # Always a download (never rendered inline), never cached by shared caches.
    assert download.headers["content-disposition"] == f'attachment; filename="{name}"'
    assert download.headers["content-type"].startswith("text/plain")
    assert download.headers.get_list("cache-control") == ["private, no-store"]
    assert download.headers["x-content-type-options"] == "nosniff"


def test_downloads_and_deletes_are_owner_only(client: TestClient) -> None:
    register(client)
    name = unique_name("secret", "txt")
    assert post_upload(client, name, b"top secret").status_code == 303
    upload_id = upload_id_of(client.get("/uploads").text, name)
    logout(client)

    anonymous = client.get(f"/uploads/{upload_id}/download", follow_redirects=False)
    assert anonymous.status_code == 303
    assert anonymous.headers["location"].startswith("/auth/login?next=")

    register(client)  # somebody else, same browser: same 404 as for an id that does not exist
    assert client.get(f"/uploads/{upload_id}/download").status_code == 404
    assert client.get("/uploads/999999999/download").status_code == 404
    token = get_csrf(client, "/uploads")
    stolen = client.post(f"/uploads/{upload_id}/delete", data={"csrf_token": token}, follow_redirects=False)
    assert stolen.status_code == 404


def test_file_is_removed_when_its_database_row_cannot_be_saved(logged_in_client: TestClient,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    import app.routers.uploads as uploads_module

    real_save_upload = uploads_module.save_upload

    async def save_then_break_the_row(file: UploadFile) -> Any:
        stored = await real_save_upload(file)  # the file really is written ...
        return dataclasses.replace(stored, original_name=None)  # ... but its row violates NOT NULL

    monkeypatch.setattr(uploads_module, "save_upload", save_then_break_the_row)
    before = stored_names()
    with pytest.raises(IntegrityError):
        post_upload(logged_in_client, "orphan.txt", b"no row for me")
    assert stored_names() == before  # no file without a row


def test_owner_can_delete_an_upload(logged_in_client: TestClient) -> None:
    name = unique_name("old", "txt")
    before = stored_names()
    assert post_upload(logged_in_client, name, b"delete me").status_code == 303
    (stored_name,) = stored_names() - before
    page = logged_in_client.get("/uploads").text
    upload_id = upload_id_of(page, name)
    assert f'action="/uploads/{upload_id}/delete"' in page

    no_token = logged_in_client.post(f"/uploads/{upload_id}/delete", follow_redirects=False)
    assert no_token.status_code == 403  # CSRF protected like every other form
    assert stored_name in stored_names()

    token = get_csrf(logged_in_client, "/uploads")
    response = logged_in_client.post(f"/uploads/{upload_id}/delete", data={"csrf_token": token},
                                     follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"] == "/uploads"
    assert stored_name not in stored_names()  # the file is gone from disk too
    page = logged_in_client.get("/uploads").text
    assert f"Deleted {name}." in page
    assert f"/uploads/{upload_id}/download" not in page
    assert logged_in_client.get(f"/uploads/{upload_id}/download").status_code == 404


def test_upload_quota_is_per_user_and_freed_by_deleting(client: TestClient,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "UPLOAD_QUOTA_MB", 100 / (1024 * 1024))  # 100 bytes
    register(client)
    first = unique_name("first", "txt")
    assert post_upload(client, first, b"x" * 80).status_code == 303

    before = stored_names()
    response = post_upload(client, unique_name("second", "txt"), b"y" * 80)
    assert response.status_code == 413
    assert "quota" in response.text and "delete some files first." in response.text
    assert stored_names() == before  # rejected before anything was scanned or written

    upload_id = upload_id_of(client.get("/uploads").text, first)
    token = get_csrf(client, "/uploads")
    assert client.post(f"/uploads/{upload_id}/delete", data={"csrf_token": token},
                       follow_redirects=False).status_code == 303
    assert post_upload(client, unique_name("second", "txt"), b"y" * 80).status_code == 303  # space again

    register(client)  # another user has their own quota
    assert post_upload(client, unique_name("theirs", "txt"), b"z" * 80).status_code == 303


def test_users_only_see_their_own_uploads(client: TestClient) -> None:
    register(client)
    name = unique_name("private", "txt")
    assert post_upload(client, name, b"mine only").status_code == 303
    assert name in client.get("/uploads").text
    assert client.post("/auth/logout", data={"csrf_token": get_csrf(client, "/uploads")},
                       follow_redirects=False).status_code == 303
    register(client)  # somebody else, same browser
    page = client.get("/uploads")
    assert page.status_code == 200
    assert name not in page.text


@pytest.mark.parametrize(("filename", "data", "status", "message"), [
    ("tool.exe", b"MZ\x90\x00", 400, "File type &#39;.exe&#39; is not allowed."),
    ("image.png", b"not really a png", 400, "The file content does not look like a .png file."),
    ("empty.txt", b"", 400, "The file is empty."),
])
def test_rejected_upload_shows_the_reason_and_stores_nothing(logged_in_client: TestClient, filename: str,
                                                            data: bytes, status: int, message: str) -> None:
    before = stored_names()
    response = post_upload(logged_in_client, filename, data)
    assert response.status_code == status
    assert message in response.text
    assert 'enctype="multipart/form-data"' in response.text  # the form is shown again
    assert stored_names() == before


def test_upload_over_max_upload_size_is_rejected_with_413(logged_in_client: TestClient,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_settings(), "MAX_UPLOAD_SIZE_MB", 0.01)  # ~10 KB
    before = stored_names()
    response = post_upload(logged_in_client, "big.txt", b"x" * 20_000)
    assert response.status_code == 413
    assert "File is larger than 0.01 MB." in response.text
    assert stored_names() == before


def test_clean_upload_is_scanned_and_marked_clean(logged_in_client: TestClient,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    name = unique_name("report", "csv")
    data = b"region,total\nnorth,42\n"
    with ThreadedFakeClamd() as server:
        enable_scanner(monkeypatch, ClamAVClient("127.0.0.1", server.port, timeout=5))
        response = post_upload(logged_in_client, name, data, "text/csv")
        sessions = list(server.sessions)
    assert response.status_code == 303
    assert [bytes(session.data) for session in sessions] == [data]
    page = logged_in_client.get("/uploads").text
    assert f"Uploaded {name} (clean)." in page
    assert "badge-ok" in page and ">clean<" in page


def test_infected_upload_is_rejected_with_422(logged_in_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    before = stored_names()
    with ThreadedFakeClamd() as server:
        enable_scanner(monkeypatch, ClamAVClient("127.0.0.1", server.port, timeout=5))
        response = post_upload(logged_in_client, "eicar.txt", eicar())
    assert response.status_code == 422
    assert "Malware detected (Eicar-Test-Signature). The file was rejected." in response.text
    assert "Recent uploads" not in response.text  # nothing was recorded for this user
    assert stored_names() == before


def test_infected_upload_page_escapes_the_signature_name(logged_in_client: TestClient,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    signature = 'Win.Test.<script>alert("pwned")</script>&<b>'
    with ThreadedFakeClamd(signature=signature) as server:
        enable_scanner(monkeypatch, ClamAVClient("127.0.0.1", server.port, timeout=5))
        response = post_upload(logged_in_client, "eicar.txt", eicar())
    assert response.status_code == 422
    assert ("Malware detected (Win.Test.&lt;script&gt;alert(&#34;pwned&#34;)&lt;/script&gt;&amp;&lt;b&gt;). "
            "The file was rejected.") in response.text
    assert "<script>alert(" not in response.text
    assert "&<b>" not in response.text


def test_upload_while_the_scanner_is_down_fails_closed_with_503(logged_in_client: TestClient,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    enable_scanner(monkeypatch, ClamAVClient("127.0.0.1", closed_port(), connect_timeout=0.3, timeout=1))
    before = stored_names()
    response = post_upload(logged_in_client, "notes.txt", b"hello")
    assert response.status_code == 503
    assert "The virus scanner is unavailable, please try again later." in response.text
    assert stored_names() == before


def test_upload_route_declares_a_20_per_minute_limit() -> None:
    limits = limiter._route_limits["app.routers.uploads.upload_file"]
    assert [str(limit.limit) for limit in limits] == ["20 per 1 minute"]


def test_twenty_first_upload_within_a_minute_is_rate_limited(logged_in_client: TestClient) -> None:
    token = get_csrf(logged_in_client, "/uploads")
    before = stored_names()
    responses = [post_upload(logged_in_client, f"n{i}.txt", b"tiny %d" % i, token=token) for i in range(21)]
    assert [r.status_code for r in responses] == [303] * 20 + [429]
    blocked = responses[-1]
    assert int(blocked.headers["retry-after"]) > 0
    assert "Too many requests" in blocked.text
    assert len(stored_names() - before) == 20  # the blocked upload was not stored


# ============================================================ live clamd (opt-in)
def _live_client() -> ClamAVClient:
    host, _, port = TEST_CLAMAV.rpartition(":")
    return ClamAVClient(host or "127.0.0.1", int(port), connect_timeout=10, timeout=60)


live = pytest.mark.skipif(not TEST_CLAMAV, reason="set TEST_CLAMAV=host:port to test against a real clamd")


@pytest.mark.clamav
@live
async def test_live_save_upload_rejects_malware_and_stores_clean_files(scanner: Any, dest: Path) -> None:
    scanner(_live_client())
    settings = make_settings()
    archive = io.BytesIO()  # in memory only
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("tools/eicar.com", eicar())
    for name, data in [("eicar.txt", eicar()), ("bundle.zip", archive.getvalue())]:
        with pytest.raises(UploadRejected) as excinfo:
            await save_upload(make_upload(data, name), settings=settings, destination=dest)
        assert excinfo.value.status_code == 422
        assert "eicar" in str(excinfo.value).lower()
    assert files_in(dest) == []
    stored = await save_upload(make_upload(PNG, "photo.png"), settings=settings, destination=dest)
    assert stored.scan_result == "clean"
    assert stored.path.read_bytes() == PNG


@pytest.mark.clamav
@live
def test_live_upload_route(logged_in_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    enable_scanner(monkeypatch, _live_client())
    before = stored_names()
    rejected = post_upload(logged_in_client, "eicar.txt", eicar())
    assert rejected.status_code == 422
    assert "Malware detected (" in rejected.text
    assert stored_names() == before
    name = unique_name("clean", "txt")
    assert post_upload(logged_in_client, name, b"quarterly numbers\n").status_code == 303
    page = logged_in_client.get("/uploads").text
    assert f"Uploaded {name} (clean)." in page
