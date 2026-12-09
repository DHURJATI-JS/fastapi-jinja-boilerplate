"""Automatic JS/CSS minification for every static folder.

Every ``.js`` / ``.mjs`` / ``.css`` file served from any static mount is minified on the
fly (rjsmin / rcssmin) into a cache directory and the minified copy is served instead of
the source. Nothing to configure, no build step:

* the cache key includes the source path, size and mtime, so editing a file produces a
  fresh minified copy on the next request (great with ``--reload``);
* files that are already minified (``*.min.js``, ``*.min.css``) are served untouched;
* known minifier pitfalls are guarded: JS with nested template literals is served as-is
  (rjsmin would corrupt it) and spaces inside quoted CSS ``url()`` are %20-encoded;
* ``python manage.py minify`` (and startup, when ``MINIFY_PREBUILD=true``) warms the
  cache for all static folders and removes stale entries;
* if minification ever fails, the original file is served (and the error logged).

Minifying happens inside ``StaticFiles.lookup_path`` which Starlette runs in a worker
thread, so the event loop is never blocked.

Wiring: ``create_app()`` (``app/main.py``) builds one :class:`AssetMinifier` when
``MINIFY_ENABLED`` is on, and ``app/core/static.py`` hands it to every
:class:`MinifiedStaticFiles` mount. The ``minify_js`` / ``minify_css`` template filters
(``app/core/templating.py``) use :func:`minify_js` / :func:`minify_css` from here.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import stat
import threading
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import rcssmin
import rjsmin
from starlette.responses import Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

logger = logging.getLogger(__name__)

#: Bump to invalidate every cached file after changing minifier options/libraries.
MINIFIER_VERSION = "2"
JS_SUFFIXES = (".js", ".mjs")
CSS_SUFFIXES = (".css",)
MINIFIABLE_SUFFIXES = JS_SUFFIXES + CSS_SUFFIXES


def is_minifiable(path: str | os.PathLike[str]) -> bool:
    """True for ``.js``/``.mjs``/``.css`` files that are not already minified (``*.min.*``)."""
    name = os.path.basename(os.fspath(path)).lower()
    if not name.endswith(MINIFIABLE_SUFFIXES):
        return False
    return ".min." not in name


# A "/" after one of these (or at the start) begins a regex literal, not a division.
_REGEX_AFTER_CHARS = frozenset("(,=:[!&|?{};+-*%<>~^")
_REGEX_AFTER_WORDS = frozenset({"return", "typeof", "case", "do", "else", "in", "of", "new", "delete",
                                "void", "throw", "yield", "await", "instanceof"})


def _regex_allowed(js: str, i: int) -> bool:
    """Is the ``/`` at ``js[i]`` the start of a regex literal (rather than a division)?"""
    j = i - 1
    while j >= 0 and js[j] in " \t\r\n":
        j -= 1
    if j < 0 or js[j] in _REGEX_AFTER_CHARS:
        return True
    # After a word, only keywords start a regex ("return /x/"); "total / 2" is a division.
    if js[j].isalnum() or js[j] in "_$":
        k = j
        while k >= 0 and (js[k].isalnum() or js[k] in "_$"):
            k -= 1
        return js[k + 1:j + 1] in _REGEX_AFTER_WORDS
    return False  # after ")", "]" or an identifier: division


def _skip_regex(js: str, i: int) -> int | None:
    """Index just after the regex literal that starts at ``js[i]`` (None if unterminated)."""
    n, i, in_class = len(js), i + 1, False
    while i < n:
        c = js[i]
        if c == "\\":
            i += 2
            continue
        if c == "\n":
            return None
        if in_class:
            in_class = c != "]"
        elif c == "[":
            in_class = True
        elif c == "/":
            i += 1
            while i < n and js[i].isalpha():  # flags
                i += 1
            return i
        i += 1
    return None


def has_nested_template_literal(js: str) -> bool:
    """True if a template literal occurs inside another template's ``${...}``.

    rjsmin 1.3 corrupts those (``${items.map(i => `<li>${i}</li>`)}`` loses whitespace and a
    ``//`` inside becomes a comment), so such files are served unminified. Strings, comments
    and regex literals are skipped so that a backtick inside them does not confuse the scan.
    Conservative: returns True when unsure - a false positive only means "not minified".
    """
    i, n = 0, len(js)
    depth: list[int] = []  # brace depth per open ${
    in_template = False  # inside the text part of a template literal
    while i < n:
        c = js[i]
        # Template text: look for the closing backtick or the next "${" (which switches to code).
        if in_template:
            if c == "\\":
                i += 2
                continue
            if c == "`":
                in_template = False
            elif c == "$" and js.startswith("{", i + 1):
                depth.append(0)
                in_template = False
                i += 2
                continue
            i += 1
            continue
        # Code from here on. Skip '...' and "..." strings: a backtick inside them is plain text.
        if c in "'\"":
            i += 1
            while i < n and js[i] != c and js[i] != "\n":
                i += 2 if js[i] == "\\" else 1
            if i >= n or js[i] != c:
                return True  # unterminated (e.g. a quote inside a regex literal): unsafe
            i += 1
            continue
        escaped = i > 0 and js[i - 1] == "\\"
        if c == "/" and not escaped and not js.startswith(("//", "/*"), i) and _regex_allowed(js, i):
            end = _skip_regex(js, i)
            if end is None:
                return True  # cannot tell where it ends: be safe
            i = end
            continue
        if not escaped and js.startswith("//", i):
            j = js.find("\n", i)
            i = n if j < 0 else j
            continue
        if not escaped and js.startswith("/*", i):
            j = js.find("*/", i + 2)
            if j < 0:
                return True
            i = j + 2
            continue
        # A backtick opens a template literal - a nested one when a ${ is still open. Braces
        # are counted so that the "}" closing the ${ goes back to the template text.
        if c == "`":
            if depth:
                return True
            in_template = True
        elif depth:
            if c == "{":
                depth[-1] += 1
            elif c == "}":
                if depth[-1] == 0:
                    depth.pop()
                    in_template = True
                else:
                    depth[-1] -= 1
        i += 1
    # Ending inside a template or an open ${ means the scan lost track somewhere: be safe.
    return in_template or bool(depth)


# url("...") or url('...'): group 1 = the quote character, group 2 = the URL.
_QUOTED_URL = re.compile(r"""url\(\s*(["'])(.*?)\1\s*\)""", re.IGNORECASE | re.DOTALL)


def _encode_url_spaces(match: re.Match[str]) -> str:
    """``re.sub`` callback for ``_QUOTED_URL``: spaces in the URL become ``%20`` (``data:`` URIs are kept)."""
    quote, inner = match.group(1), match.group(2)
    if " " not in inner or inner.lstrip().lower().startswith("data:"):
        return match.group(0)
    return f"url({quote}{inner.replace(' ', '%20')}{quote})"


def minify_js(source: str, *, keep_license_comments: bool = True) -> str:
    """Minify JavaScript with rjsmin (``keep_license_comments`` keeps ``/*! ... */`` comments).

    Source with nested template literals is returned unchanged.
    """
    if has_nested_template_literal(source):
        return source  # rjsmin would corrupt it
    return rjsmin.jsmin(source, keep_bang_comments=keep_license_comments)


def minify_css(source: str, *, keep_license_comments: bool = True) -> str:
    """Minify CSS with rcssmin (``keep_license_comments`` keeps ``/*! ... */`` comments)."""
    # rcssmin strips whitespace inside url(...) even when quoted: encode spaces first.
    source = _QUOTED_URL.sub(_encode_url_spaces, source)
    return rcssmin.cssmin(source, keep_bang_comments=keep_license_comments)


def minify_text(source: str, suffix: str, *, keep_license_comments: bool = True) -> str:
    """Minify by file suffix (``.js``/``.mjs``/``.css``); any other text is returned unchanged."""
    suffix = suffix.lower()
    if suffix in JS_SUFFIXES:
        return minify_js(source, keep_license_comments=keep_license_comments)
    if suffix in CSS_SUFFIXES:
        return minify_css(source, keep_license_comments=keep_license_comments)
    return source


#: Names written by the cache (``app.<20 hex>.js``) and its temp files. Cleanup only ever
#: deletes files matching this, so a mis-configured MINIFY_CACHE_DIR cannot lose user files.
_CACHE_FILE_RE = re.compile(r"^.+\.[0-9a-f]{20}\.(?:js|mjs|css)$|^\..+\.tmp$")

#: Temp files younger than this may belong to another worker that is writing right now
#: (every worker pre-builds at startup); only older ones are crash leftovers to delete.
_TMP_MAX_AGE_SECONDS = 300


def _in_use_tmp(path: Path) -> bool:
    """True for a temp file that another process may be about to rename into place."""
    if not path.name.endswith(".tmp"):
        return False
    try:
        return time.time() - path.stat().st_mtime < _TMP_MAX_AGE_SECONDS
    except OSError:
        return True  # already gone (renamed by its writer): nothing to delete


class MinificationFailed(Exception):
    """This exact file version already failed to minify (the original is served)."""


class AssetMinifier:
    """Minifies JS/CSS files into ``cache_dir`` and returns the cached path.

    One instance per app (``app.state.minifier``), shared by every static mount. Safe to use
    from several threads at once (static file lookups run in worker threads).
    """

    def __init__(self, cache_dir: Path, *, keep_license_comments: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.keep_license_comments = keep_license_comments
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        # Cache keys (= source path + size + mtime) that failed, so a broken file is not
        # re-read and re-logged on every request. Editing the file changes the key.
        self._failed: set[str] = set()

    # ----------------------------------------------------------------- paths
    def cache_path_for(self, source: Path, st: os.stat_result) -> Path:
        """Cache file for this exact version of ``source``: ``<stem>.<20 hex chars><suffix>``.

        The hash covers the path, mtime, size, options and ``MINIFIER_VERSION``, so any change
        produces a new file name (old ones are removed by :meth:`prebuild`).
        """
        fingerprint = "\0".join((
            os.path.normcase(str(Path(source).resolve())),  # normcase: Windows paths are case-insensitive
            str(st.st_mtime_ns),
            str(st.st_size),
            str(self.keep_license_comments),
            MINIFIER_VERSION,
        ))
        digest = hashlib.sha256(fingerprint.encode("utf-8", "surrogatepass")).hexdigest()[:20]
        stem = Path(source).name[: -len(Path(source).suffix)] or "asset"
        return self.cache_dir / f"{stem}.{digest}{Path(source).suffix.lower()}"

    def _lock_for(self, key: str) -> threading.Lock:
        """One lock per cache file: a file is never built twice at once, different files build in parallel."""
        with self._locks_guard:
            return self._locks.setdefault(key, threading.Lock())

    # ------------------------------------------------------------- minifying
    def get(self, source: Path | str, st: os.stat_result | None = None) -> Path:
        """Return the path of the minified copy of ``source`` (creating it if needed)."""
        source = Path(source)
        st = st or source.stat()
        target = self.cache_path_for(source, st)
        if target.is_file():
            return target
        if str(target) in self._failed:
            raise MinificationFailed(str(source))
        with self._lock_for(str(target)):
            if target.is_file():  # another thread built it while we waited
                return target
            try:
                self._build(source, target)
            except Exception:
                self._failed.add(str(target))
                raise
        return target

    def _build(self, source: Path, target: Path) -> None:
        """Minify ``source`` into ``target`` atomically, so no request ever serves a half-written file."""
        text = source.read_text(encoding="utf-8")
        minified = minify_text(text, source.suffix, keep_license_comments=self.keep_license_comments)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Write a temp file (unique per process + thread), then rename it into place in one step.
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(minified, encoding="utf-8", newline="")  # newline="": no \n -> \r\n on Windows
        try:
            os.replace(tmp, target)
        except PermissionError:
            # Windows: the target may be open by a concurrent response. The content is
            # identical (same cache key), so keeping the existing file is fine.
            tmp.unlink(missing_ok=True)
            if not target.is_file():
                raise
        logger.debug("minified %s -> %s (%d -> %d bytes)", source, target.name, len(text), len(minified))

    # -------------------------------------------------------------- prebuild
    def prebuild(self, directories: Iterable[Path], *, clean: bool = True) -> dict[str, Any]:
        """Minify every eligible file below ``directories``; optionally delete stale cache files.

        Runs at startup when ``MINIFY_PREBUILD`` is on (``lifespan`` in ``app/main.py``) and for
        ``python manage.py minify``. Returns counters for the log / command output.
        """
        built, failed, saved = 0, 0, 0
        expected: set[Path] = set()
        for directory in directories:
            directory = Path(directory)
            if not directory.is_dir():
                continue
            for root, dirs, files in os.walk(directory):
                # Skip hidden folders (.git...); changing dirs in place stops os.walk entering them.
                dirs[:] = [d for d in dirs if not d.startswith(".")]
                for name in files:
                    path = Path(root) / name
                    if not is_minifiable(path):
                        continue
                    try:
                        st = path.stat()
                        target = self.get(path, st)
                        expected.add(target.resolve())
                        built += 1
                        saved += max(0, st.st_size - target.stat().st_size)
                    except Exception:
                        failed += 1
                        logger.exception("could not minify %s", path)
        # Delete cache files no source file maps to any more (edited or deleted sources).
        removed = 0
        if clean and self.cache_dir.is_dir():
            for cached in self.cache_dir.iterdir():
                if (cached.is_file() and _CACHE_FILE_RE.match(cached.name)
                        and cached.resolve() not in expected and not _in_use_tmp(cached)):
                    try:
                        cached.unlink()
                        removed += 1
                    except OSError:
                        pass
        return {"files": built, "failed": failed, "bytes_saved": saved, "stale_removed": removed}


def _windows_alias(path: str) -> bool:
    """Windows-only path tricks: NTFS alternate data streams ("file.js:stream" would serve a
    hidden stream such as Zone.Identifier) and names ending in "." or " " (aliases)."""
    if ":" in path:
        return True
    parts = path.replace("\\", "/").split("/")
    return any(part.endswith((".", " ")) and part not in (".", "..") for part in parts)


class MinifiedStaticFiles(StaticFiles):
    """``StaticFiles`` that transparently serves minified JS/CSS and sets Cache-Control.

    ``app/core/static.py`` mounts one per static folder.
    """

    def __init__(self, *args: Any, minifier: AssetMinifier | None = None,
                 cache_control: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.minifier = minifier
        self.cache_control = cache_control

    def lookup_path(self, path: str) -> tuple[str, os.stat_result | None]:
        """Starlette hook (run in a worker thread): find the file for ``path``, swapping in the
        minified copy for JS/CSS. Returning ``("", None)`` makes Starlette answer 404."""
        if os.name == "nt" and _windows_alias(path):
            return "", None
        try:
            full_path, st = super().lookup_path(path)
        except (OSError, ValueError):
            # Windows raises WinError 123 for names > 255 chars or with <|*? - a 404, not a 500.
            return "", None
        if (self.minifier is not None and st is not None and stat.S_ISREG(st.st_mode)
                and is_minifiable(full_path)):
            try:
                target = self.minifier.get(Path(full_path), st)
                return str(target), target.stat()
            except MinificationFailed:
                pass  # already logged once for this version of the file
            except Exception:
                logger.exception("minification failed for %s; serving the original", full_path)
        return full_path, st

    def file_response(self, full_path: Any, stat_result: os.stat_result, scope: Scope,
                      status_code: int = 200) -> Response:
        """Starlette's file (or 304) response, plus ``Cache-Control`` from ``STATIC_CACHE_MAX_AGE``."""
        response = super().file_response(full_path, stat_result, scope, status_code)
        if self.cache_control and "cache-control" not in response.headers:
            response.headers["Cache-Control"] = self.cache_control
        return response
