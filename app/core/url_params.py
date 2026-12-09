"""Filter URL parameters before they are handed to templates.

``render()`` passes three views of the request's URL parameters to every template:

* ``args`` / ``query_params`` - the raw query string values, exactly as received.
* ``path_params`` - the raw path parameters, exactly as received.
* ``params`` - path + query parameters merged (path wins) and **filtered first**:

  1. keys must look like identifiers and pass the allow/block lists that come from the
     environment (``URL_PARAM_ALLOWLIST`` / ``URL_PARAM_BLOCKLIST`` in ``os.environ``);
  2. values are Unicode-normalised (NFKC), control/zero-width/bidi characters and NUL
     bytes are removed, HTML-significant characters are stripped (configurable) and
     the value is length capped;
  3. values that look like file-system paths are normalised with the operating
     system's path rules (``os.path``): drive letters / absolute roots / ``..`` segments
     are removed so the value can never point outside a base directory;
  4. script-capable URL schemes (``javascript:``, ``vbscript:``, ``data:``) are dropped.

Jinja2 autoescaping still applies on output - the filter is defence in depth, not a
replacement for escaping.

Used by ``base_context()`` in ``app/core/templating.py`` (``params``). :func:`safe_relative_path`
also cleans static asset paths (``app/core/static.py``) and :func:`is_safe_redirect` guards the
``next=`` redirect after login (``app/routers/auth.py``).
"""

from __future__ import annotations

import ntpath
import os
import posixpath
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from app.core.config import Settings, get_settings

# Accepted parameter names: 1-64 letters, digits and _ . - [ ] (e.g. "page", "filter.tag", "ids[]").
_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-\[\]]{1,64}$")
# C0/C1 controls (incl. NUL), zero-width chars, bidi overrides/isolates, BOM.
_INVISIBLE_RE = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
# Characters that can open an HTML tag or end a quoted attribute value.
_HTML_CHARS_RE = re.compile(r"[<>\"'`]")
# A Windows drive prefix such as "C:".
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
# URL schemes that can carry script when used in an href/src.
_SCRIPT_SCHEME_RE = re.compile(r"^\s*(javascript|vbscript|data)\s*:", re.IGNORECASE)


def safe_relative_path(value: str) -> str:
    """Normalise ``value`` with OS path rules into a path that cannot escape a base dir.

    >>> safe_relative_path("../../etc/passwd")
    'etc/passwd'
    >>> safe_relative_path(r"C:\\Windows\\..\\..\\boot.ini")
    'boot.ini'
    >>> safe_relative_path("css/./app.css")
    'css/app.css'
    """
    text = value.replace("\x00", "")
    # Treat both separators as separators on every OS (a Windows path sent to a Linux host
    # is still a traversal attempt).
    for sep in {os.sep, os.altsep or os.sep, "\\"}:
        text = text.replace(sep, "/")
    # Strip drive letters / UNC prefixes / absolute roots and resolve "..", repeating until
    # nothing changes: one pass can expose another drive ("/C:/x" -> "C:/x").
    while True:
        previous = text
        _drive, text = ntpath.splitdrive(text)  # Windows rules on every OS
        text = _DRIVE_RE.sub("", text)
        # Normalising against a virtual root resolves every ".." without climbing above it.
        text = posixpath.normpath("/" + text).lstrip("/")
        if text == previous:
            break
    # A ":" left inside a segment would still be a drive-relative path ("d:x") or an
    # NTFS alternate data stream ("file.txt:hidden") on Windows - never legitimate here.
    text = "/".join(part.replace(":", "") for part in text.split("/"))
    text = posixpath.normpath("/" + text).lstrip("/")
    return "" if text in (".", "") else text


def _looks_like_path(value: str) -> bool:
    """Does ``value`` look like a file path (backslash, drive letter, ``.``/``..`` segment or a
    leading ``/``)? Only such values are normalised, so text such as ``"1/2"`` is left alone."""
    if "\\" in value or _DRIVE_RE.match(value):
        return True
    if "/" not in value:
        return value == ".."
    segments = value.split("/")
    return ".." in segments or "." in segments or value.startswith("/")


@dataclass(frozen=True)
class ParamFilter:
    """Configurable URL parameter filter (built from settings / os.environ)."""

    max_length: int = 512
    max_count: int = 64
    allowlist: frozenset[str] = field(default_factory=frozenset)
    blocklist: frozenset[str] = field(default_factory=frozenset)
    strip_html: bool = True

    def __post_init__(self) -> None:
        # Keys are compared lower-cased: normalise lists given in any case. The dataclass is
        # frozen, so object.__setattr__ is the only way to replace a field here.
        object.__setattr__(self, "allowlist", frozenset(k.lower() for k in self.allowlist))
        object.__setattr__(self, "blocklist", frozenset(k.lower() for k in self.blocklist))

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> ParamFilter:
        """A filter configured by the ``URL_PARAM_*`` settings (``init_templates()`` builds one at startup)."""
        s = settings or get_settings()
        return cls(
            max_length=max(1, s.URL_PARAM_MAX_LENGTH),
            max_count=max(1, s.URL_PARAM_MAX_COUNT),
            allowlist=frozenset(k.lower() for k in s.URL_PARAM_ALLOWLIST),
            blocklist=frozenset(k.lower() for k in s.URL_PARAM_BLOCKLIST),
            strip_html=s.URL_PARAM_STRIP_HTML,
        )

    # ------------------------------------------------------------------ keys
    def clean_key(self, key: Any) -> str | None:
        """The key, NFKC-normalised, or ``None`` if it is malformed, blocked or not allow-listed."""
        # NFKC first, so look-alike characters (e.g. fullwidth letters) cannot slip past the blocklist.
        k = unicodedata.normalize("NFKC", str(key)).strip()
        if not _KEY_RE.match(k):
            return None
        lowered = k.lower()
        if lowered in self.blocklist:
            return None
        if self.allowlist and lowered not in self.allowlist:
            return None
        return k

    # ---------------------------------------------------------------- values
    def clean_value(self, value: Any) -> str:
        """One value, cleaned as in steps 2-4 of the module docstring (``""`` for script URLs)."""
        text = unicodedata.normalize("NFKC", str(value))
        # Line breaks and tabs become spaces (rather than being deleted below), so words stay apart.
        text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
        text = _INVISIBLE_RE.sub("", text)
        if _SCRIPT_SCHEME_RE.match(text):
            return ""
        if self.strip_html:
            text = _HTML_CHARS_RE.sub("", text)
        text = text.strip()
        if _looks_like_path(text):
            text = safe_relative_path(text)
        text = text[: self.max_length]
        # Checked again at the end: stripping/normalising above can re-assemble a scheme
        # ('"javascript:..."' or '../javascript:...' -> 'javascript:...').
        return "" if _SCRIPT_SCHEME_RE.match(text) else text

    # ------------------------------------------------------------------ apply
    def apply(self, *sources: Mapping[str, Any] | Iterable[tuple[str, Any]]) -> dict[str, str | list[str]]:
        """Merge ``sources`` (earlier wins) into a filtered ``{key: value | [values]}`` dict.

        A key repeated within one source (``?tag=a&tag=b``) becomes a list. At most
        ``max_count`` keys are kept, and at most ``max_count`` values per key.
        """
        result: dict[str, str | list[str]] = {}
        for source in sources:
            items = _multi_items(source)
            grouped: dict[str, list[str]] = {}
            for raw_key, raw_value in items:
                key = self.clean_key(raw_key)
                if key is None or key in result:
                    continue
                grouped.setdefault(key, []).append(self.clean_value(raw_value))
            for key, values in grouped.items():
                if len(result) >= self.max_count:
                    return result
                result[key] = values[0] if len(values) == 1 else values[: self.max_count]
        return result


def _multi_items(source: Any) -> list[tuple[str, Any]]:
    """``(key, value)`` pairs from QueryParams/FormData, a dict (a list value = a repeated key)
    or an iterable of pairs."""
    if hasattr(source, "multi_items"):  # starlette QueryParams / FormData
        return list(source.multi_items())
    if isinstance(source, Mapping):
        out: list[tuple[str, Any]] = []
        for key, value in source.items():
            if isinstance(value, (list, tuple)):
                out.extend((key, v) for v in value)
            else:
                out.append((key, value))
        return out
    return list(source)


def filter_url_params(request: Any, param_filter: ParamFilter | None = None) -> dict[str, str | list[str]]:
    """Filtered ``path_params`` + ``query_params`` of a Starlette/FastAPI request."""
    pf = param_filter or ParamFilter.from_settings()
    return pf.apply(getattr(request, "path_params", {}) or {}, getattr(request, "query_params", {}) or {})


def is_safe_redirect(target: str | None) -> bool:
    """True for same-site relative paths like ``/dashboard?x=1`` (blocks open redirects)."""
    if not target:
        return False
    target = target.strip()
    # Browsers read "\" as "/" and drop tabs/newlines, so "/\evil.example" or "/<tab>/evil.example"
    # would turn into "//evil.example" - a link to another site.
    if _INVISIBLE_RE.search(target) or "\\" in target:
        return False
    return target.startswith("/") and not target.startswith("//")
