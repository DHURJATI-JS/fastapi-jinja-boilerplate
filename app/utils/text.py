"""Small text/time helpers: :func:`slugify` (URL-friendly ASCII slugs) and :func:`utcnow`.

Also importable from the package: ``from app.utils import slugify``.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime

__all__ = ["slugify", "utcnow"]

_NON_WORD = re.compile(r"[^a-z0-9]+")  # runs of anything but lowercase ASCII letters and digits


def slugify(value: str, max_length: int = 80) -> str:
    """``"Héllo, Wörld!"`` -> ``"hello-world"`` (ASCII, lowercase, dash separated).

    Characters without an ASCII base letter (CJK, emoji, ...) are dropped, so the result can
    be empty: check it before using it as an identifier.
    """
    # NFKD splits "é" into "e" + a combining accent; encoding to ASCII with "ignore" drops the accent.
    ascii_text = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    return _NON_WORD.sub("-", ascii_text.lower()).strip("-")[:max_length].rstrip("-")  # no dash at either end


def utcnow() -> datetime:
    """Timezone-aware current UTC time (``datetime.utcnow()`` is naive and deprecated since 3.12)."""
    return datetime.now(UTC)
