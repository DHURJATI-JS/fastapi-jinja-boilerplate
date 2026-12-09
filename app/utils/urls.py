"""URL helpers that never leak credentials into pages or logs.

``redact_url`` is used by ``manage.py check``; ``url_host`` by the AI chat page (app/routers/ai.py).
"""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit

__all__ = ["redact_url", "url_host"]


def redact_url(url: str) -> str:
    """``postgresql+asyncpg://app:secret@db:5432/app`` -> ``postgresql+asyncpg://app:***@db:5432/app``.

    A URL that cannot be parsed comes back as ``"<invalid url>"``: echoing it could leak a password.
    """
    try:
        parts = urlsplit(url)
        port = parts.port  # raises ValueError for "host:abc" or "host:99999"
    except ValueError:
        return "<invalid url>"
    if parts.password is None and not parts.username:
        return url  # no user info: nothing to hide
    host = parts.hostname or ""
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    netloc = f"{parts.username or ''}:***@{host}" if parts.password is not None else f"{parts.username}@{host}"
    if port:
        netloc += f":{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def url_host(url: str) -> str:
    """Just ``host[:port]`` of a URL (no user name/password), for display."""
    try:
        parts = urlsplit(url)
        port = parts.port  # raises ValueError for "host:abc" or "host:99999"
    except ValueError:
        return ""
    host = parts.hostname or ""
    return f"{host}:{port}" if port else host
