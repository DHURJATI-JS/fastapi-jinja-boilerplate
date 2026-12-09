"""Small helpers in ``app/utils`` (URL redaction for logs/pages)."""

from __future__ import annotations

import pytest

from app.utils.urls import redact_url, url_host


@pytest.mark.parametrize(("url", "expected"), [
    ("postgresql+asyncpg://app:secret@db:5432/app", "postgresql+asyncpg://app:***@db:5432/app"),
    ("redis://:secret@127.0.0.1:6379/0", "redis://:***@127.0.0.1:6379/0"),
    ("redis://user@cache/0", "redis://user@cache/0"),
    ("http://[::1]:8080/v1", "http://[::1]:8080/v1"),  # nothing to hide: unchanged
    ("postgresql://u:p@[::1]:5432/x", "postgresql://u:***@[::1]:5432/x"),
    ("sqlite+aiosqlite:///./app.db", "sqlite+aiosqlite:///./app.db"),
    # Typos in the port must not crash `manage.py check` (and never echo the password).
    ("postgresql://u:secret@db:abc/x", "<invalid url>"),
    ("postgresql://u:secret@db:99999/x", "<invalid url>"),
    ("http://[::1/v1", "<invalid url>"),
])
def test_redact_url(url, expected):
    assert redact_url(url) == expected


@pytest.mark.parametrize(("url", "expected"), [
    ("http://user:secret@127.0.0.1:11434/v1", "127.0.0.1:11434"),
    ("https://api.openai.com/v1", "api.openai.com"),
    ("http://h:abc/v1", ""),  # a typo in LLM_BASE_URL must not turn the chat page into a 500
    ("http://h:99999/v1", ""),
    ("not a url", ""),
])
def test_url_host(url, expected):
    assert url_host(url) == expected
