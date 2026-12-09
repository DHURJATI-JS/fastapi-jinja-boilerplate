"""Application settings: ``.env`` file -> ``os.environ`` -> typed ``Settings``.

Precedence (highest first):

1. Real OS environment variables (``os.environ``) - e.g. set by Docker, systemd, CI.
2. Values from the project's ``.env`` file. They are loaded INTO ``os.environ`` by
   python-dotenv at import time, but never override a variable that is already set.
3. The defaults declared on :class:`Settings` below.

Because the ``.env`` file is copied into ``os.environ``, any module can also read raw
values with ``os.environ["KEY"]`` or the small :func:`env` helper; ``settings`` is the
typed, validated view of the same data and is what application code should prefer.

Use :func:`get_settings` to read the active settings. Every variable is documented in
``.env.example``. This module imports nothing from ``app``, so any module can import it
without creating an import cycle.
"""

from __future__ import annotations

import logging
import os
import secrets
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from dotenv import load_dotenv
from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

logger = logging.getLogger(__name__)

#: Project root (the folder that contains ``app/``, ``manage.py`` and ``.env``).
BASE_DIR: Path = Path(__file__).resolve().parents[2]
#: The ``app`` package directory.
APP_DIR: Path = BASE_DIR / "app"
#: The env file that is loaded into ``os.environ`` (override with the ENV_FILE variable).
ENV_FILE: Path = Path(os.environ.get("ENV_FILE") or (BASE_DIR / ".env"))

# Values that env(..., cast=bool) treats as true. Settings fields use pydantic's own bool parsing.
_TRUE = {"1", "true", "yes", "on", "y", "t"}


def load_env_file(path: Path | str = ENV_FILE, *, override: bool = False) -> bool:
    """Load ``KEY=value`` pairs from ``path`` into ``os.environ``.

    Existing environment variables win unless ``override`` is true. Returns True when
    the file existed and was read.
    """
    path = Path(path)
    if not path.is_file():
        return False
    return load_dotenv(path, override=override, encoding="utf-8")


# Load the .env file as early as possible so that os.environ is complete for everyone.
load_env_file()


def env(key: str, default: Any = None, cast: Callable[[str], Any] | type = str) -> Any:
    """Read a raw value from ``os.environ`` (``.env`` already merged in).

    ``cast`` may be ``str``, ``int``, ``float``, ``bool`` (``1/true/yes/on``), ``list``
    (comma separated) or any callable taking the raw string.

    >>> env("PORT", 8000, int)  # doctest: +SKIP
    """
    raw = os.environ.get(key)
    if raw is None:
        return default
    if cast is bool:
        return raw.strip().lower() in _TRUE
    if cast is list:
        return [part.strip() for part in raw.split(",") if part.strip()]
    return cast(raw)


#: A ``list[str]`` field that is written in the environment as a comma separated string
#: (``ALLOWED_HOSTS=localhost,127.0.0.1``) instead of JSON.
CSV = Annotated[list[str], NoDecode]

# Every field typed CSV must also be listed here: _split_csv turns "a,b" into a list only for
# these names, and an unlisted CSV field fails validation as soon as it is set in .env.
_CSV_FIELDS = (
    "ALLOWED_HOSTS",
    "CORS_ORIGINS",
    "CSRF_EXEMPT_PATHS",
    "CSRF_TRUSTED_ORIGINS",
    "CSP_EXTRA_IMG_SRC",
    "CSP_EXTRA_CONNECT_SRC",
    "CSP_EXTRA_FONT_SRC",
    "CSP_EXTRA_STYLE_SRC",
    "CSP_EXTRA_FRAME_SRC",
    "EXTRA_STATIC_DIRS",
    "EXTRA_TEMPLATE_DIRS",
    "URL_PARAM_ALLOWLIST",
    "URL_PARAM_BLOCKLIST",
    "ALLOWED_UPLOAD_EXTENSIONS",
    "AUTOLOAD_PACKAGES",
    "AUTOLOAD_EXCLUDE",
)

# Path fields made absolute by _resolve_path (relative values are relative to the project root).
_PATH_FIELDS = ("TEMPLATES_DIR", "STATIC_DIR", "MINIFY_CACHE_DIR", "UPLOAD_DIR")


class Settings(BaseSettings):
    """Typed settings. Every field can be set as an environment variable or in ``.env``.

    Application code reads the active instance with :func:`get_settings` (built from the
    environment, or the one given to ``create_app(settings)``) instead of creating its own.
    """

    # .env is already merged into os.environ above, so pydantic only reads os.environ.
    model_config = SettingsConfigDict(
        env_file=None,
        extra="ignore",  # unrelated variables (PATH, docker-compose keys...) are fine
        case_sensitive=False,  # Windows environment variables are case-insensitive anyway
        env_ignore_empty=True,  # "KEY=" in .env means "use the default"
        validate_default=True,
    )

    # ------------------------------------------------------------------ app
    APP_NAME: str = "FastAPI Jinja Boilerplate"
    APP_ENV: Literal["development", "production", "test"] = "development"
    DEBUG: bool = False
    SECRET_KEY: SecretStr | None = None
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    WORKERS: int = 1
    RELOAD: bool | None = None  # default: on in development when WORKERS == 1
    LOG_LEVEL: str = "INFO"
    DOCS_ENABLED: bool | None = None  # default: on outside production
    # Host names the app answers to. Loopback is always allowed too (health checks).
    ALLOWED_HOSTS: CSV = ["localhost", "127.0.0.1"]
    CORS_ORIGINS: CSV = []  # "*" disables credentialed CORS (cookies are never sent cross-site)
    FORWARDED_ALLOW_IPS: str = "127.0.0.1"

    # ------------------------------------------------------------- database
    # Use 127.0.0.1, not localhost: on Windows "localhost" adds ~2 s per new connection
    # (IPv6 ::1 is tried first). URL-encode special characters in the password with
    # urllib.parse.quote(password, safe="").
    DATABASE_URL: str = "postgresql+asyncpg://app:app@127.0.0.1:5432/app"
    DB_ECHO: bool = False
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_AUTO_CREATE: bool = False  # create missing tables at startup (dev convenience)

    # ---------------------------------------------------------------- redis
    REDIS_ENABLED: bool = True
    REDIS_URL: str = "redis://127.0.0.1:6379/0"
    CACHE_DEFAULT_TTL: int = 60
    # Namespace of every Redis key of this app (cache entries and rate-limit counters);
    # default: a slug of APP_NAME, so several apps can share one Redis.
    CACHE_KEY_PREFIX: str | None = None

    # ------------------------------------------------------ sessions & auth
    SESSION_COOKIE: str | None = None  # default: "__Host-session" on HTTPS, else "session"
    SESSION_MAX_AGE: int = 14 * 24 * 60 * 60
    SESSION_SAME_SITE: Literal["lax", "strict", "none"] = "lax"
    SESSION_HTTPS_ONLY: bool | None = None  # default: true in production
    BCRYPT_ROUNDS: int = 12
    PASSWORD_MIN_LENGTH: int = 8

    # ----------------------------------------------------------------- csrf
    CSRF_ENABLED: bool = True
    CSRF_HEADER_NAME: str = "X-CSRF-Token"
    CSRF_FIELD_NAME: str = "csrf_token"
    CSRF_EXEMPT_PATHS: CSV = []
    CSRF_TRUSTED_ORIGINS: CSV = []

    # ------------------------------------------------ security headers / csp
    SECURITY_HEADERS_ENABLED: bool = True
    CSP_ENABLED: bool = True
    CSP_REPORT_ONLY: bool = False
    CSP_REPORT_URI: str | None = None
    CSP_EXTRA_IMG_SRC: CSV = []
    CSP_EXTRA_CONNECT_SRC: CSV = []
    CSP_EXTRA_FONT_SRC: CSV = []
    CSP_EXTRA_STYLE_SRC: CSV = []
    CSP_EXTRA_FRAME_SRC: CSV = []
    HSTS_ENABLED: bool | None = None  # default: true in production
    HSTS_MAX_AGE: int = 63072000
    HSTS_PRELOAD: bool = False

    # --------------------------------------------------------- rate limiting
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_DEFAULT: str = "200/minute"
    RATE_LIMIT_STORAGE_URI: str | None = None  # default: REDIS_URL, or memory://
    RATE_LIMIT_LOGIN: str = "5/minute"  # per client IP
    RATE_LIMIT_LOGIN_ACCOUNT: str = "10/hour"  # per e-mail address, across all IPs

    # ------------------------------------------- templates / static / minify
    TEMPLATES_DIR: Path = APP_DIR / "templates"
    EXTRA_TEMPLATE_DIRS: CSV = []
    STATIC_DIR: Path = APP_DIR / "static"
    STATIC_URL: str = "/static"
    EXTRA_STATIC_DIRS: CSV = ["media"]
    STATIC_CACHE_MAX_AGE: int = 3600
    MINIFY_ENABLED: bool = True
    MINIFY_PREBUILD: bool = True
    MINIFY_CACHE_DIR: Path = BASE_DIR / ".cache" / "minified"
    MINIFY_KEEP_LICENSE_COMMENTS: bool = True

    # ----------------------------------------------------- url params filter
    URL_PARAM_MAX_LENGTH: int = 512
    URL_PARAM_MAX_COUNT: int = 64
    URL_PARAM_ALLOWLIST: CSV = []
    URL_PARAM_BLOCKLIST: CSV = ["password", "passwd", "secret", "token", "api_key", "csrf_token"]
    URL_PARAM_STRIP_HTML: bool = True

    # ------------------------------------------------------ uploads / clamav
    MAX_REQUEST_SIZE_MB: float = 26
    MAX_UPLOAD_SIZE_MB: float = 25
    # Private: outside every static folder, files are served by an authenticated route.
    UPLOAD_DIR: Path = BASE_DIR / "storage" / "uploads"
    UPLOAD_QUOTA_MB: float = 500  # total upload storage per user (0 = unlimited)
    ALLOWED_UPLOAD_EXTENSIONS: CSV = ["png", "jpg", "jpeg", "gif", "webp", "pdf", "txt", "csv", "zip"]
    CLAMAV_ENABLED: bool = True
    CLAMAV_HOST: str = "127.0.0.1"
    CLAMAV_PORT: int = 3310
    CLAMAV_UNIX_SOCKET: str | None = None
    CLAMAV_TIMEOUT: float = 60.0
    CLAMAV_MAX_STREAM_MB: float = 100  # keep equal to clamd StreamMaxLength (docker-compose.yml)
    CLAMAV_MAX_CONCURRENT_SCANS: int = 8  # per worker process (clamd MaxThreads defaults to 10)
    CLAMAV_FAIL_OPEN: bool = False  # True = accept files when the scanner is unreachable

    # ------------------------------------------------------------ embeddings
    EMBEDDINGS_ENABLED: bool = True
    EMBEDDINGS_BACKEND: Literal["local", "openai", "hash"] = "local"
    EMBEDDING_MODEL: str = "google/embeddinggemma-300m"
    EMBEDDING_REVISION: str | None = None  # optional git revision/commit of the model repo (reproducibility)
    EMBEDDING_DIM: int = 768
    EMBEDDING_DEVICE: str | None = None  # "cpu", "cuda", "mps" or empty for auto
    EMBEDDING_BATCH_SIZE: int = 16
    EMBEDDINGS_PRELOAD: bool = False
    HF_TOKEN: SecretStr | None = None

    # ----------------------------------------- openai-compatible llm gateway
    LLM_ENABLED: bool = True
    LLM_BASE_URL: str = "http://127.0.0.1:11434/v1"
    LLM_API_KEY: SecretStr | None = None
    LLM_MODEL: str = "gemma3"
    LLM_EMBEDDING_MODEL: str = "embeddinggemma"
    LLM_TIMEOUT: float = 120.0
    LLM_MAX_RETRIES: int = 1
    LLM_MAX_TOKENS: int = 1024
    LLM_MAX_TOKENS_PARAM: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    LLM_TEMPERATURE: float = 0.7
    LLM_SYSTEM_PROMPT: str = "You are a concise, helpful assistant."
    # Set by docker-compose for the app container (e.g. host.docker.internal): loopback URLs
    # such as an Ollama on the developer's machine are rewritten to reach the host.
    CONTAINER_HOST_GATEWAY: str | None = None

    # --------------------------------------------------------------- autoload
    AUTOLOAD_ENABLED: bool = True
    AUTOLOAD_PACKAGES: CSV = ["app.models", "app.services", "app.decorators", "app.schemas", "app.utils"]
    ROUTERS_PACKAGE: str = "app.routers"
    AUTOLOAD_EXCLUDE: CSV = []

    # ------------------------------------------------------------- validators
    @field_validator(*_CSV_FIELDS, mode="before")
    @classmethod
    def _split_csv(cls, value: Any) -> Any:
        """``"a, b,,c"`` -> ``["a", "b", "c"]`` for the fields in ``_CSV_FIELDS``."""
        if value is None:
            return []
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("["):  # also accept JSON lists
                import json

                return json.loads(text)
            return [part.strip() for part in text.split(",") if part.strip()]
        return value

    @field_validator(*_PATH_FIELDS, mode="after")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        """Expand ``~`` and ``$VARS``; a relative path is relative to the project root, not the CWD."""
        value = Path(os.path.expandvars(os.path.expanduser(str(value))))
        return value if value.is_absolute() else (BASE_DIR / value).resolve()

    @field_validator("EXTRA_TEMPLATE_DIRS", mode="after")
    @classmethod
    def _resolve_template_dirs(cls, value: list[str]) -> list[str]:
        # Relative to the project root (like every other path setting), not the CWD.
        out = []
        for entry in value:
            path = Path(os.path.expandvars(os.path.expanduser(entry)))
            out.append(str(path if path.is_absolute() else (BASE_DIR / path).resolve()))
        return out

    @field_validator("STATIC_URL", mode="after")
    @classmethod
    def _normalize_static_url(cls, value: str) -> str:
        """``"static/"`` -> ``"/static"``; an empty value or ``"/"`` falls back to ``/static``."""
        value = "/" + value.strip().strip("/")
        return value if value != "/" else "/static"

    @field_validator("BCRYPT_ROUNDS", mode="after")
    @classmethod
    def _check_rounds(cls, value: int) -> int:
        """bcrypt accepts a cost of 4-31; every +1 doubles the time one hash takes."""
        if not 4 <= value <= 31:
            raise ValueError("BCRYPT_ROUNDS must be between 4 and 31")
        return value

    @field_validator("LOG_LEVEL", mode="after")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        """``info`` -> ``INFO``: the logging module rejects lower-case level names."""
        return value.upper()

    @field_validator("HF_TOKEN", "LLM_API_KEY", "SECRET_KEY", "CSP_REPORT_URI", "CLAMAV_UNIX_SOCKET",
                     "EMBEDDING_DEVICE", "EMBEDDING_REVISION", "SESSION_COOKIE", "RATE_LIMIT_STORAGE_URI",
                     "CACHE_KEY_PREFIX", "CONTAINER_HOST_GATEWAY", mode="before")
    @classmethod
    def _empty_to_none(cls, value: Any) -> Any:
        # "KEY=" in .env means "not set", not "empty string".
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="after")
    def _production_checks(self) -> Settings:
        """Refuse to start in production with an unsafe setup (weak SECRET_KEY, no Host allow-list);
        warn about setups that misbehave in development."""
        if self.is_production:
            key = self.SECRET_KEY.get_secret_value() if self.SECRET_KEY else ""
            if len(key) < 32:
                raise ValueError("SECRET_KEY must be set to a random string of 32+ characters in production "
                                 "(run: python manage.py gen-secret)")
            if self.DEBUG:
                logger.warning("DEBUG=true in production: tracebacks and API docs may be exposed")
            if "*" in self.ALLOWED_HOSTS:
                raise ValueError("ALLOWED_HOSTS=* is not allowed in production: list your domain name(s)")
            if not self.ALLOWED_HOSTS:  # an empty list would switch the Host check off entirely
                raise ValueError("ALLOWED_HOSTS is empty: list your domain name(s) for production")
        elif not self.SECRET_KEY and self.WORKERS > 1:
            # Without SECRET_KEY every process invents its own key (see secret_key below), so a
            # session cookie signed by one worker is rejected by the next: random logouts/403s.
            logger.warning("SECRET_KEY is not set but WORKERS=%d: sessions and CSRF tokens will break "
                           "between workers - set SECRET_KEY (python manage.py gen-secret)", self.WORKERS)
        return self

    # ------------------------------------------------------- derived values
    # Several fields default to None, meaning "decide automatically" (DOCS_ENABLED,
    # SESSION_HTTPS_ONLY, SESSION_COOKIE, HSTS_ENABLED, RATE_LIMIT_STORAGE_URI, SECRET_KEY...).
    # The properties below resolve them: read settings.docs_enabled, not settings.DOCS_ENABLED.
    @property
    def is_production(self) -> bool:
        return self.APP_ENV == "production"

    @property
    def is_test(self) -> bool:
        return self.APP_ENV == "test"

    @property
    def docs_enabled(self) -> bool:
        return self.DOCS_ENABLED if self.DOCS_ENABLED is not None else not self.is_production

    @property
    def session_https_only(self) -> bool:
        return self.SESSION_HTTPS_ONLY if self.SESSION_HTTPS_ONLY is not None else self.is_production

    @property
    def session_cookie_name(self) -> str:
        if self.SESSION_COOKIE:
            return self.SESSION_COOKIE
        # The __Host- prefix pins the cookie to this exact host over HTTPS (no Domain, Path=/).
        return "__Host-session" if self.session_https_only else "session"

    @property
    def hsts_enabled(self) -> bool:
        return self.HSTS_ENABLED if self.HSTS_ENABLED is not None else self.is_production

    @property
    def rate_limit_storage_uri(self) -> str:
        if self.RATE_LIMIT_STORAGE_URI:
            return self.RATE_LIMIT_STORAGE_URI
        return self.REDIS_URL if self.REDIS_ENABLED else "memory://"

    @property
    def max_request_bytes(self) -> int:
        return int(self.MAX_REQUEST_SIZE_MB * 1024 * 1024)

    @property
    def max_upload_bytes(self) -> int:
        return int(self.MAX_UPLOAD_SIZE_MB * 1024 * 1024)

    @property
    def secret_key(self) -> str:
        """The secret key, or an ephemeral one in development (sessions reset on restart).

        Signs the session cookie (``SessionMiddleware`` in ``app/main.py``).
        """
        if self.SECRET_KEY and self.SECRET_KEY.get_secret_value():
            return self.SECRET_KEY.get_secret_value()
        return _ephemeral_secret()

    @property
    def is_sqlite(self) -> bool:
        return self.DATABASE_URL.startswith("sqlite")

    @property
    def llm_base_url(self) -> str:
        """LLM_BASE_URL, with 127.0.0.1/localhost mapped to the Docker host when in a container."""
        return _via_host_gateway(self.LLM_BASE_URL, self.CONTAINER_HOST_GATEWAY)

    @property
    def upload_quota_bytes(self) -> int:
        return int(self.UPLOAD_QUOTA_MB * 1024 * 1024)

    @property
    def cache_prefix(self) -> str:
        """Namespace for Redis keys of this app (two apps may share one Redis)."""
        import re

        raw = self.CACHE_KEY_PREFIX or self.APP_NAME
        return re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-") or "app"


def _via_host_gateway(url: str, gateway: str | None) -> str:
    """Inside a container "127.0.0.1" is the container itself; point loopback URLs at the
    Docker host instead. Hosted gateways (OpenAI, OpenRouter...) are left untouched."""
    if not gateway:
        return url
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(url)
    if parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        return url
    netloc = gateway + (f":{parts.port}" if parts.port else "")
    if parts.username:
        netloc = f"{parts.username}{':' + parts.password if parts.password else ''}@{netloc}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


@lru_cache(maxsize=1)
def _ephemeral_secret() -> str:
    """A random key made once per process and cached, so every request in this process uses
    the same key (and the warning is logged only once).

    Every worker process makes its own key, so a cookie signed by one worker is rejected by
    another: set SECRET_KEY whenever WORKERS > 1.
    """
    logger.warning("SECRET_KEY is not set: using a temporary key (sessions are lost on restart). "
                   "Run `python manage.py gen-secret` and put the value in .env")
    return secrets.token_urlsafe(48)


# Set by set_settings() (create_app(settings) calls it); None = use the environment.
_override: Settings | None = None


@lru_cache(maxsize=1)
def _env_settings() -> Settings:
    """Settings built from ``os.environ`` on first use, then cached for the process."""
    return Settings()


def get_settings() -> Settings:
    """The active settings: the object given to ``create_app(settings)``, else built from
    the environment once and cached (``get_settings.cache_clear()`` rebuilds it)."""
    return _override if _override is not None else _env_settings()


def set_settings(value: Settings | None) -> None:
    """Make ``value`` the settings every module sees (``None`` = back to the environment).

    Note: a few objects are built from settings at import time (the rate limiter, the
    embedding column dimension); configure those through the environment.
    """
    global _override
    _override = value


# Keeps the familiar lru_cache API: get_settings.cache_clear() makes the next call re-read
# os.environ (useful after changing environment variables, e.g. in tests).
get_settings.cache_clear = _env_settings.cache_clear  # type: ignore[attr-defined]


# Snapshot taken at import time. It does NOT follow set_settings() / create_app(settings):
# code that must see the active settings calls get_settings() instead.
settings: Settings = get_settings()
