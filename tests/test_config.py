"""Settings: ``.env`` -> ``os.environ`` -> typed ``Settings`` (``app/core/config.py``).

Every test builds its own ``Settings(...)`` from keyword arguments and/or a monkeypatched
environment; the cached global settings object is never modified.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from app.core import config
from app.core.config import APP_DIR, BASE_DIR, Settings, env, get_settings, load_env_file

# Keys in .env.example that only docker-compose reads (they are not Settings fields).
DOCKER_ONLY_KEYS = {"COMPOSE_PROJECT_NAME", "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB", "POSTGRES_PORT",
                    "REDIS_PORT", "APP_PORT", "INSTALL_ML", "FORWARDED_ALLOW_IPS_DOCKER"}
LONG_KEY = "k" * 32


@pytest.fixture
def scratch_env(monkeypatch):
    """Declare environment variable names a test may create; they are removed afterwards."""

    def _declare(*names: str) -> None:
        for name in names:
            monkeypatch.setenv(name, "placeholder")  # records the original state (absent) ...
            monkeypatch.delenv(name)  # ... so monkeypatch deletes whatever the test leaves behind

    return _declare


# ---------------------------------------------------------------- CSV lists
@pytest.mark.parametrize("field", config._CSV_FIELDS)
def test_every_csv_field_accepts_a_comma_separated_string(field):
    expected = ["a", "b", "c"]
    if field == "EXTRA_TEMPLATE_DIRS":  # folders are resolved against the project root
        expected = [str((BASE_DIR / name).resolve()) for name in expected]
    assert getattr(Settings(**{field: " a, b ,,c ,"}), field) == expected


def test_extra_template_dirs_keep_absolute_paths(tmp_path):
    assert [str(tmp_path)] == Settings(EXTRA_TEMPLATE_DIRS=str(tmp_path)).EXTRA_TEMPLATE_DIRS


@pytest.mark.parametrize(("raw", "expected"), [
    ('["x", "y,z"]', ["x", "y,z"]),  # JSON lists may contain commas inside items
    ("  [] ", []),
    ("", []),
    (None, []),
    ([], []),
    (["kept", "as list"], ["kept", "as list"]),
    ("single", ["single"]),
])
def test_csv_parsing_variants(raw, expected):
    origins = Settings(CORS_ORIGINS=raw).CORS_ORIGINS
    assert origins == expected


def test_csv_values_from_the_environment(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://a.example, https://b.example")
    monkeypatch.setenv("EXTRA_STATIC_DIRS", '["media", "dl=/files|D:\\\\shared"]')
    monkeypatch.setenv("ALLOWED_HOSTS", "example.com,www.example.com")
    settings = Settings()
    assert settings.CORS_ORIGINS == ["https://a.example", "https://b.example"]
    assert settings.EXTRA_STATIC_DIRS == ["media", "dl=/files|D:\\shared"]
    assert settings.ALLOWED_HOSTS == ["example.com", "www.example.com"]


def test_invalid_json_list_is_a_validation_error():
    with pytest.raises(ValidationError):
        Settings(ALLOWED_HOSTS="[not json")
    with pytest.raises(ValidationError):
        Settings(ALLOWED_HOSTS="[1, 2]")  # list[str]


# ---------------------------------------------------- empty values / booleans
@pytest.mark.parametrize(("key", "expected"), [
    ("PORT", 8000),
    ("ALLOWED_HOSTS", ["localhost", "127.0.0.1"]),
    ("APP_NAME", "FastAPI Jinja Boilerplate"),
    ("LOG_LEVEL", "INFO"),
    ("EXTRA_STATIC_DIRS", ["media"]),
    ("SECRET_KEY", None),
    ("DOCS_ENABLED", None),
    ("HSTS_ENABLED", None),
    ("SESSION_COOKIE", None),
    ("RATE_LIMIT_STORAGE_URI", None),
    ("BCRYPT_ROUNDS", 12),
])
def test_empty_environment_value_means_default(monkeypatch, key, expected):
    monkeypatch.setenv(key, "")  # "KEY=" in .env
    assert getattr(Settings(), key) == expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("1", True), ("true", True), ("TRUE", True), ("yes", True), ("on", True), ("y", True), ("t", True),
    ("0", False), ("false", False), ("no", False), ("off", False), ("n", False), ("f", False),
])
def test_bool_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv("DEBUG", raw)
    monkeypatch.setenv("CSRF_ENABLED", raw)
    settings = Settings()
    assert settings.DEBUG is expected
    assert settings.CSRF_ENABLED is expected


@pytest.mark.parametrize(("key", "raw"), [
    ("DEBUG", "maybe"), ("PORT", "eighty"), ("APP_ENV", "staging"), ("SESSION_SAME_SITE", "sometimes"),
    ("EMBEDDINGS_BACKEND", "gpu"), ("LLM_MAX_TOKENS_PARAM", "tokens"), ("MAX_UPLOAD_SIZE_MB", "lots"),
])
def test_invalid_values_are_rejected(monkeypatch, key, raw):
    monkeypatch.setenv(key, raw)
    with pytest.raises(ValidationError):
        Settings()


def test_precedence_kwargs_then_environment_then_defaults(monkeypatch):
    monkeypatch.setenv("PORT", "9001")
    assert Settings().PORT == 9001
    assert Settings(PORT=7000).PORT == 7000
    monkeypatch.delenv("PORT")
    assert Settings().PORT == 8000


def test_unrelated_variables_and_unknown_keys_are_ignored(monkeypatch):
    monkeypatch.setenv("FJB_TOTALLY_UNRELATED", "x")
    settings = Settings(NOT_A_SETTING="ignored")
    assert not hasattr(settings, "NOT_A_SETTING")


# ------------------------------------------------------------------- paths
@pytest.mark.parametrize("field", config._PATH_FIELDS)
def test_relative_paths_are_resolved_against_base_dir(field):
    value = getattr(Settings(**{field: "some/dir"}), field)
    assert value.is_absolute()
    assert value == (BASE_DIR / "some" / "dir").resolve()


def test_path_expansion_and_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("FJB_CFG_DIR", str(tmp_path))
    def upload_dir(raw: str) -> Path:
        return Settings(UPLOAD_DIR=raw).UPLOAD_DIR

    assert upload_dir(str(tmp_path / "abs")) == tmp_path / "abs"
    assert upload_dir("$FJB_CFG_DIR/up") == tmp_path / "up"
    assert upload_dir("~/fjb-up") == Path.home() / "fjb-up"
    cache_dir = Settings(MINIFY_CACHE_DIR="../outside").MINIFY_CACHE_DIR
    assert cache_dir == (BASE_DIR.parent / "outside").resolve()
    if sys.platform == "win32":
        assert upload_dir("%FJB_CFG_DIR%\\up") == tmp_path / "up"


def test_default_paths_point_into_the_project():
    settings = Settings()
    assert settings.TEMPLATES_DIR == APP_DIR / "templates"
    assert settings.STATIC_DIR == APP_DIR / "static"
    assert APP_DIR == BASE_DIR / "app"
    assert (BASE_DIR / "manage.py").is_file() and (APP_DIR / "main.py").is_file()


@pytest.mark.parametrize(("raw", "expected"), [
    ("assets/", "/assets"), ("/", "/static"), ("", "/static"), (" /x/y/ ", "/x/y"), ("static", "/static"),
    ("//", "/static"), ("/cdn/v1", "/cdn/v1"),
])
def test_static_url_is_normalised(raw, expected):
    static_url = Settings(STATIC_URL=raw).STATIC_URL
    assert static_url == expected


@pytest.mark.parametrize(("rounds", "ok"), [(3, False), (4, True), (12, True), (31, True), (32, False), (0, False)])
def test_bcrypt_rounds_bounds(rounds, ok):
    if ok:
        assert rounds == Settings(BCRYPT_ROUNDS=rounds).BCRYPT_ROUNDS
    else:
        with pytest.raises(ValidationError, match="BCRYPT_ROUNDS must be between 4 and 31"):
            Settings(BCRYPT_ROUNDS=rounds)


def test_log_level_is_upper_cased(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "debug")
    assert Settings().LOG_LEVEL == "DEBUG"


# -------------------------------------------------------------- production
@pytest.mark.parametrize("key", [None, "", " " * 40, "short", "x" * 31])
def test_production_requires_a_secret_key_of_32_chars(monkeypatch, key):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    kwargs = {} if key is None else {"SECRET_KEY": key}
    with pytest.raises(ValidationError, match="SECRET_KEY must be set"):
        Settings(APP_ENV="production", **kwargs)


def test_production_secret_key_from_the_environment(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("SECRET_KEY", "too-short")
    with pytest.raises(ValidationError):
        Settings()
    monkeypatch.setenv("SECRET_KEY", LONG_KEY)
    assert Settings(ALLOWED_HOSTS=["example.com"]).secret_key == LONG_KEY


def test_production_warnings(caplog):
    with caplog.at_level(logging.WARNING, logger="app.core.config"):
        Settings(APP_ENV="production", SECRET_KEY=LONG_KEY, DEBUG=True, ALLOWED_HOSTS=["example.com"])
    messages = " ".join(r.getMessage() for r in caplog.records)
    assert "DEBUG=true in production" in messages

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="app.core.config"):
        Settings(APP_ENV="production", SECRET_KEY=LONG_KEY, DEBUG=False, ALLOWED_HOSTS=["example.com"])
    assert not caplog.records


def test_wildcard_allowed_hosts_is_refused_in_production():
    # Host-header attacks (password-reset poisoning, cache poisoning) need a real allow-list.
    with pytest.raises(ValidationError, match=r"ALLOWED_HOSTS=\* is not allowed in production"):
        Settings(APP_ENV="production", SECRET_KEY=LONG_KEY, ALLOWED_HOSTS=["*"])
    assert Settings(APP_ENV="development", ALLOWED_HOSTS=["*"]).ALLOWED_HOSTS == ["*"]


def test_development_works_without_a_secret_key(monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    settings = Settings(APP_ENV="development")
    assert settings.SECRET_KEY is None
    ephemeral = settings.secret_key
    assert len(ephemeral) >= 32
    assert Settings(APP_ENV="development").secret_key == ephemeral  # stable for the process lifetime
    assert Settings(SECRET_KEY="explicit-key").secret_key == "explicit-key"
    assert "explicit-key" not in repr(Settings(SECRET_KEY="explicit-key"))  # SecretStr hides it


# ---------------------------------------------------------- derived values
def test_derived_values_in_development():
    settings = Settings(APP_ENV="development")
    assert not settings.is_production and not settings.is_test
    assert settings.docs_enabled is True
    assert settings.session_https_only is False
    assert settings.session_cookie_name == "session"
    assert settings.hsts_enabled is False


def test_derived_values_in_production():
    settings = Settings(APP_ENV="production", SECRET_KEY=LONG_KEY, ALLOWED_HOSTS=["example.com"])
    assert settings.is_production
    assert settings.docs_enabled is False
    assert settings.session_https_only is True
    assert settings.session_cookie_name == "__Host-session"  # pinned to the host over HTTPS
    assert settings.hsts_enabled is True


def test_explicit_values_override_the_environment_defaults():
    prod = Settings(APP_ENV="production", SECRET_KEY=LONG_KEY, ALLOWED_HOSTS=["example.com"],
                    DOCS_ENABLED=True, HSTS_ENABLED=False, SESSION_HTTPS_ONLY=False)
    assert prod.docs_enabled is True and prod.hsts_enabled is False
    assert prod.session_cookie_name == "session"
    assert Settings(SESSION_HTTPS_ONLY=True).session_cookie_name == "__Host-session"
    assert Settings(SESSION_COOKIE="sid", SESSION_HTTPS_ONLY=True).session_cookie_name == "sid"
    assert Settings(APP_ENV="test").is_test


def test_rate_limit_storage_uri():
    assert Settings(RATE_LIMIT_STORAGE_URI="memory://custom").rate_limit_storage_uri == "memory://custom"
    assert Settings(REDIS_ENABLED=True, REDIS_URL="redis://cache:6379/2").rate_limit_storage_uri == \
        "redis://cache:6379/2"
    assert Settings(REDIS_ENABLED=False).rate_limit_storage_uri == "memory://"
    assert Settings(REDIS_ENABLED=False, RATE_LIMIT_STORAGE_URI="  ").rate_limit_storage_uri == "memory://"


def test_size_and_database_helpers():
    settings = Settings(MAX_UPLOAD_SIZE_MB=25, MAX_REQUEST_SIZE_MB=26)
    assert settings.max_upload_bytes == 25 * 1024 * 1024
    assert settings.max_request_bytes == 26 * 1024 * 1024
    assert Settings(MAX_UPLOAD_SIZE_MB=0.5).max_upload_bytes == 524288
    assert Settings(DATABASE_URL="sqlite+aiosqlite:///x.db").is_sqlite
    assert not Settings(DATABASE_URL="postgresql+asyncpg://u:p@127.0.0.1/db").is_sqlite


# ---------------------------------------------------------------- env() helper
def test_env_helper_casts(monkeypatch, scratch_env):
    scratch_env("FJB_CFG_MISSING")
    monkeypatch.setenv("FJB_CFG_INT", "42")
    monkeypatch.setenv("FJB_CFG_FLOAT", "1.5")
    monkeypatch.setenv("FJB_CFG_LIST", " a, b,,c ")
    monkeypatch.setenv("FJB_CFG_TEXT", "hello")
    assert env("FJB_CFG_INT", 0, int) == 42
    assert env("FJB_CFG_FLOAT", 0.0, float) == 1.5
    assert env("FJB_CFG_LIST", [], list) == ["a", "b", "c"]
    assert env("FJB_CFG_TEXT") == "hello"
    assert env("FJB_CFG_INT", cast=lambda raw: raw * 2) == "4242"
    assert env("FJB_CFG_MISSING") is None
    assert env("FJB_CFG_MISSING", "fallback") == "fallback"
    assert env("FJB_CFG_MISSING", 5, int) == 5  # the default is returned as-is
    with pytest.raises(ValueError):
        env("FJB_CFG_TEXT", 0, int)


@pytest.mark.parametrize(("raw", "expected"), [
    ("1", True), ("true", True), (" Yes ", True), ("ON", True), ("y", True), ("t", True),
    ("0", False), ("false", False), ("no", False), ("", False), ("enabled", False),
])
def test_env_helper_booleans(monkeypatch, raw, expected):
    monkeypatch.setenv("FJB_CFG_BOOL", raw)
    assert env("FJB_CFG_BOOL", None, bool) is expected


# ------------------------------------------------------------- .env loading
def test_load_env_file_never_overrides_real_environment_variables(tmp_path, monkeypatch, scratch_env):
    scratch_env("FJB_CFG_NEW", "FJB_CFG_UNICODE", "FJB_CFG_QUOTED", "FJB_CFG_EXPORTED", "FJB_CFG_EMPTY")
    monkeypatch.setenv("FJB_CFG_REAL", "from-os")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment line\n"
        "FJB_CFG_REAL=from-file\n"
        "FJB_CFG_NEW=new value\n"
        "FJB_CFG_UNICODE=Zo\u00eb \u2713\n"
        'FJB_CFG_QUOTED="keeps # inside quotes"\n'
        "export FJB_CFG_EXPORTED=1\n"
        "FJB_CFG_EMPTY=\n",
        encoding="utf-8",
    )
    assert load_env_file(env_file) is True
    assert os.environ["FJB_CFG_REAL"] == "from-os"  # the real environment wins
    assert os.environ["FJB_CFG_NEW"] == "new value"
    assert os.environ["FJB_CFG_UNICODE"] == "Zo\u00eb \u2713"
    assert os.environ["FJB_CFG_QUOTED"] == "keeps # inside quotes"
    assert os.environ["FJB_CFG_EXPORTED"] == "1"
    assert os.environ["FJB_CFG_EMPTY"] == ""

    assert load_env_file(str(env_file), override=True) is True
    assert os.environ["FJB_CFG_REAL"] == "from-file"


def test_load_env_file_missing_file(tmp_path, scratch_env):
    assert load_env_file(tmp_path / "nope.env") is False
    assert load_env_file(tmp_path) is False  # a directory is not a file


def test_load_env_file_handles_a_utf8_bom(tmp_path, scratch_env):
    """Windows editors (and PowerShell 5.1 Out-File) may write a BOM before the first key."""
    scratch_env("FJB_CFG_BOM_FIRST", "FJB_CFG_BOM_SECOND")
    env_file = tmp_path / "bom.env"
    env_file.write_bytes("\ufeffFJB_CFG_BOM_FIRST=1\r\nFJB_CFG_BOM_SECOND=2\r\n".encode())
    assert load_env_file(env_file) is True
    assert os.environ["FJB_CFG_BOM_FIRST"] == "1"
    assert os.environ["FJB_CFG_BOM_SECOND"] == "2"


def test_env_file_values_reach_settings_but_real_env_wins(tmp_path, monkeypatch, scratch_env):
    scratch_env("APP_NAME", "CACHE_DEFAULT_TTL")
    monkeypatch.setenv("PORT", "9100")
    env_file = tmp_path / ".env"
    env_file.write_text("APP_NAME=From Dotenv\nPORT=9200\nCACHE_DEFAULT_TTL=33\n", encoding="utf-8")
    load_env_file(env_file)
    settings = Settings()
    assert settings.APP_NAME == "From Dotenv"
    assert settings.CACHE_DEFAULT_TTL == 33
    assert settings.PORT == 9100


def test_env_example_is_a_valid_configuration():
    values = dotenv_values(BASE_DIR / ".env.example")
    assert set(values) - set(Settings.model_fields) == DOCKER_ONLY_KEYS  # no typos in setting names
    settings = Settings(**{k: v for k, v in values.items() if v})
    assert settings.APP_ENV == "development"
    assert settings.EXTRA_STATIC_DIRS == ["media"]
    assert "password" in settings.URL_PARAM_BLOCKLIST
    assert settings.UPLOAD_DIR == BASE_DIR / "storage" / "uploads"  # private: never under a static folder
    # The example works in production too once SECRET_KEY is generated.
    production = Settings(**{**{k: v for k, v in values.items() if v}, "APP_ENV": "production",
                             "SECRET_KEY": LONG_KEY})
    assert production.is_production and production.hsts_enabled


# --------------------------------------------------------- global settings
def test_get_settings_is_cached_and_reflects_the_test_environment():
    assert get_settings() is get_settings()
    settings = get_settings()
    assert settings.is_test
    assert settings.REDIS_ENABLED is False
    env_file = config.ENV_FILE
    assert env_file == Path(os.environ["ENV_FILE"])  # the developer's .env is never read in tests


def test_empty_allowed_hosts_is_refused_in_production():
    with pytest.raises(ValidationError, match="ALLOWED_HOSTS is empty"):
        Settings(APP_ENV="production", SECRET_KEY=LONG_KEY, ALLOWED_HOSTS=[])


def test_several_workers_without_a_secret_key_warn_in_development(monkeypatch, caplog):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    with caplog.at_level(logging.WARNING, logger="app.core.config"):
        Settings(APP_ENV="development", WORKERS=1)
        assert "WORKERS" not in caplog.text
        Settings(APP_ENV="development", WORKERS=4)
    assert "SECRET_KEY is not set but WORKERS=4" in caplog.text
