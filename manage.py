#!/usr/bin/env python
"""Project command line.  Run ``python manage.py --help`` for the list of commands.

    python manage.py run                     # web server (reloads on code changes in development)
    python manage.py init-db                 # CREATE EXTENSION vector + migrations
    python manage.py db revision -m "msg"    # autogenerate a migration
    python manage.py minify                  # pre-build minified JS/CSS
    python manage.py add-static assets       # create + mount another static folder
    python manage.py new router blog         # scaffold a router (auto-included)
    python manage.py check                   # are Postgres/Redis/ClamAV/LLM reachable?
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import getpass
import keyword
import os
import re
import secrets
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # imported for type hints only: app.* is imported inside the commands
    from app.core.static import StaticFolder

# How this file is organised:
#   * helpers         small shared functions (.env writing, Alembic config, DB error hints, port probing)
#   * commands        one ``cmd_<name>(args)`` function per sub-command: ``init-env`` runs cmd_init_env()
#   * build_parser()  declares every sub-command with its options and binds it to its cmd_* function
# To add a command: write ``def cmd_foo(args: argparse.Namespace) -> None`` and register it in
# build_parser() with ``sub.add_parser("foo", help=...).set_defaults(func=cmd_foo)``.
#
# ``app.*`` modules are imported inside the functions, never up here: importing the settings reads and
# validates .env, so a top-level import would make every command, even gen-secret and init-env, fail on
# an invalid configuration (e.g. APP_ENV=production without SECRET_KEY). It also keeps --help fast.
#
# install.sh, scripts/install.ps1, run.sh, run.bat, docker-compose.yml, the Dockerfile, the Makefile and
# CI call these commands: keep their names, options and exit codes stable.

BASE_DIR = Path(__file__).resolve().parent
# The folder the command was started from: ``scan FILE`` resolves a relative FILE from here.
INVOCATION_DIR = Path.cwd()
# Work from the project root wherever manage.py is started from: ``import app`` finds this project's
# package, and relative settings paths (a relative ENV_FILE, add-static --path...) are resolved
# inside the project.
sys.path.insert(0, str(BASE_DIR))
os.chdir(BASE_DIR)

if sys.platform == "win32":  # make Unicode output safe on legacy Windows consoles
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]


# ----------------------------------------------------------------- helpers
def _settings():
    """The app settings (.env + environment variables), imported lazily: see the note at the top."""
    from app.core.config import get_settings

    return get_settings()


def _env_path() -> Path:
    """The .env file the app reads (``ENV_FILE`` overrides the default ``<project>/.env``).

    Same rule as ``app.core.config.ENV_FILE``, repeated here so init-env / env-set never import the settings.
    """
    return Path(os.environ.get("ENV_FILE") or (BASE_DIR / ".env"))


def _write_private(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` readable by the owner only (it holds secrets)."""
    # 0o600 = read/write for the owner, nothing for group/others. Given to os.open(), it is applied
    # the moment a new file is created, so the secrets are never readable by other users, even briefly.
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    # encoding="utf-8" writes no BOM; newline="\n" keeps LF line endings on Windows too.
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o600)  # also for an existing file (no effect on Windows ACLs)


def _set_env_value(key: str, value: str) -> Path:
    """Set ``key=value`` in .env (created owner-only if missing), keeping every other line; return its path.

    Used by ``env-set`` and ``add-static``.
    """
    from dotenv import set_key

    env_path = _env_path()
    if not env_path.exists():
        _write_private(env_path, "")
    # quote_mode="auto" single-quotes any value that is not purely alphanumeric, so spaces, "#",
    # quotes... read back intact.
    set_key(str(env_path), key, value, quote_mode="auto")
    # set_key() swaps in a rewritten temporary copy of the file: make sure the result is still owner-only.
    with contextlib.suppress(OSError):
        os.chmod(env_path, 0o600)
    return env_path


def _alembic_config():
    """Alembic's settings: alembic.ini plus an absolute path to migrations/.

    The database URL is not in alembic.ini: migrations/env.py takes DATABASE_URL from the app settings.
    """
    from alembic.config import Config

    cfg = Config(str(BASE_DIR / "alembic.ini"))
    cfg.set_main_option("script_location", str(BASE_DIR / "migrations"))
    return cfg


def _ok(msg: str) -> None:
    print(f"  [ok] {msg}")


def _warn(msg: str) -> None:
    print(f"  [!!] {msg}")


# ---------------------------------------------------------------- commands
def cmd_run(args: argparse.Namespace) -> None:
    """Start the web server (uvicorn serving ``app.main:app``); it runs until Ctrl+C.

    Used in development (run.sh / run.bat) and in production (the Docker image runs
    ``run --host 0.0.0.0 --port 8000 --no-reload``). The options override HOST / PORT / WORKERS /
    RELOAD from .env. Auto-reload restarts the server when a ``.py`` file under app/ changes; it is on
    by default in development with 1 worker. .env is read only at start: restart after editing it.
    """
    import uvicorn

    s = _settings()
    workers = args.workers or s.WORKERS
    # --reload/--no-reload > RELOAD in .env > default: reload in development with 1 worker.
    if args.reload is not None:
        reload = args.reload
    elif s.RELOAD is not None:
        reload = s.RELOAD
    else:
        reload = not s.is_production and workers == 1
    if reload and workers > 1:
        print("Auto-reload cannot be combined with several workers: using 1 worker "
              "(set RELOAD=false or pass --no-reload to run WORKERS processes)")
        workers = 1
    if sys.platform == "win32" and (reload or workers > 1):
        # uvicorn restarts/stops worker processes with CTRL_C_EVENT; make sure this process
        # tree has Ctrl+C enabled (it is disabled when launched from some IDEs/services).
        import ctypes

        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    uvicorn.run(
        # An import string, not the app object: reload and workers import the app again in new processes.
        "app.main:app",
        host=args.host or s.HOST,
        port=args.port if args.port is not None else s.PORT,
        reload=reload,
        # Watch only app/; by default uvicorn would watch the whole project folder, .venv/ included.
        reload_dirs=[str(BASE_DIR / "app")] if reload else None,
        workers=None if reload else workers,
        # Trust X-Forwarded-For / X-Forwarded-Proto only from FORWARDED_ALLOW_IPS (your reverse proxy),
        # so rate limits and logs see the real client IP.
        proxy_headers=True,
        forwarded_allow_ips=s.FORWARDED_ALLOW_IPS,
        log_level=s.LOG_LEVEL.lower(),
        # No "server: uvicorn" response header: do not advertise the server software.
        server_header=False,
    )


def cmd_init_db(args: argparse.Namespace) -> None:
    """Prepare the database: pgvector extension + Alembic migrations (or create_all).

    Run it after installing, after pulling new migrations and on every deploy (the Docker ``app``
    service runs it before the server starts). Safe to repeat: applied migrations are skipped.
    Changes the database only. ``--create-all`` creates the tables straight from the models instead
    of running the migrations, then records them as migrated.
    """
    import sqlalchemy as sa
    from alembic import command
    from sqlalchemy.exc import DBAPIError

    from app.db.init_db import create_all, ensure_extensions
    from app.db.session import dispose_engine, init_engine

    s = _settings()

    # Step 1 (async): enable pgvector, run create_all if asked, and list the tables that already exist.
    async def _prepare() -> set[str]:
        engine = init_engine(s)
        try:
            async with engine.begin() as conn:
                await ensure_extensions(conn)  # PostgreSQL only; needs a superuser the first time
            if args.create_all:
                await create_all(engine)
            async with engine.connect() as conn:
                return await conn.run_sync(lambda sync_conn: set(sa.inspect(sync_conn).get_table_names()))
        finally:
            await dispose_engine()

    try:
        tables = asyncio.run(_prepare())
    except (OSError, DBAPIError) as exc:
        # Server down / unknown host (OSError) or refused by PostgreSQL (DBAPIError): print a short
        # message with the password masked and a hint, instead of a traceback.
        sys.exit(f"Cannot use the database at {_redact(s.DATABASE_URL)}: {exc}\n{_db_error_hint(exc)}")
    # Step 2: Alembic. It runs outside asyncio.run() above because migrations/env.py starts its own
    # event loop, and event loops cannot be nested.
    cfg = _alembic_config()
    if args.create_all:
        command.stamp(cfg, "head")  # so later `init-db` / `db upgrade` do not re-create tables
        print("Tables created with metadata.create_all and marked as migrated (alembic stamp head).")
        return
    if "alembic_version" not in tables and "users" in tables:
        # Created earlier by DB_AUTO_CREATE / --create-all: adopt it instead of failing
        # with "table already exists". The "users" table is the sign that the schema exists;
        # stamping assumes it matches the newest migration.
        print("Existing tables without migration history found: marking them as migrated (stamp head).")
        command.stamp(cfg, "head")
    command.upgrade(cfg, "head")
    print("Database is up to date (alembic upgrade head).")


def _redact(url: str) -> str:
    """``url`` with its password replaced by ``***``, safe to print (CI logs, screen sharing...)."""
    from app.utils.urls import redact_url

    return redact_url(url)


# PostgreSQL error codes (SQLSTATE) of connection errors that retrying will never fix:
# 28P01 invalid_password, 28000 invalid_authorization_specification (e.g. the role does not exist),
# 3D000 invalid_catalog_name (the database named in DATABASE_URL does not exist).
_FATAL_SQLSTATES = {"28P01": "wrong password", "28000": "user not allowed", "3D000": "database does not exist"}


def _db_error_kind(exc: BaseException) -> str | None:
    """'wrong password' / ... for errors that waiting will never fix, else None.

    SQLAlchemy wraps the driver's exception (``.orig``, ``.driver_exception``, ``__cause__``), so every
    exception in the chain is checked for a PostgreSQL error code (asyncpg ``sqlstate``, psycopg2
    ``pgcode``) or a known asyncpg exception class name.
    """
    # Follow __cause__ / __context__ links; ``seen`` stops a cyclic chain from looping forever.
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for candidate in (current, getattr(current, "orig", None), getattr(current, "driver_exception", None)):
            code = getattr(candidate, "sqlstate", None) or getattr(candidate, "pgcode", None)
            if code in _FATAL_SQLSTATES:
                return _FATAL_SQLSTATES[code]
            name = type(candidate).__name__
            if name == "InvalidPasswordError":
                return "wrong password"
            if name == "InvalidAuthorizationSpecificationError":
                return "user not allowed"
            if name == "InvalidCatalogNameError":
                return "database does not exist"
        current = current.__cause__ or current.__context__
    return None


def _db_error_hint(exc: BaseException) -> str:
    """One line of advice printed under a database connection error (init-db, wait-services)."""
    kind = _db_error_kind(exc)
    if kind == "wrong password":
        return ("The password in DATABASE_URL does not match the database. PostgreSQL keeps the password it was "
                "first created with: restore the old POSTGRES_PASSWORD/DATABASE_URL in .env, or recreate the "
                "database volume with `docker compose down -v` (DELETES ALL DATA) and run the installer again.")
    if kind == "database does not exist":
        return "Create the database (or fix the name at the end of DATABASE_URL)."
    if kind == "user not allowed":
        return ("The database user in DATABASE_URL does not exist or may not connect. The Docker database "
                "creates POSTGRES_USER only when its volume is first initialised: use that user name in "
                "DATABASE_URL, or recreate the volume with `docker compose down -v` (DELETES ALL DATA).")
    # Anything else (server down, wrong host/port...) gets the generic hint.
    return "Start it with `docker compose up -d db` (or fix DATABASE_URL in .env)."


def cmd_db(args: argparse.Namespace) -> None:
    """Run an Alembic command: ``python manage.py db <action> [revision] [-m MESSAGE] [--empty]``.

    * ``upgrade [rev]``: apply migrations up to ``rev`` (default ``head``, the newest)
    * ``downgrade [rev]``: undo migrations (default ``-1``: only the last one)
    * ``revision -m "msg"``: write a new file in migrations/versions/, autogenerated by comparing the
      models with the database, which must be running and up to date (``--empty``: a blank file to fill
      in by hand). Review the file before committing it: autogenerate does not detect everything.
    * ``current`` / ``history``: show the database's revision / the list of migrations
    * ``stamp [rev]``: record ``rev`` (default ``head``) as applied WITHOUT running anything

    upgrade, downgrade and stamp change the database; revision only writes a file.
    """
    from alembic import command

    cfg = _alembic_config()
    if args.action == "upgrade":
        command.upgrade(cfg, args.revision or "head")
    elif args.action == "downgrade":
        command.downgrade(cfg, args.revision or "-1")
    elif args.action == "revision":
        command.revision(cfg, message=args.message or "change", autogenerate=not args.empty)
    elif args.action == "current":
        command.current(cfg, verbose=True)
    elif args.action == "history":
        command.history(cfg, verbose=False)
    elif args.action == "stamp":
        command.stamp(cfg, args.revision or "head")


def cmd_minify(args: argparse.Namespace) -> None:
    """Minify every .js / .mjs / .css file of every static folder into MINIFY_CACHE_DIR.

    Optional: the server also minifies files on first request (and at startup when
    MINIFY_PREBUILD=true). Use it to warm the cache before a deploy or to see the savings.
    Writes only to the cache folder (source files are never modified) and deletes stale cache
    files unless ``--no-clean`` is given.
    """
    from app.core.minify import AssetMinifier
    from app.core.static import StaticRegistry, parse_static_spec

    s = _settings()
    # Resolve folders exactly like the server does (~, $VARS, relative to the project).
    # create=False: a folder that does not exist is skipped, not created.
    registry = StaticRegistry()
    registry.register("static", s.STATIC_DIR, s.STATIC_URL, create=False)
    for spec in s.EXTRA_STATIC_DIRS:
        name, url, path = parse_static_spec(spec)
        registry.register(name, path, url, create=False)
    folders = [folder.directory for folder in registry]
    stats = AssetMinifier(s.MINIFY_CACHE_DIR, keep_license_comments=s.MINIFY_KEEP_LICENSE_COMMENTS).prebuild(
        folders, clean=not args.no_clean)
    print(f"Minified {stats['files']} file(s), saved {stats['bytes_saved']} bytes, "
          f"{stats['failed']} failed, {stats['stale_removed']} stale cache file(s) removed.")
    print(f"Cache: {s.MINIFY_CACHE_DIR}")


def cmd_add_static(args: argparse.Namespace) -> None:
    """Create another PUBLIC static folder and register it in EXTRA_STATIC_DIRS in .env.

    ``add-static downloads --url /files`` creates ``<project>/downloads``, served at ``/files``
    (defaults: URL ``/<name>``, folder ``<project>/<name>``; ``--path`` may point anywhere).
    Anyone can download its files without logging in. Restart the server to start serving it.
    """
    from app.core.static import StaticRegistry, normalize_url_prefix, parse_static_spec

    s = _settings()
    name = args.name
    # EXTRA_STATIC_DIRS is one comma-separated list of "name[=url][|path]" entries (app/core/static.py).
    for label, value in (("--url", args.url), ("--path", args.path)):
        if value and any(ch in value for ch in ",|="):
            sys.exit(f"{label} must not contain ',', '|' or '=' (they separate EXTRA_STATIC_DIRS entries)")
    # Everything is validated before anything is created or written; problems end with one clear line.
    try:
        url = normalize_url_prefix(args.url) if args.url else None
        # A throw-away registry holding the folders that already exist: register() for the new folder
        # raises ValueError on a bad or duplicate name or a clashing URL prefix.
        registry = StaticRegistry()
        registry.register("static", s.STATIC_DIR, s.STATIC_URL, create=False)
        for existing in s.EXTRA_STATIC_DIRS:
            ename, eurl, epath = parse_static_spec(existing)
            registry.register(ename, epath, eurl, create=False)
        folder = registry.register(name, args.path, url, create=False)
        # A page under the same URL prefix (e.g. a folder named "auth") would stop the server starting.
        _check_page_routes(folder)
    except ValueError as exc:
        sys.exit(f"Cannot add the static folder: {exc}")
    spec = name + (f"={url}" if url else "") + (f"|{args.path}" if args.path else "")
    folder.directory.mkdir(parents=True, exist_ok=True)
    # Append to the current list (from .env, the environment or the default "media").
    _set_env_value("EXTRA_STATIC_DIRS", ",".join([*s.EXTRA_STATIC_DIRS, spec]))
    print(f"Created {folder.directory} - it will be served at {folder.url}/ after a restart.")
    # Four braces in an f-string print two: the output shows the Jinja syntax {{ ... }}.
    print(f"Templates: {{{{ static_urls.{name} }}}} -> {folder.url}   "
          f"{{{{ static('file.png', folder='{name}') }}}}")


def _check_page_routes(folder: StaticFolder) -> None:
    """``ValueError`` when a page route lives under ``folder.url`` (setup_static would refuse to start).

    Builds the app (routers are discovered exactly as at startup) without running its lifespan:
    no database or other service is contacted.
    """
    from app.core.static import StaticRegistry, _check_route_collisions
    from app.main import create_app

    only_new = StaticRegistry()
    only_new.register(folder.name, folder.directory, folder.url, create=False)
    _check_route_collisions(create_app(_settings()), only_new)


# Templates for ``python manage.py new <kind> <name>``: kind -> (file to create, its content).
# Both are filled in with str.format(): {name} "blog_post", {title} "Blog Post", {cls} "BlogPost",
# {url} "blog-post". Literal braces in the generated code are therefore doubled ({{ and }}).
_SCAFFOLDS = {
    "router": ("app/routers/{name}.py", '''"""{title} pages - auto-included, nothing to register."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from app.core.templating import render

router = APIRouter(prefix="/{url}", tags=["{name}"])


@router.get("", response_class=HTMLResponse, name="{name}_index")
async def index() -> HTMLResponse:
    return render("{name}/index.html", {{"title": "{title}"}})
'''),
    "service": ("app/services/{name}.py", '''"""{title} service - importable as `from app.services import ...`."""

from __future__ import annotations

__all__ = ["{name}_hello"]


async def {name}_hello(name: str = "world") -> str:
    return f"Hello, {{name}} from the {name} service"
'''),
    # "<name>_decorator.py", not "<name>.py": a module named like its function would make
    # `from app.decorators import <name>` return the module instead of the decorator.
    "decorator": ("app/decorators/{name}_decorator.py", '''"""`@{name}` decorator.

Importable as `from app.decorators import {name}` (auto-exported).
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any

__all__ = ["{name}"]


def {name}(fn: Callable[..., Any]) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            # before
            result = await fn(*args, **kwargs)
            # after
            return result

        return async_wrapper

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return fn(*args, **kwargs)

    return wrapper
'''),
    "model": ("app/models/{name}.py", '''"""{title} model - picked up by create_all and Alembic autogenerate."""

from __future__ import annotations

from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin

__all__ = ["{cls}"]


class {cls}(TimestampMixin, Base):
    __tablename__ = "{name}s"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
'''),
    "schema": ("app/schemas/{name}.py", '''"""{title} schemas - importable as `from app.schemas import {cls}In`."""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["{cls}In", "{cls}Out"]


class {cls}In(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class {cls}Out({cls}In):
    id: int
'''),
}

# The page created with a new router (app/templates/<name>/index.html), also filled in with
# str.format(): {{% ... %}} and {{{{ title }}}} come out as the Jinja tags {% ... %} and {{ title }}.
_ROUTER_TEMPLATE = '''{{% extends "base.html" %}}

{{% block content %}}
<section class="card">
  <h1>{{{{ title }}}}</h1>
  <p class="muted">Edit app/templates/{name}/index.html and app/routers/{name}.py.</p>
</section>
{{% endblock %}}
'''


def cmd_new(args: argparse.Namespace) -> None:
    """Scaffold a module: ``python manage.py new <router|service|decorator|model|schema> <name>``.

    Creates one file under app/ (plus app/templates/<name>/index.html for a router) and never
    overwrites anything. Nothing needs registering: routers are included and the other modules are
    importable from their package automatically (app/core/autoload.py). A new model still needs a
    migration: the command prints the next steps.
    """
    name = args.name.strip().lower().replace("-", "_")
    # The name becomes a module (file) name, so it must be a lowercase Python identifier and not a
    # keyword ("class.py" could never be imported).
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", name) or keyword.iskeyword(name):
        sys.exit(f"Invalid name {args.name!r}: use lowercase letters, digits and _")
    path_tpl, code_tpl = _SCAFFOLDS[args.kind]
    title = name.replace("_", " ").title()
    # e.g. "blog_post" -> title "Blog Post", cls "BlogPost" (class names), url "blog-post" (URL prefix).
    values = {"name": name, "title": title, "cls": title.replace(" ", ""), "url": name.replace("_", "-")}
    target = BASE_DIR / path_tpl.format(**values)
    if target.exists():
        sys.exit(f"{target.relative_to(BASE_DIR)} already exists")
    if target.with_suffix("").is_dir():
        # A package with the same name wins over the module: the new file would never load.
        sys.exit(f"{target.with_suffix('').relative_to(BASE_DIR)}/ already exists as a package; choose another name")
    target.write_text(code_tpl.format(**values), encoding="utf-8")
    print(f"Created {target.relative_to(BASE_DIR)}")
    if args.kind == "router":
        page = BASE_DIR / "app" / "templates" / name / "index.html"
        page.parent.mkdir(parents=True, exist_ok=True)
        if not page.exists():
            page.write_text(_ROUTER_TEMPLATE.format(name=name), encoding="utf-8")
            print(f"Created {page.relative_to(BASE_DIR)}")
        print(f"Restart the server and open /{values['url']} - no registration needed.")
    elif args.kind == "model":
        print('Now run: python manage.py db revision -m "add ' + name + '" && python manage.py db upgrade')


def cmd_check(args: argparse.Namespace) -> None:
    """Print the active settings and whether each backing service answers. Changes nothing.

    Shows which .env is used and every service URL with its password masked, then probes the
    database, Redis, ClamAV, embeddings and the LLM gateway (those enabled, 5 s each). For the local
    embedding backend "reachable" only means sentence-transformers is installed: ``embed`` really
    loads the model. Exits with 0 even when a service is down (in scripts use ``wait-services``).
    """
    from app.core.config import ENV_FILE
    from app.db.session import dispose_engine, init_engine
    from app.services.health import service_status
    from app.services.redis_client import close_redis, init_redis

    s = _settings()
    # Every URL is printed with its password masked (CI logs, screen sharing...).
    print(f"Environment : {s.APP_ENV} (debug={s.DEBUG})  .env: {ENV_FILE if ENV_FILE.exists() else 'missing'}")
    print(f"Database    : {_redact(s.DATABASE_URL)}")
    print(f"Redis       : {_redact(s.REDIS_URL) if s.REDIS_ENABLED else 'disabled'}")
    print(f"ClamAV      : {f'{s.CLAMAV_HOST}:{s.CLAMAV_PORT}' if s.CLAMAV_ENABLED else 'disabled'}")
    print(f"Embeddings  : {s.EMBEDDINGS_BACKEND} / {s.EMBEDDING_MODEL} ({s.EMBEDDING_DIM} dims)")
    print(f"LLM gateway : {_redact(s.LLM_BASE_URL)} model={s.LLM_MODEL}" if s.LLM_ENABLED else "LLM gateway : disabled")
    # 0o077 = any permission for group/others. Not checked on Windows, which uses ACLs, not mode bits.
    if os.name != "nt" and ENV_FILE.exists() and ENV_FILE.stat().st_mode & 0o077:
        _warn(f"{ENV_FILE} is readable by other users: chmod 600 {ENV_FILE}")

    # The same probe as the dashboard and /api/v1/status (app/services/health.py), all services in parallel.
    async def _run() -> dict[str, bool]:
        init_engine(s)
        await init_redis(s)
        try:
            return await service_status(timeout=5)
        finally:
            await close_redis()
            await dispose_engine()

    status = asyncio.run(_run())
    for name, ok in status.items():
        (_ok if ok else _warn)(f"{name}: {'reachable' if ok else 'NOT reachable'}")
    if not s.SECRET_KEY:
        _warn("SECRET_KEY is not set (run: python manage.py gen-secret)")


def cmd_gen_secret(args: argparse.Namespace) -> None:
    """Print a new random SECRET_KEY (64 URL-safe characters). Changes nothing by itself.

    To store it without the value ever appearing on a command line:
    ``python manage.py gen-secret | python manage.py env-set SECRET_KEY --stdin``.
    A new SECRET_KEY signs everybody out (session cookies are signed with it).
    """
    print(secrets.token_urlsafe(48))


def cmd_env_set(args: argparse.Namespace) -> None:
    """Set one KEY=value in .env (creates the file if needed).

    ``--stdin`` reads the value from standard input, so secrets (tokens, passwords) never
    appear on the command line where other users / process listings could see them.
    Every other line of .env is kept. Restart the server afterwards: it reads .env only at startup.
    """
    # Setting names are UPPER_CASE (letters, digits, _), as in .env.example.
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", args.key):
        sys.exit(f"Invalid key {args.key!r}")
    if args.stdin:
        value = sys.stdin.readline().rstrip("\r\n")
    elif args.value is not None:
        value = args.value
    else:
        sys.exit("Give a value or use --stdin")
    env_path = _set_env_value(args.key, value)
    print(f"{args.key} updated in {env_path.name}")


def cmd_wait_services(args: argparse.Namespace) -> None:
    """Wait until PostgreSQL (and Redis, if enabled) accept connections.

    The installers run it right after ``docker compose up -d``: the containers need a few seconds
    (more on the very first start) before they accept connections. Retries every 2 s; exits with an
    error once ``--timeout`` seconds have passed, or at once for errors that waiting cannot fix
    (wrong password, missing database...). Changes nothing. ClamAV is not waited for.
    """
    import time

    from sqlalchemy import text

    from app.db.session import build_engine

    s = _settings()
    # One deadline for all the services together, not --timeout per service.
    deadline = time.monotonic() + args.timeout

    # Each attempt runs in a fresh asyncio.run() event loop, so it builds and disposes its own
    # engine / client (connections cannot be reused across event loops). Errors are returned, not
    # raised, so the loop below can decide whether waiting longer makes sense.
    async def _db_ready() -> BaseException | None:
        engine = build_engine(s.DATABASE_URL)
        try:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return None
        except Exception as exc:  # noqa: BLE001 - classified below
            return exc
        finally:
            await engine.dispose()

    async def _redis_ready() -> BaseException | None:
        from redis.asyncio import Redis

        client = Redis.from_url(s.REDIS_URL, socket_connect_timeout=2, socket_timeout=2)
        try:
            await client.ping()
            return None
        except Exception as exc:  # noqa: BLE001
            return exc
        finally:
            await client.aclose()

    checks = {"database": _db_ready}
    if s.REDIS_ENABLED:
        checks["redis"] = _redis_ready
    for name, check in checks.items():
        print(f"Waiting for {name} ...", end="", flush=True)
        # check() returns None once the service answers, else the exception it got.
        while (error := asyncio.run(check())) is not None:
            if name == "database" and _db_error_kind(error):
                # Waiting cannot fix a wrong password or a missing database: say so now.
                print(" failed")
                sys.exit(f"{name}: {error}\n{_db_error_hint(error)}")
            if time.monotonic() > deadline:
                print(" timed out")
                sys.exit(f"{name} is not reachable: {error}\nIs Docker running? (docker compose ps)")
            print(".", end="", flush=True)
            time.sleep(2)
        print(" ready")


def _slug(text: str) -> str:
    """``"My Project!"`` -> ``"my-project"``: lowercase letters, digits and dashes, at most 40 characters.

    Used for COMPOSE_PROJECT_NAME (Docker Compose accepts only lowercase letters, digits, - and _ there).
    Falls back to "fastapi-boilerplate" when nothing is left (e.g. a folder name in another alphabet).
    """
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "fastapi-boilerplate"


def _port_free(port: int) -> bool:
    """True when ``port`` can be bound on 127.0.0.1, i.e. no other program is listening there.

    127.0.0.1 because docker-compose.yml publishes the service ports on that address only. Best
    effort: another program can still take the port between this check and ``docker compose up``.
    """
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def _free_port(preferred: int, taken: set[int]) -> int:
    """``preferred`` if nothing listens there, else the next free port (5432 -> 5433...).

    ``taken`` holds the ports already handed out in this run (probing does not reserve them). If all
    50 ports from ``preferred`` on are busy, ``preferred`` is returned and ``docker compose up`` will
    report the clash.
    """
    for port in range(preferred, preferred + 50):
        if port not in taken and _port_free(port):
            return port
    return preferred


def _env_values(path: Path) -> dict[str, str]:
    """The KEY=value pairs of an existing .env file (``{}`` if there is none; bare ``KEY`` lines are dropped)."""
    from dotenv import dotenv_values

    return {k: v for k, v in dotenv_values(path).items() if v is not None} if path.exists() else {}


def cmd_init_env(args: argparse.Namespace) -> None:
    """Create .env from .env.example with fresh secrets (never overwrites without --force).

    The installers run it every time; an existing .env is left untouched, so re-running them is safe.
    The new file is .env.example (comments included) with these values filled in: a new SECRET_KEY,
    a random database password, DATABASE_URL / REDIS_URL, a COMPOSE_PROJECT_NAME unique to this
    folder and free host ports for PostgreSQL / Redis / ClamAV. ``--hf-token`` and
    ``--embeddings-backend`` fill in HF_TOKEN / EMBEDDINGS_BACKEND as well.

    ``--force`` rebuilds the file from .env.example but keeps what belongs to the existing install:
    the database user, name and password, the ports, COMPOSE_PROJECT_NAME and HF_TOKEN. SECRET_KEY is
    new (everybody is signed out) and every other value you changed goes back to the .env.example
    default. ``--rotate-db-password`` (with --force) also generates a new database password, which
    needs a new database volume.
    """
    import hashlib
    from urllib.parse import quote

    env_path, example = _env_path(), BASE_DIR / ".env.example"
    if env_path.exists() and not args.force:
        print(f"{env_path.name} already exists - left untouched (use --force to regenerate it).")
        return
    previous = _env_values(env_path)  # only non-empty with --force on an existing install
    # The defaults: every KEY=value line of .env.example (comment lines are skipped).
    lines = example.read_text(encoding="utf-8").splitlines()
    values: dict[str, str] = {}
    for line in lines:
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    # The database user and name belong to the existing data volume (PostgreSQL creates them only
    # when the volume is first initialised), so values from the old .env win.
    user = previous.get("POSTGRES_USER") or values.get("POSTGRES_USER", "app")
    db = previous.get("POSTGRES_DB") or values.get("POSTGRES_DB", "app")
    # PostgreSQL keeps the password its data volume was created with, so an existing one is
    # reused unless rotation is explicitly requested.
    db_password = previous.get("POSTGRES_PASSWORD") if not args.rotate_db_password else None
    if not db_password:
        db_password = secrets.token_urlsafe(18)  # URL-safe: no escaping needed anywhere
        if previous.get("POSTGRES_PASSWORD"):
            print("New database password generated: recreate the database volume (docker compose down -v, "
                  "DELETES DATA) or the app will not be able to log in.")
    # Host ports: keep the defaults when free, otherwise pick the next free port, so a
    # locally installed PostgreSQL/Redis does not break `docker compose up`.
    # Preference: the old .env, then .env.example, then the built-in default. Ports from the old .env
    # (--force) are kept as they are: this project's own running containers would make them look busy.
    # ``taken`` stops two services from getting the same port.
    taken: set[int] = set()
    ports = {}
    for key in ("POSTGRES_PORT", "REDIS_PORT", "CLAMAV_PORT"):
        wanted = int(previous.get(key) or values.get(key) or {"POSTGRES_PORT": 5432, "REDIS_PORT": 6379,
                                                              "CLAMAV_PORT": 3310}[key])
        ports[key] = wanted if previous.get(key) else _free_port(wanted, taken)
        taken.add(ports[key])
        if ports[key] != wanted:
            print(f"Port {wanted} is in use: {key}={ports[key]}")
    # docker compose names containers and volumes after COMPOSE_PROJECT_NAME. Folder name + the first
    # 6 hex digits of a hash of its full path: unique per checkout, so two copies of the project never
    # share containers/volumes (each keeps its own database and password).
    project = f"{_slug(BASE_DIR.name)[:30]}-{hashlib.sha256(str(BASE_DIR).lower().encode()).hexdigest()[:6]}"
    updates = {
        "SECRET_KEY": secrets.token_urlsafe(48),
        "POSTGRES_USER": user,
        "POSTGRES_DB": db,
        "POSTGRES_PASSWORD": db_password,
        # quote(): a password kept from an older .env may contain characters that are special in URLs.
        "DATABASE_URL": (f"postgresql+asyncpg://{user}:{quote(db_password, safe='')}"
                         f"@127.0.0.1:{ports['POSTGRES_PORT']}/{db}"),
        "REDIS_URL": f"redis://127.0.0.1:{ports['REDIS_PORT']}/0",
        "COMPOSE_PROJECT_NAME": previous.get("COMPOSE_PROJECT_NAME") or project,
        **{key: str(port) for key, port in ports.items()},
    }
    if args.hf_token:
        updates["HF_TOKEN"] = args.hf_token.strip()
    elif previous.get("HF_TOKEN"):
        updates["HF_TOKEN"] = previous["HF_TOKEN"]
    if args.embeddings_backend:
        updates["EMBEDDINGS_BACKEND"] = args.embeddings_backend
    # Copy .env.example line by line (comments and order kept), replacing the values of the keys in
    # ``updates``. A key that does not appear in .env.example is not written.
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        out.append(f"{key}={updates[key]}" if key in updates else line)
    # UTF-8 without BOM, LF line endings, owner-only permissions (it holds secrets).
    _write_private(env_path, "\n".join(out) + "\n")
    kept = previous.get("POSTGRES_PASSWORD") == db_password
    print(f"Created {env_path.name} with a new SECRET_KEY and "
          f"{'the existing database credentials' if kept else 'a new database password'}.")


def cmd_create_user(args: argparse.Namespace) -> None:
    """Create a user account, e.g. the first one on a new install: ``create-user me@example.com``.

    Asks for the password without echoing it; ``--password-stdin`` reads it from standard input
    instead (for scripts). Applies the same rules as the sign-up page (password policy, unique
    e-mail) and needs a migrated database (init-db). Exits with the reason if it cannot be created.
    """
    from app.db.session import dispose_engine, get_sessionmaker, init_engine
    from app.services.users import UserError, create_user

    password = sys.stdin.readline().rstrip("\n") if args.password_stdin else getpass.getpass("Password: ")

    async def _run() -> None:
        init_engine()
        try:
            async with get_sessionmaker()() as db:
                user = await create_user(db, args.email, password)
                print(f"Created user #{user.id} {user.email}")
        finally:
            await dispose_engine()

    try:
        asyncio.run(_run())
    except UserError as exc:
        sys.exit(str(exc))


def cmd_routes(args: argparse.Namespace) -> None:
    """List every static mount and every route: methods, path and route name (for ``url_for``).

    Handy to check that a new router was picked up. Importing app.main builds the app without
    starting it, so the database and Redis do not need to be running.
    """
    from fastapi.routing import iter_route_contexts
    from starlette.routing import Mount

    from app.main import app

    for route in app.routes:  # static mounts
        if isinstance(route, Mount):
            print(f"{'MOUNT':12} {route.path:40} {route.name}")
    # FastAPI >= 0.166 keeps included routers lazily; iter_route_contexts flattens them.
    for ctx in iter_route_contexts(app.routes):
        if isinstance(ctx.original_route, Mount):
            continue  # already listed above
        methods = ",".join(sorted(ctx.methods or [])) or "-"
        print(f"{methods:12} {ctx.path:40} {ctx.name}")


def cmd_scan(args: argparse.Namespace) -> None:
    """Scan one file with ClamAV (clamd) and print ``CLEAN`` or ``INFECTED: <signature>``.

    Use it to check that the scanner works, e.g. with the harmless EICAR test file. A relative path
    is resolved from the folder the command was started in. Exit codes as with clamdscan: 0 = clean,
    1 = infected, 2 = the scan itself failed (file missing, clamd unreachable, error reply...).
    """
    from app.services.clamav import ClamAVError, get_clamav

    path = Path(args.file)
    path = path if path.is_absolute() else INVOCATION_DIR / path

    async def _run() -> bool:
        client = get_clamav()
        print(f"clamd {await client.version()}")
        result = await client.scan_file(path)
        print("CLEAN" if result.clean else f"INFECTED: {result.signature}")
        return result.clean

    if not path.is_file():
        print(f"Scan failed: no such file: {path}", file=sys.stderr)
        sys.exit(2)
    try:
        clean = asyncio.run(_run())
    except ClamAVError as exc:
        print(f"Scan failed: {exc}", file=sys.stderr)
        sys.exit(2)
    sys.exit(0 if clean else 1)


def cmd_embed(args: argparse.Namespace) -> None:
    """Embed one text with the configured backend; print the backend, the dimension and the first values.

    Use it to test EMBEDDINGS_BACKEND / HF_TOKEN / the LLM gateway. With the local backend the first
    run downloads the model into the Hugging Face cache (the default EmbeddingGemma is gated: it needs
    HF_TOKEN).
    """
    from app.services.embeddings import get_embedder

    async def _run() -> None:
        embedder = get_embedder()
        vector = await embedder.embed_query(args.text)
        print(embedder.info())
        print(f"dim={len(vector)} first values={[round(v, 4) for v in vector[:6]]}")

    asyncio.run(_run())


# -------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    """Declare every sub-command and its options; ``set_defaults(func=...)`` names the cmd_* to run."""
    # --help prints the module docstring at the top of this file, then the list of sub-commands.
    parser = argparse.ArgumentParser(prog="manage.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="start the web server (uvicorn)")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--workers", type=int)
    # --reload and --no-reload both set args.reload; None (neither given) lets cmd_run use RELOAD / its default.
    p.add_argument("--reload", dest="reload", action="store_true", default=None)
    p.add_argument("--no-reload", dest="reload", action="store_false")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("init-db", help="enable pgvector and apply migrations")
    p.add_argument("--create-all", action="store_true", help="create tables directly instead of migrations")
    p.set_defaults(func=cmd_init_db)

    p = sub.add_parser("db", help="alembic migrations")
    p.add_argument("action", choices=["upgrade", "downgrade", "revision", "current", "history", "stamp"])
    p.add_argument("revision", nargs="?")
    p.add_argument("-m", "--message")
    p.add_argument("--empty", action="store_true", help="revision without autogenerate")
    p.set_defaults(func=cmd_db)

    p = sub.add_parser("minify", help="pre-build the minified JS/CSS cache")
    p.add_argument("--no-clean", action="store_true", help="keep stale cache files")
    p.set_defaults(func=cmd_minify)

    p = sub.add_parser("add-static", help="create another static folder and register it in .env")
    p.add_argument("name")
    p.add_argument("--url", help="URL prefix (default /<name>)")
    p.add_argument("--path", help="folder on disk (default ./<name>)")
    p.set_defaults(func=cmd_add_static)

    p = sub.add_parser("new", help="scaffold a router/service/decorator/model/schema")
    p.add_argument("kind", choices=sorted(_SCAFFOLDS))
    p.add_argument("name")
    p.set_defaults(func=cmd_new)

    sub.add_parser("check", help="show config and check every service").set_defaults(func=cmd_check)
    sub.add_parser("gen-secret", help="print a new random SECRET_KEY").set_defaults(func=cmd_gen_secret)

    p = sub.add_parser("init-env", help="create .env from .env.example with fresh secrets")
    p.add_argument("--force", action="store_true",
                   help="rebuild an existing .env from .env.example: new SECRET_KEY (signs everyone out), other "
                        "settings back to their defaults; keeps the database user/name/password, ports, "
                        "COMPOSE_PROJECT_NAME and HF_TOKEN")
    p.add_argument("--rotate-db-password", action="store_true",
                   help="with --force: also generate a new database password (needs a new DB volume)")
    p.add_argument("--hf-token", help="Hugging Face token for EmbeddingGemma")
    p.add_argument("--embeddings-backend", choices=["local", "openai", "hash"])
    p.set_defaults(func=cmd_init_env)

    p = sub.add_parser("env-set", help="set KEY=value in .env")
    p.add_argument("key")
    p.add_argument("value", nargs="?")
    p.add_argument("--stdin", action="store_true", help="read the value from standard input (for secrets)")
    p.set_defaults(func=cmd_env_set)

    p = sub.add_parser("wait-services", help="wait until the database (and Redis) accept connections")
    p.add_argument("--timeout", type=float, default=120)
    p.set_defaults(func=cmd_wait_services)
    sub.add_parser("routes", help="list all routes").set_defaults(func=cmd_routes)

    p = sub.add_parser("create-user", help="create a user account")
    p.add_argument("email")
    p.add_argument("--password-stdin", action="store_true")
    p.set_defaults(func=cmd_create_user)

    p = sub.add_parser("scan", help="scan a file with ClamAV")
    p.add_argument("file")
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("embed", help="embed a text with the configured backend")
    p.add_argument("text")
    p.set_defaults(func=cmd_embed)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point: parse the command line (``argv``, default ``sys.argv``) and run the chosen command."""
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
