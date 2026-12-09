"""``manage.py`` command line.

manage.py changes the working directory, ``sys.path`` and the console encoding when it is
imported, so it is loaded once with importlib and all of that is restored. Commands that
write files run against a temp project (``manage.BASE_DIR`` and ``app.core.static.BASE_DIR``
are monkeypatched) and an autouse guard checks that the real project is never modified.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import py_compile
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import quote

import jinja2
import pytest
from dotenv import dotenv_values
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import make_url

from app.core import static as static_module
from app.core import templating
from app.core.config import Settings
from app.core.static import setup_static

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {"run", "init-db", "db", "minify", "add-static", "new", "check", "gen-secret", "init-env", "env-set",
            "wait-services", "create-user", "routes", "scan", "embed"}
URLSAFE = re.compile(r"^[A-Za-z0-9_-]+$")
WATCHED_DIRS = ("", "app", "app/routers", "app/services", "app/decorators", "app/models", "app/schemas",
                "app/templates", "app/static", "media")


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="module")
def manage():
    """Import manage.py without leaking its import-time side effects (cwd, sys.path, stdio)."""
    cwd, path = os.getcwd(), list(sys.path)
    streams = [(s, s.encoding, s.errors) for s in (sys.stdout, sys.stderr) if hasattr(s, "reconfigure")]
    spec = importlib.util.spec_from_file_location("fjb_manage_under_test", ROOT / "manage.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
        sys.path[:] = path
        for stream, encoding, errors in streams:
            try:
                if (stream.encoding, stream.errors) != (encoding, errors):
                    stream.reconfigure(encoding=encoding, errors=errors)
            except (AttributeError, ValueError, OSError):
                pass
    assert module.BASE_DIR == ROOT
    return module


def _snapshot() -> tuple:
    def relevant(name: str) -> bool:  # ignore tool caches (.pytest_cache, .ruff_cache, __pycache__ ...)
        return name != "__pycache__" and (not name.startswith(".") or name.startswith(".env"))

    env_file = ROOT / ".env"
    listings = tuple(sorted(p.name for p in (ROOT / d).iterdir() if relevant(p.name)) for d in WATCHED_DIRS)
    return (env_file.exists() and env_file.stat().st_mtime_ns, listings)


@pytest.fixture(autouse=True)
def real_project_untouched():
    before = _snapshot()
    yield
    assert _snapshot() == before, "a manage.py test modified the real project"


@pytest.fixture
def project(tmp_path, monkeypatch, manage):
    """A throw-away project folder (with a space and parentheses in its name)."""
    root = tmp_path / "My Project (Test)"
    for sub in ("app/routers", "app/services", "app/decorators", "app/models", "app/schemas", "app/templates",
                "app/static"):
        (root / sub).mkdir(parents=True)
    shutil.copy(ROOT / ".env.example", root / ".env.example")
    settings = Settings(STATIC_DIR=str(root / "app" / "static"), EXTRA_STATIC_DIRS=["media"],
                        MINIFY_CACHE_DIR=str(root / ".cache" / "minified"))
    monkeypatch.setattr(manage, "BASE_DIR", root)
    monkeypatch.setattr(static_module, "BASE_DIR", root)
    monkeypatch.setattr(manage, "_settings", lambda: settings)
    # manage.py writes the .env that the app reads: ENV_FILE (conftest points it elsewhere).
    monkeypatch.setenv("ENV_FILE", str(root / ".env"))
    return SimpleNamespace(root=root, settings=settings, env=root / ".env")


def run(manage, *argv: str) -> None:
    args = manage.build_parser().parse_args(list(argv))
    args.func(args)


def load_module(path: Path, monkeypatch):
    name = f"fjb_scaffold_{uuid.uuid4().hex[:10]}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


# -------------------------------------------------------------------- parser
def test_parser_has_every_command(manage):
    parser = manage.build_parser()
    [subparsers] = [a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction"]
    assert set(subparsers.choices) == COMMANDS


@pytest.mark.parametrize(("argv", "handler", "expected"), [
    (["run"], "cmd_run", {"host": None, "port": None, "workers": None, "reload": None}),
    (["run", "--host", "192.0.2.10", "--port", "9000", "--workers", "2", "--no-reload"], "cmd_run",
     {"host": "192.0.2.10", "port": 9000, "workers": 2, "reload": False}),
    (["run", "--reload"], "cmd_run", {"reload": True}),
    (["init-db", "--create-all"], "cmd_init_db", {"create_all": True}),
    (["db", "revision", "-m", "msg", "--empty"], "cmd_db", {"action": "revision", "message": "msg", "empty": True}),
    (["db", "downgrade", "-1"], "cmd_db", {"action": "downgrade", "revision": "-1"}),
    (["minify", "--no-clean"], "cmd_minify", {"no_clean": True}),
    (["add-static", "assets", "--url", "/a", "--path", "x"], "cmd_add_static",
     {"name": "assets", "url": "/a", "path": "x"}),
    (["new", "router", "blog"], "cmd_new", {"kind": "router", "name": "blog"}),
    (["check"], "cmd_check", {}),
    (["gen-secret"], "cmd_gen_secret", {}),
    (["init-env", "--force", "--hf-token", "hf_x", "--embeddings-backend", "hash"], "cmd_init_env",
     {"force": True, "hf_token": "hf_x", "embeddings_backend": "hash"}),
    (["env-set", "KEY", "value"], "cmd_env_set", {"key": "KEY", "value": "value"}),
    (["wait-services"], "cmd_wait_services", {"timeout": 120}),
    (["wait-services", "--timeout", "2.5"], "cmd_wait_services", {"timeout": 2.5}),
    (["routes"], "cmd_routes", {}),
    (["create-user", "a@example.com", "--password-stdin"], "cmd_create_user",
     {"email": "a@example.com", "password_stdin": True}),
    (["scan", "file.txt"], "cmd_scan", {"file": "file.txt"}),
    (["embed", "hello world"], "cmd_embed", {"text": "hello world"}),
])
def test_commands_parse_to_their_handlers(manage, argv, handler, expected):
    args = manage.build_parser().parse_args(argv)
    assert args.func is getattr(manage, handler)
    for key, value in expected.items():
        assert getattr(args, key) == value, key


@pytest.mark.parametrize("argv", [
    [], ["nope"], ["new", "widget", "x"], ["new", "router"], ["db", "explode"],
    ["init-env", "--embeddings-backend", "gpu"], ["run", "--port", "abc"],
])
def test_parser_rejects_bad_input(manage, argv, capsys):
    with pytest.raises(SystemExit) as exc:
        manage.build_parser().parse_args(argv)
    assert exc.value.code == 2


def test_new_offers_every_scaffold_kind(manage):
    assert set(manage._SCAFFOLDS) == {"router", "service", "decorator", "model", "schema"}


# ---------------------------------------------------------------- subprocess
def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603 - fixed argv: this interpreter + manage.py
        [sys.executable, "manage.py", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
        timeout=60, env={**os.environ, "PYTHONIOENCODING": "utf-8"}, check=False,
    )


def test_help_exits_zero_and_lists_the_commands():
    result = _run_cli("--help")
    assert result.returncode == 0, result.stderr
    assert "usage: manage.py" in result.stdout
    for command in COMMANDS:
        assert command in result.stdout


def test_gen_secret_from_the_command_line(manage, capsys):
    result = _run_cli("gen-secret")
    assert result.returncode == 0, result.stderr
    secret = result.stdout.strip()
    assert len(secret) == 64 and URLSAFE.match(secret)

    run(manage, "gen-secret")
    run(manage, "gen-secret")
    first, second = capsys.readouterr().out.split()
    assert len(first) == len(second) == 64 and first != second


# ------------------------------------------------------------------ init-env
def test_init_env_creates_env_with_fresh_secrets(manage, project, capsys, monkeypatch):
    monkeypatch.setattr(manage, "_port_free", lambda port: True)  # default ports, whatever runs locally
    run(manage, "init-env")
    assert "Created .env" in capsys.readouterr().out
    raw = project.env.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")  # UTF-8 without BOM
    assert b"\r" not in raw and raw.endswith(b"\n")  # LF line endings
    raw.decode("utf-8")

    values = dotenv_values(project.env)
    example = dotenv_values(project.root / ".env.example")
    assert list(values) == list(example)  # same keys, same order

    secret, password = values["SECRET_KEY"], values["POSTGRES_PASSWORD"]
    assert len(secret) >= 48 and URLSAFE.match(secret)
    assert password != example["POSTGRES_PASSWORD"] and len(password) >= 24
    assert values["DATABASE_URL"] == f"postgresql+asyncpg://app:{quote(password, safe='')}@127.0.0.1:5432/app"
    assert make_url(values["DATABASE_URL"]).password == password
    # Folder slug + a short hash of the absolute path: unique per checkout.
    assert re.fullmatch(r"my-project-test-[0-9a-f]{6}", values["COMPOSE_PROJECT_NAME"])

    changed = {"SECRET_KEY", "POSTGRES_PASSWORD", "DATABASE_URL", "COMPOSE_PROJECT_NAME", "REDIS_URL",
               "POSTGRES_PORT", "REDIS_PORT", "CLAMAV_PORT"}
    assert {k: v for k, v in values.items() if k not in changed} == \
        {k: v for k, v in example.items() if k not in changed}
    example_lines = (project.root / ".env.example").read_text(encoding="utf-8").splitlines()
    env_lines = project.env.read_text(encoding="utf-8").splitlines()
    assert len(env_lines) == len(example_lines)
    assert [x for x in env_lines if x.startswith("#")] == [x for x in example_lines if x.startswith("#")]


def test_init_env_url_encodes_special_characters_in_the_password(manage, project, monkeypatch):
    monkeypatch.setattr(manage, "_port_free", lambda port: True)  # default ports, whatever runs locally
    password = "p@ss:w/rd%?&="

    def fake_token_urlsafe(nbytes: int) -> str:
        return password if nbytes == 18 else "s" * 64

    monkeypatch.setattr(manage, "secrets", SimpleNamespace(token_urlsafe=fake_token_urlsafe))
    run(manage, "init-env")
    values = dotenv_values(project.env)
    assert values["POSTGRES_PASSWORD"] == password
    assert values["DATABASE_URL"] == "postgresql+asyncpg://app:p%40ss%3Aw%2Frd%25%3F%26%3D@127.0.0.1:5432/app"
    url = make_url(values["DATABASE_URL"])
    assert (url.username, url.password, url.host, url.port, url.database) == ("app", password, "127.0.0.1", 5432,
                                                                              "app")


def test_init_env_refuses_to_overwrite_without_force(manage, project, capsys):
    project.env.write_text("KEEP=1\n", encoding="utf-8")
    run(manage, "init-env")
    assert "already exists" in capsys.readouterr().out
    assert project.env.read_text(encoding="utf-8") == "KEEP=1\n"

    run(manage, "init-env", "--force")
    values = dotenv_values(project.env)
    assert "KEEP" not in values and len(values["SECRET_KEY"]) >= 48

    previous = values["SECRET_KEY"]
    run(manage, "init-env", "--force")
    assert dotenv_values(project.env)["SECRET_KEY"] != previous


def test_init_env_force_keeps_the_database_identity(manage, project, capsys):
    """User, name and password belong to the existing database volume: --force must keep all three."""
    project.env.write_text("POSTGRES_USER=shop\nPOSTGRES_DB=shopdb\nPOSTGRES_PASSWORD=old-secret\n"
                           "POSTGRES_PORT=5544\nAPP_NAME=Custom\n", encoding="utf-8")
    run(manage, "init-env", "--force")
    values = dotenv_values(project.env)
    assert (values["POSTGRES_USER"], values["POSTGRES_DB"], values["POSTGRES_PASSWORD"]) == \
        ("shop", "shopdb", "old-secret")
    assert values["DATABASE_URL"] == "postgresql+asyncpg://shop:old-secret@127.0.0.1:5544/shopdb"
    assert values["APP_NAME"] == "FastAPI Jinja Boilerplate"  # other settings go back to the defaults
    assert "the existing database credentials" in capsys.readouterr().out


def test_init_env_options(manage, project):
    run(manage, "init-env", "--hf-token", "  hf_abc123  ", "--embeddings-backend", "hash")
    values = dotenv_values(project.env)
    assert values["HF_TOKEN"] == "hf_abc123"
    assert values["EMBEDDINGS_BACKEND"] == "hash"


def test_init_env_output_is_a_valid_production_configuration(manage, project):
    run(manage, "init-env")
    values = {k: v for k, v in dotenv_values(project.env).items() if v}
    settings = Settings(**{**values, "APP_ENV": "production", "ALLOWED_HOSTS": "example.com"})
    assert settings.secret_key == values["SECRET_KEY"]
    assert values["DATABASE_URL"] == settings.DATABASE_URL


@pytest.mark.parametrize(("name", "slug"), [
    ("My Project (Test)", "my-project-test"),
    ("ai as a probelm solver", "ai-as-a-probelm-solver"),
    ("!!!", "fastapi-boilerplate"),
    ("Café 2", "caf-2"),
    ("x" * 100, "x" * 40),
])
def test_compose_project_slug(manage, name, slug):
    result = manage._slug(name)
    assert result == slug
    assert re.fullmatch(r"[a-z0-9][a-z0-9_-]*", result)  # a valid Docker Compose project name


# ---------------------------------------------------------------- add-static
def test_add_static_creates_the_folder_and_registers_it(manage, project, capsys):
    assert not project.env.exists()
    run(manage, "add-static", "assets")
    assert (project.root / "assets").is_dir()
    assert dotenv_values(project.env)["EXTRA_STATIC_DIRS"] == "media,assets"
    out = capsys.readouterr().out
    assert "/assets" in out and "static_urls.assets" in out


def test_add_static_with_url_and_path_is_servable(manage, project):
    target = project.root / "shared files" / "dl"
    run(manage, "add-static", "dl", "--url", "files/", "--path", str(target))
    assert target.is_dir()
    spec = dotenv_values(project.env)["EXTRA_STATIC_DIRS"]
    assert spec == f"media,dl=/files|{target}"

    (target / "hello.txt").write_text("served", encoding="utf-8")
    asgi = FastAPI()
    registry = setup_static(asgi, Settings(STATIC_DIR=str(project.root / "app" / "static"),
                                           EXTRA_STATIC_DIRS=spec), None)
    assert registry.urls()["dl"] == "/files"
    assert TestClient(asgi).get("/files/hello.txt").text == "served"


def test_add_static_keeps_the_rest_of_the_env_file(manage, project):
    project.env.write_text("# my settings\nAPP_NAME=Mine\nEXTRA_STATIC_DIRS=media\nPORT=9000\n", encoding="utf-8")
    run(manage, "add-static", "assets", "--url", "/a")
    text = project.env.read_text(encoding="utf-8")
    assert text.startswith("# my settings\n")
    assert dotenv_values(project.env) == {"APP_NAME": "Mine", "EXTRA_STATIC_DIRS": "media,assets=/a", "PORT": "9000"}


@pytest.mark.parametrize("argv", [
    ["add-static", "1bad"], ["add-static", "a b"], ["add-static", "media"], ["add-static", "static"],
    ["add-static", "zz", "--url", "/media"], ["add-static", "zz", "--url", "/static"],
    ["add-static", "zz", "--url", "/"], ["add-static", "zz", "--url", "/a b"], ["add-static", "zz", "--url", ".."],
])
def test_add_static_rejects_invalid_input_without_side_effects(manage, project, argv):
    with pytest.raises(SystemExit, match="Cannot add the static folder: "):  # a message, not a traceback
        run(manage, *argv)
    assert not project.env.exists()
    assert not (project.root / "zz").exists()


@pytest.mark.parametrize("argv", [["add-static", "auth"], ["add-static", "files", "--url", "/uploads"]])
def test_add_static_refuses_a_url_that_page_routes_use(manage, project, argv):
    # /auth/login and /uploads are pages: the server would refuse to start with this folder.
    with pytest.raises(SystemExit, match="collides with the route"):
        run(manage, *argv)
    assert not project.env.exists()
    assert not (project.root / argv[1]).exists()


# ----------------------------------------------------------------------- new
def test_new_router_scaffold(manage, project, capsys):
    run(manage, "new", "router", "My-Blog")
    out = capsys.readouterr().out
    module_path = project.root / "app" / "routers" / "my_blog.py"
    template_path = project.root / "app" / "templates" / "my_blog" / "index.html"
    assert module_path.is_file() and template_path.is_file()
    py_compile.compile(str(module_path), doraise=True)
    jinja2.Environment(autoescape=True).parse(template_path.read_text(encoding="utf-8"))
    code = module_path.read_text(encoding="utf-8")
    assert 'APIRouter(prefix="/my-blog", tags=["my_blog"])' in code
    assert 'name="my_blog_index"' in code
    assert "open /my-blog" in out


def test_new_router_scaffold_serves_a_page(manage, project, monkeypatch):
    from app.main import create_app

    run(manage, "new", "router", "blog")
    module = load_module(project.root / "app" / "routers" / "blog.py", monkeypatch)
    monkeypatch.setattr(templating, "_templates", templating._templates)
    monkeypatch.setattr(templating, "_param_filter", templating._param_filter)
    fresh = create_app(Settings(EXTRA_TEMPLATE_DIRS=[str(project.root / "app" / "templates")]))
    fresh.include_router(module.router)

    response = TestClient(fresh).get("/blog")
    assert response.status_code == 200
    assert "<h1>Blog</h1>" in response.text
    assert "Edit app/templates/blog/index.html" in response.text
    assert fresh.url_path_for("blog_index") == "/blog"


def test_new_service_scaffold(manage, project, monkeypatch):
    run(manage, "new", "service", "billing")
    module = load_module(project.root / "app" / "services" / "billing.py", monkeypatch)
    assert module.__all__ == ["billing_hello"]
    assert asyncio.run(module.billing_hello("Ada")) == "Hello, Ada from the billing service"


def test_new_decorator_scaffold(manage, project, monkeypatch):
    run(manage, "new", "decorator", "audit")
    # <name>_decorator.py: a module named like its function would shadow it on package import.
    assert not (project.root / "app" / "decorators" / "audit.py").exists()
    module = load_module(project.root / "app" / "decorators" / "audit_decorator.py", monkeypatch)

    @module.audit
    def add(a, b):
        return a + b

    @module.audit
    async def mul(a, b):
        return a * b

    assert add(2, 3) == 5 and add.__name__ == "add"
    assert asyncio.run(mul(2, 3)) == 6 and mul.__name__ == "mul"


def test_new_schema_scaffold(manage, project, monkeypatch):
    run(manage, "new", "schema", "invoice_item")
    module = load_module(project.root / "app" / "schemas" / "invoice_item.py", monkeypatch)
    assert module.InvoiceItemIn(name="x").name == "x"
    assert module.InvoiceItemOut(id=1, name="y").id == 1
    with pytest.raises(ValidationError):
        module.InvoiceItemIn(name="")


def test_new_model_scaffold_compiles(manage, project, capsys):
    run(manage, "new", "model", "order_line")
    path = project.root / "app" / "models" / "order_line.py"
    py_compile.compile(str(path), doraise=True)  # not imported: it would join the shared metadata
    code = path.read_text(encoding="utf-8")
    assert "class OrderLine(TimestampMixin, Base):" in code
    assert '__tablename__ = "order_lines"' in code
    assert "db revision" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["Bad Name", "1abc", "class", "a" * 42, "", "café", "a.b", "../x", "x/y",
                                  "x\\y", "_private"])
def test_new_rejects_invalid_names(manage, project, name):
    with pytest.raises(SystemExit) as exc:
        run(manage, "new", "router", name)
    assert "Invalid name" in str(exc.value.code)
    assert list((project.root / "app" / "routers").iterdir()) == []
    assert list((project.root / "app" / "templates").iterdir()) == []


def test_new_refuses_to_overwrite(manage, project):
    run(manage, "new", "service", "billing")
    path = project.root / "app" / "services" / "billing.py"
    path.write_text("# customised\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        run(manage, "new", "service", "billing")
    assert "already exists" in str(exc.value.code)
    assert path.read_text(encoding="utf-8") == "# customised\n"


def test_new_router_refuses_a_name_shadowed_by_an_existing_package(manage, project):
    package = project.root / "app" / "routers" / "api"
    package.mkdir()
    (package / "__init__.py").write_text('ROUTER_PREFIX = "/api"\n', encoding="utf-8")
    with pytest.raises(SystemExit):
        run(manage, "new", "router", "api")


# ------------------------------------------------------------------- env-set
def test_env_set_creates_and_updates_keys(manage, project, capsys):
    run(manage, "env-set", "FEATURE_FLAG", "1")
    assert dotenv_values(project.env) == {"FEATURE_FLAG": "1"}
    project.env.write_text("# keep\nOTHER=x\nFEATURE_FLAG=1\n", encoding="utf-8")
    run(manage, "env-set", "FEATURE_FLAG", "2")
    assert dotenv_values(project.env) == {"OTHER": "x", "FEATURE_FLAG": "2"}
    assert project.env.read_text(encoding="utf-8").startswith("# keep\n")
    assert "FEATURE_FLAG updated" in capsys.readouterr().out


@pytest.mark.parametrize("key", ["lower", "1ABC", "WITH-DASH", "A B", ""])
def test_env_set_rejects_invalid_keys(manage, project, key):
    with pytest.raises(SystemExit):
        run(manage, "env-set", key, "v")
    assert dotenv_values(project.env) == {}


@pytest.mark.parametrize("value", ["plain", 'a"b', "x=y", "back\\slash", "$HOME", "https://example.com/v1?x=1&y=2",
                                   "Zoë", "p@ss:w/rd%"])
def test_env_set_round_trips_values(manage, project, value):
    run(manage, "env-set", "SOME_KEY", value)
    assert dotenv_values(project.env)["SOME_KEY"] == value


@pytest.mark.parametrize("value", ["Answer in Markdown #headings", " leading space", "trailing space ", "'quoted'"])
def test_env_set_round_trips_values_with_comment_chars_spaces_or_quotes(manage, project, value):
    run(manage, "env-set", "LLM_SYSTEM_PROMPT", value)
    assert dotenv_values(project.env)["LLM_SYSTEM_PROMPT"] == value


# -------------------------------------------------------------------- minify
def test_minify_command_prebuilds_every_static_folder(manage, project, capsys):
    (project.root / "app" / "static" / "a.js").write_text("function  a ( ) {  return 1 ; }", encoding="utf-8")
    (project.root / "media").mkdir()
    (project.root / "media" / "m.css").write_text("a  {  color : red ;  }", encoding="utf-8")
    cache = project.settings.MINIFY_CACHE_DIR

    run(manage, "minify")
    assert "Minified 2 file(s)" in capsys.readouterr().out
    names = sorted(p.name for p in cache.iterdir())
    assert len(names) == 2 and names[0].startswith("a.") and names[1].startswith("m.")
    assert (cache / names[0]).read_text(encoding="utf-8") == "function a(){return 1;}"

    stale = cache / "stale.0123456789abcdef0123.js"  # named like a cache entry
    stale.write_text("x", encoding="utf-8")
    foreign = cache / "notes.txt"  # not a cache entry: must never be deleted
    foreign.write_text("keep me", encoding="utf-8")
    run(manage, "minify", "--no-clean")
    assert stale.exists()
    run(manage, "minify")
    assert "1 stale cache file(s) removed" in capsys.readouterr().out
    assert not stale.exists() and foreign.exists()


def test_minify_command_resolves_folders_like_the_server(manage, project, monkeypatch, capsys):
    external = project.root / "external assets"
    external.mkdir()
    (external / "x.js").write_text("var  x = 1 ;", encoding="utf-8")
    monkeypatch.setenv("FJB_EXTERNAL_ASSETS", str(external))
    settings = Settings(STATIC_DIR=str(project.root / "app" / "static"), EXTRA_STATIC_DIRS=["ext|$FJB_EXTERNAL_ASSETS"],
                        MINIFY_CACHE_DIR=str(project.root / ".cache" / "minified"))
    monkeypatch.setattr(manage, "_settings", lambda: settings)
    registry = setup_static(FastAPI(), settings, None)
    assert registry.get("ext").directory == external.resolve()  # the server finds the folder ...

    run(manage, "minify")
    assert "Minified 1 file(s)" in capsys.readouterr().out  # ... the minify command should too


# ------------------------------------------------------------- other commands
def test_routes_command_lists_mounts_and_routes(manage, capsys):
    run(manage, "routes")
    out = capsys.readouterr().out
    assert re.search(r"^MOUNT\s+/static\s+static$", out, re.MULTILINE)
    assert re.search(r"^MOUNT\s+/media\s+media$", out, re.MULTILINE)
    assert re.search(r"^GET\s+/api/v1/status\s+status$", out, re.MULTILINE)
    assert re.search(r"^POST\s+/auth/login\s+login$", out, re.MULTILINE)


def test_embed_command_with_the_hash_backend(manage, monkeypatch, capsys):
    from app.services import embeddings

    service = embeddings.EmbeddingService(Settings(EMBEDDINGS_BACKEND="hash", EMBEDDING_DIM=256))
    monkeypatch.setattr(embeddings, "_service", service)
    run(manage, "embed", "hello world")
    out = capsys.readouterr().out
    assert "'backend': 'hash'" in out
    assert "dim=256" in out


@pytest.fixture
def fake_uvicorn(monkeypatch, manage):
    calls: list[dict] = []
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=lambda app, **kw: calls.append({"app": app, **kw})))
    if sys.platform == "win32":
        import ctypes

        monkeypatch.setattr(ctypes.windll.kernel32, "SetConsoleCtrlHandler", lambda *a: 1)
    return calls


def _use_settings(monkeypatch, manage, **kwargs) -> Settings:
    settings = Settings(**kwargs)
    monkeypatch.setattr(manage, "_settings", lambda: settings)
    return settings


def test_run_command_development_defaults(manage, fake_uvicorn, monkeypatch):
    settings = _use_settings(monkeypatch, manage, APP_ENV="development", HOST="127.0.0.1", PORT=8123,
                             FORWARDED_ALLOW_IPS="10.0.0.1", LOG_LEVEL="WARNING")
    run(manage, "run")
    [call] = fake_uvicorn
    assert call["app"] == "app.main:app"
    assert call["reload"] is True and call["workers"] is None
    assert call["reload_dirs"] == [str(ROOT / "app")]
    assert (call["host"], call["port"]) == ("127.0.0.1", 8123)
    assert call["proxy_headers"] is True and call["forwarded_allow_ips"] == settings.FORWARDED_ALLOW_IPS
    assert call["server_header"] is False
    assert call["log_level"] == "warning"


def test_run_command_options(manage, fake_uvicorn, monkeypatch, capsys):
    _use_settings(monkeypatch, manage, APP_ENV="development")
    run(manage, "run", "--host", "192.0.2.10", "--port", "9000", "--workers", "4")
    assert fake_uvicorn[-1]["reload"] is False and fake_uvicorn[-1]["workers"] == 4  # several workers: no reload
    assert (fake_uvicorn[-1]["host"], fake_uvicorn[-1]["port"]) == ("192.0.2.10", 9000)

    run(manage, "run", "--reload", "--workers", "3")
    assert "cannot be combined" in capsys.readouterr().out
    assert fake_uvicorn[-1]["reload"] is True and fake_uvicorn[-1]["workers"] is None


def test_run_command_in_production(manage, fake_uvicorn, monkeypatch):
    _use_settings(monkeypatch, manage, APP_ENV="production", SECRET_KEY="p" * 40, ALLOWED_HOSTS=["example.com"],
                  WORKERS=3)
    run(manage, "run")
    assert fake_uvicorn[-1]["reload"] is False
    assert fake_uvicorn[-1]["workers"] == 3
    assert fake_uvicorn[-1]["reload_dirs"] is None


# ------------------------------------------------- database error classification
def _driver_error(class_name: str, **attributes: Any) -> Exception:
    error = type(class_name, (Exception,), {})("driver says no")
    for key, value in attributes.items():
        setattr(error, key, value)
    return error


@pytest.mark.parametrize(("error", "kind", "hint_part"), [
    (_driver_error("InvalidPasswordError"), "wrong password", "password in DATABASE_URL"),
    (_driver_error("X", sqlstate="28P01"), "wrong password", "password in DATABASE_URL"),
    (_driver_error("InvalidAuthorizationSpecificationError"), "user not allowed", "database user"),
    (_driver_error("X", sqlstate="28000"), "user not allowed", "database user"),
    (_driver_error("InvalidCatalogNameError"), "database does not exist", "Create the database"),
    (ConnectionRefusedError("refused"), None, "docker compose up -d db"),
])
def test_database_errors_are_classified_with_a_matching_hint(manage, error, kind, hint_part):
    wrapped = RuntimeError("connect failed")
    wrapped.__cause__ = error  # SQLAlchemy wraps the driver's exception
    assert manage._db_error_kind(wrapped) == kind
    assert hint_part in manage._db_error_hint(wrapped)


# ------------------------------------------------------------------- scan
class _FakeClamd:
    def __init__(self, signature: str | None = None, error: Exception | None = None) -> None:
        self.signature, self.error, self.scanned = signature, error, []

    async def version(self) -> str:
        return "ClamAV 1.5"

    async def scan_file(self, path: Path) -> Any:
        if self.error:
            raise self.error
        self.scanned.append(Path(path))
        return SimpleNamespace(clean=self.signature is None, signature=self.signature)


def test_scan_exit_codes_follow_clamdscan_and_paths_are_relative_to_the_callers_folder(
        manage, monkeypatch, tmp_path, capsys):
    import app.services.clamav as clamav_module

    target = tmp_path / "doc.txt"
    target.write_text("hello", encoding="utf-8")
    monkeypatch.setattr(manage, "INVOCATION_DIR", tmp_path)  # "the folder the command was run from"

    def scan(file: str, clamd: _FakeClamd) -> int:
        monkeypatch.setattr(clamav_module, "get_clamav", lambda: clamd)
        with pytest.raises(SystemExit) as info:
            manage.cmd_scan(argparse.Namespace(file=file))
        return info.value.code

    clean = _FakeClamd()
    assert scan("doc.txt", clean) == 0 and clean.scanned == [target]
    assert scan(str(target), _FakeClamd("Eicar-Test-Signature")) == 1
    assert "INFECTED: Eicar-Test-Signature" in capsys.readouterr().out
    assert scan("missing.txt", _FakeClamd()) == 2
    assert scan("doc.txt", _FakeClamd(error=clamav_module.ClamAVError("clamd is down"))) == 2
    assert "Scan failed: clamd is down" in capsys.readouterr().err
