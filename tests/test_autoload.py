"""Automatic router inclusion, module autoloading and lazy package re-exports (``app/core/autoload.py``).

Discovery semantics are tested on throwaway packages written to ``tmp_path`` and put on
``sys.path``; they get unique names and are removed from ``sys.modules`` afterwards.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import textwrap
import types
import uuid

import pytest
from fastapi import FastAPI
from fastapi.routing import iter_route_contexts
from fastapi.testclient import TestClient

from app.core.autoload import (
    autoload,
    discover_routers,
    import_modules,
    include_routers,
    iter_module_names,
    public_names,
)

LAZY_INIT = "from app.core.autoload import lazy_exports\n__getattr__, __dir__ = lazy_exports(__name__)\n"


def router_module(path: str, *, name: str, prefix: str = "", tags: str = "", extra: str = "") -> str:
    return textwrap.dedent(f"""
        from fastapi import APIRouter

        router = APIRouter(prefix={prefix!r}{', tags=' + tags if tags else ''})
        {extra}

        @router.get({path!r}, name={name!r})
        async def endpoint():
            return {{"module": __name__}}
    """)


@pytest.fixture
def make_package(tmp_path, monkeypatch):
    """Write ``{relative path: source}`` as a uniquely named package and return its name."""
    created: list[str] = []
    root = tmp_path / "pkgs"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))

    def _make(files: dict[str, str]) -> str:
        name = f"fjb_autoload_{uuid.uuid4().hex[:10]}"
        for relative, source in {"__init__.py": "", **files}.items():
            path = root / name / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(textwrap.dedent(source), encoding="utf-8")
        importlib.invalidate_caches()
        created.append(name)
        return name

    yield _make
    for name in created:
        for module in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[module]


def route_table(application: FastAPI) -> dict[str, list[str]]:
    """``{path: tags}`` of every GET operation, from the OpenAPI schema."""
    return {path: ops["get"].get("tags", []) for path, ops in application.openapi()["paths"].items() if "get" in ops}


# --------------------------------------------------------------- real routers
def test_include_routers_finds_every_router_module_of_the_app():
    fresh = FastAPI()
    included = include_routers(fresh, "app.routers")

    expected = {"app.routers.health", "app.routers.home", "app.routers.ai", "app.routers.api.v1.status",
                "app.routers.auth", "app.routers.dashboard", "app.routers.search", "app.routers.uploads"}
    assert expected <= set(included)
    assert len(included) == len(set(included))
    assert included[:2] == ["app.routers.health", "app.routers.home"]  # ROUTER_ORDER 1 and 10
    assert included[2:] == sorted(included[2:])  # default order 100, then by name
    with_router = [m for m in iter_module_names("app.routers") if hasattr(importlib.import_module(m), "router")]
    assert set(with_router) == set(included)

    table = route_table(fresh)
    assert table["/api/v1/status"] == ["api"]  # ROUTER_PREFIX /api + /v1, ROUTER_TAGS ["api"]
    assert table["/api/v1/search"] == ["api"]
    assert table["/healthz"] == ["health"]
    assert table["/"] == ["pages"]
    assert table["/auth/login"] == ["auth"]
    assert "/status" not in table and "/v1/status" not in table


def test_main_app_has_the_nested_api_routes(app):
    assert app.url_path_for("status") == "/api/v1/status"
    assert app.url_path_for("search") == "/api/v1/search"
    paths = {ctx.path for ctx in iter_route_contexts(app.routes)}
    assert {"/api/v1/status", "/api/v1/search", "/healthz", "/", "/auth/login", "/dashboard"} <= paths


def test_iter_module_names_of_the_real_packages():
    names = iter_module_names("app.routers")
    assert names == sorted(names)
    assert {"app.routers.api", "app.routers.api.v1", "app.routers.api.v1.status"} <= set(names)
    assert "app.decorators._utils" not in iter_module_names("app.decorators")  # _private skipped
    assert iter_module_names("app.routers", recursive=False) == [n for n in names if n.count(".") == 2]
    assert not [n for n in iter_module_names("app.routers", exclude=["app.routers.api*"]) if ".api" in n]
    assert iter_module_names("app.core.config") == []  # a plain module has no submodules
    assert iter_module_names(importlib.import_module("app.routers")) == names  # module objects work too


# ------------------------------------------------------- discovery semantics
def test_iter_module_names_skips_private_modules_and_honours_excludes(make_package):
    pkg = make_package({
        "a.py": "",
        "_private.py": "",
        "z.py": "",
        "sub/__init__.py": "",
        "sub/b.py": "",
        "sub/_c.py": "",
        "sub/deeper/__init__.py": "",
        "sub/deeper/d.py": "",
        "_privpkg/__init__.py": "",
        "_privpkg/e.py": "",
        "data.txt": "not a module",
    })
    assert iter_module_names(pkg) == [
        f"{pkg}.a", f"{pkg}.sub", f"{pkg}.sub.b", f"{pkg}.sub.deeper", f"{pkg}.sub.deeper.d", f"{pkg}.z",
    ]
    assert iter_module_names(pkg, recursive=False) == [f"{pkg}.a", f"{pkg}.sub", f"{pkg}.z"]
    assert iter_module_names(pkg, exclude=[f"{pkg}.sub*"]) == [f"{pkg}.a", f"{pkg}.z"]
    assert iter_module_names(pkg, exclude=[f"{pkg}.sub.deeper"]) == [f"{pkg}.a", f"{pkg}.sub", f"{pkg}.sub.b",
                                                                     f"{pkg}.z"]
    assert iter_module_names(pkg, exclude=["*.b", "*.z"]) == [f"{pkg}.a", f"{pkg}.sub", f"{pkg}.sub.deeper",
                                                              f"{pkg}.sub.deeper.d"]
    # Listing imports sub-*packages* (their __path__ is needed to recurse) but never plain modules.
    assert sorted(m for m in sys.modules if m.startswith(pkg + ".")) == [f"{pkg}.sub", f"{pkg}.sub.deeper"]


def test_routers_are_ordered_filtered_and_prefixed(make_package):
    pkg = make_package({
        "alpha.py": router_module("/alpha", name="alpha"),
        "beta.py": router_module("/beta", name="beta", extra="ROUTER_ORDER = 50"),
        "zeta.py": router_module("/zeta", name="zeta", extra="ROUTER_ORDER = 1"),
        "off.py": router_module("/off", name="off", extra="AUTOLOAD = False"),
        "_hidden.py": router_module("/hidden", name="hidden"),
        "norouter.py": "VALUE = 1\n",
        "notarouter.py": "router = 'not an APIRouter'\n",
        "many.py": textwrap.dedent("""
            from fastapi import APIRouter

            one, two = APIRouter(), APIRouter()

            @one.get("/many1", name="many1")
            async def m1():
                return {}

            @two.get("/many2", name="many2")
            async def m2():
                return {}

            router = one
            routers = [one, two, "ignored"]
        """),
        "api/__init__.py": 'ROUTER_PREFIX = "api/"\nROUTER_TAGS = ["api"]\n',
        "api/v2/__init__.py": 'ROUTER_PREFIX = "/v2"\nROUTER_TAGS = ["v2"]\n',
        "api/v2/things.py": router_module("/list", name="things", prefix="/things", tags='["things"]'),
    })
    fresh = FastAPI()
    included = include_routers(fresh, pkg)
    assert included == [f"{pkg}.zeta", f"{pkg}.beta", f"{pkg}.alpha", f"{pkg}.api.v2.things",
                        f"{pkg}.many", f"{pkg}.many"]  # `router` + the second entry of `routers`

    table = route_table(fresh)
    assert set(table) == {"/zeta", "/beta", "/alpha", "/api/v2/things/list", "/many1", "/many2"}
    assert table["/api/v2/things/list"] == ["api", "v2", "things"]
    assert table["/alpha"] == []

    pairs = discover_routers(pkg, exclude=[f"{pkg}.api*", f"{pkg}.many"])
    assert [module.__name__ for module, _ in pairs] == [f"{pkg}.zeta", f"{pkg}.beta", f"{pkg}.alpha"]


def test_router_order_decides_which_duplicate_route_wins(make_package):
    pkg = make_package({
        "first.py": router_module("/same", name="from_first"),
        "second.py": router_module("/same", name="from_second", extra="ROUTER_ORDER = 5"),
    })
    fresh = FastAPI()
    include_routers(fresh, pkg)
    assert TestClient(fresh).get("/same").json() == {"module": f"{pkg}.second"}


def test_root_package_prefix_applies_to_every_router(make_package):
    pkg = make_package({
        "__init__.py": 'ROUTER_PREFIX = "/root"\nROUTER_TAGS = ["root"]\n',
        "a.py": router_module("/a", name="a"),
        "sub/__init__.py": 'ROUTER_PREFIX = "sub"\n',
        "sub/b.py": router_module("/b", name="b"),
    })
    fresh = FastAPI()
    include_routers(fresh, pkg)
    table = route_table(fresh)
    assert table == {"/root/a": ["root"], "/root/sub/b": ["root"]}
    assert TestClient(fresh).get("/root/sub/b").json() == {"module": f"{pkg}.sub.b"}


def test_a_broken_module_fails_loudly(make_package):
    pkg = make_package({"ok.py": router_module("/ok", name="ok"), "broken.py": "raise RuntimeError('boom')\n"})
    with pytest.raises(RuntimeError, match="boom"):
        include_routers(FastAPI(), pkg)


def test_autoload_imports_every_module_of_every_package(make_package):
    first = make_package({"m1.py": "", "sub/__init__.py": "", "sub/m2.py": "", "_skip.py": "raise SystemExit"})
    second = make_package({"x.py": "", "skipme.py": "raise RuntimeError('excluded modules are not imported')"})
    loaded = autoload([first, "  ", "", f" {second} "], exclude=[f"{second}.skipme"])
    assert loaded == {
        first: [f"{first}.m1", f"{first}.sub", f"{first}.sub.m2"],
        second: [f"{second}.x"],
    }
    assert f"{first}.sub.m2" in sys.modules and f"{first}._skip" not in sys.modules
    assert [m.__name__ for m in import_modules(first, recursive=False)] == [f"{first}.m1", f"{first}.sub"]


# -------------------------------------------------------------- lazy exports
def test_names_are_importable_from_app_services():
    from app.services import ClamAVClient, create_user, get_llm
    from app.services.clamav import ClamAVClient as clamav_client
    from app.services.llm import get_llm as llm_getter
    from app.services.users import create_user as user_factory

    assert ClamAVClient is clamav_client
    assert create_user is user_factory
    assert get_llm is llm_getter


def test_names_are_importable_from_app_decorators():
    from app.decorators import cached, csrf_exempt, login_required, template
    from app.decorators.auth import login_required as auth_login_required
    from app.decorators.cache import cached as cache_cached
    from app.decorators.csrf import csrf_exempt as csrf_csrf_exempt
    from app.decorators.templating import template as templating_template

    assert login_required is auth_login_required
    assert cached is cache_cached
    assert csrf_exempt is csrf_csrf_exempt
    assert template is templating_template


def test_rate_limit_decorator_is_importable_from_app_decorators():
    from app.decorators import rate_limit

    assert not isinstance(rate_limit, types.ModuleType)
    assert callable(rate_limit("5/minute"))  # a decorator factory, usable as @rate_limit("5/minute")


def test_flash_function_is_importable_from_app_services():
    from app.services import flash

    assert not isinstance(flash, types.ModuleType)
    assert list(inspect.signature(flash).parameters)[:2] == ["request", "message"]


def test_other_lazy_packages():
    from app.middleware import RequestContextMiddleware
    from app.middleware.request_context import RequestContextMiddleware as real_middleware
    from app.models import Document, Upload, User
    from app.schemas import ChatRequest
    from app.utils import slugify

    assert RequestContextMiddleware is real_middleware
    assert {User.__tablename__, Document.__tablename__, Upload.__tablename__} <= {"users", "documents", "uploads"}
    assert ChatRequest.__module__ == "app.schemas.chat"
    assert slugify.__module__ == "app.utils.text"


def test_dir_lists_public_names_and_submodules():
    import app.decorators
    import app.services

    names = dir(app.services)
    assert {"create_user", "ClamAVClient", "get_llm", "save_upload", "clamav", "users", "llm"} <= set(names)
    assert names == sorted(names)
    assert {"login_required", "cached", "csrf_exempt", "template", "rate_limit_exempt"} <= set(dir(app.decorators))
    assert "_utils" not in dir(app.decorators)


def test_unknown_names_raise_attribute_and_import_errors():
    import app.services

    with pytest.raises(AttributeError, match="no attribute 'definitely_missing'"):
        app.services.definitely_missing  # noqa: B018
    with pytest.raises(ImportError):
        from app.services import definitely_missing  # noqa: F401
    with pytest.raises(AttributeError):
        app.services.__definitely_dunder__  # noqa: B018
    assert not hasattr(app.services, "__wrapped__")


def test_submodules_are_reachable_as_package_attributes():
    import app.services
    from app.services import users

    assert app.services.clamav.__name__ == "app.services.clamav"
    assert users is sys.modules["app.services.users"]


def test_lazy_exports_semantics_on_a_temp_package(make_package):
    pkg = make_package({
        "__init__.py": LAZY_INIT,
        "alpha.py": textwrap.dedent("""
            __all__ = ["exported"]

            def exported():
                return "alpha"

            def not_in_all():
                return "hidden"
        """),
        "beta.py": textwrap.dedent("""
            import os
            from json import dumps

            CONSTANT = 1

            def public():
                return "beta"

            def _private():
                return "private"

            class Thing:
                pass
        """),
        "gamma.py": "def public():\n    return 'gamma'\n\ndef only_gamma():\n    return 'g'\n",
        "_internal.py": "def hidden():\n    return 'internal'\n",
    })
    package = importlib.import_module(pkg)
    assert not [m for m in sys.modules if m.startswith(pkg + ".")]  # nothing imported yet

    assert package.exported() == "alpha"
    assert package.public() == "beta"  # the first module (sorted by name) wins a name clash
    assert f"{pkg}.gamma" not in sys.modules  # ... and later modules are not even imported
    assert package.only_gamma() == "g"
    assert package.Thing.__name__ == "Thing"
    assert package.public is package.public  # cached
    assert package.alpha.__name__ == f"{pkg}.alpha"  # submodule attribute

    for missing in ("not_in_all", "dumps", "os", "CONSTANT", "_private", "hidden", "_internal", "nope"):
        with pytest.raises(AttributeError):
            getattr(package, missing)
    with pytest.raises(ImportError):
        exec(f"from {pkg} import not_in_all", {})  # noqa: S102

    names = dir(package)
    assert {"exported", "public", "Thing", "only_gamma", "alpha", "beta", "gamma"} <= set(names)
    assert not {"not_in_all", "dumps", "os", "CONSTANT", "_private", "hidden", "_internal"} & set(names)


def test_public_names():
    module = importlib.import_module("app.core.static")
    names = public_names(module)
    assert {"StaticRegistry", "normalize_url_prefix", "parse_static_spec", "setup_static"} <= set(names)
    assert "Path" not in names and "FastAPI" not in names  # imported, not defined here
    assert public_names(importlib.import_module("app.decorators.csrf")) == ["csrf_exempt"]  # __all__ wins
