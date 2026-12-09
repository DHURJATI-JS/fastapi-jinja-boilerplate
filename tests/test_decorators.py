"""Decorators and auth dependencies, exercised inside a real app.

A NEW app is built with ``create_app()`` (all middleware, global CSRF/rate-limit
dependencies, auto-included routers) and this module's own ``APIRouter`` is included
before the first request. This module deliberately uses ``from __future__ import
annotations``: every annotation below is a string, exactly like in the app's routers,
and the decorators must still produce signatures FastAPI understands.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import sys
import threading
import uuid
from collections.abc import Awaitable, Callable, Iterator
from types import ModuleType
from typing import TYPE_CHECKING, Any, TypeVar
from urllib.parse import urlencode

import jinja2
import pytest
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.testclient import TestClient
from slowapi import Limiter
from sqlalchemy import delete, func, update
from sqlalchemy.ext.asyncio import AsyncSession

import app.main as main_module
from app.core.autoload import autoload
from app.core.config import get_settings
from app.core.rate_limit import _EMPTY_CONFIG, client_key, limiter
from app.core.templating import get_templates
from app.db.session import get_sessionmaker
from app.decorators.auth import CurrentUser, OptionalUser, login_required, require_user
from app.decorators.cache import cached
from app.decorators.csrf import csrf_exempt
from app.decorators.rate_limiting import rate_limit, rate_limit_exempt
from app.decorators.templating import template
from app.models.user import User
from tests.conftest import NONCE_HEADER_RE, register

if TYPE_CHECKING:  # importable for type checkers only - must not break the decorators
    from decimal import Decimal as OnlyForTypeCheckers

T = TypeVar("T")
TPL = "tests/decorated.html"
TEST_TEMPLATES = {
    TPL: (
        '<p id="value">{{ value }}</p>\n'
        '<p id="arg">{{ args.get("q", "") }}</p>\n'
        '<p id="user">{{ current_user.email if current_user else "anonymous" }}</p>\n'
        '<script nonce="{{ csp_nonce }}">/* ok */</script>\n'
    ),
}


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


# ------------------------------------------------------ the test router
router = APIRouter(prefix="/t", tags=["decorator-tests"])


@router.get("/no-request")
@login_required
async def no_request() -> dict[str, bool]:
    """Docstring kept by the decorator."""
    return {"ok": True}


@router.get("/with-request")
@login_required
async def with_request(request: Request) -> dict[str, Any]:
    return {"email": request.state.user.email}


@router.get("/sync")
@login_required
def sync_endpoint(request: Request) -> dict[str, Any]:
    return {"email": request.state.user.email, "on_event_loop": _on_event_loop(),
            "thread": threading.current_thread().name}


@router.get("/kwargs")
@login_required
async def kwargs_endpoint(q: str = "default", **kwargs: Any) -> dict[str, Any]:
    return {"q": q, "kwargs": kwargs}


@router.get("/current")
async def current(user: CurrentUser) -> dict[str, Any]:
    return {"email": user.email}


@router.get("/optional")
async def optional(user: OptionalUser) -> dict[str, Any]:
    return {"email": user.email if user else None}


@router.post("/hook")
@csrf_exempt
async def hook() -> dict[str, bool]:
    return {"ok": True}


@router.post("/guarded")
async def guarded() -> dict[str, bool]:
    return {"ok": True}


@router.get("/limited")
@rate_limit("2/minute")
async def limited(request: Request) -> dict[str, bool]:
    return {"ok": True}


@router.get("/unlimited")
@rate_limit_exempt
async def unlimited(request: Request) -> dict[str, bool]:
    return {"ok": True}


@router.get("/plain")
async def plain() -> dict[str, bool]:
    return {"ok": True}


@router.get("/tpl", response_class=HTMLResponse)
@template(TPL)
async def tpl_async() -> dict[str, Any]:
    return {"value": "<b>bold</b>"}


@router.get("/tpl/none", response_class=HTMLResponse)
@template(TPL)
async def tpl_none() -> None:
    return None


@router.get("/tpl/redirect")
@template(TPL)
async def tpl_redirect() -> Any:
    return RedirectResponse("/somewhere-else", status_code=303)


@router.get("/tpl/sync", response_class=HTMLResponse)
@template(TPL)
def tpl_sync() -> dict[str, Any]:
    return {"value": f"on-loop={_on_event_loop()}"}


@router.get("/tpl/created", response_class=HTMLResponse)
@template(TPL, status_code=201)
async def tpl_created() -> dict[str, Any]:
    return {"value": "created"}


@router.get("/tpl/item/{item_id}", response_class=HTMLResponse)
@template(TPL)
async def tpl_item(item_id: int, q: str = "") -> dict[str, Any]:
    return {"value": f"item={item_id * 2};q={q}"}


@router.get("/tpl/members", response_class=HTMLResponse)
@template(TPL)
@login_required
async def tpl_members(request: Request) -> dict[str, Any]:
    return {"value": f"member={request.state.user.email}"}


@router.get("/tpl/members-outer", response_class=HTMLResponse)
@login_required
@template(TPL)
def tpl_members_outer(request: Request) -> dict[str, Any]:
    return {"value": f"outer={request.state.user.email};on-loop={_on_event_loop()}"}


# ------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def deco_app() -> Iterator[FastAPI]:
    templates = get_templates()
    with pytest.MonkeyPatch.context() as mp:
        # create_app() would rebuild the process-wide Jinja environment; keep the
        # existing (identically configured) one so other test modules are unaffected.
        mp.setattr(main_module, "init_templates", lambda settings=None: templates)
        application = main_module.create_app()
    application.include_router(router)  # before the first request
    with pytest.MonkeyPatch.context() as mp:
        overlay = jinja2.ChoiceLoader([jinja2.DictLoader(TEST_TEMPLATES), templates.env.loader])
        mp.setattr(templates.env, "loader", overlay)
        yield application


@pytest.fixture
def deco_client(deco_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(deco_app, base_url="http://testserver") as test_client:
        yield test_client


@pytest.fixture
def member(deco_client: TestClient) -> str:
    """Register (and thereby log in) a user on the decorator test app; returns the e-mail."""
    return register(deco_client)


def run_db(client: TestClient, fn: Callable[[AsyncSession], Awaitable[T]]) -> T:
    assert client.portal is not None

    async def runner() -> T:
        async with get_sessionmaker()() as session:
            return await fn(session)

    return client.portal.call(runner)


def set_active(client: TestClient, email: str, active: bool) -> None:
    async def query(session: AsyncSession) -> None:
        await session.execute(update(User).where(func.lower(User.email) == email.lower()).values(is_active=active))
        await session.commit()

    run_db(client, query)


def delete_user(client: TestClient, email: str) -> None:
    async def query(session: AsyncSession) -> None:
        await session.execute(delete(User).where(func.lower(User.email) == email.lower()))
        await session.commit()

    run_db(client, query)


def page_part(page: str, element_id: str) -> str:
    start = page.index(f'<p id="{element_id}">') + len(f'<p id="{element_id}">')
    return page[start:page.index("</p>", start)]


# ------------------------------------------------- login_required (HTTP)
PROTECTED_URLS = ["/t/no-request", "/t/with-request", "/t/sync", "/t/kwargs?kwargs=1", "/t/current",
                  "/t/tpl/members", "/t/tpl/members-outer"]


@pytest.mark.parametrize("url", PROTECTED_URLS)
def test_anonymous_browser_is_redirected_to_login_with_next(deco_client, url):
    response = deco_client.get(url, follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/auth/login?" + urlencode({"next": url})


@pytest.mark.parametrize("url", PROTECTED_URLS)
def test_anonymous_api_client_gets_401_json(deco_client, url):
    response = deco_client.get(url, headers={"Accept": "application/json"}, follow_redirects=False)

    assert response.status_code == 401
    assert response.json() == {"detail": "Authentication required"}


def test_login_required_async_endpoint_without_request_parameter(deco_client, member):
    response = deco_client.get("/t/no-request")

    assert response.status_code == 200
    assert response.json() == {"ok": True}


def test_login_required_puts_the_user_on_request_state(deco_client, member):
    response = deco_client.get("/t/with-request")

    assert response.status_code == 200
    assert response.json() == {"email": member}


def test_login_required_sync_endpoint_runs_in_the_threadpool(deco_client, member):
    response = deco_client.get("/t/sync")

    assert response.status_code == 200
    body = response.json()
    assert body["email"] == member
    assert body["on_event_loop"] is False
    assert body["thread"] != threading.current_thread().name


def test_login_required_endpoint_with_var_keyword_parameters(deco_client, member):
    # FastAPI exposes **kwargs as a query parameter literally named "kwargs".
    response = deco_client.get("/t/kwargs", params={"q": "hi", "kwargs": "1"})

    assert response.status_code == 200
    body = response.json()
    assert body["q"] == "hi"
    assert "_login_required_user" not in body["kwargs"]  # the injected value never leaks


def test_login_required_does_not_add_query_parameters_to_openapi(deco_app):
    paths = deco_app.openapi()["paths"]

    assert paths["/t/no-request"]["get"].get("parameters", []) == []
    with_request_params = [p["name"] for p in paths["/t/with-request"]["get"].get("parameters", [])]
    assert with_request_params == []
    kwargs_params = [p["name"] for p in paths["/t/kwargs"]["get"]["parameters"]]
    assert "q" in kwargs_params
    assert "_login_required_user" not in kwargs_params


# ------------------------------------------- login_required (signatures)
def test_login_required_resolves_string_annotations_and_keeps_metadata():
    params = inspect.signature(with_request).parameters

    assert list(params) == ["request", "_login_required_user"]
    assert params["request"].annotation is Request  # not the string "Request"
    extra = params["_login_required_user"]
    assert extra.kind is inspect.Parameter.KEYWORD_ONLY
    assert extra.default.dependency is require_user
    assert with_request.__name__ == "with_request"
    assert with_request.__wrapped__.__name__ == "with_request"
    assert no_request.__doc__ == "Docstring kept by the decorator."
    assert inspect.iscoroutinefunction(with_request)
    assert not inspect.iscoroutinefunction(sync_endpoint)


def test_login_required_inserts_its_parameter_before_var_keyword():
    params = inspect.signature(kwargs_endpoint).parameters

    assert list(params) == ["q", "_login_required_user", "kwargs"]
    assert [p.kind for p in params.values()] == [
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.VAR_KEYWORD,
    ]


async def test_login_required_wrappers_strip_the_injected_value():
    @login_required
    async def async_target(a: int, **kw: Any) -> tuple[int, dict[str, Any]]:
        return a, kw

    @login_required
    def sync_target(a: int, *, b: int = 0) -> tuple[int, int]:
        return a, b

    assert await async_target(1, _login_required_user=object(), extra=2) == (1, {"extra": 2})
    assert sync_target(5, b=6, _login_required_user=object()) == (5, 6)
    assert list(inspect.signature(sync_target).parameters) == ["a", "b", "_login_required_user"]


def test_login_required_tolerates_annotations_that_only_exist_for_type_checkers():
    def target(amount: OnlyForTypeCheckers) -> None:
        return None

    wrapped = login_required(target)

    params = inspect.signature(wrapped).parameters
    assert params["amount"].annotation == "OnlyForTypeCheckers"  # left unresolved, no crash
    assert "_login_required_user" in params


# ------------------------------------------- CurrentUser / OptionalUser
def test_optional_and_current_user_dependencies(deco_client):
    assert deco_client.get("/t/optional").json() == {"email": None}

    email = register(deco_client)

    assert deco_client.get("/t/optional").json() == {"email": email}
    assert deco_client.get("/t/current").json() == {"email": email}


def test_deactivated_user_is_logged_out_and_stays_logged_out(deco_client, member):
    set_active(deco_client, member, False)

    assert deco_client.get("/t/optional").json() == {"email": None}
    assert deco_client.cookies.get(get_settings().session_cookie_name) is None  # cleared by the server

    set_active(deco_client, member, True)
    assert deco_client.get("/t/optional").json() == {"email": None}
    response = deco_client.get("/t/current", follow_redirects=False)
    assert response.status_code == 303


def test_deleted_user_is_treated_as_anonymous(deco_client, member):
    delete_user(deco_client, member)

    response = deco_client.get("/t/with-request", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/auth/login?next=%2Ft%2Fwith-request"
    assert deco_client.get("/t/optional").json() == {"email": None}


# ------------------------------------------------------ @template(...)
def test_template_renders_the_returned_dict_with_the_default_context(deco_client):
    response = deco_client.get("/t/tpl", params={"q": "<i>raw</i>"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert page_part(response.text, "value") == "&lt;b&gt;bold&lt;/b&gt;"  # autoescaped
    assert page_part(response.text, "arg") == "&lt;i&gt;raw&lt;/i&gt;"  # raw request args, escaped
    assert page_part(response.text, "user") == "anonymous"
    header_nonce = NONCE_HEADER_RE.findall(response.headers["content-security-policy"])[0]
    assert f'nonce="{header_nonce}"' in response.text


def test_template_with_a_none_result_renders_an_empty_context(deco_client):
    response = deco_client.get("/t/tpl/none")

    assert response.status_code == 200
    assert page_part(response.text, "value") == ""


def test_template_passes_responses_through(deco_client):
    response = deco_client.get("/t/tpl/redirect", follow_redirects=False)

    assert response.status_code == 303
    assert response.headers["location"] == "/somewhere-else"


def test_template_runs_sync_functions_in_the_threadpool(deco_client):
    response = deco_client.get("/t/tpl/sync")

    assert response.status_code == 200
    assert page_part(response.text, "value") == "on-loop=False"


def test_template_uses_the_given_status_code(deco_client):
    response = deco_client.get("/t/tpl/created")

    assert response.status_code == 201
    assert page_part(response.text, "value") == "created"


def test_template_keeps_path_and_query_parameter_handling(deco_client):
    response = deco_client.get("/t/tpl/item/21", params={"q": "x"})
    assert response.status_code == 200
    assert page_part(response.text, "value") == "item=42;q=x"

    invalid = deco_client.get("/t/tpl/item/not-a-number", headers={"Accept": "application/json"})
    assert invalid.status_code == 422


def test_template_stacks_on_top_of_login_required(deco_client):
    anonymous = deco_client.get("/t/tpl/members", follow_redirects=False)
    assert anonymous.status_code == 303

    email = register(deco_client)
    response = deco_client.get("/t/tpl/members")

    assert response.status_code == 200
    assert page_part(response.text, "value") == f"member={email}"
    assert page_part(response.text, "user") == email

    # the other stacking order works too (and the sync body still runs off the event loop)
    outer = deco_client.get("/t/tpl/members-outer")
    assert outer.status_code == 200
    assert page_part(outer.text, "value") == f"outer={email};on-loop=False"


def test_template_keeps_the_endpoint_signature_and_name():
    assert tpl_item.__name__ == "tpl_item"
    assert list(inspect.signature(tpl_item).parameters) == ["item_id", "q"]
    assert inspect.iscoroutinefunction(tpl_sync)  # sync bodies are wrapped, not run on the loop


# ----------------------------------- csrf_exempt / rate-limit aliases
def test_csrf_exempt_route_accepts_posts_without_a_token(deco_client):
    assert hook.__csrf_exempt__ is True
    assert deco_client.post("/t/hook").status_code == 200
    assert deco_client.post("/t/guarded").status_code == 403


def test_rate_limit_alias_limits_the_route(deco_client):
    codes = [deco_client.get("/t/limited").status_code for _ in range(3)]

    assert codes == [200, 200, 429]


def test_rate_limit_exempt_alias_and_default_limits_on_a_router_added_after_create_app(deco_client, monkeypatch):
    strict = Limiter(key_func=client_key, default_limits=["2/minute"], config_filename=str(_EMPTY_CONFIG))
    monkeypatch.setattr(limiter, "_default_limits", strict._default_limits)

    assert [deco_client.get("/t/plain").status_code for _ in range(3)] == [200, 200, 429]
    assert [deco_client.get("/t/unlimited").status_code for _ in range(5)] == [200] * 5


def test_decorators_package_re_exports_public_decorators():
    import app.decorators as decorators

    assert decorators.login_required is login_required
    assert decorators.CurrentUser is CurrentUser
    assert decorators.OptionalUser is OptionalUser
    assert decorators.csrf_exempt is csrf_exempt
    assert decorators.template is template
    assert decorators.rate_limit_exempt is rate_limit_exempt
    assert decorators.cached is cached
    with pytest.raises(AttributeError):
        _ = decorators.no_such_decorator


def test_documented_package_import_of_rate_limit_is_the_decorator():
    from app.decorators import rate_limit as exported  # as in app/decorators/__init__.py's docstring

    assert exported is rate_limit


def test_module_named_like_its_export_is_shadowed_so_the_scaffold_avoids_it(tmp_path, monkeypatch):
    """Python binds ``pkg.shout`` to the *submodule* as soon as ``pkg/shout.py`` is imported
    (autoload imports everything at startup), hiding a function ``shout`` defined in it.
    That is why ``manage.py new decorator shout`` writes ``shout_decorator.py`` and why the
    built-in rate-limit decorator lives in ``rate_limiting.py``."""
    package = f"lazy_pkg_{uuid.uuid4().hex[:8]}"
    (tmp_path / package).mkdir()
    (tmp_path / package / "__init__.py").write_text(
        "from app.core.autoload import lazy_exports\n\n__getattr__, __dir__ = lazy_exports(__name__)\n",
        encoding="utf-8")
    (tmp_path / package / "shout.py").write_text(  # the layout to avoid
        "__all__ = ['shout']\n\n\ndef shout(fn):\n    return fn\n", encoding="utf-8")
    (tmp_path / package / "whisper_decorator.py").write_text(  # the scaffold's layout
        "__all__ = ['whisper']\n\n\ndef whisper(fn):\n    return fn\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        autoload([package])  # what create_app() does for AUTOLOAD_PACKAGES at startup
        imported = importlib.import_module(package)
        assert isinstance(imported.shout, ModuleType)  # == from <package> import shout: the module
        exported = imported.whisper  # == from <package> import whisper: the function
        assert not isinstance(exported, ModuleType)
        assert exported(len) is len
    finally:
        for name in [n for n in sys.modules if n == package or n.startswith(package + ".")]:
            del sys.modules[name]
