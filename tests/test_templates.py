"""Jinja2 setup and ``render()`` (``app/core/templating.py``).

Test templates live in a temp folder that is added through ``EXTRA_TEMPLATE_DIRS`` on a fresh
``create_app()``; the global Jinja environment that ``create_app`` replaces is restored after
every test. Context values are rendered one per line (``key=value``) and parsed back.
"""

from __future__ import annotations

import html
import json
import sys
from types import SimpleNamespace

import jinja2
import pytest
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.testclient import TestClient
from markupsafe import Markup
from starlette.requests import Request as StarletteRequest

from app.core import templating
from app.core.config import Settings, get_settings
from app.core.templating import (
    context_processor,
    create_environment,
    get_templates,
    render,
    render_string,
    render_template,
    safe_url,
)
from app.services.flash_messages import flash
from tests.conftest import NONCE_HEADER_RE, register

DEFAULT_KEYS = ("request", "args", "query_params", "path_params", "params", "csp_nonce", "csrf_token",
                "static_urls", "current_user", "get_flashed_messages")

TEMPLATES = {
    "t/ctx.html": "\n".join([
        *(f"has_{key}={{{{ {key} is defined }}}}" for key in DEFAULT_KEYS),
        "args_is_query_params={{ args is sameas query_params }}",
        "args_is_request_query={{ args is sameas request.query_params }}",
        "args_q={{ args.get('q') }}",
        "args_pages={{ args.getlist('page') | tojson }}",
        "path_item={{ path_params.get('item') }}",
        "params={{ params | tojson }}",
        "nonce={{ csp_nonce }}",
        "csrf={{ csrf_token }}",
        "static_urls={{ static_urls | tojson }}",
        "user={{ current_user | tojson }}",
        "flashes={{ get_flashed_messages() | tojson }}",
        "path={{ request.url.path }}",
        "extra={{ extra | default('-') }}",
        "",
    ]),
    "t/override.html": "\n".join([
        "nonce={{ csp_nonce }}",
        "args={{ args }}",
        "params={{ params | tojson }}",
        "static_urls={{ static_urls | tojson }}",
        "user={{ current_user | tojson }}",
        "path={{ request.url.path }}",
        "",
    ]),
    "t/simple.html": "Hello {{ name }}!|{{ csp_nonce }}|{{ csrf_token }}",
    "t/plain.txt": "text: {{ x }}",
    "t/proc.html": "from_processor={{ from_processor }}|extra={{ extra }}",
    "t/links.html": "\n".join([
        "url_path={{ url_path('login_page') }}",
        "url_for={{ url_for('login_page') }}",
        "static_mount={{ url_path('static', path='css/app.css') }}",
        "static={{ static('css/app.css') }}",
        "media={{ static('x.png', folder='media', version=False) }}",
        '<a href="{{ u | safe_url }}">link</a>',
        "{{ csrf_input() }}",
        "",
    ]),
    "t/filters.html": "\n".join([
        '<script nonce="{{ csp_nonce }}">',
        "{% filter minify_js %}",
        "const limit = 10;",
        'if (count < limit && ready) {  start ( "go" ) ;  }',
        "const user = {{ v | tojson }};",
        "{% endfilter %}",
        "</script>",
        '<style nonce="{{ csp_nonce }}">{% filter minify_css %}a > b {  color : red ;  }{% endfilter %}</style>',
        "<p>{{ v | minify_js }}</p>",
        "",
    ]),
}


def parse(text: str) -> dict[str, str]:
    """``key=value`` lines -> dict (values HTML-unescaped)."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line and not line.startswith("<"):
            key, value = line.split("=", 1)
            out[key.strip()] = html.unescape(value)
    return out


def header_nonce(response) -> str:
    match = NONCE_HEADER_RE.search(response.headers["content-security-policy"])
    assert match
    return match.group(1)


# ------------------------------------------------------------------- fixture
@pytest.fixture
def tpl(tmp_path, monkeypatch):
    """A fresh create_app() whose Jinja loader also searches a temp folder, plus test routes."""
    from app.decorators.templating import template
    from app.main import create_app

    folder = tmp_path / "templates"
    for name, source in TEMPLATES.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(source, encoding="utf-8")

    monkeypatch.setattr(templating, "_templates", templating._templates)
    monkeypatch.setattr(templating, "_param_filter", templating._param_filter)
    monkeypatch.setattr(templating, "_context_processors", list(templating._context_processors))
    application = create_app(Settings(EXTRA_TEMPLATE_DIRS=[str(folder)]))
    seen: dict[str, object] = {}
    router = APIRouter(prefix="/__t")

    @router.get("/ctx/{item}", response_class=HTMLResponse)
    async def ctx_page(item: str) -> HTMLResponse:
        return render("t/ctx.html", {"extra": "from-route"})  # no request= : picked up automatically

    @router.get("/override", response_class=HTMLResponse)
    async def override_page() -> HTMLResponse:
        return render("t/override.html", {
            "csp_nonce": "MINE", "args": "mine", "params": {"p": "mine"},
            "static_urls": {"only": "/only"}, "current_user": {"id": 0}, "request": "not-a-request",
        })

    @router.get("/forge-login")
    async def forge_login(request: Request) -> RedirectResponse:
        # A session that names a user but has no server-side session id behind it.
        request.session["user_id"] = 7
        request.session["user_email"] = "e@example.com"
        return RedirectResponse("/__t/ctx/1", status_code=303)

    @router.get("/flash")
    async def flash_and_redirect(request: Request) -> RedirectResponse:
        flash(request, "hello <b>world</b>", "success")
        return RedirectResponse("/__t/ctx/1", status_code=303)

    @router.get("/explicit", response_class=HTMLResponse)
    async def explicit(request: Request) -> HTMLResponse:
        return render("t/simple.html", {"name": "explicit"}, request=request)

    @router.get("/status", response_class=HTMLResponse)
    async def status_page() -> HTMLResponse:
        return render("t/simple.html", {"name": "teapot"}, status_code=418, headers={"X-Extra": "1"})

    @router.get("/txt", response_class=HTMLResponse)
    async def txt(x: str) -> HTMLResponse:
        return render("t/plain.txt", {"x": x})

    @router.get("/mutation", response_class=HTMLResponse)
    async def mutation() -> HTMLResponse:
        context = {"name": "m"}
        response = render("t/simple.html", context)
        seen["context_after_render"] = dict(context)
        return response

    @router.get("/render-string", response_class=PlainTextResponse)
    async def rendered_string() -> PlainTextResponse:
        return PlainTextResponse(render_string("t/ctx.html", {"extra": "rs"}))

    @router.get("/filters", response_class=HTMLResponse)
    async def filters(v: str) -> HTMLResponse:
        return render("t/filters.html", {"v": v})

    @router.get("/links", response_class=HTMLResponse)
    async def links(u: str = "") -> HTMLResponse:
        return render("t/links.html", {"u": u})

    @router.get("/proc", response_class=HTMLResponse)
    async def proc() -> HTMLResponse:
        return render("t/proc.html", {"extra": "from-route"})

    @router.get("/decorated", response_class=HTMLResponse)
    @template("t/simple.html")
    async def decorated(name: str = "deco"):
        if name == "redirect":
            return RedirectResponse("/", status_code=303)
        return {"name": name}

    @router.post("/echo", response_class=PlainTextResponse)
    async def echo() -> str:
        return "ok"

    application.include_router(router)
    with TestClient(application) as test_client:  # runs the lifespan (creates the DB tables)
        yield SimpleNamespace(app=application, client=test_client, folder=folder, seen=seen)


# ------------------------------------------------------------ default context
def test_render_passes_every_default_context_value(tpl):
    response = tpl.client.get("/__t/ctx/abc")
    assert response.status_code == 200
    values = parse(response.text)
    for key in DEFAULT_KEYS:
        assert values[f"has_{key}"] == "True", key
    assert values["extra"] == "from-route"
    assert values["path"] == "/__t/ctx/abc"


def test_args_and_path_params_are_the_raw_request_values(tpl):
    response = tpl.client.get(
        "/__t/ctx/abc%3Cx%3E",
        params=[("q", "<script>alert(1)</script>"), ("page", "2"), ("page", "3"), ("password", "hunter2")],
    )
    values = parse(response.text)
    assert values["args_is_query_params"] == "True"
    assert values["args_is_request_query"] == "True"  # args IS request.query_params
    assert values["args_q"] == "<script>alert(1)</script>"
    assert json.loads(values["args_pages"]) == ["2", "3"]
    assert values["path_item"] == "abc<x>"
    # raw values are still autoescaped on output
    assert "<script>alert(1)</script>" not in response.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in response.text


def test_params_are_filtered_first(tpl):
    response = tpl.client.get("/__t/ctx/abc%3Cx%3E", params=[
        ("q", "<script>alert(1)</script>"), ("page", "2"), ("page", "3"), ("item", "from-query"),
        ("file", "..\\..\\Windows\\win.ini"), ("abs", "C:\\boot.ini"), ("next", "javascript:alert(1)"),
        ("password", "hunter2"), ("token", "t0k"), ("csrf_token", "c"), ("bad key!", "x"),
    ])
    params = json.loads(parse(response.text)["params"])
    assert params == {
        "item": "abcx",  # path parameter wins over the query parameter, HTML chars stripped
        "q": "scriptalert(1)/script",
        "page": ["2", "3"],
        "file": "Windows/win.ini",  # OS path rules: no '..' / drive
        "abs": "boot.ini",
        "next": "",  # script-capable URL scheme dropped
    }


def test_csp_nonce_in_context_matches_the_response_header(tpl):
    response = tpl.client.get("/__t/ctx/1")
    nonce = parse(response.text)["nonce"]
    assert nonce and nonce == header_nonce(response)
    assert parse(tpl.client.get("/__t/ctx/1").text)["nonce"] != nonce  # fresh per request


def test_csrf_token_in_context_is_valid_for_the_session(tpl):
    token = parse(tpl.client.get("/__t/ctx/1").text)["csrf"]
    assert len(token) > 40
    assert tpl.client.post("/__t/echo", data={"csrf_token": token}).text == "ok"
    assert tpl.client.post("/__t/echo", data={"csrf_token": "forged"}).status_code == 403
    assert tpl.client.post("/__t/echo").status_code == 403


def test_static_urls_current_user_and_flashed_messages(tpl):
    anonymous = parse(tpl.client.get("/__t/ctx/1").text)
    assert json.loads(anonymous["static_urls"]) == {"static": "/static", "media": "/media"}
    assert json.loads(anonymous["user"]) is None
    assert json.loads(anonymous["flashes"]) == []

    # Only a valid server-side session makes a logged-in user: a cookie that merely
    # names a user id is ignored (and wiped).
    forged = tpl.client.get("/__t/forge-login")
    assert forged.status_code == 200
    assert json.loads(parse(forged.text)["user"]) is None

    email = register(tpl.client)  # a real login
    tpl.client.get("/__t/ctx/2")  # shows (and so consumes) any flash the sign-up left
    logged_in = tpl.client.get("/__t/flash")  # flashes a message, redirects to the page
    assert logged_in.status_code == 200
    values = parse(logged_in.text)
    user = json.loads(values["user"])
    assert user["email"] == email and isinstance(user["id"], int)
    assert json.loads(values["flashes"]) == [{"message": "hello <b>world</b>", "category": "success"}]
    assert "<b>world</b>" not in logged_in.text  # tojson escapes '<' too

    assert json.loads(parse(tpl.client.get("/__t/ctx/2").text)["flashes"]) == []  # shown once


def test_user_context_overrides_defaults_but_not_the_request(tpl):
    response = tpl.client.get("/__t/override", params={"q": "zzz"})
    values = parse(response.text)
    assert values["nonce"] == "MINE" != header_nonce(response)
    assert values["args"] == "mine"
    assert json.loads(values["params"]) == {"p": "mine"}
    assert json.loads(values["static_urls"]) == {"only": "/only"}
    assert json.loads(values["user"]) == {"id": 0}
    assert values["path"] == "/__t/override"  # `request` always stays the real request


def test_render_does_not_mutate_the_callers_context(tpl):
    assert tpl.client.get("/__t/mutation").status_code == 200
    assert tpl.seen["context_after_render"] == {"name": "m"}


def test_render_with_status_code_headers_and_security_headers(tpl):
    response = tpl.client.get("/__t/status")
    assert response.status_code == 418
    assert response.headers["x-extra"] == "1"
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.text.startswith("Hello teapot!|")


def test_render_with_explicit_request(tpl):
    response = tpl.client.get("/__t/explicit")
    assert response.status_code == 200 and response.text.startswith("Hello explicit!|")


def test_render_outside_a_request_raises(tpl):
    with pytest.raises(RuntimeError, match="outside of a request"):
        render("t/simple.html", {"name": "x"})
    assert render_template is render


def test_render_with_a_hand_built_request_outside_the_middleware(tpl):
    scope = {"type": "http", "method": "GET", "path": "/x", "raw_path": b"/x", "query_string": b"a=1&b=%3Cb%3E",
             "headers": [], "app": tpl.app, "path_params": {}}
    response = render("t/simple.html", {"name": "<i>"}, request=StarletteRequest(scope))
    assert response.status_code == 200
    assert response.body == b"Hello &lt;i&gt;!||"  # no nonce/session outside the middleware stack


def test_render_string_inside_a_request_uses_the_defaults(tpl):
    values = parse(tpl.client.get("/__t/render-string").text)
    assert values["has_request"] == values["has_csrf_token"] == "True"
    assert values["extra"] == "rs"
    assert values["nonce"]


def test_render_string_without_a_request_uses_only_the_given_context(tpl):
    assert render_string("t/simple.html", {"name": "<b>"}) == "Hello &lt;b&gt;!||"


def test_template_decorator_renders_dicts_and_passes_responses_through(tpl):
    assert tpl.client.get("/__t/decorated").text.startswith("Hello deco!|")
    redirect = tpl.client.get("/__t/decorated", params={"name": "redirect"}, follow_redirects=False)
    assert redirect.status_code == 303 and redirect.headers["location"] == "/"


# ---------------------------------------------------------------- autoescape
@pytest.fixture
def jinja_env(tmp_path):
    """The app's Jinja environment (create_environment) reading templates from a temp folder."""
    env = create_environment(get_settings())
    env.loader = jinja2.FileSystemLoader(str(tmp_path))
    return env, tmp_path


@pytest.mark.parametrize("name", ["a.html", "a.htm", "a.xml", "a.svg", "a.txt", "a.j2", "a.jinja",
                                  "a.html.j2", "a.css", "a.js", "a.weird", "noext"])
def test_autoescape_is_on_for_every_template_extension(jinja_env, name):
    env, folder = jinja_env
    (folder / name).write_text("{{ x }}", encoding="utf-8")
    assert env.get_template(name).render(x="<b>&'\"") == "&lt;b&gt;&amp;&#39;&#34;"


def test_autoescape_is_on_for_string_templates(jinja_env):
    env, _ = jinja_env
    assert env.from_string("{{ x }}").render(x="<img src=x onerror=alert(1)>") == \
        "&lt;img src=x onerror=alert(1)&gt;"
    assert env.from_string("{{ x }}").render(x=Markup("<em>trusted</em>")) == "<em>trusted</em>"


@pytest.mark.skipif(sys.platform != "win32", reason="Win32 file name aliases")
@pytest.mark.parametrize("alias", ["page.html.", "page.html::$DATA", "PAGE.HTML"])
def test_windows_template_name_aliases_are_still_escaped(jinja_env, alias):
    env, folder = jinja_env
    (folder / "page.html").write_text("{{ x }}", encoding="utf-8")
    assert env.get_template(alias).render(x="<b>") == "&lt;b&gt;"


def test_txt_template_rendered_through_render_is_escaped(tpl):
    response = tpl.client.get("/__t/txt", params={"x": "<script>alert(1)</script>"})
    assert response.text == "text: &lt;script&gt;alert(1)&lt;/script&gt;"


# ------------------------------------------------------------ minify filters
def test_minify_filter_blocks_stay_markup_and_variables_stay_escaped(jinja_env):
    env, _ = jinja_env
    block = env.from_string('{% filter minify_js %}if (a < b && c > d) {  x = "y" ;  }{% endfilter %}').render()
    assert block == 'if(a<b&&c>d){x="y";}'  # no double escaping of trusted template text
    css = env.from_string("{% filter minify_css %}a > b {  color : red ;  }{% endfilter %}").render()
    assert css == "a>b{color:red}"

    hostile = "</script><script>alert(1)</script>"
    assert env.from_string("{{ v | minify_js }}").render(v=hostile) == \
        "&lt;/script&gt;&lt;script&gt;alert(1)&lt;/script&gt;"
    assert env.from_string("{{ v | minify_css }}").render(v="a{}</style>") == "a{}&lt;/style&gt;"
    assert env.from_string("{{ v | minify_js }}").render(v=Markup("a < b")) == "a<b"  # Markup in, Markup out


def test_minify_filters_in_a_rendered_page(tpl):
    hostile = "</script><script>alert(1)</script>"
    response = tpl.client.get("/__t/filters", params={"v": hostile})
    body, nonce = response.text, header_nonce(response)
    assert f'<script nonce="{nonce}">' in body and f'<style nonce="{nonce}">' in body
    assert 'if(count<limit&&ready){start("go");}' in body
    assert "const user=\"\\u003c/script\\u003e\\u003cscript\\u003ealert(1)\\u003c/script\\u003e\";" in body
    assert "a>b{color:red}" in body
    assert "<p>&lt;/script&gt;&lt;script&gt;alert(1)&lt;/script&gt;</p>" in body
    assert hostile not in body


# ------------------------------------------------------------- url helpers
@pytest.mark.parametrize("value", [
    "javascript:alert(1)", "JaVaScRiPt:alert(1)", " javascript:alert(1)", "java\tscript:alert(1)",
    "\x01javascript:alert(1)", "data:text/html,<script>alert(1)</script>", "vbscript:msgbox(1)",
    "//evil.example", "/\\evil.example", "\\\\evil.example", "tel:123", "ftp://example.com", "", "   ", None,
])
def test_safe_url_blocks_dangerous_urls(value):
    assert safe_url(value) == "#"
    assert safe_url(value, "/fallback") == "/fallback"


@pytest.mark.parametrize("value", ["https://example.com/x?y=1", "http://example.com", "mailto:a@example.com",
                                   "/relative?x=1", "page.html", "#frag", "?q=1"])
def test_safe_url_allows_normal_links(value):
    assert safe_url(value) == value


def test_links_csrf_input_and_url_path_in_a_page(tpl):
    response = tpl.client.get("/__t/links", params={"u": 'javascript:alert("x")'})
    values = parse(response.text)
    assert values["url_path"] == "/auth/login"  # relative ...
    assert values["url_for"] == "http://testserver/auth/login"  # ... unlike Starlette's url_for
    assert values["static_mount"] == "/static/css/app.css"
    assert values["static"].startswith("/static/css/app.css?v=")
    assert values["media"] == "/media/x.png"
    assert '<a href="#">link</a>' in response.text
    assert '<input type="hidden" name="csrf_token" value="' in response.text

    quoted = tpl.client.get("/__t/links", params={"u": '/x?a=1&b="2"'})
    assert '<a href="/x?a=1&amp;b=&#34;2&#34;">link</a>' in quoted.text


def test_csrf_input_and_meta_escape_the_token(jinja_env):
    env, _ = jinja_env
    settings = get_settings()
    hostile = '"><script>alert(1)</script>'
    rendered = env.from_string("{{ csrf_input() }}").render(csrf_token=hostile)
    assert rendered == (f'<input type="hidden" name="{settings.CSRF_FIELD_NAME}" '
                        'value="&#34;&gt;&lt;script&gt;alert(1)&lt;/script&gt;">')
    meta = env.from_string("{{ csrf_meta() }}").render(csrf_token=hostile)
    assert '<meta name="csrf-token" content="&#34;&gt;&lt;script&gt;' in meta
    assert f'<meta name="csrf-header" content="{settings.CSRF_HEADER_NAME}">' in meta
    assert env.from_string("{{ csrf_input() }}").render() == \
        f'<input type="hidden" name="{settings.CSRF_FIELD_NAME}" value="">'


def test_environment_globals_and_options(jinja_env):
    env, _ = jinja_env
    settings = get_settings()
    assert env.globals["app_name"] == settings.APP_NAME
    assert env.globals["app_env"] == settings.APP_ENV
    for name in ("csrf_input", "csrf_meta", "url_path", "static", "now"):
        assert callable(env.globals[name]), name
    for name in ("minify_js", "minify_css", "safe_url"):
        assert name in env.filters
    assert env.from_string("{% if true %}\n  x\n{% endif %}\n").render() == "  x\n"  # trim/lstrip blocks
    assert env.globals["now"]().tzinfo is not None


def test_global_templates_search_the_extra_template_dirs(tpl):
    loader = get_templates().env.loader
    assert isinstance(loader, jinja2.FileSystemLoader)
    assert loader.searchpath[0] == str(get_settings().TEMPLATES_DIR)
    assert str(tpl.folder) in loader.searchpath


# --------------------------------------------------------- context processors
def test_context_processor_values_reach_every_template(tpl):
    def processor(request):
        return {"from_processor": f"yes:{request.url.path}", "extra": "from-processor"}

    assert context_processor(processor) is processor  # usable as a decorator
    context_processor(processor)  # registering twice does not duplicate it
    assert templating._context_processors.count(processor) == 1

    assert tpl.client.get("/__t/proc").text == "from_processor=yes:/__t/proc|extra=from-route"  # route wins
    values = parse(tpl.client.get("/__t/ctx/1").text)
    assert values["extra"] == "from-route"


def test_context_processor_overrides_defaults(tpl):
    @context_processor
    def nonce_override(request):
        return {"csp_nonce": "from-processor"}

    assert parse(tpl.client.get("/__t/ctx/1").text)["nonce"] == "from-processor"
