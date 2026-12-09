"""Jinja2 setup and the :func:`render` helper.

``render("pages/about.html", {"title": "About"})`` is all an endpoint needs:

* the template path and the context dict are the only arguments - the current request is
  picked up automatically (pass ``request=`` explicitly if you prefer);
* by default every template receives the request and its arguments as-is:
  ``request``, ``args`` (= ``query_params``) and ``path_params``;
* plus ``params``: the same URL parameters **filtered first** (see ``app/core/url_params.py``);
* plus security values: ``csp_nonce`` (use on every ``<script>``/``<style>``),
  ``csrf_token`` and the helpers ``csrf_input()`` / ``csrf_meta()``;
* plus ``static_urls`` (URL of every static folder), ``current_user`` and
  ``get_flashed_messages()``.

Autoescaping is always on (HTML/XML templates *and* templates rendered from strings).
Your own context wins over the defaults. Register extra per-request values with
:func:`context_processor`.

Wiring: ``create_app()`` (``app/main.py``) calls :func:`init_templates` once at startup.
The "current request" is provided by ``app/middleware/request_context.py``.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import jinja2
from markupsafe import Markup
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import HTMLResponse
from starlette.routing import NoMatchFound
from starlette.templating import Jinja2Templates

from app.core.config import Settings, get_settings
from app.core.minify import minify_css, minify_js
from app.core.url_params import ParamFilter, filter_url_params
from app.middleware.request_context import get_current_request

logger = logging.getLogger(__name__)

ContextProcessor = Callable[[Request], Mapping[str, Any]]

# Process-wide state: the first two are set by init_templates(), the list grows with @context_processor.
_templates: Jinja2Templates | None = None
_param_filter: ParamFilter | None = None
_context_processors: list[ContextProcessor] = []

AUTOESCAPE_EXTENSIONS = ("html", "htm", "xml", "xhtml", "svg", "jinja", "jinja2", "j2")


# ----------------------------------------------------------------- filters
def _minify_filter(minifier: Callable[[str], str]) -> Callable[[Any], Any]:
    """Wrap a minifier as a Jinja filter: ``{% filter minify_js %}...{% endfilter %}``."""
    def _filter(value: Any) -> Any:
        # Block content inside {% filter minify_js %} is trusted template text (Markup):
        # keep it Markup. Plain variables stay plain str so autoescaping still applies.
        if isinstance(value, Markup):
            return Markup(minifier(str(value)))  # noqa: S704 - input was already Markup (trusted)
        return minifier(str(value))

    return _filter


# Spaces, control characters and invisible Unicode characters (zero-width, line separators, BOM).
_URL_INVISIBLE_RE = re.compile("[\x00-\x20\x7f-\x9f\u200b-\u200f\u2028\u2029\ufeff]")


def safe_url(value: Any, default: str = "#") -> str:
    """Allow only relative URLs and http(s)/mailto links (blocks ``javascript:`` etc.).

    Jinja filter for user-supplied links: ``<a href="{{ link | safe_url }}">``. Anything else
    becomes ``default``, including ``//host`` URLs, backslashes and URLs that contain spaces
    or invisible characters (encode spaces as ``%20``).
    """
    raw = str(value or "").strip()
    # Browsers ignore tabs/newlines inside URLs ("/\t/evil" -> "//evil", "java\tscript:"),
    # so decide on the URL with those characters removed.
    text = _URL_INVISIBLE_RE.sub("", raw)
    if not text:
        return default
    scheme = urlsplit(text).scheme.lower()
    # "//evil.example" points to another site, and browsers read "\" as "/" ("/\evil.example").
    # A URL that only looks safe once hidden characters are removed is rejected, not repaired.
    if scheme in ("", "http", "https", "mailto") and not text.startswith("//") and "\\" not in text:
        return text if text == raw else default
    return default


# ----------------------------------------------------------------- globals
@jinja2.pass_context
def csrf_input(context: Any) -> Markup:
    """``{{ csrf_input() }}`` - hidden ``<input>`` with this page's CSRF token; put it in every POST form."""
    settings = get_settings()
    token = context.get("csrf_token") or ""
    # Markup.format() escapes the inserted values, so they cannot break out of the attribute.
    return Markup('<input type="hidden" name="{}" value="{}">').format(settings.CSRF_FIELD_NAME, token)


@jinja2.pass_context
def csrf_meta(context: Any) -> Markup:
    """``{{ csrf_meta() }}`` (in base.html) - ``<meta>`` tags from which ``static/js/app.js`` reads
    the token and header name it adds to same-origin ``fetch`` calls."""
    settings = get_settings()
    token = context.get("csrf_token") or ""
    return Markup('<meta name="csrf-token" content="{}"><meta name="csrf-header" content="{}">').format(
        token, settings.CSRF_HEADER_NAME)


@jinja2.pass_context
def url_path(context: Any, name: str, /, **path_params: Any) -> str:
    """Relative URL for a route name (``url_for`` returns an absolute URL).

    Returns "" when the route does not exist, so a template keeps rendering when an
    optional router is excluded (combine with ``has_route`` to hide the link).
    """
    request: Request = context["request"]
    try:
        return str(request.app.url_path_for(name, **path_params))
    except NoMatchFound:
        logger.debug("url_path(%r): no such route", name)
        return ""


@jinja2.pass_context
def has_route(context: Any, name: str) -> bool:
    """``{% if has_route('chat_page') %}`` - true when a route with that name exists."""
    request: Request = context["request"]
    return name in _route_names(request.app)


def _route_names(app: Any) -> frozenset[str]:
    """Names of every route, cached on ``app.state`` and recomputed when routes are added."""
    routes = app.routes
    cached = getattr(app.state, "route_names", None)  # (number of top-level routes, names)
    if cached is None or cached[0] != len(routes):
        from fastapi.routing import iter_route_contexts

        # app.routes holds included routers as lazy wrappers; iter_route_contexts lists the
        # routes inside them too.
        names = frozenset(ctx.name for ctx in iter_route_contexts(routes) if ctx.name)
        cached = (len(routes), names)
        app.state.route_names = cached
    return cached[1]


@jinja2.pass_context
def static(context: Any, path: str, folder: str = "static", version: bool = True) -> str:
    """``{{ static('css/app.css') }}`` -> ``/static/css/app.css?v=<hash>`` (see ``StaticRegistry.asset_url``)."""
    request: Request = context["request"]
    return request.app.state.static.asset_url(path, folder, version=version)


def create_environment(settings: Settings) -> jinja2.Environment:
    """The Jinja2 environment: template folders, autoescaping, and the filters/globals every
    template can use."""
    # TEMPLATES_DIR first, so its templates win over same-named ones in EXTRA_TEMPLATE_DIRS.
    search_path = [str(settings.TEMPLATES_DIR), *(str(p) for p in settings.EXTRA_TEMPLATE_DIRS)]
    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(search_path, encoding="utf-8"),
        autoescape=jinja2.select_autoescape(
            enabled_extensions=AUTOESCAPE_EXTENSIONS,
            default_for_string=True,
            default=True,  # unknown extensions are escaped too - opt out explicitly if needed
        ),
        auto_reload=settings.DEBUG or not settings.is_production,  # pick up edited templates without a restart
        # {% ... %} lines leave no blank line / indentation behind in the HTML.
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    keep = settings.MINIFY_KEEP_LICENSE_COMMENTS
    env.filters.update(
        minify_js=_minify_filter(lambda s: minify_js(s, keep_license_comments=keep)),
        minify_css=_minify_filter(lambda s: minify_css(s, keep_license_comments=keep)),
        safe_url=safe_url,
    )
    env.globals.update(
        app_name=settings.APP_NAME,
        app_env=settings.APP_ENV,
        debug=settings.DEBUG,
        csrf_input=csrf_input,
        csrf_meta=csrf_meta,
        url_path=url_path,
        has_route=has_route,
        static=static,
        now=lambda: datetime.now(UTC),
    )
    return env


def init_templates(settings: Settings | None = None) -> Jinja2Templates:
    """Create the global ``Jinja2Templates`` instance (called by ``create_app``)."""
    global _templates, _param_filter
    settings = settings or get_settings()
    _templates = Jinja2Templates(env=create_environment(settings))
    _param_filter = ParamFilter.from_settings(settings)
    return _templates


def get_templates() -> Jinja2Templates:
    """The global ``Jinja2Templates``, built on first use if ``create_app()`` has not run (scripts, tests)."""
    if _templates is None:
        return init_templates()
    return _templates


def context_processor(func: ContextProcessor) -> ContextProcessor:
    """Decorator: ``func(request) -> dict`` is merged into every template context."""
    if func not in _context_processors:
        _context_processors.append(func)
    return func


# ---------------------------------------------------------------- context
def base_context(request: Request) -> dict[str, Any]:
    """The default context every template receives (built anew for every render).

    Context processors run last, so their values override the defaults below.
    """
    from app.core.csrf import generate_csrf_token  # local import: avoids an import cycle
    from app.core.security_headers import get_csp_nonce
    from app.services.flash_messages import get_flashed_messages_factory

    session = request.scope.get("session")
    state = request.scope.get("state", {})
    if "user" in state:
        # Set by the global user dependency after validating the server-side session.
        user = {"id": state["user"].id, "email": state["user"].email} if state["user"] is not None else None
    elif session and session.get("user_id"):
        # Pages produced before routing (404, 413...): display-only values from the cookie.
        user = {"id": session.get("user_id"), "email": session.get("user_email")}
    else:
        user = None
    static_registry = getattr(request.app.state, "static", None)
    ctx: dict[str, Any] = {
        "request": request,
        # raw request arguments, as-is
        "args": request.query_params,
        "query_params": request.query_params,
        "path_params": request.path_params,
        # filtered URL parameters (path + query)
        "params": filter_url_params(request, _param_filter),
        # security. Pages rendered outside SessionMiddleware (e.g. the 413 from
        # BodySizeLimitMiddleware) have no session, and request.session would raise there.
        "csp_nonce": get_csp_nonce(request),
        "csrf_token": generate_csrf_token(request) if session is not None else "",
        # app helpers
        "static_urls": static_registry.urls() if static_registry else {},
        "current_user": user,
        "get_flashed_messages": get_flashed_messages_factory(request),
    }
    for processor in _context_processors:
        ctx.update(processor(request))
    return ctx


def _resolve_request(request: Request | None) -> Request:
    """``request`` if given, else the request being handled right now (``get_current_request()``)."""
    if request is not None:
        return request
    current = get_current_request()
    if current is None:
        raise RuntimeError("render() was called outside of a request; pass request=...")
    return current


def render(
    template: str,
    context: Mapping[str, Any] | None = None,
    *,
    request: Request | None = None,
    status_code: int = 200,
    headers: Mapping[str, str] | None = None,
    media_type: str | None = None,
    background: BackgroundTask | None = None,
) -> HTMLResponse:
    """Render ``template`` (path relative to the templates folder) with ``context``.

    >>> @router.get("/about")
    ... async def about():
    ...     return render("pages/about.html", {"title": "About us"})
    """
    req = _resolve_request(request)
    ctx = base_context(req)
    if context:
        ctx.update(context)
    # Always the real request, even if `context` had a "request" key: url_path(), static()
    # and has_route() read it from the template context.
    ctx["request"] = req
    return get_templates().TemplateResponse(
        req, template, ctx, status_code=status_code, headers=headers,
        media_type=media_type, background=background,
    )


def render_string(template: str, context: Mapping[str, Any] | None = None, *,
                  request: Request | None = None) -> str:
    """Render a template to a string (e-mails, fragments). Uses the same defaults.

    Outside a request only ``context`` and the environment globals exist, so such templates
    cannot call ``url_path()``, ``has_route()`` or ``static()`` (they need the request).
    """
    req = request or get_current_request()
    ctx = base_context(req) if req is not None else {}
    if context:
        ctx.update(context)
    return get_templates().get_template(template).render(ctx)


# Convenience alias with the familiar Flask-style name.
render_template = render
