"""Application factory. ``uvicorn app.main:app`` (or ``python manage.py run``).

Request flow (outermost first)::

    SecurityHeadersMiddleware   Secweb headers + per-request CSP nonce (also on 500s)
    └ RequestContextMiddleware  X-Request-ID, "current request" for render() (also on 500s)
      └ ServerErrorMiddleware   (FastAPI) last-resort 500 page
        └ TrustedHostMiddleware rejects unknown Host headers (ALLOWED_HOSTS + loopback)
          └ CORSMiddleware      only when CORS_ORIGINS is set
            └ BodySizeLimit     413 for bodies > MAX_REQUEST_SIZE_MB
              └ GZipMiddleware
                └ SessionMiddleware   signed cookie (session token, CSRF secret, flashes)
                  └ router -> global dependencies, in this order:
                       1. enforce_default_limits   RATE_LIMIT_DEFAULT per client
                       2. csrf_protect             token check on POST/PUT/PATCH/DELETE
                       3. bind_request             FastAPI's Request for get_current_request()
                       4. get_current_user_optional  validates the server-side session
                     -> endpoint (auto-included from app/routers/**)
       static folders (/static, /media, ...) are mounted after the routers

Where each piece lives: the two outer layers are added by ``SecureFastAPI``
(app/core/security_headers.py), ServerErrorMiddleware by FastAPI itself, the rest in
:func:`create_app` below. The global dependencies come from app/core/rate_limit.py,
app/core/csrf.py, app/middleware/request_context.py and app/decorators/auth.py.
Startup/shutdown work (database, Redis, ...) is in :func:`lifespan`.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from starlette.concurrency import run_in_threadpool
from starlette.middleware.sessions import SessionMiddleware

from app import __version__
from app.core.autoload import autoload, include_routers
from app.core.config import Settings, get_settings, set_settings
from app.core.csrf import csrf_protect
from app.core.errors import register_exception_handlers
from app.core.logging_config import configure_logging
from app.core.minify import AssetMinifier
from app.core.rate_limit import enforce_default_limits, setup_rate_limiting
from app.core.security_headers import SecureFastAPI, security_headers_options
from app.core.static import register_mimetypes, setup_static
from app.core.templating import init_templates
from app.decorators.auth import get_current_user_optional
from app.middleware.body_limit import BodySizeLimitMiddleware
from app.middleware.request_context import bind_request

logger = logging.getLogger("app")

#: Always accepted Host names, so container/orchestrator health checks on loopback work
#: even when ALLOWED_HOSTS only lists the public domain.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup: DB engine, optional create_all, Redis, asset pre-minify, model preload.
    Shutdown: close the LLM client, Redis and the DB pool."""
    from app.db.init_db import create_all
    from app.db.session import dispose_engine, init_engine
    from app.services.embeddings import get_embedder
    from app.services.llm import close_llm
    from app.services.redis_client import close_redis, init_redis

    settings: Settings = app.state.settings  # set by create_app()
    # Only builds the engine and its pool: no connection is opened until the first query,
    # so a database that is down does not stop the app from starting.
    init_engine(settings)
    if settings.DB_AUTO_CREATE:
        try:
            await create_all()
        except Exception:  # the app can still serve pages without a DB
            logger.exception("DB_AUTO_CREATE failed (is the database running?)")
    # If Redis is down the app starts anyway and skips it for a while (circuit breaker in
    # app/services/redis_client.py).
    await init_redis(settings)

    # Minify every JS/CSS file now instead of on the first request for each file. This is
    # blocking file work, so it runs in a worker thread rather than on the event loop.
    minifier: AssetMinifier | None = app.state.minifier
    if minifier is not None and settings.MINIFY_PREBUILD:
        folders = [folder.directory for folder in app.state.static]
        stats = await run_in_threadpool(minifier.prebuild, folders)
        logger.info("assets minified: %(files)d files, %(bytes_saved)d bytes saved", stats)

    if settings.EMBEDDINGS_ENABLED and settings.EMBEDDINGS_PRELOAD:
        # A daemon thread (not the worker pool): shutdown / --reload never wait for a
        # first-time model download to finish.
        embedder = get_embedder()
        threading.Thread(target=embedder.preload_sync, name="embedding-preload", daemon=True).start()

    logger.info("%s started (env=%s)", settings.APP_NAME, settings.APP_ENV)
    try:
        yield  # the app serves requests while paused here; shutdown code follows
    finally:
        await close_llm()
        await close_redis()
        await dispose_engine()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. ``settings`` (optional) becomes the active settings for the
    whole process; by default they come from the environment / ``.env``."""
    if settings is not None:
        set_settings(settings)  # e.g. tests: every get_settings() call now returns these
    settings = settings or get_settings()
    configure_logging(settings)  # first, so everything below logs with the right format/level
    register_mimetypes()  # correct Content-Type for .js/.css on every OS (app/core/static.py)

    # /docs, /redoc and /openapi.json: on by default outside production (DOCS_ENABLED).
    docs = settings.docs_enabled
    app = SecureFastAPI(
        title=settings.APP_NAME,
        version=__version__,
        debug=settings.DEBUG,
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
        # Global dependencies run (in order) for every route, auto-included ones too.
        dependencies=[Depends(enforce_default_limits), Depends(csrf_protect),
                      Depends(bind_request), Depends(get_current_user_optional)],
    )
    # Read by SecureFastAPI when it builds the middleware stack (on startup); None = no
    # security headers at all (SECURITY_HEADERS_ENABLED=false).
    app.security_headers = security_headers_options(settings)
    app.state.settings = settings  # read by lifespan()

    # Templates: the Jinja2 environment behind render() (app/core/templating.py).
    init_templates(settings)

    # Auto-import models/services/decorators/schemas/utils, then auto-include every router.
    if settings.AUTOLOAD_ENABLED:
        autoload(settings.AUTOLOAD_PACKAGES, exclude=settings.AUTOLOAD_EXCLUDE)
    if settings.ROUTERS_PACKAGE:
        include_routers(app, settings.ROUTERS_PACKAGE, exclude=settings.AUTOLOAD_EXCLUDE)

    # Static folders (+ auto-minified JS/CSS) after the routers, so a route always wins.
    minifier = (AssetMinifier(settings.MINIFY_CACHE_DIR, keep_license_comments=settings.MINIFY_KEEP_LICENSE_COMMENTS)
                if settings.MINIFY_ENABLED else None)
    setup_static(app, settings, minifier)

    setup_rate_limiting(app)  # app.state.limiter + the 429 page (app/core/rate_limit.py)
    register_exception_handlers(app)  # HTML error pages for browsers, JSON for APIs (app/core/errors.py)

    # Middleware: the LAST added is the OUTERMOST (RequestContext and SecurityHeaders are
    # wrapped around everything by SecureFastAPI itself).
    # The session cookie is signed, not encrypted: the user can read its content but not
    # change it, so request.session must not hold anything the user may not see.
    app.add_middleware(
        SessionMiddleware,
        secret_key=settings.secret_key,
        session_cookie=settings.session_cookie_name,
        max_age=settings.SESSION_MAX_AGE,
        same_site=settings.SESSION_SAME_SITE,
        https_only=settings.session_https_only,
    )
    app.add_middleware(GZipMiddleware, minimum_size=1024)
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_bytes)
    if settings.CORS_ORIGINS:
        wildcard = "*" in settings.CORS_ORIGINS
        if wildcard:
            logger.warning("CORS_ORIGINS=*: cross-origin requests are allowed WITHOUT cookies/credentials")
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.CORS_ORIGINS,
            # Never combine "*" with credentials: that would let any website read users' pages.
            allow_credentials=not wildcard,
            allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "Authorization", settings.CSRF_HEADER_NAME],
        )
    # Added last = outermost of the middleware added here: requests for unknown host names
    # (Host header attacks, DNS rebinding) are refused before sessions or routes run. "*"
    # turns the check off, which Settings refuses in production (app/core/config.py).
    if settings.ALLOWED_HOSTS and "*" not in settings.ALLOWED_HOSTS:
        allowed = list(dict.fromkeys([*settings.ALLOWED_HOSTS, *LOOPBACK_HOSTS]))  # de-duplicated, order kept
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed)
    return app


#: The app uvicorn serves (``app.main:app``), built once at import time. Tests call
#: ``create_app()`` themselves to get fresh instances with their own settings.
app = create_app()
