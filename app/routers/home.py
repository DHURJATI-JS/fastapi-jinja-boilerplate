"""The public landing page.

* ``GET /`` (route name ``home``) - anyone, logged in or not; rendered by ``templates/index.html``.
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

from app.core.templating import render

router = APIRouter(tags=["pages"])
ROUTER_ORDER = 10  # included before routers with the default order (100), see app/routers/__init__.py

#: The feature cards shown on the landing page.
FEATURES = [
    {"title": "Secure by default", "text": "Strict nonce-based CSP, Secweb headers (nosniff, HSTS, COOP…), "
                                           "CSRF on every form, autoescaping, rate limits."},
    {"title": "Auto-wired", "text": "Drop a file in routers/, services/, decorators/ or models/ - "
                                    "it is imported and registered automatically."},
    {"title": "Data & AI", "text": "Async SQLAlchemy on PostgreSQL + pgvector, EmbeddingGemma embeddings, "
                                   "any OpenAI-compatible LLM gateway."},
    {"title": "Production bits", "text": "Redis cache + rate-limit storage, ClamAV-scanned uploads, "
                                         "auto-minified JS/CSS, Alembic migrations."},
]


@router.get("/", response_class=HTMLResponse, name="home")
async def home() -> HTMLResponse:
    """Landing page."""
    # The template path + a context dict is all render() needs: the request, its raw args
    # and the filtered params are added automatically.
    return render("index.html", {"title": "Home", "features": FEATURES})
