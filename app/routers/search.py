"""Semantic search over *your own* documents: EmbeddingGemma embeddings stored in pgvector.

Logged-in users only (anonymous visitors are sent to the login page):

* ``GET  /search?q=...``      search form, results and the "add a document" form (``templates/search.html``)
* ``POST /search/documents``  embed a new document, save it, redirect back to ``/search``

The work happens in app/services/documents.py and app/services/embeddings.py; the JSON
twin of the search is ``GET /api/v1/search`` (app/routers/api/v1/status.py).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Form, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app.core.rate_limit import limiter, user_or_ip_key
from app.core.templating import render
from app.db.session import DbSession
from app.decorators.auth import CurrentUser
from app.services.documents import create_document, search_documents
from app.services.embeddings import EmbeddingError, get_embedder
from app.services.flash_messages import flash

router = APIRouter(prefix="/search", tags=["search"])


@router.get("", response_class=HTMLResponse, name="search_page")
@limiter.limit("60/minute", key_func=user_or_ip_key)  # per account: every query runs the embedding model
async def search_page(
    request: Request,  # unused here, but slowapi's @limiter.limit requires a parameter with this name
    user: CurrentUser,
    db: DbSession,
    q: Annotated[str | None, Query(max_length=500)] = None,
) -> HTMLResponse:
    """Search your documents by meaning (``q``) and add new ones."""
    query = (q or "").strip()
    results, errors = [], []
    if query:
        try:
            results = await search_documents(db, query, owner_id=user.id, limit=10)
        except EmbeddingError as exc:  # e.g. model disabled or not loadable: show why, not a 500
            errors.append(str(exc))
    return render("search.html", {
        "title": "Search",
        "query": query,
        "results": results,
        "errors": errors,
        "embedding_info": get_embedder().info(),
    })


@router.post("/documents", name="add_document")
@limiter.limit("30/minute", key_func=user_or_ip_key)  # per account (form in templates/search.html)
async def add_document(
    request: Request,
    user: CurrentUser,
    db: DbSession,
    title: Annotated[str, Form(min_length=1, max_length=200)],
    content: Annotated[str, Form(min_length=1, max_length=20000)],
) -> RedirectResponse:
    """Embed a new document, save it, and go back to the search page."""
    title, content = title.strip(), content.strip()
    if not title or not content:  # min_length=1 passed, but it was only spaces
        flash(request, "Please enter a title and some text.", "error")
        return RedirectResponse(request.app.url_path_for("search_page"), status_code=303)
    try:
        # Embeds first (can take seconds), then inserts and commits: no DB connection is held
        # while the model works.
        await create_document(db, title, content, owner_id=user.id)
        flash(request, "Document embedded and saved.", "success")
    except EmbeddingError as exc:
        flash(request, f"Could not embed the document: {exc}", "error")
    return RedirectResponse(request.app.url_path_for("search_page"), status_code=303)
