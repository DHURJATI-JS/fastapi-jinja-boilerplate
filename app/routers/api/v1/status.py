"""``GET /api/v1/status`` and ``GET /api/v1/search`` - JSON examples of nested auto-routing.

``status`` reports which backing services are reachable; ``search`` is the JSON twin of the
``/search`` page (``?q=...&limit=10``, only your own documents).

This file only defines ``router``; its URL prefix comes from the package ``__init__.py``
files (``/api`` + ``/v1``). Both endpoints use the browser session (log in first, otherwise
401 JSON); for a token-authenticated API add your own auth dependency and ``@csrf_exempt``
for writes.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel

from app.core.config import get_settings
from app.core.rate_limit import limiter, user_or_ip_key
from app.db.session import DbSession
from app.decorators.auth import CurrentUser
from app.services.documents import search_documents
from app.services.embeddings import EmbeddingError
from app.services.health import service_status

router = APIRouter()


class StatusOut(BaseModel):
    """Application name, environment and ``{service: reachable}``."""

    app: str
    environment: str
    services: dict[str, bool]


class SearchHitOut(BaseModel):
    """One matching document; ``score`` is the cosine similarity (higher = closer in meaning, at most 1.0)."""

    id: int
    title: str
    score: float


@router.get("/status", response_model=StatusOut)
async def status(user: CurrentUser) -> StatusOut:
    """Which backing services are reachable (cached briefly inside service_status)."""
    settings = get_settings()
    return StatusOut(app=settings.APP_NAME, environment=settings.APP_ENV, services=await service_status())


@router.get("/search", response_model=list[SearchHitOut])
@limiter.limit("60/minute", key_func=user_or_ip_key)
async def search(request: Request, user: CurrentUser, db: DbSession,
                 # pattern \S: at least one non-space character (blank queries are a 422 too)
                 q: Annotated[str, Query(min_length=1, max_length=500, pattern=r"\S")],
                 limit: Annotated[int, Query(ge=1, le=50)] = 10) -> list[SearchHitOut]:
    """Semantic search over your own documents, best match first."""
    try:
        hits = await search_documents(db, q.strip(), owner_id=user.id, limit=limit)
    except EmbeddingError as exc:  # embeddings disabled or the model is unavailable
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return [SearchHitOut(id=h.document.id, title=h.document.title, score=h.score) for h in hits]
