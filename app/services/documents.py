"""Documents + semantic search (pgvector cosine distance, HNSW index).

Used by app/routers/search.py and ``GET /api/v1/search``; the vectors come from
app/services/embeddings.py and live in the ``documents.embedding`` column (app/models/document.py).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from app.models.document import Document
from app.services.embeddings import get_embedder

__all__ = ["SearchHit", "create_document", "search_documents"]


@dataclass(frozen=True)
class SearchHit:
    """One search result: the document and how similar it is to the query."""

    document: Document
    score: float  # cosine similarity in [-1, 1] (1 = identical direction)


async def create_document(db: AsyncSession, title: str, content: str, *, owner_id: int | None = None) -> Document:
    """Embed ``content`` (with ``title`` in the document prompt), then store it as a new :class:`Document`.

    Raises :class:`~app.services.embeddings.EmbeddingError` when embedding fails; nothing is stored then.
    """
    [vector] = await get_embedder().embed_documents([content], titles=[title])
    document = Document(title=title, content=content, owner_id=owner_id, embedding=vector)
    db.add(document)
    await db.commit()
    await db.refresh(document)
    return document


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in plain Python (the non-PostgreSQL fallback of :func:`search_documents`)."""
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


async def search_documents(db: AsyncSession, query: str, *, owner_id: int, limit: int = 10) -> list[SearchHit]:
    """Semantic search over the documents of ``owner_id`` (users never see others' documents).

    The query is embedded *before* touching the database, so no DB connection is held while
    the embedding model works.
    """
    vector = await get_embedder().embed_query(query)
    dialect = (await db.connection()).dialect.name
    # Only the caller's own documents, and only those that have a vector.
    visible = (Document.owner_id == owner_id) & Document.embedding.is_not(None)
    if dialect == "postgresql":
        # WHERE owner_id = :me ORDER BY embedding <=> :query LIMIT n. PostgreSQL normally walks
        # the owner_id index and sorts that user's documents exactly - precise, and fast for
        # thousands of documents per user. The HNSW index serves searches without the owner
        # filter; filtering *after* an approximate HNSW scan can return fewer than `limit` hits
        # (pgvector >= 0.8: SET hnsw.iterative_scan = relaxed_order fixes that if you need it).
        distance = Document.embedding.cosine_distance(vector).label("distance")
        rows = (await db.execute(
            select(Document, distance).where(visible).order_by(distance).limit(limit)
        )).all()
        # pgvector's cosine *distance* is 1 - cosine similarity.
        return [SearchHit(document=doc, score=1.0 - float(dist)) for doc, dist in rows]

    # Other databases (e.g. SQLite in tests): brute-force cosine similarity in Python.
    # undefer(): the embedding column is deferred (not loaded by default), see app/models/document.py.
    documents = (await db.scalars(
        select(Document).options(undefer(Document.embedding)).where(visible)
    )).all()
    scored = [SearchHit(document=doc, score=_cosine(vector, list(doc.embedding))) for doc in documents]
    scored.sort(key=lambda hit: hit.score, reverse=True)
    return scored[:limit]
