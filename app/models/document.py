"""A text document with a pgvector embedding (semantic search demo)."""

from __future__ import annotations

from pgvector.sqlalchemy import Vector
from sqlalchemy import ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.config import get_settings
from app.db.base import Base, TimestampMixin

__all__ = ["EMBEDDING_DIM", "Document"]

#: Must match the embedding model output (EmbeddingGemma: 768, or 512/256/128 truncated).
#: Changing it requires a migration (the column type changes).
EMBEDDING_DIM: int = get_settings().EMBEDDING_DIM


class Document(TimestampMixin, Base):
    """A user's text document plus its embedding vector, used by the semantic search
    (app/services/documents.py, ``/search`` and ``/api/v1/search``)."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Searches filter on this column: users only ever find their own documents.
    owner_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    title: Mapped[str] = mapped_column(String(200))  # also given to the embedding model
    content: Mapped[str] = mapped_column(Text)  # the full text that was embedded
    # Deferred: list queries do not load 768 floats per row. Values come back as list[float].
    # NULL = not embedded; such rows never show up in search results.
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM), nullable=True, deferred=True)

    __table_args__ = (
        # Approximate nearest-neighbour index for cosine distance (pgvector >= 0.5).
        # m / ef_construction are pgvector's defaults (links per graph node / candidates kept
        # while building). The initial migration creates the same index.
        Index(
            "ix_documents_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    def __repr__(self) -> str:
        return f"<Document id={self.id} title={self.title!r}>"
