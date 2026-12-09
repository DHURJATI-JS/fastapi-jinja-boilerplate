"""initial schema: users, user_sessions, documents (pgvector embedding + HNSW index), uploads

Revision ID: e01c1c0a1967
Revises:
Create Date: 2026-12-10 00:43:00.842650

Portable on purpose: runs on PostgreSQL (production) and on SQLite (quick local tries).
PostgreSQL-only parts (the pgvector extension, the HNSW index options) are ignored or
skipped elsewhere.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR

from app.core.config import get_settings

# revision identifiers, used by Alembic.
revision: str = "e01c1c0a1967"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

#: Embedding size of the documents table. Decide EMBEDDING_DIM (768, or 512/256/128 with
#: Matryoshka truncation) BEFORE the first `init-db`; changing it later needs a new
#: migration (the column type changes and existing vectors must be re-embedded).
EMBEDDING_DIM = get_settings().EMBEDDING_DIM


def _timestamps() -> list[sa.Column]:
    """``created_at``/``updated_at`` as declared by ``TimestampMixin`` (app/db/base.py).

    Its ``onupdate`` is applied by SQLAlchemy, not by the database, so it has no DDL here.
    """
    # sa.func.now() renders as now() on PostgreSQL and CURRENT_TIMESTAMP on SQLite.
    return [
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    ]


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        # Autogenerate never emits this, and the "vector" column type needs it. pgvector is
        # not a trusted extension: creating it needs a superuser (the docker-compose
        # POSTGRES_USER is one). On managed PostgreSQL let an admin run it once.
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    # users first: the three other tables have foreign keys to it.
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        *_timestamps(),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_users")),
    )
    op.create_index(op.f("ix_users_email"), "users", ["email"], unique=True)

    # Server-side login sessions (the cookie carries a token, this table its SHA-256).
    op.create_table(
        "user_sessions",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("user_agent", sa.String(length=255), nullable=True),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("fk_user_sessions_user_id_users"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_user_sessions")),
    )
    op.create_index(op.f("ix_user_sessions_user_id"), "user_sessions", ["user_id"], unique=False)
    op.create_index(op.f("ix_user_sessions_expires_at"), "user_sessions", ["expires_at"], unique=False)

    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("owner_id", sa.Integer(), nullable=True),
        sa.Column("title", sa.String(length=200), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", VECTOR(EMBEDDING_DIM), nullable=True),
        *_timestamps(),
        sa.ForeignKeyConstraint(
            ["owner_id"], ["users.id"], name=op.f("fk_documents_owner_id_users"), ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
    )
    # Approximate nearest-neighbour index for cosine distance (ORDER BY embedding <=> :query).
    # Other databases just get a plain index (the postgresql_* options are ignored there).
    op.create_index(
        "ix_documents_embedding_hnsw",
        "documents",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index(op.f("ix_documents_owner_id"), "documents", ["owner_id"], unique=False)

    op.create_table(
        "uploads",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("owner_id", sa.Integer(), nullable=True),
        sa.Column("original_name", sa.String(length=255), nullable=False),
        sa.Column("stored_name", sa.String(length=80), nullable=False),
        sa.Column("content_type", sa.String(length=127), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("scan_result", sa.String(length=32), nullable=False),
        *_timestamps(),
        sa.ForeignKeyConstraint(
            ["owner_id"], ["users.id"], name=op.f("fk_uploads_owner_id_users"), ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_uploads")),
        sa.UniqueConstraint("stored_name", name=op.f("uq_uploads_stored_name")),
    )
    op.create_index(op.f("ix_uploads_owner_id"), "uploads", ["owner_id"], unique=False)
    op.create_index(op.f("ix_uploads_sha256"), "uploads", ["sha256"], unique=False)


def downgrade() -> None:
    # Reverse order of upgrade(): the tables that reference users go before users itself.
    op.drop_index(op.f("ix_uploads_sha256"), table_name="uploads")
    op.drop_index(op.f("ix_uploads_owner_id"), table_name="uploads")
    op.drop_table("uploads")

    op.drop_index(op.f("ix_documents_owner_id"), table_name="documents")
    op.drop_index(
        "ix_documents_embedding_hnsw",
        table_name="documents",
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.drop_table("documents")

    op.drop_index(op.f("ix_user_sessions_expires_at"), table_name="user_sessions")
    op.drop_index(op.f("ix_user_sessions_user_id"), table_name="user_sessions")
    op.drop_table("user_sessions")

    op.drop_index(op.f("ix_users_email"), table_name="users")
    op.drop_table("users")
    # The "vector" extension is left installed on purpose: other tables or applications in
    # this database may use it (drop it by hand with DROP EXTENSION vector if needed).
