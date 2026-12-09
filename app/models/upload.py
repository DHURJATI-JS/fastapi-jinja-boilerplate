"""Metadata of a file uploaded through the ClamAV-scanned upload form."""

from __future__ import annotations

from sqlalchemy import BigInteger, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin

__all__ = ["Upload"]


class Upload(TimestampMixin, Base):
    """One stored file. The bytes live on disk at ``UPLOAD_DIR/<stored_name>``; this row holds
    the metadata. Created by ``POST /uploads`` (app/routers/uploads.py)."""

    __tablename__ = "uploads"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Only this user may download or delete the file. If the user is deleted the row (and the
    # file) stay with owner_id = NULL, and nobody can download them any more.
    owner_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    # Cleaned file name sent by the browser: shown to the user, never used as a path.
    original_name: Mapped[str] = mapped_column(String(255))
    # Random "<32 hex chars>.<ext>" name of the file inside UPLOAD_DIR (app/services/storage.py).
    stored_name: Mapped[str] = mapped_column(String(80), unique=True)
    # Derived from the file extension by the server, not taken from the browser.
    content_type: Mapped[str] = mapped_column(String(127))
    size_bytes: Mapped[int] = mapped_column(BigInteger)  # counts towards UPLOAD_QUOTA_MB
    # Hex SHA-256 of the content (shown on the uploads page; indexed to find identical files).
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    # "clean" = ClamAV found nothing; "not-scanned" = CLAMAV_ENABLED=false, or the scanner was
    # down and CLAMAV_FAIL_OPEN=true. Infected files are rejected and never get a row.
    scan_result: Mapped[str] = mapped_column(String(32))  # "clean" | "not-scanned"

    def __repr__(self) -> str:
        return f"<Upload id={self.id} name={self.original_name!r} scan={self.scan_result}>"
