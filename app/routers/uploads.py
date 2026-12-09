"""File uploads scanned by ClamAV (see app/services/storage.py for the full pipeline).

Logged-in users only; every file belongs to the user who uploaded it:

* ``GET  /uploads``                upload form + your 20 newest files (``templates/uploads.html``)
* ``POST /uploads``                upload one file: quota check, virus scan, store
* ``GET  /uploads/<id>/download``  download - owner only
* ``POST /uploads/<id>/delete``    delete the file and its row - owner only (frees quota)

Uploaded files live in ``UPLOAD_DIR`` (private, outside every static folder), so the
download route above is the only way to fetch them.
"""

from __future__ import annotations

import logging
import re
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from sqlalchemy import func, select

from app.core.config import get_settings
from app.core.rate_limit import limiter, user_or_ip_key
from app.core.templating import render
from app.db.session import DbSession
from app.decorators.auth import CurrentUser
from app.models.upload import Upload
from app.services.flash_messages import flash
from app.services.storage import UploadRejected, save_upload

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/uploads", tags=["uploads"])

# Shape of the random names save_upload() gives files ("<32 hex chars>.<ext>"). Checked again
# before touching the disk, so even a tampered database row cannot point outside UPLOAD_DIR.
_STORED_NAME_RE = re.compile(r"^[0-9a-f]{32}\.[a-z0-9]{1,16}$")


async def _page(db: DbSession, user_id: int, errors: list[str] | None = None,
                status_code: int = 200) -> HTMLResponse:
    """Render templates/uploads.html with the user's 20 newest uploads (and ``errors``, if any)."""
    settings = get_settings()
    uploads = (await db.scalars(
        select(Upload).where(Upload.owner_id == user_id).order_by(Upload.id.desc()).limit(20)
    )).all()
    return render("uploads.html", {
        "title": "Uploads",
        "uploads": uploads,
        "errors": errors or [],
        "allowed": settings.ALLOWED_UPLOAD_EXTENSIONS,
        "max_mb": f"{settings.MAX_UPLOAD_SIZE_MB:g}",
        "clamav_enabled": settings.CLAMAV_ENABLED,
    }, status_code=status_code)


@router.get("", response_class=HTMLResponse, name="uploads_page")
async def uploads_page(user: CurrentUser, db: DbSession) -> HTMLResponse:
    """Upload form and your newest uploads."""
    return await _page(db, user.id)


@router.post("", response_class=HTMLResponse, name="upload_file")
@limiter.limit("20/minute", key_func=user_or_ip_key)  # per account: each upload is hashed and virus-scanned
async def upload_file(
    request: Request,
    user: CurrentUser,
    db: DbSession,
    file: Annotated[UploadFile, File(description="File to scan and store")],
) -> Response:
    """Upload a file: it is checked, virus-scanned and stored privately."""
    settings = get_settings()
    try:
        # Per-user storage quota (checked before scanning anything). Best effort: two uploads
        # sent at the same moment can both pass; the 20/minute limit bounds the overshoot.
        if settings.upload_quota_bytes > 0:
            used = (await db.scalar(
                select(func.coalesce(func.sum(Upload.size_bytes), 0)).where(Upload.owner_id == user.id)
            )) or 0
            await db.commit()  # release the connection while the file is scanned
            if used + (file.size or 0) > settings.upload_quota_bytes:
                raise UploadRejected(f"Upload quota of {settings.UPLOAD_QUOTA_MB:g} MB reached; "
                                     "delete some files first.", status_code=413)
        # Type and size checks, ClamAV scan, then a write under a random name (app/services/storage.py).
        stored = await save_upload(file)
    except UploadRejected as exc:
        # The message is safe to show; the status (413, 422, 503...) was chosen by the check.
        return await _page(db, user.id, [str(exc)], status_code=exc.status_code)
    finally:
        await file.close()  # frees the temporary file Starlette spooled the upload into
    db.add(Upload(
        owner_id=user.id,
        original_name=stored.original_name,
        stored_name=stored.stored_name,
        content_type=stored.content_type,
        size_bytes=stored.size_bytes,
        sha256=stored.sha256,
        scan_result=stored.scan_result,
    ))
    try:
        await db.commit()
    except Exception:
        # No row means nobody could ever download or delete the file: do not leave it behind.
        (settings.UPLOAD_DIR / stored.stored_name).unlink(missing_ok=True)
        raise
    flash(request, f"Uploaded {stored.original_name} ({stored.scan_result}).", "success")
    return RedirectResponse(request.app.url_path_for("uploads_page"), status_code=303)


@router.get("/{upload_id}/download", name="download_upload")
async def download_upload(upload_id: int, user: CurrentUser, db: DbSession) -> FileResponse:
    """Owner-only download, always as an attachment (never rendered inline by the browser)."""
    upload = await db.get(Upload, upload_id)
    # Same 404 for "missing" and "not yours": do not reveal which ids exist.
    if upload is None or upload.owner_id != user.id or not _STORED_NAME_RE.match(upload.stored_name):
        raise HTTPException(status_code=404)
    path = get_settings().UPLOAD_DIR / upload.stored_name
    if not path.is_file():  # row without a file (e.g. removed by hand)
        raise HTTPException(status_code=404)
    return FileResponse(
        path,
        media_type=upload.content_type,
        filename=upload.original_name,
        # "attachment" = always a download, never shown inline on our site (HTML, SVG or PDF
        # files can carry scripts).
        content_disposition_type="attachment",
        headers={"Cache-Control": "private, no-store"},  # private data: no proxy or browser cache
    )


@router.post("/{upload_id}/delete", name="delete_upload")
async def delete_upload(request: Request, upload_id: int, user: CurrentUser, db: DbSession) -> RedirectResponse:
    """Owner-only delete of the database row and the stored file (frees quota)."""
    upload = await db.get(Upload, upload_id)
    if upload is None or upload.owner_id != user.id:
        raise HTTPException(status_code=404)  # same answer for "missing" and "not yours"
    original_name, stored_name = upload.original_name, upload.stored_name
    await db.delete(upload)
    await db.commit()  # the row goes first: a leftover file is harmless, a dangling row is not
    if _STORED_NAME_RE.match(stored_name):  # never unlink a path built from an unexpected name
        path = get_settings().UPLOAD_DIR / stored_name
        try:
            path.unlink(missing_ok=True)
        except OSError:  # e.g. Windows: the file is being downloaded right now
            logger.warning("could not delete %s; remove it by hand", path)
    flash(request, f"Deleted {original_name}.", "success")
    return RedirectResponse(request.app.url_path_for("uploads_page"), status_code=303)
