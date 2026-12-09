"""The personal dashboard.

* ``GET /dashboard`` (route name ``dashboard``) - logged in only; anonymous visitors are sent
  to the login page. Shows the user's 10 newest uploads and documents and which backing
  services are up; rendered by ``templates/dashboard.html``. Login and sign-up redirect here.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from sqlalchemy import select

from app.core.templating import render
from app.db.session import DbSession
from app.decorators.auth import CurrentUser
from app.models.document import Document
from app.models.upload import Upload
from app.services.health import service_status

router = APIRouter(tags=["pages"])


@router.get("/dashboard", response_class=HTMLResponse, name="dashboard")
async def dashboard(request: Request, user: CurrentUser, db: DbSession) -> HTMLResponse:
    """Your newest uploads and documents, and the status of the backing services."""
    # Both queries filter on owner_id: users only ever see their own rows.
    uploads = (await db.scalars(
        select(Upload).where(Upload.owner_id == user.id).order_by(Upload.id.desc()).limit(10)
    )).all()
    documents = (await db.scalars(
        select(Document).where(Document.owner_id == user.id).order_by(Document.id.desc()).limit(10)
    )).all()
    # End the read transaction: service_status() below may wait seconds on a service that is
    # down, and must not hold a pooled database connection meanwhile.
    await db.commit()
    previous = request.session.get("previous_login_at")  # stored by the login route
    try:
        previous_login_at = datetime.fromisoformat(previous) if previous else None
    except (TypeError, ValueError):
        previous_login_at = None
    return render("dashboard.html", {
        "title": "Dashboard",
        "user": user,
        "previous_login_at": previous_login_at,
        "uploads": uploads,
        "documents": documents,
        # Cached for a few seconds in app/services/health.py: page views do not probe every
        # service each time.
        "status": await service_status(),
    })
