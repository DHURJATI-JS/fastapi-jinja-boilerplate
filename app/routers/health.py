"""Liveness / readiness probes for Docker, Kubernetes, load balancers.

* ``/healthz`` - the process is up (no I/O at all).
* ``/readyz``  - the database answers (one cheap query). It deliberately does not call
  Redis, ClamAV or the LLM gateway: an anonymous, unthrottled probe must not trigger
  outbound requests. The full per-service report is on the dashboard / ``/api/v1/status``.

Both are public (anonymous, no login) and exempt from rate limiting so orchestrators can
poll them freely.
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from app.core.rate_limit import limiter
from app.services.health import database_ready

router = APIRouter(tags=["health"])
ROUTER_ORDER = 1  # included first: these paths win over any later route with the same path


@router.get("/healthz", name="healthz")
@limiter.exempt
async def healthz(request: Request) -> dict[str, str]:
    """The process is up."""
    return {"status": "ok"}


@router.get("/readyz", name="readyz")
@limiter.exempt
async def readyz(request: Request) -> JSONResponse:
    """Ready to serve traffic: the database is reachable (503 otherwise)."""
    ready = await database_ready()
    return JSONResponse({"ready": ready}, status_code=200 if ready else 503)
