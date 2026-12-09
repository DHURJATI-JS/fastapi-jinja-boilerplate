"""Chat with any OpenAI-compatible gateway (OpenAI, OpenRouter, LiteLLM, vLLM, Ollama…).

Logged-in users only:

* ``GET  /ai/chat``         the chat page (``templates/chat.html``, driven by ``static/js/app.js``)
* ``POST /ai/chat/stream``  JSON in, Server-Sent Events out - what the chat page uses
* ``POST /ai/chat``         JSON in, JSON out - non-streaming alternative, not used by the page

Both POSTs need the CSRF token in the ``X-CSRF-Token`` header (app.js adds it). The gateway
client is app/services/llm.py; request/response shapes are in app/schemas/chat.py.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from app.core.config import get_settings
from app.core.rate_limit import limiter, user_or_ip_key
from app.core.templating import render
from app.decorators.auth import CurrentUser
from app.schemas.chat import ChatReply, ChatRequest
from app.services.llm import LLMError, get_llm
from app.utils.urls import url_host

router = APIRouter(prefix="/ai", tags=["ai"])


@router.get("/chat", response_class=HTMLResponse, name="chat_page")
async def chat_page(user: CurrentUser) -> HTMLResponse:
    """The AI chat page."""
    settings = get_settings()
    return render("chat.html", {
        "title": "AI chat",
        "model": settings.LLM_MODEL,
        "base_url_host": url_host(settings.LLM_BASE_URL),  # never show credentials from the URL
        "llm_enabled": settings.LLM_ENABLED,
    })


@router.post("/chat", response_model=ChatReply, name="chat_complete")
@limiter.limit("30/minute", key_func=user_or_ip_key)  # per account: LLM calls cost money
async def chat_complete(request: Request, payload: ChatRequest, user: CurrentUser) -> ChatReply:
    """Non-streaming JSON endpoint (send the ``X-CSRF-Token`` header)."""
    llm = get_llm()
    try:
        # to_messages(): system prompt + the (clipped) history + the new message.
        reply = await llm.chat(payload.to_messages())
    except LLMError as exc:
        # The message is safe to show; app/core/errors.py turns this into JSON for the client.
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return ChatReply(reply=reply, model=llm.model)


@router.post("/chat/stream", name="chat_stream")
@limiter.limit("30/minute", key_func=user_or_ip_key)
async def chat_stream(request: Request, payload: ChatRequest, user: CurrentUser) -> StreamingResponse:
    """Server-Sent Events: ``data: {"delta": "..."}`` chunks, then ``event: done``."""
    llm = get_llm()
    try:
        # Opened before responding: auth/model/connection problems become a real HTTP error.
        stream = await llm.open_stream(payload.to_messages())
    except LLMError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    # X-Accel-Buffering: no stops nginx-style proxies from buffering the stream, so each
    # chunk reaches the browser as soon as the model produces it.
    return StreamingResponse(llm.sse(stream), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
