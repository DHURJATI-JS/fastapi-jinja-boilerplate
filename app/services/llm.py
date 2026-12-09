"""OpenAI-compatible LLM gateway client (official ``openai`` SDK, any compatible server).

Point ``LLM_BASE_URL`` at any OpenAI-compatible endpoint - the path must include the API
prefix (``/v1``)::

    OpenAI        https://api.openai.com/v1
    OpenRouter    https://openrouter.ai/api/v1
    LiteLLM proxy http://127.0.0.1:4000/v1
    vLLM          http://127.0.0.1:8001/v1       (vLLM defaults to 8000, which this app uses)
    Ollama        http://127.0.0.1:11434/v1      (default; no key needed)
    llama.cpp     http://127.0.0.1:8080/v1

(127.0.0.1 rather than ``localhost``: on Windows, ``localhost`` tries IPv6 first and can add
about two seconds to every new connection.)

Everything is passed explicitly from settings; the SDK's implicit ``OPENAI_*`` environment
variables (organisation/project/custom headers) are never sent to third-party gateways.
One client per process is created lazily and closed in the app lifespan.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from collections.abc import AsyncIterator, Sequence
from typing import Any

import anyio
import openai
from openai import AsyncOpenAI, Omit, omit
from openai.types import CreateEmbeddingResponse
from openai.types.chat import ChatCompletion

from app.core.config import Settings, get_settings

__all__ = ["LLMError", "LLMGateway", "close_llm", "get_llm"]

logger = logging.getLogger(__name__)

_NO_KEY = "sk-no-key-required"  # the SDK refuses an empty key; keyless servers ignore it


class LLMError(RuntimeError):
    """A gateway problem; ``str(exc)`` is safe to show to users, ``status_code`` for HTTP."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _to_llm_error(exc: openai.APIError) -> LLMError:
    """Map an SDK error to an :class:`LLMError` with a safe message and the HTTP status to return.

    Callers log the original error. Upstream failures become 502/504 (a gateway problem, not a
    bad request); even a 401 from the gateway is a 502, since it is our key that was rejected.
    """
    # Order matters: APITimeoutError is a subclass of APIConnectionError.
    if isinstance(exc, openai.APITimeoutError):
        return LLMError("The AI service timed out.", 504)
    if isinstance(exc, openai.APIConnectionError):
        return LLMError("The AI service is unreachable.", 502)
    if isinstance(exc, openai.AuthenticationError):
        return LLMError("The AI service rejected our credentials (check LLM_API_KEY).", 502)
    if isinstance(exc, openai.RateLimitError):
        return LLMError("The AI service is rate limiting us, try again shortly.", 429)
    if isinstance(exc, openai.NotFoundError):
        return LLMError("The AI model was not found (check LLM_MODEL).", 502)
    if isinstance(exc, openai.APIStatusError):
        return LLMError(f"The AI service returned HTTP {exc.status_code}.", 502)
    return LLMError("The AI service failed.", 502)


def sse_event(data: Any, event: str | None = None) -> str:
    """One Server-Sent Events frame: optional ``event:`` line, ``data:`` line, blank line.

    ``data`` is JSON-encoded, so newlines in the model's text cannot break the frame. The browser
    side is the chat code in app/static/js/app.js.
    """
    return (f"event: {event}\n" if event else "") + f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


class LLMGateway:
    """Async client for one OpenAI-compatible server: chat, streaming, embeddings, health ping.

    SDK errors come out as :class:`LLMError`. Use the shared instance from :func:`get_llm`;
    ``http_client`` lets tests plug in a fake transport (see tests/test_llm.py).
    """

    def __init__(self, settings: Settings | None = None, *, http_client: Any = None) -> None:
        s = settings or get_settings()
        self.settings = s
        self.enabled = s.LLM_ENABLED
        self.model = s.LLM_MODEL
        self.embedding_model = s.LLM_EMBEDDING_MODEL
        api_key = (s.LLM_API_KEY.get_secret_value() if s.LLM_API_KEY else "") or _NO_KEY
        # The SDK silently adds headers from OPENAI_ORG_ID / OPENAI_PROJECT_ID and from every
        # "Name: value" line of OPENAI_CUSTOM_HEADERS to requests sent to ANY base_url.
        # Suppress them all, and pin Authorization to our own key.
        headers: dict[str, Any] = {"OpenAI-Organization": Omit(), "OpenAI-Project": Omit()}
        for line in os.environ.get("OPENAI_CUSTOM_HEADERS", "").splitlines():
            name = line.partition(":")[0].strip()
            if name:
                headers[name] = Omit()
        headers["Authorization"] = f"Bearer {api_key}"
        self.client = AsyncOpenAI(
            base_url=s.llm_base_url,  # LLM_BASE_URL (loopback mapped to the host in Docker)
            api_key=api_key,
            timeout=openai.Timeout(s.LLM_TIMEOUT, connect=min(10.0, s.LLM_TIMEOUT)),
            max_retries=s.LLM_MAX_RETRIES,
            default_headers=headers,  # type: ignore[arg-type]
            http_client=http_client,
        )

    # ------------------------------------------------------------- helpers
    def _check_enabled(self) -> None:
        """Raise a 503 :class:`LLMError` when ``LLM_ENABLED=false``, before any network call."""
        if not self.enabled:
            raise LLMError("The AI gateway is disabled (LLM_ENABLED=false).", 503)

    def _params(self, temperature: float | None, max_tokens: int | None) -> dict[str, Any]:
        """Sampling options: the per-call values, else ``LLM_TEMPERATURE`` / ``LLM_MAX_TOKENS``."""
        s = self.settings
        temp = s.LLM_TEMPERATURE if temperature is None else temperature
        tokens = s.LLM_MAX_TOKENS if max_tokens is None else max_tokens
        return {
            "temperature": temp,
            # Some providers (OpenAI reasoning models) want max_completion_tokens instead.
            # 0 = send no limit: `omit` leaves the field out, so the server's default applies.
            s.LLM_MAX_TOKENS_PARAM: tokens if tokens else omit,
        }

    # ---------------------------------------------------------------- chat
    async def chat(self, messages: Sequence[dict[str, Any]], *, model: str | None = None,
                   temperature: float | None = None, max_tokens: int | None = None,
                   **extra_body: Any) -> str:
        """Single, non-streaming completion; returns the assistant text.

        Extra keyword arguments are sent as additional JSON fields (provider-specific options).
        Used by ``POST /ai/chat`` (app/routers/ai.py).
        """
        self._check_enabled()
        try:
            response = await self.client.chat.completions.create(
                model=model or self.model,
                messages=list(messages),  # type: ignore[arg-type]
                extra_body=extra_body or None,
                **self._params(temperature, max_tokens),
            )
        except openai.APIError as exc:
            logger.warning("LLM chat failed: %s", exc)
            raise _to_llm_error(exc) from exc
        if not isinstance(response, ChatCompletion) or not response.choices:
            # A 200 with a non-JSON body (proxy/login page) comes back as a plain str.
            raise LLMError("The AI service returned an unexpected response.")
        message = getattr(response.choices[0], "message", None)
        if message is None:  # e.g. a legacy /completions-style {"choices": [{"text": ...}]}
            raise LLMError("The AI service returned an unexpected response.")
        return message.content or ""

    async def open_stream(self, messages: Sequence[dict[str, Any]], *, model: str | None = None,
                          temperature: float | None = None, max_tokens: int | None = None) -> Any:
        """Start a streaming completion. Await this *before* returning a StreamingResponse
        so authentication/model/connection errors still become a proper HTTP status."""
        self._check_enabled()
        try:
            stream = await self.client.chat.completions.create(
                model=model or self.model,
                messages=list(messages),  # type: ignore[arg-type]
                stream=True,
                **self._params(temperature, max_tokens),
            )
        except openai.APIError as exc:
            logger.warning("LLM stream failed to start: %s", exc)
            raise _to_llm_error(exc) from exc
        # A proxy/login page or a server that ignores stream=true answers 200 with HTML or a
        # plain JSON completion: that would look like an empty answer. Fail clearly instead.
        content_type = stream.response.headers.get("content-type", "")
        if not content_type.startswith("text/event-stream"):
            await stream.close()
            raise LLMError("The AI service returned an unexpected response.")
        return stream

    @staticmethod
    async def iter_text(stream: Any) -> AsyncIterator[str]:
        """Text deltas of an open stream; always releases the upstream connection."""
        try:
            async for chunk in stream:
                if chunk.choices:  # usage-only / content-filter chunks have no choices
                    delta = chunk.choices[0].delta.content
                    if delta:
                        yield delta
        except openai.APIError as exc:  # mid-stream: timeout, dropped connection, error payload
            logger.warning("LLM stream failed mid-way: %s", exc)
            raise _to_llm_error(exc) from exc
        except ValueError as exc:  # a "data:" line that is not JSON (json.JSONDecodeError)
            logger.warning("LLM stream sent invalid data: %s", exc)
            raise LLMError("The AI service sent an invalid response.") from exc
        finally:
            # Also runs when the browser disconnects (Starlette cancels the generator):
            # closing the stream aborts the upstream request so the model stops generating.
            with anyio.CancelScope(shield=True):
                await stream.close()

    async def stream_chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> AsyncIterator[str]:
        """Convenience: open a stream and yield its text deltas.

        In routes call :meth:`open_stream` first instead (as app/routers/ai.py does): errors raised
        here only appear once a StreamingResponse has already started with status 200.
        """
        stream = await self.open_stream(messages, **kwargs)
        async for delta in self.iter_text(stream):
            yield delta

    async def sse(self, stream: Any) -> AsyncIterator[str]:
        """Relay an open stream as SSE frames: ``data: {"delta": ...}`` then ``event: done``."""
        try:
            # aclosing: if the client disconnects, the inner generator (and so the upstream
            # request) is closed right away instead of whenever it is garbage collected.
            async with contextlib.aclosing(self.iter_text(stream)) as deltas:
                async for delta in deltas:
                    yield sse_event({"delta": delta})
            yield sse_event({}, event="done")
        except LLMError as exc:
            # The 200 status line is already sent: report the failure in-band, as an "error" event.
            yield sse_event({"detail": str(exc)}, event="error")

    # ---------------------------------------------------------- embeddings
    async def embed(self, texts: Sequence[str], *, model: str | None = None,
                    dimensions: int | None = None) -> list[list[float]]:
        """Vectors for ``texts`` (same order) from ``/v1/embeddings``.

        Used by the ``openai`` embeddings backend (app/services/embeddings.py), which adds the prompts.
        """
        self._check_enabled()
        try:
            response = await self.client.embeddings.create(
                model=model or self.embedding_model,
                input=list(texts),
                encoding_format="float",  # otherwise the SDK silently asks for base64
                dimensions=omit if dimensions is None else dimensions,  # only sent when asked for
            )
        except openai.APIError as exc:
            logger.warning("LLM embeddings failed: %s", exc)
            raise _to_llm_error(exc) from exc
        # A 200 that is not an embeddings response (e.g. a proxy's HTML login page) comes back
        # from the SDK as a plain string: report it like every other gateway failure.
        if not isinstance(response, CreateEmbeddingResponse):
            raise LLMError("The AI service returned an unexpected response.")
        # Each item carries the index of its input: do not rely on the order of the list.
        try:
            vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
        except (AttributeError, TypeError) as exc:  # JSON, but not shaped like an embeddings reply
            raise LLMError("The AI service returned an unexpected response.") from exc
        if len(vectors) != len(texts):
            raise LLMError(f"The embedding service returned {len(vectors)} vectors for {len(texts)} inputs.")
        # The SDK does not validate replies: a missing "embedding" field arrives as None.
        if not all(isinstance(vector, list) and vector for vector in vectors):
            raise LLMError("The AI service returned an unexpected response.")
        return vectors

    # -------------------------------------------------------------- health
    async def ping(self) -> bool:
        """True when the gateway answers and accepts our key. Never raises."""
        if not self.enabled:
            return False
        try:
            # with_options() shares the pool - never close the copy.
            page = await self.client.with_options(timeout=3.0, max_retries=0).models.list()
            return page is not None
        except openai.NotFoundError:
            return True  # reachable, it just does not implement /models
        except openai.APIError:
            return False  # unreachable, bad key (401/403) or failing upstream (5xx)
        except Exception:  # e.g. a 200 HTML page instead of JSON
            logger.debug("LLM ping failed", exc_info=True)
            return False

    async def close(self) -> None:
        await self.client.close()  # AsyncOpenAI has close(), not aclose()


_gateway: LLMGateway | None = None


def get_llm() -> LLMGateway:
    """The process-wide gateway (created on first use)."""
    global _gateway
    if _gateway is None:
        _gateway = LLMGateway()
    return _gateway


async def close_llm() -> None:
    """Close and forget the shared gateway; called on shutdown by the lifespan in app/main.py."""
    global _gateway
    if _gateway is not None:
        await _gateway.close()
    _gateway = None
