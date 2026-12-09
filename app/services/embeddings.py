"""Text embeddings with EmbeddingGemma (default) for pgvector semantic search.

Backends (``EMBEDDINGS_BACKEND``):

* ``local`` (default) - ``google/embeddinggemma-300m`` through sentence-transformers, on
  CPU or GPU, in a worker thread. 768-dim vectors (or 512/256/128 via Matryoshka
  truncation: set ``EMBEDDING_DIM``). The model is *gated* on Hugging Face: accept the
  Gemma licence on its model page and put ``HF_TOKEN=hf_...`` in ``.env``. Needs the ML
  extras (``pip install -r requirements-ml.txt``; the installer does this).
* ``openai`` - any OpenAI-compatible ``/v1/embeddings`` endpoint, e.g. Ollama
  (``ollama pull embeddinggemma``), llama.cpp ``--embeddings``, vLLM or TEI, via the LLM
  gateway client (``LLM_BASE_URL`` / ``LLM_EMBEDDING_MODEL``). Lightweight: no torch.
* ``hash`` - dependency-free hashing embeddings (lexical, deterministic) for tests and for
  trying the app without any model. Not semantic.

EmbeddingGemma is trained with task prompts: queries are embedded as
``"task: search result | query: <text>"`` and documents as
``"title: <title or none> | text: <text>"``. The local backend uses the model's own
prompts; the OpenAI-compatible backend prepends them itself (servers do not).
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import logging
import math
import os
import re
import threading
import time
from collections.abc import Sequence
from typing import Any

from starlette.concurrency import run_in_threadpool

from app.core.config import Settings, get_settings

__all__ = ["EmbeddingError", "EmbeddingService", "get_embedder"]

logger = logging.getLogger(__name__)

#: EmbeddingGemma's retrieval prompts (from its model card). Queries and documents get different
#: prefixes; embedding them without (or with the wrong) prompt makes search results worse.
QUERY_PROMPT = "task: search result | query: "
DOCUMENT_PROMPT = "title: {title} | text: "


class EmbeddingError(RuntimeError):
    """Embedding failed; ``str(exc)`` is safe to show (app/routers/search.py displays it)."""


def _normalize(vector: Sequence[float], dim: int) -> list[float]:
    """The first ``dim`` values (Matryoshka truncation) scaled back to unit length, as plain floats.

    An all-zero vector (e.g. the hash backend on text without any word) is returned unchanged.
    """
    values = [float(v) for v in vector[:dim]]
    norm = math.sqrt(sum(v * v for v in values))
    return [v / norm for v in values] if norm else values


def _document_prefix(title: str | None) -> str:
    """Document prompt for ``title``: whitespace collapsed, ``none`` when there is no title (model card)."""
    clean = " ".join((title or "").split()) or "none"
    return DOCUMENT_PROMPT.format(title=clean)


# ------------------------------------------------------------------ backends
class _Backend:
    """Interface of the backends (chosen by ``EMBEDDINGS_BACKEND``, see ``_BACKENDS`` below).

    ``queries``/``documents`` return one unit-length vector of ``dim`` floats per input text.
    """

    name = "base"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dim = settings.EMBEDDING_DIM
        self.model_name = settings.EMBEDDING_MODEL

    async def queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed search queries (with the query prompt)."""
        raise NotImplementedError

    async def documents(self, texts: Sequence[str], titles: Sequence[str | None]) -> list[list[float]]:
        """Embed documents to store; ``titles[i]`` belongs to ``texts[i]`` (``None`` = no title)."""
        raise NotImplementedError

    async def available(self) -> bool:
        """Can this backend embed right now? A cheap check for the status page (app/services/health.py)."""
        return True

    async def preload(self) -> None:
        """Load heavy resources before the first request (nothing to do by default)."""
        return None


class LocalGemmaBackend(_Backend):
    """sentence-transformers model loaded lazily, one encode at a time per process."""

    name = "local"

    #: After a failed load, fail fast for this many seconds instead of retrying (and
    #: re-downloading / re-logging) on every request.
    RETRY_AFTER_SECONDS = 60.0

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self._model: Any = None  # the SentenceTransformer, once loaded
        self._load_lock = threading.Lock()  # concurrent first requests load the model only once
        self._encode_lock = threading.Lock()  # serialises encodes from worker threads: one batch in memory
        self._failure: tuple[float, EmbeddingError] | None = None  # (monotonic time, error) of the last failed load

    def _recent_failure(self) -> EmbeddingError | None:
        """The last load error if it is less than ``RETRY_AFTER_SECONDS`` old, else ``None``."""
        if self._failure and time.monotonic() - self._failure[0] < self.RETRY_AFTER_SECONDS:
            return self._failure[1]
        return None

    def _load(self) -> Any:
        """Return the model, loading it on first use. Blocking: call it from a worker thread.

        Double-checked locking: the checks before the lock keep the common path lock-free; the
        same checks inside it stop threads that were waiting from loading the model again.
        """
        if self._model is not None:
            return self._model
        if failure := self._recent_failure():
            raise failure
        with self._load_lock:
            if self._model is not None:
                return self._model
            if failure := self._recent_failure():
                raise failure
            try:
                return self._load_locked()
            except EmbeddingError as exc:
                self._failure = (time.monotonic(), exc)
                raise

    def _load_locked(self) -> Any:
        """Load the model (called with _load_lock held)."""
        # Keep server logs clean: no download/"Loading weights" progress bars, and no
        # symlink warning on Windows without Developer Mode (the HF cache copies instead).
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. Run `pip install -r requirements-ml.txt`, "
                "or set EMBEDDINGS_BACKEND=openai (e.g. Ollama embeddinggemma) or hash.") from exc
        token = self.settings.HF_TOKEN.get_secret_value() if self.settings.HF_TOKEN else None
        kwargs: dict[str, Any] = {"token": token}
        if self.settings.EMBEDDING_REVISION:
            kwargs["revision"] = self.settings.EMBEDDING_REVISION  # pin exact model weights
        if self.settings.EMBEDDING_DEVICE:
            kwargs["device"] = self.settings.EMBEDDING_DEVICE
        if self.dim < 768:
            kwargs["truncate_dim"] = self.dim  # Matryoshka: 512 / 256 / 128 (re-normalised below)
        logger.info("loading embedding model %s ...", self.model_name)
        try:
            model = SentenceTransformer(self.model_name, **kwargs)
        except Exception as exc:
            logger.exception("could not load %s", self.model_name)
            hint = ""
            # Hugging Face answers 401/403 ("gated repo") until the licence is accepted and HF_TOKEN is set.
            if "gated" in str(exc).lower() or "401" in str(exc) or "403" in str(exc):
                hint = (" The model is gated: accept the licence at https://huggingface.co/"
                        f"{self.model_name} and set HF_TOKEN in .env.")
            raise EmbeddingError(f"Could not load the embedding model {self.model_name}.{hint}") from exc
        # sentence-transformers >= 6 renamed get_sentence_embedding_dimension (now deprecated).
        get_dim = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        native = get_dim()
        # EMBEDDING_DIM may shorten the model's vectors, never lengthen them (None: size not declared).
        if native is not None and native < self.dim:
            raise EmbeddingError(f"{self.model_name} produces {native}-dim vectors but EMBEDDING_DIM={self.dim}")
        self._model = model
        logger.info("embedding model ready (%s dims, device=%s)", self.dim, model.device)
        return model

    def _encode(self, kind: str, texts: Sequence[str], titles: Sequence[str | None] = ()) -> list[list[float]]:
        """Blocking encode, run in a worker thread; ``kind`` is ``"query"`` or ``"document"``."""
        model = self._load()
        options = {"batch_size": self.settings.EMBEDDING_BATCH_SIZE, "normalize_embeddings": True,
                   "convert_to_numpy": True, "show_progress_bar": False}
        with self._encode_lock:
            try:
                if kind == "query":
                    # encode_query() adds the model's own query prompt (the same text as QUERY_PROMPT).
                    vectors = model.encode_query(list(texts), **options)
                else:
                    # Not encode_document(): its built-in prompt always says "title: none"; ours has the title.
                    full = [_document_prefix(title) + text for text, title in zip(texts, titles, strict=True)]
                    vectors = model.encode(full, prompt="", **options)  # prompt already applied
            except Exception as exc:  # e.g. out of (GPU) memory: a clear error the pages can show, not a 500
                logger.exception("embedding with %s failed", self.model_name)
                raise EmbeddingError("The embedding model failed to process the text.") from exc
        # numpy -> plain floats: exactly `dim` values, unit length (also after Matryoshka truncation).
        return [_normalize(vector.tolist(), self.dim) for vector in vectors]

    async def queries(self, texts: Sequence[str]) -> list[list[float]]:
        # Encoding (and the first-use model load) blocks: run it in Starlette's thread pool.
        return await run_in_threadpool(self._encode, "query", texts)

    async def documents(self, texts: Sequence[str], titles: Sequence[str | None]) -> list[list[float]]:
        return await run_in_threadpool(self._encode, "document", texts, titles)

    async def available(self) -> bool:
        """Cheap: never loads the model (that can take minutes); a first load may still fail later."""
        if self._model is not None:
            return True
        if self._recent_failure() is not None:
            return False  # the model could not be loaded (e.g. gated model without HF_TOKEN)
        return importlib.util.find_spec("sentence_transformers") is not None

    async def preload(self) -> None:
        """Load the model now, in a worker thread; a failure is logged, not raised."""
        try:
            await run_in_threadpool(self._load)
        except EmbeddingError as exc:
            logger.warning("embedding preload failed: %s", exc)


class OpenAICompatibleBackend(_Backend):
    """``/v1/embeddings`` of an OpenAI-compatible server (prompts prepended here)."""

    name = "openai"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.model_name = settings.LLM_EMBEDDING_MODEL  # the server's model name, e.g. Ollama's "embeddinggemma"

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        """Call ``/v1/embeddings`` through the shared LLM gateway (app/services/llm.py), check the answer."""
        from app.services.llm import LLMError, get_llm

        try:
            vectors = await get_llm().embed(texts, model=self.model_name)
        except LLMError as exc:
            # Callers only handle EmbeddingError; LLMError messages are already safe to show.
            raise EmbeddingError(f"Embedding service error: {exc}") from exc
        if len(vectors) != len(texts):
            raise EmbeddingError(f"{self.model_name} returned {len(vectors)} vectors for {len(texts)} inputs")
        out = []
        for vector in vectors:
            if len(vector) < self.dim:
                raise EmbeddingError(f"{self.model_name} returned {len(vector)} dims; EMBEDDING_DIM is {self.dim}")
            out.append(_normalize(vector, self.dim))  # Matryoshka-truncate + re-normalise
        return out

    async def queries(self, texts: Sequence[str]) -> list[list[float]]:
        return await self._embed([QUERY_PROMPT + text for text in texts])

    async def documents(self, texts: Sequence[str], titles: Sequence[str | None]) -> list[list[float]]:
        return await self._embed([_document_prefix(t) + text for text, t in zip(texts, titles, strict=True)])

    async def available(self) -> bool:
        """The LLM gateway answers (this does not check that ``LLM_EMBEDDING_MODEL`` exists there)."""
        from app.services.llm import get_llm

        return await get_llm().ping()


class HashingBackend(_Backend):
    """Feature hashing of words + word pairs. Deterministic, instant, NOT semantic."""

    name = "hash"

    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.model_name = "feature-hashing"

    def _vector(self, text: str) -> list[float]:
        """Signed feature hashing ("hashing trick") of the lower-cased words and word pairs of ``text``.

        A BLAKE2b digest picks each feature's slot (first 4 bytes) and sign (lowest bit of byte 5);
        random signs make collisions cancel out on average. Unlike Python's per-process salted
        ``hash()``, BLAKE2b gives the same vector in every process, so stored vectors stay valid.
        """
        vector = [0.0] * self.dim
        tokens = re.findall(r"\w+", text.lower())
        for feature in tokens + [f"{a} {b}" for a, b in itertools.pairwise(tokens)]:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            vector[index] += 1.0 if digest[4] & 1 else -1.0
        return _normalize(vector, self.dim)

    async def queries(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def documents(self, texts: Sequence[str], titles: Sequence[str | None]) -> list[list[float]]:
        return [self._vector(f"{title or ''} {text}") for text, title in zip(texts, titles, strict=True)]


#: ``EMBEDDINGS_BACKEND`` value -> backend class (the setting only accepts these keys).
_BACKENDS: dict[str, type[_Backend]] = {
    "local": LocalGemmaBackend,
    "openai": OpenAICompatibleBackend,
    "hash": HashingBackend,
}


class EmbeddingService:
    """What the rest of the app calls: input checks + the backend chosen by ``EMBEDDINGS_BACKEND``.

    Get the shared instance with :func:`get_embedder` (used by app/services/documents.py, the
    search pages, the status checks and ``manage.py embed``). Expected failures (disabled, bad
    input, model or gateway problems) raise :class:`EmbeddingError`.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.enabled = self.settings.EMBEDDINGS_ENABLED
        self.backend: _Backend = _BACKENDS[self.settings.EMBEDDINGS_BACKEND](self.settings)

    @property
    def dimension(self) -> int:
        """Length of every vector (``EMBEDDING_DIM``; must match the ``documents.embedding`` column)."""
        return self.backend.dim

    def info(self) -> dict[str, Any]:
        """Backend, model and dimension, shown on the search page and by ``manage.py embed``."""
        return {"backend": self.backend.name, "model": self.backend.model_name,
                "dim": self.backend.dim, "enabled": self.enabled}

    def _check(self, texts: Sequence[str]) -> None:
        """Raise :class:`EmbeddingError` when disabled, or when ``texts`` is empty or holds non-strings."""
        if not self.enabled:
            raise EmbeddingError("Embeddings are disabled (EMBEDDINGS_ENABLED=false).")
        if not texts or any(not isinstance(t, str) for t in texts):
            raise EmbeddingError("Nothing to embed.")

    async def embed_query(self, text: str) -> list[float]:
        """Unit-length vector for one search query."""
        self._check([text])
        return (await self.backend.queries([text]))[0]

    async def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        """Batch version of :meth:`embed_query` (one vector per text, same order)."""
        self._check(texts)
        return await self.backend.queries(texts)

    async def embed_documents(self, texts: Sequence[str], titles: Sequence[str | None] | None = None
                              ) -> list[list[float]]:
        """Vectors for documents to store; optional ``titles`` (one per text) go into the prompt."""
        self._check(texts)
        titles = list(titles) if titles is not None else [None] * len(texts)
        if len(titles) != len(texts):
            raise EmbeddingError("titles and texts must have the same length")
        return await self.backend.documents(texts, titles)

    async def available(self) -> bool:
        """Enabled, and the backend can serve right now (status checks in app/services/health.py)."""
        return self.enabled and await self.backend.available()

    async def preload(self) -> None:
        """Async variant of :meth:`preload_sync`; failures are logged, never raised."""
        if self.enabled:
            await self.backend.preload()

    def preload_sync(self) -> None:
        """Blocking preload for a background thread (only the local model needs loading).

        The app lifespan (app/main.py) runs it in a daemon thread when ``EMBEDDINGS_PRELOAD=true``.
        """
        if self.enabled and isinstance(self.backend, LocalGemmaBackend):
            try:
                self.backend._load()  # noqa: SLF001
            except EmbeddingError as exc:
                logger.warning("embedding preload failed: %s", exc)


_service: EmbeddingService | None = None


def get_embedder() -> EmbeddingService:
    """The process-wide :class:`EmbeddingService` (created on first use, from the settings)."""
    global _service
    if _service is None:
        _service = EmbeddingService()
    return _service
