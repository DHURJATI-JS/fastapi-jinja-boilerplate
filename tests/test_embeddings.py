"""Embeddings (``app/services/embeddings.py``): hash, OpenAI-compatible and local backends.

Nothing is downloaded: the local EmbeddingGemma backend gets a fake ``sentence_transformers``
module through ``sys.modules`` (mirroring the sentence-transformers 5/6 API it relies on), and
the OpenAI-compatible backend talks to an ``httpx2.MockTransport`` through the LLM gateway.
"""

from __future__ import annotations

import importlib.machinery
import json
import logging
import math
import sys
import types
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import httpx2
import openai
import pytest

import app.services.embeddings as emb_module
import app.services.llm as llm_module
from app.core.config import Settings, get_settings
from app.services.embeddings import (
    DOCUMENT_PROMPT,
    QUERY_PROMPT,
    EmbeddingError,
    EmbeddingService,
    HashingBackend,
    LocalGemmaBackend,
    OpenAICompatibleBackend,
    get_embedder,
)
from app.services.llm import LLMGateway

BASE_SETTINGS: dict[str, Any] = {
    "EMBEDDINGS_ENABLED": True,
    "EMBEDDINGS_BACKEND": "hash",
    "EMBEDDING_MODEL": "google/embeddinggemma-300m",
    "EMBEDDING_DIM": 768,
    "EMBEDDING_DEVICE": None,
    "EMBEDDING_BATCH_SIZE": 16,
    "HF_TOKEN": None,
    "LLM_ENABLED": True,
    "LLM_BASE_URL": "http://llm.test/v1",
    "LLM_API_KEY": None,
    "LLM_MAX_RETRIES": 0,
    "LLM_EMBEDDING_MODEL": "embeddinggemma-test",
}


def make_settings(**overrides: Any) -> Settings:
    return Settings(**{**BASE_SETTINGS, **overrides})


def service(**overrides: Any) -> EmbeddingService:
    return EmbeddingService(make_settings(**overrides))


def norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (norm(a) * norm(b))


def test_prompts_are_the_embeddinggemma_task_prompts():
    assert QUERY_PROMPT == "task: search result | query: "
    assert DOCUMENT_PROMPT.format(title="none") == "title: none | text: "


# ================================================================ hash backend
@pytest.mark.parametrize("dim", [8, 64, 768])
async def test_hash_vectors_have_the_configured_dim_and_unit_length(dim):
    svc = service(EMBEDDING_DIM=dim)
    assert svc.dimension == dim
    query = await svc.embed_query("The quick brown fox")
    [document] = await svc.embed_documents(["jumps over the lazy dog"], titles=["Fox facts"])
    for vector in (query, document):
        assert len(vector) == dim
        assert all(isinstance(v, float) for v in vector)
        assert norm(vector) == pytest.approx(1.0)


async def test_hash_embeddings_are_deterministic_and_case_insensitive():
    first = await service().embed_query("Hello, World!")
    again = await service().embed_query("Hello, World!")  # a separate service instance
    assert first == again
    assert await service().embed_query("hello world") == first  # case and punctuation ignored
    assert await service().embed_query("goodbye world") != first


async def test_hash_similarity_follows_word_overlap():
    svc = service()
    query = await svc.embed_query("bake sourdough bread")
    documents = await svc.embed_documents([
        "how to bake sourdough bread with a starter",
        "bread recipes for beginners",
        "quarterly tax filing deadlines for freelancers",
    ])
    close, partial, unrelated = (cosine(query, d) for d in documents)
    assert close > partial > unrelated
    assert close > 0.4
    assert abs(unrelated) < 0.2


async def test_hash_untitled_document_equals_the_same_query_text():
    svc = service()
    query = await svc.embed_query("pgvector cosine search")
    [document] = await svc.embed_documents(["pgvector cosine search"])
    assert cosine(query, document) == pytest.approx(1.0)


async def test_hash_document_titles_are_embedded_too():
    svc = service()
    plain, titled = await svc.embed_documents(["shared body text", "shared body text"], titles=[None, "Kubernetes"])
    assert plain != titled
    query = await svc.embed_query("kubernetes")
    assert cosine(query, titled) > cosine(query, plain)


async def test_text_without_words_gives_a_zero_vector_not_nan():
    assert await service(EMBEDDING_DIM=16).embed_query("?! ... ---") == [0.0] * 16


# =========================================================== service behaviour
def test_backend_selection():
    assert isinstance(service(EMBEDDINGS_BACKEND="hash").backend, HashingBackend)
    assert isinstance(service(EMBEDDINGS_BACKEND="openai").backend, OpenAICompatibleBackend)
    assert isinstance(service(EMBEDDINGS_BACKEND="local").backend, LocalGemmaBackend)


def test_info_describes_backend_model_and_dim():
    assert service(EMBEDDING_DIM=64).info() == {
        "backend": "hash", "model": "feature-hashing", "dim": 64, "enabled": True}
    assert service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=256).info() == {
        "backend": "openai", "model": "embeddinggemma-test", "dim": 256, "enabled": True}
    assert service(EMBEDDINGS_BACKEND="local").info() == {
        "backend": "local", "model": "google/embeddinggemma-300m", "dim": 768, "enabled": True}
    assert service(EMBEDDINGS_ENABLED=False).info()["enabled"] is False


async def test_available():
    assert await service().available() is True
    assert await service(EMBEDDINGS_ENABLED=False).available() is False


async def test_disabled_service_refuses_to_embed():
    svc = service(EMBEDDINGS_ENABLED=False)
    calls: list[Callable[[], Any]] = [
        lambda: svc.embed_query("x"), lambda: svc.embed_queries(["x"]), lambda: svc.embed_documents(["x"])]
    for call in calls:
        with pytest.raises(EmbeddingError, match=r"Embeddings are disabled \(EMBEDDINGS_ENABLED=false\)"):
            await call()


@pytest.mark.parametrize("texts", [[], [None], [b"bytes"], [42], ["fine", 2]], ids=repr)
async def test_empty_or_non_string_input_is_rejected(texts):
    svc = service()
    with pytest.raises(EmbeddingError, match="Nothing to embed"):
        await svc.embed_queries(texts)
    with pytest.raises(EmbeddingError, match="Nothing to embed"):
        await svc.embed_documents(texts)


async def test_embed_query_rejects_non_strings():
    with pytest.raises(EmbeddingError, match="Nothing to embed"):
        await service().embed_query(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(("texts", "titles"), [(["a", "b"], ["only one"]), (["a"], ["one", "two"]), (["a"], [])])
async def test_titles_must_match_texts(texts, titles):
    with pytest.raises(EmbeddingError, match="same length"):
        await service().embed_documents(texts, titles=titles)


async def test_batches_keep_input_order():
    svc = service()
    texts = ["alpha", "beta", "gamma"]
    assert await svc.embed_queries(texts) == [await svc.embed_query(text) for text in texts]


def test_get_embedder_is_a_lazy_process_wide_singleton(monkeypatch):
    monkeypatch.setattr(emb_module, "_service", None)
    first = get_embedder()
    assert get_embedder() is first
    assert first.settings is get_settings()
    assert first.info()["backend"] == get_settings().EMBEDDINGS_BACKEND


# ===================================================== openai-compatible backend
class EmbeddingsUpstream:
    """Fake ``/v1/embeddings`` (+ ``/v1/models``) server recording what it was asked to embed."""

    def __init__(self, vector_for: Callable[[str], list[float]] | None = None, *,
                 handler: Callable[[httpx2.Request], httpx2.Response] | None = None,
                 reverse: bool = False) -> None:
        self.vector_for = vector_for or (lambda text: [1.0, 2.0, 3.0, 4.0])
        self.handler = handler
        self.reverse = reverse
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.handler is not None:
            return self.handler(request)
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json={"object": "list", "data": []})
        body = json.loads(request.content)
        data = [{"object": "embedding", "index": i, "embedding": self.vector_for(text)}
                for i, text in enumerate(body["input"])]
        if self.reverse:
            data.reverse()
        return httpx2.Response(200, json={"object": "list", "model": body["model"], "data": data,
                                          "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    def last_body(self) -> dict[str, Any]:
        return json.loads(self.requests[-1].content)


@pytest.fixture
async def install_gateway(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[Callable[..., LLMGateway]]:
    """Point the process-wide LLM gateway (used by the openai backend) at a fake upstream."""
    created: list[LLMGateway] = []

    def install(upstream: EmbeddingsUpstream, **overrides: Any) -> LLMGateway:
        http_client = openai.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(upstream))
        gateway = LLMGateway(make_settings(**overrides), http_client=http_client)
        created.append(gateway)
        monkeypatch.setattr(llm_module, "_gateway", gateway)
        return gateway

    yield install
    for gateway in created:
        await gateway.close()


async def test_openai_backend_prepends_the_query_prompt(install_gateway):
    upstream = EmbeddingsUpstream()
    install_gateway(upstream)
    svc = service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=4)

    vector = await svc.embed_query("what is pgvector?")

    body = upstream.last_body()
    assert body["input"] == ["task: search result | query: what is pgvector?"]
    assert body["model"] == "embeddinggemma-test"
    assert body["encoding_format"] == "float"
    assert vector == pytest.approx([v / math.sqrt(30) for v in (1.0, 2.0, 3.0, 4.0)])


async def test_openai_backend_prepends_the_document_prompt_with_clean_titles(install_gateway):
    upstream = EmbeddingsUpstream()
    install_gateway(upstream)
    svc = service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=4)

    await svc.embed_documents(["body one", "body two", "body three"], titles=["  Release \n  notes ", None, ""])

    assert upstream.last_body()["input"] == [
        "title: Release notes | text: body one",
        "title: none | text: body two",
        "title: none | text: body three",
    ]


async def test_openai_backend_defaults_untitled_documents_to_none(install_gateway):
    upstream = EmbeddingsUpstream()
    install_gateway(upstream)
    await service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=4).embed_documents(["just text"])
    assert upstream.last_body()["input"] == ["title: none | text: just text"]


async def test_openai_backend_truncates_longer_vectors_and_renormalises(install_gateway):
    install_gateway(EmbeddingsUpstream(lambda text: [3.0, 4.0, 12.0, 84.0, 1.0, 1.0, 1.0, 1.0]))
    svc = service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=2)

    query = await svc.embed_query("q")
    [document] = await svc.embed_documents(["d"])

    assert query == pytest.approx([0.6, 0.8])  # Matryoshka: first 2 dims, unit length again
    assert document == pytest.approx([0.6, 0.8])


async def test_openai_backend_rejects_shorter_vectors(install_gateway):
    install_gateway(EmbeddingsUpstream(lambda text: [1.0, 2.0, 3.0]))
    svc = service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=4)
    with pytest.raises(EmbeddingError, match="embeddinggemma-test returned 3 dims; EMBEDDING_DIM is 4"):
        await svc.embed_query("q")


async def test_openai_backend_keeps_input_order_when_the_server_reorders(install_gateway):
    install_gateway(EmbeddingsUpstream(
        lambda text: [1.0, 0.0] if text.endswith("first") else [0.0, 1.0], reverse=True))
    svc = service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=2)
    assert await svc.embed_queries(["first", "second"]) == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.parametrize(("handler", "message"), [
    (lambda request: httpx2.Response(500, json={"error": {"message": "secret internals"}}),
     "Embedding service error: The AI service returned HTTP 500."),
    (lambda request: httpx2.Response(404, json={"error": {"message": "model 'x' not found"}}),
     "Embedding service error: The AI model was not found (check LLM_MODEL)."),
    (lambda request: (_ for _ in ()).throw(httpx2.ConnectError("refused")),
     "Embedding service error: The AI service is unreachable."),
])
async def test_openai_backend_maps_gateway_errors(install_gateway, handler, message):
    install_gateway(EmbeddingsUpstream(handler=handler))
    svc = service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=4)
    with pytest.raises(EmbeddingError) as info:
        await svc.embed_query("q")
    assert str(info.value) == message
    assert "secret internals" not in str(info.value)
    assert isinstance(info.value.__cause__, llm_module.LLMError)


async def test_openai_backend_with_disabled_gateway(install_gateway):
    upstream = EmbeddingsUpstream()
    install_gateway(upstream, LLM_ENABLED=False)
    with pytest.raises(EmbeddingError, match="disabled"):
        await service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=4).embed_query("q")
    assert upstream.requests == []


async def test_openai_backend_availability_is_the_gateway_ping(install_gateway):
    svc = service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=4)
    upstream = EmbeddingsUpstream()
    install_gateway(upstream)
    assert await svc.available() is True
    assert upstream.requests[-1].url.path == "/v1/models"

    install_gateway(EmbeddingsUpstream(handler=lambda request: (_ for _ in ()).throw(httpx2.ConnectError("x"))))
    assert await svc.available() is False


async def test_openai_backend_detects_missing_vectors(install_gateway):
    install_gateway(EmbeddingsUpstream(handler=lambda request: httpx2.Response(200, json={
        "object": "list", "model": "m", "data": [], "usage": {"prompt_tokens": 0, "total_tokens": 0}})))
    svc = service(EMBEDDINGS_BACKEND="openai", EMBEDDING_DIM=4)
    with pytest.raises(EmbeddingError):
        await svc.embed_query("q")
    with pytest.raises(EmbeddingError):
        await svc.embed_documents(["d"])


# ================================================================ local backend
class FakeVector(list):
    """Stands in for a numpy row (the backend calls ``.tolist()``)."""

    def tolist(self) -> list[float]:
        return list(self)


class FakeST:
    """Configuration + call log of the fake ``sentence_transformers.SentenceTransformer``."""

    def __init__(self) -> None:
        self.instances: list[Any] = []
        self.load_attempts = 0
        self.load_error: BaseException | None = None
        self.native_dim = 768
        self.vector: Callable[[str], list[float]] = lambda text: [3.0, 4.0] + [0.0] * 766


@pytest.fixture
def fake_st(monkeypatch: pytest.MonkeyPatch) -> FakeST:
    config = FakeST()

    class FakeSentenceTransformer:
        def __init__(self, model_name_or_path: str, **kwargs: Any) -> None:
            config.load_attempts += 1
            if config.load_error is not None:
                raise config.load_error
            self.model_name = model_name_or_path
            self.kwargs = kwargs
            self.device = "cpu"
            self.calls: list[tuple[str, list[str], dict[str, Any]]] = []
            config.instances.append(self)

        def get_sentence_embedding_dimension(self) -> int:
            return self.kwargs.get("truncate_dim") or config.native_dim

        def encode_query(self, inputs: list[str], **kwargs: Any) -> list[FakeVector]:
            self.calls.append(("encode_query", list(inputs), kwargs))
            return [FakeVector(config.vector(text)) for text in inputs]

        def encode(self, inputs: list[str], **kwargs: Any) -> list[FakeVector]:
            self.calls.append(("encode", list(inputs), kwargs))
            return [FakeVector(config.vector(text)) for text in inputs]

    module = types.ModuleType("sentence_transformers")
    module.__spec__ = importlib.machinery.ModuleSpec("sentence_transformers", loader=None)
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    return config


ENCODE_OPTIONS = {"normalize_embeddings": True, "convert_to_numpy": True, "show_progress_bar": False}


async def test_local_backend_without_sentence_transformers_explains_the_fix(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # import -> ImportError
    svc = service(EMBEDDINGS_BACKEND="local")

    with pytest.raises(EmbeddingError) as info:
        await svc.embed_query("q")
    assert "sentence-transformers is not installed" in str(info.value)
    assert "pip install -r requirements-ml.txt" in str(info.value)
    assert "EMBEDDINGS_BACKEND=openai" in str(info.value)
    assert isinstance(info.value.__cause__, ImportError)

    assert await svc.available() is False
    with caplog.at_level(logging.WARNING, logger="app.services.embeddings"):
        await svc.preload()  # logged, never raised
    assert "embedding preload failed" in caplog.text


async def test_local_backend_queries_use_encode_query_and_the_models_own_prompt(fake_st):
    svc = service(EMBEDDINGS_BACKEND="local", EMBEDDING_BATCH_SIZE=8)

    vectors = await svc.embed_queries(["what is RAG?", "pgvector"])

    [model] = fake_st.instances
    assert model.calls == [("encode_query", ["what is RAG?", "pgvector"], {"batch_size": 8, **ENCODE_OPTIONS})]
    assert len(vectors) == 2 and all(len(v) == 768 for v in vectors)


async def test_local_backend_documents_get_the_title_prefix_and_no_model_prompt(fake_st):
    svc = service(EMBEDDINGS_BACKEND="local")

    await svc.embed_documents(["Body one", "Body two"], titles=["  Release   notes ", None])

    [model] = fake_st.instances
    assert model.calls == [(
        "encode",
        ["title: Release notes | text: Body one", "title: none | text: Body two"],
        {"batch_size": 16, **ENCODE_OPTIONS, "prompt": ""},  # prompt already applied by the app
    )]


@pytest.mark.parametrize(("overrides", "expected_kwargs"), [
    ({}, {"token": None}),
    ({"EMBEDDING_DIM": 512}, {"token": None, "truncate_dim": 512}),
    ({"EMBEDDING_DIM": 256, "HF_TOKEN": "hf_secret", "EMBEDDING_DEVICE": "cpu"},
     {"token": "hf_secret", "device": "cpu", "truncate_dim": 256}),
])
async def test_local_backend_model_loading_options(fake_st, overrides, expected_kwargs):
    await service(EMBEDDINGS_BACKEND="local", **overrides).embed_query("q")
    [model] = fake_st.instances
    assert model.model_name == "google/embeddinggemma-300m"
    assert model.kwargs == expected_kwargs


async def test_local_backend_truncates_and_normalises_vectors(fake_st):
    fake_st.vector = lambda text: [3.0, 4.0, 12.0] + [5.0] * 765  # not normalised, full 768 dims

    query = await service(EMBEDDINGS_BACKEND="local", EMBEDDING_DIM=2).embed_query("q")
    [full] = await service(EMBEDDINGS_BACKEND="local").embed_documents(["d"])

    assert query == pytest.approx([0.6, 0.8])
    assert len(full) == 768 and norm(full) == pytest.approx(1.0)


async def test_local_backend_loads_the_model_once(fake_st):
    svc = service(EMBEDDINGS_BACKEND="local")
    await svc.embed_query("one")
    await svc.embed_queries(["two", "three"])
    await svc.embed_documents(["four"])
    assert len(fake_st.instances) == 1
    assert [call[0] for call in fake_st.instances[0].calls] == ["encode_query", "encode_query", "encode"]


async def test_local_backend_rejects_a_model_with_too_few_dimensions(fake_st):
    fake_st.native_dim = 384
    with pytest.raises(EmbeddingError, match="produces 384-dim vectors but EMBEDDING_DIM=768"):
        await service(EMBEDDINGS_BACKEND="local").embed_query("q")


@pytest.mark.parametrize("error", [
    OSError("401 Client Error: Unauthorized for url: https://huggingface.co/google/embeddinggemma-300m/"),
    OSError("403 Forbidden: you are not in the authorized list"),
    OSError("Cannot access gated repo for url https://huggingface.co/google/embeddinggemma-300m."),
])
async def test_local_backend_gated_model_errors_explain_hf_token(fake_st, error):
    fake_st.load_error = error
    with pytest.raises(EmbeddingError) as info:
        await service(EMBEDDINGS_BACKEND="local").embed_query("q")
    message = str(info.value)
    assert message.startswith("Could not load the embedding model google/embeddinggemma-300m.")
    assert "The model is gated" in message
    assert "https://huggingface.co/google/embeddinggemma-300m" in message
    assert "HF_TOKEN" in message
    assert info.value.__cause__ is error


async def test_local_backend_other_load_errors_have_no_gated_hint_and_are_retried(fake_st, monkeypatch):
    fake_st.load_error = OSError("No space left on device")
    svc = service(EMBEDDINGS_BACKEND="local")
    with pytest.raises(EmbeddingError) as info:
        await svc.embed_query("q")
    assert str(info.value) == "Could not load the embedding model google/embeddinggemma-300m."
    assert fake_st.load_attempts == 1

    # The failure is remembered for a while: requests fail fast instead of each one
    # re-reading ~1 GB of weights from disk (or the network) and failing again.
    fake_st.load_error = None  # e.g. disk space freed
    with pytest.raises(EmbeddingError, match="Could not load"):
        await svc.embed_query("q")
    assert fake_st.load_attempts == 1
    assert await svc.available() is False

    # After the retry window the next call loads the model.
    monkeypatch.setattr(type(svc.backend), "RETRY_AFTER_SECONDS", 0.0)
    assert len(await svc.embed_query("q")) == 768
    assert fake_st.load_attempts == 2 and len(fake_st.instances) == 1
    assert await svc.available() is True


async def test_local_backend_preload_and_available(fake_st, caplog):
    svc = service(EMBEDDINGS_BACKEND="local")
    assert await svc.available() is True  # package importable, model not loaded yet
    assert fake_st.instances == []
    await svc.preload()
    assert len(fake_st.instances) == 1

    fake_st.load_error = RuntimeError("401 Unauthorized")
    other = service(EMBEDDINGS_BACKEND="local")
    with caplog.at_level(logging.WARNING, logger="app.services.embeddings"):
        await other.preload()  # failures are logged, the app keeps starting
    assert "embedding preload failed" in caplog.text


async def test_disabled_service_never_loads_the_model(fake_st):
    svc = service(EMBEDDINGS_BACKEND="local", EMBEDDINGS_ENABLED=False)
    await svc.preload()
    with pytest.raises(EmbeddingError, match="disabled"):
        await svc.embed_query("q")
    assert await svc.available() is False
    assert fake_st.instances == []


async def test_local_encode_failures_become_embedding_errors(fake_st, caplog):
    """e.g. CUDA out of memory while encoding: the search page shows a message, not a 500."""
    def out_of_memory(text: str) -> list[float]:
        raise RuntimeError("CUDA out of memory")

    fake_st.vector = out_of_memory
    svc = service(EMBEDDINGS_BACKEND="local")
    with caplog.at_level(logging.ERROR, logger="app.services.embeddings"):
        with pytest.raises(EmbeddingError, match="failed to process the text") as info:
            await svc.embed_query("q")
        with pytest.raises(EmbeddingError):
            await svc.embed_documents(["doc"], titles=["t"])
    assert isinstance(info.value.__cause__, RuntimeError)
    assert "CUDA out of memory" in caplog.text  # the real cause is logged for the operator
