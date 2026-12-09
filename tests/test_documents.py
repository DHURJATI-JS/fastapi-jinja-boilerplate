"""Documents + semantic search: ``app/services/documents.py``, ``/search`` and ``/api/v1/search``.

Runs on SQLite with the dependency-free ``hash`` embeddings (lexical and deterministic), which
exercises the brute-force cosine fallback the service uses for non-PostgreSQL databases.
The shared test database keeps documents of other tests, so every app-level test uses words
made unique with a random tag.
"""

from __future__ import annotations

import asyncio
import html
import math
import re
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2
import openai
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.services.embeddings as emb_module
import app.services.llm as llm_module
from app.core.config import Settings, get_settings
from app.db.init_db import create_all
from app.db.session import build_engine
from app.models.document import EMBEDDING_DIM, Document
from app.models.user import User
from app.services.documents import SearchHit, create_document, search_documents
from app.services.embeddings import EmbeddingError, EmbeddingService
from app.services.llm import LLMGateway
from tests.conftest import get_csrf, register

RESULT_RE = re.compile(r'<li>\s*<strong>(.*?)</strong>\s*<span class="badge"[^>]*>([-0-9.na]+)</span>', re.S)


def make_embedder(**overrides: Any) -> EmbeddingService:
    return EmbeddingService(Settings(**{
        "EMBEDDINGS_ENABLED": True, "EMBEDDINGS_BACKEND": "hash", "EMBEDDING_DIM": EMBEDDING_DIM,
        "LLM_ENABLED": True, "LLM_BASE_URL": "http://llm.test/v1", "LLM_MAX_RETRIES": 0, **overrides}))


@pytest.fixture(autouse=True)
def embedder(monkeypatch: pytest.MonkeyPatch) -> EmbeddingService:
    """Every test starts with hash embeddings whose size matches the Vector column."""
    service = make_embedder()
    monkeypatch.setattr(emb_module, "_service", service)
    return service


@pytest.fixture
async def db(tmp_path) -> AsyncIterator[AsyncSession]:
    """An isolated, freshly created SQLite database for service-level tests."""
    engine = build_engine(f"sqlite+aiosqlite:///{(tmp_path / 'documents.db').as_posix()}")
    await create_all(engine)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False, autoflush=False)() as session:
            yield session
    finally:
        await engine.dispose()


@pytest.fixture
async def owner(db) -> int:
    """Id of a user that owns the documents of a service-level test."""
    user = User(email=f"owner-{uuid.uuid4().hex[:8]}@example.com", password_hash="x")
    db.add(user)
    await db.commit()
    return user.id


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


# ===================================================================== service
async def test_create_document_stores_text_owner_and_embedding(db, embedder):
    user = User(email="owner@example.com", password_hash="x")
    db.add(user)
    await db.commit()

    document = await create_document(db, "Sourdough basics", "Feed the starter every day.", owner_id=user.id)

    assert document.id is not None
    assert (document.title, document.content, document.owner_id) == (
        "Sourdough basics", "Feed the starter every day.", user.id)
    stored = (await db.execute(select(Document.embedding).where(Document.id == document.id))).scalar_one()
    [expected] = await embedder.embed_documents(["Feed the starter every day."], titles=["Sourdough basics"])
    assert len(stored) == EMBEDDING_DIM
    assert [float(v) for v in stored] == pytest.approx(expected, abs=1e-6)


async def test_search_ranks_the_lexically_closest_document_first(db, owner):
    await create_document(db, "Taxes", "quarterly tax filing deadlines for freelancers", owner_id=owner)
    await create_document(db, "Sourdough", "how to bake sourdough bread with a starter", owner_id=owner)
    await create_document(db, "Bread", "simple bread recipes for beginners", owner_id=owner)
    await create_document(db, "Bikes", "fixing a flat bicycle tire on the road", owner_id=owner)

    hits = await search_documents(db, "bake sourdough bread", owner_id=owner)

    assert all(isinstance(hit, SearchHit) for hit in hits)
    assert [hit.document.title for hit in hits[:2]] == ["Sourdough", "Bread"]
    scores = [hit.score for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0001 <= score <= 1.0001 for score in scores)
    assert hits[0].score > 0.3


async def test_search_scores_are_the_cosine_similarity_of_the_embeddings(db, embedder, owner):
    texts = {"Alpha": "postgres vector index", "Beta": "redis cache layer", "Gamma": "vector cache"}
    for title, content in texts.items():
        await create_document(db, title, content, owner_id=owner)

    hits = await search_documents(db, "vector cache", owner_id=owner)

    query = await embedder.embed_query("vector cache")
    for hit in hits:
        [vector] = await embedder.embed_documents([hit.document.content], titles=[hit.document.title])
        assert float(hit.score) == pytest.approx(cosine(query, vector), abs=1e-5)


async def test_search_limit_and_empty_database(db, owner):
    assert await search_documents(db, "anything", owner_id=owner) == []
    for i in range(5):
        await create_document(db, f"Doc {i}", f"text number {i}", owner_id=owner)
    assert len(await search_documents(db, "text", owner_id=owner, limit=3)) == 3
    assert len(await search_documents(db, "text", owner_id=owner)) == 5


async def test_search_skips_documents_without_an_embedding(db, owner):
    db.add(Document(title="No vector", content="bake sourdough bread", embedding=None, owner_id=owner))
    await db.commit()
    await create_document(db, "With vector", "bake sourdough bread", owner_id=owner)

    hits = await search_documents(db, "bake sourdough bread", owner_id=owner)

    assert [hit.document.title for hit in hits] == ["With vector"]


async def test_search_only_returns_the_owners_documents(db, owner):
    other = User(email=f"other-{uuid.uuid4().hex[:8]}@example.com", password_hash="x")
    db.add(other)
    await db.commit()
    await create_document(db, "Mine", "bake sourdough bread", owner_id=owner)
    await create_document(db, "Theirs", "bake sourdough bread", owner_id=other.id)
    await create_document(db, "Orphan", "bake sourdough bread", owner_id=None)

    assert [h.document.title for h in await search_documents(db, "sourdough", owner_id=owner)] == ["Mine"]
    assert [h.document.title for h in await search_documents(db, "sourdough", owner_id=other.id)] == ["Theirs"]


async def test_disabled_embeddings_raise_and_store_nothing(db, monkeypatch, owner):
    monkeypatch.setattr(emb_module, "_service", make_embedder(EMBEDDINGS_ENABLED=False))

    with pytest.raises(EmbeddingError, match="disabled"):
        await create_document(db, "Title", "content", owner_id=owner)
    with pytest.raises(EmbeddingError, match="disabled"):
        await search_documents(db, "content", owner_id=owner)
    assert await db.scalar(select(func.count()).select_from(Document)) == 0


# ===================================================================== helpers
def unique_words(tag: str, *words: str) -> str:
    return " ".join(f"{word}{tag}" for word in words)


def add_document(client: TestClient, title: str, content: str, *, token: str | None = None) -> Any:
    token = token or get_csrf(client, "/search")
    return client.post("/search/documents", data={"title": title, "content": content, "csrf_token": token},
                       follow_redirects=False)


def results(page_html: str) -> list[tuple[str, float]]:
    section = page_html.split('<ol class="results">', 1)
    if len(section) < 2:
        return []
    return [(html.unescape(title), float(score)) for title, score in RESULT_RE.findall(section[1])]


def owner_email(title: str) -> str | None:
    """Look the document's owner up with a separate engine (the app's engine lives in its own loop)."""

    async def query() -> str | None:
        engine = build_engine(get_settings().DATABASE_URL)
        try:
            async with engine.connect() as conn:
                return (await conn.execute(
                    select(User.email).join(Document, Document.owner_id == User.id).where(Document.title == title)
                )).scalar_one_or_none()
        finally:
            await engine.dispose()

    return asyncio.run(query())


@pytest.fixture
def install_gateway(monkeypatch: pytest.MonkeyPatch) -> Callable[[Callable[[httpx2.Request], httpx2.Response]], None]:
    """Point the process-wide LLM gateway (used by the openai embeddings backend) at a fake upstream."""

    def install(handler: Callable[[httpx2.Request], httpx2.Response]) -> None:
        http_client = openai.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
        settings = Settings(LLM_ENABLED=True, LLM_BASE_URL="http://llm.test/v1", LLM_MAX_RETRIES=0)
        monkeypatch.setattr(llm_module, "_gateway", LLMGateway(settings, http_client=http_client))

    return install


# ====================================================================== /search
def test_added_documents_are_searchable_and_ranked(client):
    email = register(client)
    tag = uuid.uuid4().hex[:10]
    alpha, beta, gamma = f"Alpha {tag}", f"Beta {tag}", f"Gamma {tag}"

    page = client.get("/search")
    assert page.status_code == 200
    assert 'action="/search/documents"' in page.text  # the add form is shown to logged-in users
    token = get_csrf(client, "/search")
    for title, content in [
        (alpha, unique_words(tag, "sourdough", "bread", "starter", "feeding")),
        (beta, unique_words(tag, "bread", "invoices", "deadlines")),
        (gamma, unique_words(tag, "bicycle", "tire", "repair")),
    ]:
        response = add_document(client, title, content, token=token)
        assert response.status_code == 303
        assert response.headers["location"] == "/search"

    after = client.get("/search")
    assert "Document embedded and saved." in after.text  # flash message from the POST

    query = unique_words(tag, "sourdough", "bread")
    page = client.get("/search", params={"q": query})
    assert page.status_code == 200
    assert f"Results for “{query}”" in page.text
    found = results(page.text)
    assert found and found[0][0] == alpha
    titles = [title for title, _ in found]
    assert beta in titles and titles.index(alpha) < titles.index(beta)
    assert owner_email(alpha) == email


def test_api_v1_search_returns_ranked_json(client, embedder):
    register(client)
    tag = uuid.uuid4().hex[:10]
    docs = {
        f"Alpha {tag}": unique_words(tag, "kubernetes", "helm", "chart", "upgrade"),
        f"Beta {tag}": unique_words(tag, "helm", "rollback"),
        f"Gamma {tag}": unique_words(tag, "espresso", "grinder"),
    }
    token = get_csrf(client, "/search")
    for title, content in docs.items():
        assert add_document(client, title, content, token=token).status_code == 303

    query = unique_words(tag, "helm", "chart", "upgrade")
    response = client.get("/api/v1/search", params={"q": query, "limit": 50})

    assert response.status_code == 200
    hits = response.json()
    assert hits[0]["title"] == f"Alpha {tag}"
    assert all(set(hit) == {"id", "title", "score"} for hit in hits)
    scores = [hit["score"] for hit in hits]
    assert scores == sorted(scores, reverse=True)
    mine = {hit["title"]: hit["score"] for hit in hits if hit["title"] in docs}
    assert set(mine) == set(docs)

    async def expected_scores() -> dict[str, float]:
        query_vector = await embedder.embed_query(query)
        vectors = await embedder.embed_documents(list(docs.values()), titles=list(docs))
        return {title: cosine(query_vector, vector) for title, vector in zip(docs, vectors, strict=True)}

    for title, score in asyncio.run(expected_scores()).items():
        assert mine[title] == pytest.approx(score, abs=1e-5)
    assert len(client.get("/api/v1/search", params={"q": query, "limit": 2}).json()) == 2


@pytest.mark.parametrize("params", [{}, {"q": ""}, {"q": "   "}, {"q": "x" * 501}, {"q": "x", "limit": 0},
                                    {"q": "x", "limit": 51}])
def test_api_v1_search_validation(logged_in_client, params):
    response = logged_in_client.get("/api/v1/search", params=params)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_search_results_are_html_escaped(client):
    register(client)
    tag = uuid.uuid4().hex[:10]
    title = f'<script>alert("{tag}")</script>'
    assert add_document(client, title, f"<img src=x onerror=alert(1)> {tag}payload").status_code == 303

    page = client.get("/search", params={"q": f"{tag}payload"})

    assert page.status_code == 200
    assert f'&lt;script&gt;alert(&#34;{tag}&#34;)&lt;/script&gt;' in page.text
    assert f'<script>alert("{tag}")' not in page.text
    assert "<img src=x onerror" not in page.text
    assert results(page.text)[0][0] == title


def test_search_requires_login(client):
    page = client.get("/search", params={"q": "x"}, follow_redirects=False)
    assert page.status_code == 303
    assert page.headers["location"] == "/auth/login?next=%2Fsearch%3Fq%3Dx"
    api = client.get("/api/v1/search", params={"q": "x"})
    assert api.status_code == 401
    assert api.json() == {"detail": "Authentication required"}


def test_users_never_see_each_others_documents(app):
    tag = uuid.uuid4().hex[:10]
    secret = unique_words(tag, "confidential", "salary")
    with TestClient(app) as alice, TestClient(app) as bob:
        register(alice)
        assert add_document(alice, f"Alice notes {tag}", secret).status_code == 303
        register(bob)
        page = bob.get("/search", params={"q": secret})
        assert page.status_code == 200 and f"Alice notes {tag}" not in page.text
        assert all(hit["title"] != f"Alice notes {tag}"
                   for hit in bob.get("/api/v1/search", params={"q": secret, "limit": 50}).json())
        assert results(alice.get("/search", params={"q": secret}).text)[0][0] == f"Alice notes {tag}"


def test_search_query_is_escaped_in_the_page(logged_in_client):
    page = logged_in_client.get("/search", params={"q": '"><script>alert(1)</script>'})
    assert page.status_code == 200
    assert "<script>alert(1)</script>" not in page.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page.text


def test_adding_a_document_requires_login(client):
    token = get_csrf(client, "/")  # anonymous page: token comes from the meta tag
    response = client.post("/search/documents", data={"title": "Title", "content": "content", "csrf_token": token},
                           headers={"Referer": "http://testserver/search"}, follow_redirects=False)
    assert response.status_code == 303
    # Back to the page with the form after logging in (not to the POST-only URL: that would be a 405).
    assert response.headers["location"] == "/auth/login?next=%2Fsearch"


def test_adding_a_document_requires_csrf(logged_in_client):
    response = logged_in_client.post("/search/documents", data={"title": "T", "content": "c"})
    assert response.status_code == 403
    forged = add_document(logged_in_client, "T", "c", token="forged")
    assert forged.status_code == 403


@pytest.mark.parametrize(("title", "content", "field"), [
    ("", "content", "title"),
    ("Title", "", "content"),
    ("x" * 201, "content", "title"),
])
def test_adding_a_document_validates_the_form(logged_in_client, title, content, field):
    response = add_document(logged_in_client, title, content)
    assert response.status_code == 422
    assert response.headers["content-type"].startswith("text/html")
    assert f"Please check these fields: {field}" in response.text


@pytest.mark.parametrize(("title", "content"), [("   ", "content"), ("Title", " \n\t ")])
def test_blank_title_or_text_is_refused_with_a_message(logged_in_client, title, content):
    response = add_document(logged_in_client, title, content)
    assert response.status_code == 303 and response.headers["location"] == "/search"
    page = logged_in_client.get("/search").text
    assert "Please enter a title and some text." in page
    assert "Document embedded and saved." not in page


def test_disabled_embeddings_show_an_error_instead_of_a_500(logged_in_client, monkeypatch):
    monkeypatch.setattr(emb_module, "_service", make_embedder(EMBEDDINGS_ENABLED=False))
    message = "Embeddings are disabled (EMBEDDINGS_ENABLED=false)."

    page = logged_in_client.get("/search", params={"q": "hello"})
    assert page.status_code == 200
    assert message in page.text
    assert results(page.text) == []

    api = logged_in_client.get("/api/v1/search", params={"q": "hello"})
    assert api.status_code == 503
    assert api.json() == {"detail": message}

    tag = uuid.uuid4().hex[:10]
    response = add_document(logged_in_client, f"Never stored {tag}", "content")
    assert response.status_code == 303
    follow = logged_in_client.get(response.headers["location"])
    assert f"Could not embed the document: {message}" in follow.text

    monkeypatch.setattr(emb_module, "_service", make_embedder())
    titles = [hit["title"] for hit in logged_in_client.get(
        "/api/v1/search", params={"q": "content", "limit": 50}).json()]
    assert f"Never stored {tag}" not in titles


def test_unreachable_embedding_server_is_reported_on_the_page(logged_in_client, monkeypatch, install_gateway):
    install_gateway(lambda request: httpx2.Response(500, json={"error": {"message": "secret internals"}}))
    monkeypatch.setattr(emb_module, "_service", make_embedder(EMBEDDINGS_BACKEND="openai"))
    message = "Embedding service error: The AI service returned HTTP 500."

    page = logged_in_client.get("/search", params={"q": "hello"})
    assert page.status_code == 200
    assert message in page.text
    assert "secret internals" not in page.text

    api = logged_in_client.get("/api/v1/search", params={"q": "hello"})
    assert api.status_code == 503
    assert api.json() == {"detail": message}


def test_empty_embedding_response_is_reported_not_a_500(app, monkeypatch, install_gateway):
    install_gateway(lambda request: httpx2.Response(200, json={
        "object": "list", "model": "m", "data": [], "usage": {"prompt_tokens": 0, "total_tokens": 0}}))
    monkeypatch.setattr(emb_module, "_service", make_embedder(EMBEDDINGS_BACKEND="openai"))

    with TestClient(app, raise_server_exceptions=False) as client:
        register(client)
        page = client.get("/search", params={"q": "hello"})
        assert page.status_code == 200
        response = add_document(client, "Title", "content")
        assert response.status_code == 303
