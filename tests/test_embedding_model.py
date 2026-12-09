"""The real EmbeddingGemma model through the app's ``local`` backend (opt-in and slow).

Downloads/loads ~1.2 GB and needs ``pip install -r requirements-ml.txt``::

    TEST_EMBEDDING_MODEL=google/embeddinggemma-300m python -m pytest -m model   (needs HF_TOKEN)
    TEST_EMBEDDING_MODEL=/path/to/a/saved/copy python -m pytest -m model        (offline)

Checks the scores published on the model card, so a wrong prompt format (queries vs
documents) or a broken Matryoshka truncation shows up as a failing test.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

import pytest

from app.core.config import Settings
from app.services.embeddings import EmbeddingService

MODEL = os.environ.get("TEST_EMBEDDING_MODEL", "").strip()
pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not MODEL, reason="set TEST_EMBEDDING_MODEL to a model id or a saved copy"),
]

# The example from the EmbeddingGemma model card, with its published similarity scores.
QUERY = "Which planet is known as the Red Planet?"
DOCUMENTS = [
    "Venus is often called Earth's twin because of its similar size and proximity.",
    "Mars, known for its reddish appearance, is often referred to as the Red Planet.",
    "Jupiter, the largest planet in our solar system, has a prominent red spot.",
    "Saturn, famous for its rings, is sometimes mistaken for the Red Planet.",
]
MODEL_CARD_SCORES = [0.3011, 0.6359, 0.4930, 0.4889]


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def embedder(dim: int) -> EmbeddingService:
    return EmbeddingService(Settings(EMBEDDINGS_ENABLED=True, EMBEDDINGS_BACKEND="local", EMBEDDING_MODEL=MODEL,
                                     EMBEDDING_DIM=dim, EMBEDDING_DEVICE="cpu"))


@pytest.fixture(scope="module")
def full() -> EmbeddingService:
    return embedder(768)


async def test_scores_match_the_model_card(full: EmbeddingService) -> None:
    query = await full.embed_query(QUERY)
    documents = await full.embed_documents(DOCUMENTS)  # no titles: "title: none | text: ..."
    assert len(query) == 768 and all(len(vector) == 768 for vector in documents)
    scores = [cosine(query, vector) for vector in documents]
    assert scores == pytest.approx(MODEL_CARD_SCORES, abs=0.01)
    assert max(range(len(scores)), key=scores.__getitem__) == 1  # Mars


async def test_matryoshka_truncation_keeps_unit_length_and_ranking() -> None:
    small = embedder(256)
    query = await small.embed_query(QUERY)
    documents = await small.embed_documents(DOCUMENTS)
    assert len(query) == 256
    assert math.sqrt(sum(x * x for x in query)) == pytest.approx(1.0, abs=1e-5)  # re-normalised
    scores = [cosine(query, vector) for vector in documents]
    assert max(range(len(scores)), key=scores.__getitem__) == 1
