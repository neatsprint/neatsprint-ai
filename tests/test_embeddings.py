"""Embedding adapter (`P3-T02`)."""

from __future__ import annotations

import math

import pytest

from neatsprint_ai.providers.base import ProviderError
from neatsprint_ai.providers.embeddings import StubEmbedder, build_embedder


def _cosine(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


async def test_vectors_are_deterministic_and_normalised() -> None:
    embedder = StubEmbedder(dimension=64)
    text = "Release review blocked on AUTH-12"
    first, second = await embedder.embed([text, text])
    assert first == second
    assert len(first) == 64
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0, rel_tol=1e-9)


async def test_related_text_scores_higher_than_unrelated_text() -> None:
    embedder = StubEmbedder(dimension=256)
    query, related, unrelated = await embedder.embed(
        [
            "items blocked in the sprint review",
            "sprint review: two items blocked",
            "lunch menu for friday",
        ]
    )
    assert _cosine(query, related) > _cosine(query, unrelated)


async def test_stopwords_only_produces_a_zero_vector() -> None:
    vector = (await StubEmbedder(dimension=8).embed(["the and of to"]))[0]
    assert vector == [0.0] * 8


async def test_empty_input_returns_an_empty_list() -> None:
    assert await StubEmbedder().embed([]) == []


def test_stub_is_the_default_and_names_its_dimension() -> None:
    embedder = build_embedder(provider="stub", dimension=128)
    assert embedder.dimension == 128
    assert embedder.model == "stub-embed-1"


def test_cloud_embedding_clients_are_not_built_yet() -> None:
    with pytest.raises(ProviderError) as caught:
        build_embedder(provider="openai", dimension=1536)
    assert caught.value.code == "embedding_not_implemented"


def test_unknown_embedding_provider_is_rejected() -> None:
    with pytest.raises(ProviderError) as caught:
        build_embedder(provider="mystery", dimension=8)
    assert caught.value.code == "embedding_unknown"
