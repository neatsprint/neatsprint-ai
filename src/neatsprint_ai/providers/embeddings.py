"""Embedding adapter (`P3-T02`).

The same rule as the chat adapter: the service asks for vectors, the deployment decides who makes
them. `stub` is a deterministic hashed bag-of-words embedder — good enough that similar text scores
higher than unrelated text, and usable offline, in tests and in CI without a vendor key.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Protocol

from neatsprint_ai.providers.base import ProviderError

_TOKEN = re.compile(r"[a-z0-9]+")

# Words so common that they carry no retrieval signal.
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is",
        "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with",
    }
)


class Embedder(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True, slots=True)
class StubEmbedder:
    """Hashed bag-of-words vectors, L2-normalised.

    Deterministic across processes and machines (SHA-256, not `hash()`), so a stored vector can be
    compared with a freshly computed one in a test.
    """

    dimension: int = 384
    name: str = "stub"
    model: str = "stub-embed-1"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(text) for text in texts]

    def _one(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        tokens = [token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimension
            # Sub-linear weight so a repeated word cannot dominate the vector.
            vector[index] += 1.0 + math.log1p(digest[4] / 255.0)
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]


def build_embedder(*, provider: str, dimension: int) -> Embedder:
    name = (provider or "stub").strip().lower()
    if name == "stub":
        return StubEmbedder(dimension=dimension)
    if name in {"openai", "gemini", "cohere"}:
        raise ProviderError(
            "embedding_not_implemented",
            f"The {name} embedding client is not built yet; it lands with the vendor decision "
            "(ADR-043).",
        )
    raise ProviderError(
        "embedding_unknown",
        f"EMBEDDING_PROVIDER '{name}' is not supported.",
    )
