"""Citations for grounded answers (`P3-T05`).

An answer without sources is an opinion. The retrieved chunks are numbered, trimmed and embedded
in the prompt, and the same numbering is returned to the client so every claim can be traced back
to a document the caller is allowed to open.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from neatsprint_ai.services.library_store import Hit


@dataclass(frozen=True, slots=True)
class Citation:
    index: int
    document_id: UUID
    source: str
    source_id: UUID
    title: str
    snippet: str
    score: float
    permission: str

    def payload(self) -> dict[str, object]:
        return {
            "index": self.index,
            "document_id": str(self.document_id),
            "source": self.source,
            "source_id": str(self.source_id),
            "title": self.title,
            "snippet": self.snippet,
            "score": self.score,
            "permission": self.permission,
        }


NO_SOURCES = "(no indexed source matched the question)"


def build_citations(
    hits: list[Hit] | tuple[Hit, ...],
    *,
    limit: int,
    chars: int,
) -> tuple[Citation, ...]:
    """Number the hits, trim each snippet, and stop at the configured budget.

    A zero score means the query and the document share nothing; including such a hit only gives
    the model unrelated text to cite by mistake, so it is dropped.
    """
    citations: list[Citation] = []
    used = 0
    for hit in hits[:limit]:
        if hit.score <= 0:
            continue
        if chars > 0 and used >= chars:
            break
        snippet = hit.snippet.strip()
        if chars > 0:
            snippet = snippet[: max(0, chars - used)]
        used += len(snippet)
        citations.append(
            Citation(
                index=len(citations) + 1,
                document_id=hit.document_id,
                source=hit.source,
                source_id=hit.source_id,
                title=hit.title or f"{hit.source} {hit.source_id}",
                snippet=snippet,
                score=hit.score,
                permission=hit.permission,
            )
        )
    return tuple(citations)


def context_block(citations: tuple[Citation, ...]) -> str:
    """The numbered source block the model is asked to cite; defensive against empty results."""
    if not citations:
        return NO_SOURCES
    return "\n".join(
        f"[{citation.index}] {citation.title} ({citation.source}, {citation.permission}): "
        f"{citation.snippet}"
        for citation in citations
    )


def citations_payload(citations: tuple[Citation, ...]) -> list[dict[str, object]]:
    return [citation.payload() for citation in citations]
