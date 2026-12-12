"""Ingestion and retrieval (`P3-T02`, `P3-T03`).

Ingestion is idempotent: a document is keyed by `(tenant, source, source_id)` and skipped when the
scrubbed content hash is unchanged, so a service may push the same item on every save without
paying for embeddings. Retrieval returns the best chunk per document and nothing the caller could
not already open.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from uuid import UUID

from neatsprint_lib.errors import ApiError

from neatsprint_ai.providers.embeddings import Embedder
from neatsprint_ai.services import chunking
from neatsprint_ai.services.library_store import (
    ChunkDraft,
    DocumentDraft,
    Hit,
    LibraryStore,
)
from neatsprint_ai.services.pii import scrub
from neatsprint_ai.services.scope import CallScope
from neatsprint_ai.settings import Settings


@dataclass(frozen=True, slots=True)
class IngestOutcome:
    document_id: UUID
    chunks: int
    redactions: int
    changed: bool
    embedding_model: str


@dataclass(frozen=True, slots=True)
class SearchOutcome:
    hits: tuple[Hit, ...]
    permissions: frozenset[str]

    def payload(self) -> dict[str, object]:
        return {
            "results": [
                {
                    "document_id": str(hit.document_id),
                    "source": hit.source,
                    "source_id": str(hit.source_id),
                    "title": hit.title,
                    "snippet": hit.snippet,
                    "score": hit.score,
                    "permission": hit.permission,
                    "project_id": str(hit.project_id) if hit.project_id else None,
                }
                for hit in self.hits
            ],
            "permissions": sorted(self.permissions),
        }


def allowed_permissions(scope: CallScope) -> frozenset[str]:
    """Documents are reachable only with a permission the caller and the service both hold."""
    return frozenset(scope.caller & scope.service)


def content_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require_known_source(source: str, settings: Settings) -> str:
    normalised = source.strip().lower()
    if normalised not in settings.document_source_set:
        raise ApiError(
            422,
            "unknown_source",
            f"'{source}' is not an indexed source. Allowed: "
            f"{', '.join(sorted(settings.document_source_set))}.",
        )
    return normalised


async def ingest_document(
    *,
    store: LibraryStore,
    embedder: Embedder,
    settings: Settings,
    tenant_id: UUID,
    source: str,
    source_id: UUID,
    content: str,
    required_permission: str,
    title: str = "",
    project_id: UUID | None = None,
    owner_id: UUID | None = None,
) -> IngestOutcome:
    source = require_known_source(source, settings)
    if not required_permission.strip():
        raise ApiError(422, "permission_required", "A document must name its permission.")

    cleaned = scrub(content)
    text = cleaned.text.strip()
    if not text:
        raise ApiError(422, "document_empty", "Nothing to index: the content is empty.")
    digest = content_digest(text)
    scrubbed_title = scrub(title).text.strip()

    existing = await store.find_document(tenant_id, source, source_id)
    if existing is not None and existing[1] == digest:
        return IngestOutcome(
            document_id=existing[0],
            chunks=0,
            redactions=cleaned.redactions,
            changed=False,
            embedding_model=embedder.model,
        )

    document_id = await store.upsert_document(
        DocumentDraft(
            tenant_id=tenant_id,
            source=source,
            source_id=source_id,
            title=scrubbed_title,
            content=text,
            content_hash=digest,
            required_permission=required_permission.strip(),
            project_id=project_id,
            owner_id=owner_id,
        )
    )

    pieces = chunking.split(
        text,
        chunk_chars=settings.embedding_chunk_chars,
        overlap_chars=settings.embedding_chunk_overlap,
    )
    vectors = await embedder.embed([piece.text for piece in pieces]) if pieces else []
    await store.replace_chunks(
        tenant_id=tenant_id,
        document_id=document_id,
        chunks=[
            ChunkDraft(
                index=piece.index,
                content=piece.text,
                embedding=vector,
                model=embedder.model,
            )
            for piece, vector in zip(pieces, vectors, strict=True)
        ],
    )
    await store.mark_embedded(document_id, embedder.model)
    return IngestOutcome(
        document_id=document_id,
        chunks=len(pieces),
        redactions=cleaned.redactions,
        changed=True,
        embedding_model=embedder.model,
    )


async def delete_document(
    *,
    store: LibraryStore,
    tenant_id: UUID,
    source: str,
    source_id: UUID,
    settings: Settings,
) -> bool:
    return await store.delete_document(
        tenant_id, require_known_source(source, settings), source_id
    )


async def search_library(
    *,
    store: LibraryStore,
    embedder: Embedder,
    scope: CallScope,
    query: str,
    settings: Settings,
    limit: int | None = None,
    min_score: float | None = None,
    sources: frozenset[str] | None = None,
) -> SearchOutcome:
    cleaned = scrub(query).text.strip()
    if not cleaned:
        raise ApiError(422, "question_required", "Ask something to search for.")

    permissions = allowed_permissions(scope)
    if not permissions:
        return SearchOutcome(hits=(), permissions=permissions)

    wanted = sources or settings.document_source_set
    unknown = wanted - settings.document_source_set
    if unknown:
        raise ApiError(
            422,
            "unknown_source",
            f"Unknown sources: {', '.join(sorted(unknown))}.",
        )

    vector = (await embedder.embed([cleaned]))[0]
    hits = await store.search(
        tenant_id=scope.tenant_id,
        permissions=permissions,
        embedding=vector,
        limit=limit or settings.ai_search_limit,
        min_score=settings.ai_search_min_score if min_score is None else min_score,
        sources=frozenset(wanted),
        owner_id=scope.user_id,
    )
    return SearchOutcome(hits=tuple(hits), permissions=permissions)
