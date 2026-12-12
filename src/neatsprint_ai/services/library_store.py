"""Persistence for the retrieval library (`P3-T02`, `P3-T03`).

The permission column does the heavy lifting: a search can only ever return a document whose
`required_permission` is in the caller's allowed set, so a leaked prompt cannot reach data the
caller could not open in the product.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from sqlalchemy import delete, or_, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from neatsprint_ai.db.models import AiChunk, AiDocument


@dataclass(frozen=True, slots=True)
class DocumentDraft:
    tenant_id: UUID
    source: str
    source_id: UUID
    title: str
    content: str
    content_hash: str
    required_permission: str
    project_id: UUID | None = None
    owner_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    index: int
    content: str
    embedding: list[float]
    model: str


@dataclass(frozen=True, slots=True)
class Hit:
    document_id: UUID
    source: str
    source_id: UUID
    title: str
    snippet: str
    score: float
    permission: str
    project_id: UUID | None = None


class LibraryStore(Protocol):
    async def find_document(
        self, tenant_id: UUID, source: str, source_id: UUID
    ) -> tuple[UUID, str] | None: ...

    async def upsert_document(self, draft: DocumentDraft) -> UUID: ...

    async def replace_chunks(
        self, *, tenant_id: UUID, document_id: UUID, chunks: Sequence[ChunkDraft]
    ) -> None: ...

    async def mark_embedded(self, document_id: UUID, model: str) -> None: ...

    async def delete_document(
        self, tenant_id: UUID, source: str, source_id: UUID
    ) -> bool: ...

    async def search(
        self,
        *,
        tenant_id: UUID,
        permissions: frozenset[str],
        embedding: list[float],
        limit: int,
        min_score: float,
        sources: frozenset[str],
        owner_id: UUID,
    ) -> list[Hit]: ...


class SqlLibraryStore:
    """SQLAlchemy implementation; the caller owns the transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def find_document(
        self, tenant_id: UUID, source: str, source_id: UUID
    ) -> tuple[UUID, str] | None:
        stmt = select(AiDocument.id, AiDocument.content_hash).where(
            AiDocument.tenant_id == tenant_id,
            AiDocument.source == source,
            AiDocument.source_id == source_id,
        )
        row = (await self.session.execute(stmt)).first()
        if row is None:
            return None
        return row[0], row[1]

    async def upsert_document(self, draft: DocumentDraft) -> UUID:
        values = {
            "tenant_id": draft.tenant_id,
            "source": draft.source,
            "source_id": draft.source_id,
            "project_id": draft.project_id,
            "owner_id": draft.owner_id,
            "title": draft.title[:300],
            "content": draft.content,
            "content_hash": draft.content_hash,
            "required_permission": draft.required_permission,
            "deleted_at": None,
            "updated_at": datetime.now(tz=UTC),
        }
        stmt = (
            pg_insert(AiDocument)
            .values(**values)
            .on_conflict_do_update(
                constraint="uq_ai_documents_source",
                set_={
                    key: values[key]
                    for key in (
                        "project_id",
                        "owner_id",
                        "title",
                        "content",
                        "content_hash",
                        "required_permission",
                        "deleted_at",
                        "updated_at",
                    )
                },
            )
            .returning(AiDocument.id)
        )
        return (await self.session.execute(stmt)).scalar_one()

    async def replace_chunks(
        self, *, tenant_id: UUID, document_id: UUID, chunks: Sequence[ChunkDraft]
    ) -> None:
        await self.session.execute(
            delete(AiChunk).where(
                AiChunk.tenant_id == tenant_id, AiChunk.document_id == document_id
            )
        )
        if not chunks:
            return
        await self.session.execute(
            pg_insert(AiChunk).values(
                [
                    {
                        "tenant_id": tenant_id,
                        "document_id": document_id,
                        "index": chunk.index,
                        "content": chunk.content,
                        "embedding": chunk.embedding,
                        "embedding_model": chunk.model,
                    }
                    for chunk in chunks
                ]
            )
        )

    async def mark_embedded(self, document_id: UUID, model: str) -> None:
        await self.session.execute(
            update(AiDocument)
            .where(AiDocument.id == document_id)
            .values(embedding_model=model, embedded_at=datetime.now(tz=UTC))
        )

    async def delete_document(
        self, tenant_id: UUID, source: str, source_id: UUID
    ) -> bool:
        """Soft-delete the document and drop its chunks immediately (`P3-T08`)."""
        document = (
            await self.session.execute(
                select(AiDocument).where(
                    AiDocument.tenant_id == tenant_id,
                    AiDocument.source == source,
                    AiDocument.source_id == source_id,
                )
            )
        ).scalar_one_or_none()
        if document is None:
            return False
        await self.session.execute(
            delete(AiChunk).where(
                AiChunk.tenant_id == tenant_id, AiChunk.document_id == document.id
            )
        )
        document.deleted_at = datetime.now(tz=UTC)
        document.embedded_at = None
        document.embedding_model = None
        return True

    async def search(
        self,
        *,
        tenant_id: UUID,
        permissions: frozenset[str],
        embedding: list[float],
        limit: int,
        min_score: float,
        sources: frozenset[str],
        owner_id: UUID,
    ) -> list[Hit]:
        if not permissions or not sources:
            return []
        distance = AiChunk.embedding.cosine_distance(embedding)
        stmt = (
            select(
                AiChunk.document_id,
                AiChunk.content,
                distance.label("distance"),
                AiDocument.source,
                AiDocument.source_id,
                AiDocument.title,
                AiDocument.required_permission,
                AiDocument.project_id,
            )
            .join(AiDocument, AiDocument.id == AiChunk.document_id)
            .where(
                AiChunk.tenant_id == tenant_id,
                AiDocument.tenant_id == tenant_id,
                AiDocument.deleted_at.is_(None),
                AiDocument.required_permission.in_(tuple(permissions)),
                # Personal text (a worklog entry) is visible only to its owner; project and
                # team documents carry no owner and stay governed by their permission.
                or_(
                    AiDocument.owner_id.is_(None),
                    AiDocument.owner_id == owner_id,
                ),
                AiDocument.source.in_(tuple(sources)),
                distance <= 1.0 - min_score,
            )
            .order_by(distance)
            .limit(limit)
        )
        rows = (await self.session.execute(stmt)).all()

        hits: list[Hit] = []
        seen: set[UUID] = set()
        for row in rows:
            if row.document_id in seen:
                continue
            seen.add(row.document_id)
            hits.append(
                Hit(
                    document_id=row.document_id,
                    source=row.source,
                    source_id=row.source_id,
                    title=row.title,
                    snippet=row.content,
                    score=round(1.0 - float(row.distance), 4),
                    permission=row.required_permission,
                    project_id=row.project_id,
                )
            )
        return hits
