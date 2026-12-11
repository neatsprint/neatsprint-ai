"""Internal ingestion API (`P3-T02`, `P3-T08`).

Other services push permitted text here after a save and call the delete endpoint when the
underlying record disappears. The routes are mounted at `/internal`, are never exposed by the
gateway, and are guarded by the shared service token - the same pattern as Monitoring.
"""

from __future__ import annotations

import secrets
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Request
from neatsprint_lib.db import bind_tenant, get_session
from neatsprint_lib.errors import ApiError
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from neatsprint_ai.services.library import delete_document, ingest_document
from neatsprint_ai.services.library_store import SqlLibraryStore

router = APIRouter(prefix="/internal", tags=["internal"])

SessionDep = Annotated[AsyncSession, Depends(get_session)]


async def _service_guard(
    request: Request, x_service_token: Annotated[str | None, Header()] = None
) -> None:
    settings = request.app.state.settings
    expected = settings.service_token or settings.bootstrap_token
    if not expected or not x_service_token or not secrets.compare_digest(
        x_service_token, expected
    ):
        raise ApiError(403, "permission_denied", "Invalid service token.")


ServiceDep = Annotated[None, Depends(_service_guard)]


class DocumentUpsert(BaseModel):
    tenant_id: UUID
    source: str = Field(max_length=40)
    source_id: UUID
    title: str = Field(default="", max_length=300)
    content: str = Field(min_length=1, max_length=200_000)
    required_permission: str = Field(min_length=1, max_length=64)
    project_id: UUID | None = None
    owner_id: UUID | None = None


@router.post("/documents", status_code=201, summary="Index or re-index a permitted document")
async def upsert_document(
    payload: DocumentUpsert, _: ServiceDep, request: Request, session: SessionDep
) -> dict[str, object]:
    bind_tenant(session, payload.tenant_id)
    outcome = await ingest_document(
        store=SqlLibraryStore(session),
        embedder=request.app.state.embedder,
        settings=request.app.state.settings,
        tenant_id=payload.tenant_id,
        source=payload.source,
        source_id=payload.source_id,
        content=payload.content,
        required_permission=payload.required_permission,
        title=payload.title,
        project_id=payload.project_id,
        owner_id=payload.owner_id,
    )
    await session.commit()
    return {
        "data": {
            "document_id": str(outcome.document_id),
            "chunks": outcome.chunks,
            "redactions": outcome.redactions,
            "changed": outcome.changed,
            "embedding_model": outcome.embedding_model,
        }
    }


@router.delete(
    "/documents/{source}/{source_id}",
    summary="Purge a document and its embeddings",
)
async def remove_document(
    source: str,
    source_id: UUID,
    tenant_id: UUID,
    _: ServiceDep,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    bind_tenant(session, tenant_id)
    removed = await delete_document(
        store=SqlLibraryStore(session),
        tenant_id=tenant_id,
        source=source,
        source_id=source_id,
        settings=request.app.state.settings,
    )
    await session.commit()
    return {"data": {"removed": removed}}
