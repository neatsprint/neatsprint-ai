"""Persistence for drafted actions (`P3-T07`).

A draft belongs to exactly one user and expires. Confirmation rules live in :mod:`drafts`-adjacent
pure helpers so the HTTP layer stays thin and the rules are testable without a database.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from neatsprint_ai.db.models import AiAction


class ActionStore(Protocol):
    async def create(
        self,
        *,
        tenant_id: UUID,
        user_id: UUID,
        kind: str,
        payload: dict[str, Any],
        expires_at: datetime,
        audit_id: UUID | None,
    ) -> UUID: ...

    async def get(self, tenant_id: UUID, action_id: UUID) -> dict[str, Any] | None: ...

    async def set_status(
        self,
        tenant_id: UUID,
        action_id: UUID,
        status: str,
        *,
        result: dict[str, Any] | None = None,
    ) -> None: ...


class SqlActionStore:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(
        self,
        *,
        tenant_id: UUID,
        user_id: UUID,
        kind: str,
        payload: dict[str, Any],
        expires_at: datetime,
        audit_id: UUID | None,
    ) -> UUID:
        action = AiAction(
            tenant_id=tenant_id,
            user_id=user_id,
            kind=kind,
            status="DRAFT",
            payload=payload,
            expires_at=expires_at,
            audit_id=audit_id,
        )
        self.session.add(action)
        await self.session.flush()
        return action.id

    async def get(self, tenant_id: UUID, action_id: UUID) -> dict[str, Any] | None:
        row = (
            await self.session.execute(
                select(AiAction).where(
                    AiAction.tenant_id == tenant_id, AiAction.id == action_id
                )
            )
        ).scalar_one_or_none()
        return None if row is None else action_payload(row)

    async def set_status(
        self,
        tenant_id: UUID,
        action_id: UUID,
        status: str,
        *,
        result: dict[str, Any] | None = None,
    ) -> None:
        row = (
            await self.session.execute(
                select(AiAction).where(
                    AiAction.tenant_id == tenant_id, AiAction.id == action_id
                )
            )
        ).scalar_one_or_none()
        if row is None:
            return
        row.status = status
        row.result = result
        row.confirmed_at = datetime.now(tz=UTC) if status == "CONFIRMED" else None


def action_payload(row: AiAction) -> dict[str, Any]:
    return {
        "id": str(row.id),
        "kind": row.kind,
        "status": row.status,
        "user_id": str(row.user_id),
        "payload": row.payload,
        "result": row.result,
        "audit_id": str(row.audit_id) if row.audit_id else None,
        "expires_at": row.expires_at.isoformat(),
        "confirmed_at": row.confirmed_at.isoformat() if row.confirmed_at else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }
