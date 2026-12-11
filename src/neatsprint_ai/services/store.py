"""Persistence for audit and usage (`P3-T09`, `P3-T11`).

The orchestrator depends on the :class:`AiStore` protocol, not on SQLAlchemy, so the answer
pipeline is testable without a database and the storage can change without touching the rules.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from neatsprint_ai.db.models import AiAuditEntry, AiTenantState, AiUsageDaily
from neatsprint_ai.services.quota import Totals


@dataclass(frozen=True, slots=True)
class AuditDraft:
    """Everything one request must leave behind, already scrubbed."""

    tenant_id: UUID
    user_id: UUID
    request_id: str | None
    action: str
    prompt_version: str
    provider: str
    model: str
    prompt: str
    response: str
    sources: tuple[str, ...]
    tools: tuple[str, ...]
    prompt_tokens: int
    completion_tokens: int
    cost_micros: int
    latency_ms: int
    redactions: int
    status: str = "OK"


@dataclass(frozen=True, slots=True)
class TenantPolicy:
    enabled: bool = True
    daily_requests: int | None = None
    monthly_tokens: int | None = None
    disabled_reason: str | None = None


class AiStore(Protocol):
    async def user_totals(self, tenant_id: UUID, user_id: UUID, day: date) -> Totals: ...

    async def tenant_totals(self, tenant_id: UUID, since: datetime) -> Totals: ...

    async def tenant_policy(self, tenant_id: UUID) -> TenantPolicy: ...

    async def record(self, draft: AuditDraft) -> UUID: ...

    async def audit_page(
        self, tenant_id: UUID, *, limit: int, offset: int
    ) -> list[dict[str, Any]]: ...

    async def audit_count(self, tenant_id: UUID) -> int: ...

    async def set_tenant_switch(
        self,
        tenant_id: UUID,
        *,
        enabled: bool,
        actor_id: UUID,
        reason: str | None = None,
    ) -> TenantPolicy: ...


class SqlAiStore:
    """SQLAlchemy implementation; the caller owns the transaction."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def user_totals(self, tenant_id: UUID, user_id: UUID, day: date) -> Totals:
        stmt = select(
            AiUsageDaily.requests, AiUsageDaily.prompt_tokens, AiUsageDaily.completion_tokens
        ).where(
            AiUsageDaily.tenant_id == tenant_id,
            AiUsageDaily.user_id == user_id,
            AiUsageDaily.day == day,
        )
        row = (await self.session.execute(stmt)).first()
        if row is None:
            return Totals()
        return Totals(
            requests=int(row[0]), prompt_tokens=int(row[1]), completion_tokens=int(row[2])
        )

    async def tenant_totals(self, tenant_id: UUID, since: datetime) -> Totals:
        stmt = select(
            func.coalesce(func.sum(AiUsageDaily.requests), 0),
            func.coalesce(func.sum(AiUsageDaily.prompt_tokens), 0),
            func.coalesce(func.sum(AiUsageDaily.completion_tokens), 0),
        ).where(AiUsageDaily.tenant_id == tenant_id, AiUsageDaily.day >= since.date())
        row = (await self.session.execute(stmt)).one()
        return Totals(
            requests=int(row[0]), prompt_tokens=int(row[1]), completion_tokens=int(row[2])
        )

    async def tenant_policy(self, tenant_id: UUID) -> TenantPolicy:
        state = (
            await self.session.execute(
                select(AiTenantState).where(AiTenantState.tenant_id == tenant_id)
            )
        ).scalar_one_or_none()
        if state is None:
            return TenantPolicy()
        return TenantPolicy(
            enabled=state.enabled,
            daily_requests=state.daily_requests,
            monthly_tokens=state.monthly_tokens,
            disabled_reason=state.disabled_reason,
        )

    async def record(self, draft: AuditDraft) -> UUID:
        entry = AiAuditEntry(
            tenant_id=draft.tenant_id,
            user_id=draft.user_id,
            request_id=draft.request_id,
            action=draft.action,
            prompt_version=draft.prompt_version,
            status=draft.status,
            provider=draft.provider,
            model=draft.model,
            prompt=draft.prompt,
            response=draft.response,
            sources=list(draft.sources),
            tools=list(draft.tools),
            prompt_tokens=draft.prompt_tokens,
            completion_tokens=draft.completion_tokens,
            cost_micros=draft.cost_micros,
            latency_ms=draft.latency_ms,
            redactions=draft.redactions,
        )
        self.session.add(entry)

        day = datetime.now(tz=UTC).date()
        stmt = (
            pg_insert(AiUsageDaily)
            .values(
                tenant_id=draft.tenant_id,
                user_id=draft.user_id,
                day=day,
                requests=1,
                prompt_tokens=draft.prompt_tokens,
                completion_tokens=draft.completion_tokens,
                cost_micros=draft.cost_micros,
            )
            .on_conflict_do_update(
                constraint="uq_ai_usage_daily_user_day",
                set_={
                    "requests": AiUsageDaily.requests + 1,
                    "prompt_tokens": AiUsageDaily.prompt_tokens + draft.prompt_tokens,
                    "completion_tokens": (
                        AiUsageDaily.completion_tokens + draft.completion_tokens
                    ),
                    "cost_micros": AiUsageDaily.cost_micros + draft.cost_micros,
                    "updated_at": func.now(),
                },
            )
            .returning(AiUsageDaily.id)
        )
        await self.session.execute(stmt)
        # Assign the id now: a column default only materialises on flush, and the response must
        # name the audit row it created.
        await self.session.flush()
        return entry.id

    async def audit_page(
        self, tenant_id: UUID, *, limit: int, offset: int
    ) -> list[dict[str, Any]]:
        stmt = (
            select(AiAuditEntry)
            .where(AiAuditEntry.tenant_id == tenant_id)
            .order_by(AiAuditEntry.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = (await self.session.execute(stmt)).scalars().all()
        return [audit_payload(entry) for entry in rows]

    async def audit_count(self, tenant_id: UUID) -> int:
        stmt = select(func.count()).select_from(AiAuditEntry).where(
            AiAuditEntry.tenant_id == tenant_id
        )
        return int((await self.session.execute(stmt)).scalar_one())

    async def set_tenant_switch(
        self,
        tenant_id: UUID,
        *,
        enabled: bool,
        actor_id: UUID,
        reason: str | None = None,
    ) -> TenantPolicy:
        state = (
            await self.session.execute(
                select(AiTenantState).where(AiTenantState.tenant_id == tenant_id)
            )
        ).scalar_one_or_none()
        now = datetime.now(tz=UTC)
        if state is None:
            state = AiTenantState(tenant_id=tenant_id)
            self.session.add(state)
        state.enabled = enabled
        state.updated_by = actor_id
        state.disabled_reason = None if enabled else reason
        state.disabled_at = None if enabled else now
        return TenantPolicy(
            enabled=state.enabled,
            daily_requests=state.daily_requests,
            monthly_tokens=state.monthly_tokens,
            disabled_reason=state.disabled_reason,
        )


def audit_payload(entry: AiAuditEntry) -> dict[str, Any]:
    """The shape the admin viewer reads; never includes anything unscrubbed."""
    return {
        "id": str(entry.id),
        "user_id": str(entry.user_id),
        "request_id": entry.request_id,
        "action": entry.action,
        "prompt_version": entry.prompt_version,
        "status": entry.status,
        "provider": entry.provider,
        "model": entry.model,
        "prompt": entry.prompt,
        "response": entry.response,
        "sources": list(entry.sources or []),
        "tools": list(entry.tools or []),
        "prompt_tokens": entry.prompt_tokens,
        "completion_tokens": entry.completion_tokens,
        "cost_micros": entry.cost_micros,
        "latency_ms": entry.latency_ms,
        "redactions": entry.redactions,
        "created_at": entry.created_at.isoformat() if entry.created_at else None,
    }
