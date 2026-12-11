"""HTTP routes for the AI service (`P3-T01`, `P3-T09`, `P3-T11`).

Every route declares the permission it needs; the service account never borrows the caller's
rights and the caller never gets the service account's (`SECURITY.md`, ADR-042).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from neatsprint_lib.auth import Principal, require_permission
from neatsprint_lib.db import get_tenant_session
from neatsprint_lib.errors import ApiError
from sqlalchemy.ext.asyncio import AsyncSession

from neatsprint_ai.api.schemas import (
    AskRequest,
    SearchRequest,
    SwitchOut,
    SwitchRequest,
    UsageOut,
)
from neatsprint_ai.prompts import catalogue, get_prompt
from neatsprint_ai.providers.base import Provider, ProviderError
from neatsprint_ai.services import quota
from neatsprint_ai.services.library import search_library
from neatsprint_ai.services.library_store import SqlLibraryStore
from neatsprint_ai.services.orchestrator import answer_question, policy_for
from neatsprint_ai.services.scope import scope_for
from neatsprint_ai.services.store import SqlAiStore

api_router = APIRouter()

SessionDep = Annotated[AsyncSession, Depends(get_tenant_session)]
UsePrincipal = Annotated[Principal, Depends(require_permission("ai:use"))]
AuditPrincipal = Annotated[Principal, Depends(require_permission("ai:audit:view"))]
TenantAdmin = Annotated[Principal, Depends(require_permission("core:tenant:update"))]


def envelope(request: Request, data: object, **meta: object) -> dict[str, object]:
    return {
        "data": data,
        "meta": {"request_id": getattr(request.state, "request_id", None), **meta},
    }


def active_provider(request: Request) -> Provider:
    provider = getattr(request.app.state, "provider", None)
    if provider is None:
        raise ApiError(
            503,
            "provider_not_configured",
            "No AI provider is configured for this deployment.",
        )
    return provider  # type: ignore[no-any-return]


@api_router.get("/ping", tags=["platform"], summary="Service liveness echo")
async def ping() -> dict[str, Any]:
    return {"ping": "pong", "service": "ai"}


@api_router.get("/prompts", summary="Prompts available to the caller")
async def prompts(
    principal: UsePrincipal, request: Request
) -> dict[str, object]:
    """The catalogue, filtered by what this caller may actually use."""
    available = [entry for entry in catalogue() if principal.can(entry["permission"])]
    return envelope(request, available)


@api_router.post("/ask", summary="Ask a question over permitted project data")
async def ask(
    payload: AskRequest,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    scope = scope_for(principal, request.app.state.settings.service_permission_set)
    prompt = get_prompt(payload.prompt_id)
    scope.require(prompt.permission)
    try:
        answer = await answer_question(
            scope=scope,
            question=payload.question,
            prompt_id=prompt.id,
            provider=active_provider(request),
            store=SqlAiStore(session),
            settings=request.app.state.settings,
            request_id=getattr(request.state, "request_id", None),
        )
    except ProviderError as exc:
        raise ApiError(503, exc.code, exc.detail) from exc
    await session.commit()
    return envelope(request, answer.payload())


@api_router.post("/search", summary="Search permitted project data")
async def search(
    payload: SearchRequest,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    """Vector search over the indexed library, filtered by the caller's permissions."""
    scope = scope_for(principal, request.app.state.settings.service_permission_set)
    outcome = await search_library(
        store=SqlLibraryStore(session),
        embedder=request.app.state.embedder,
        scope=scope,
        query=payload.query,
        settings=request.app.state.settings,
        limit=payload.limit,
        min_score=payload.min_score,
        sources=frozenset(payload.sources) if payload.sources else None,
    )
    return envelope(request, outcome.payload())


@api_router.get("/usage", summary="AI usage for the caller and workspace")
async def usage(
    principal: UsePrincipal, request: Request, session: SessionDep
) -> dict[str, object]:
    from datetime import UTC, datetime

    store = SqlAiStore(session)
    now = datetime.now(tz=UTC)
    today = await store.user_totals(principal.tenant_id, principal.user_id, now.date())
    month = await store.tenant_totals(principal.tenant_id, quota.month_start(now))
    limits = policy_for(
        request.app.state.settings, await store.tenant_policy(principal.tenant_id)
    )
    payload = UsageOut(
        today_requests=today.requests,
        today_tokens=today.total_tokens,
        month_tokens=month.total_tokens,
        daily_request_limit=limits.daily_requests_per_user,
        monthly_token_limit=limits.monthly_tokens_per_tenant,
    )
    return envelope(request, payload.model_dump())


@api_router.get("/audit", summary="AI audit log (admin)")
async def audit(
    principal: AuditPrincipal,
    request: Request,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, object]:
    store = SqlAiStore(session)
    entries = await store.audit_page(principal.tenant_id, limit=limit, offset=offset)
    total = await store.audit_count(principal.tenant_id)
    return envelope(request, entries, total=total, limit=limit, offset=offset)


@api_router.get("/admin/state", summary="AI switch for this workspace")
async def read_state(
    principal: TenantAdmin, request: Request, session: SessionDep
) -> dict[str, object]:
    policy = await SqlAiStore(session).tenant_policy(principal.tenant_id)
    payload = SwitchOut(
        enabled=policy.enabled,
        daily_requests=policy.daily_requests,
        monthly_tokens=policy.monthly_tokens,
        disabled_reason=policy.disabled_reason,
    )
    return envelope(request, payload.model_dump())


@api_router.post("/admin/state", summary="Turn the assistant on or off for this workspace")
async def write_state(
    payload: SwitchRequest,
    principal: TenantAdmin,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    policy = await SqlAiStore(session).set_tenant_switch(
        principal.tenant_id,
        enabled=payload.enabled,
        actor_id=principal.user_id,
        reason=payload.reason,
    )
    await session.commit()
    body = SwitchOut(
        enabled=policy.enabled,
        daily_requests=policy.daily_requests,
        monthly_tokens=policy.monthly_tokens,
        disabled_reason=policy.disabled_reason,
    )
    return envelope(request, body.model_dump())
