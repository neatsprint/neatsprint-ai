"""HTTP routes for the AI service (`P3-T01`, `P3-T05`, `P3-T06`, `P3-T07`).

Every route declares the permission it needs; the service account never borrows the caller's
rights and the caller never gets the service account's (`SECURITY.md`, ADR-042, ADR-044).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, date, datetime, time, timedelta
from typing import Annotated, Any, cast
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from neatsprint_lib.auth import Principal, require_permission
from neatsprint_lib.db import get_tenant_session
from neatsprint_lib.errors import ApiError
from sqlalchemy.ext.asyncio import AsyncSession

from neatsprint_ai.api.schemas import (
    AskRequest,
    ConfirmRequest,
    DraftRequest,
    SearchRequest,
    SummaryRequest,
    SwitchOut,
    SwitchRequest,
    UsageOut,
)
from neatsprint_ai.prompts import catalogue, get_prompt
from neatsprint_ai.providers.base import Provider, ProviderError, StreamingProvider
from neatsprint_ai.providers.registry import with_session
from neatsprint_ai.services import quota, streaming
from neatsprint_ai.services.actions_store import SqlActionStore
from neatsprint_ai.services.citations import (
    Citation,
    build_citations,
    citations_payload,
    context_block,
)
from neatsprint_ai.services.confirm import assert_confirmable, create_item_body
from neatsprint_ai.services.directory import resolve_names
from neatsprint_ai.services.drafts import parse_backlog_draft
from neatsprint_ai.services.insights import (
    facts_block,
    fetch_project_time,
    resolve_project,
    wants_time_facts,
)
from neatsprint_ai.services.library import search_library
from neatsprint_ai.services.library_store import SqlLibraryStore
from neatsprint_ai.services.orchestrator import (
    answer_question,
    finish,
    policy_for,
    prepare,
)
from neatsprint_ai.services.scope import CallScope, scope_for
from neatsprint_ai.services.store import SqlAiStore
from neatsprint_ai.services.task_client import create_item
from neatsprint_ai.services.worklog_client import fetch_entries, format_entries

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


def provider_for(request: Request, principal: Principal, *, streaming: bool = False) -> Provider:
    """The configured provider, tagged with a stable per-user session id."""
    provider = active_provider(request)
    if request.app.state.settings.llm_send_session_header:
        provider = with_session(
            provider, f"neatsprint-{principal.tenant_id}-{principal.user_id}"
        )
    return provider


async def project_facts(
    request: Request, principal: Principal, scope: CallScope, question: str
) -> tuple[str, dict[str, object] | None]:
    """Computed numbers for a question that asks for time totals, when a project is named.

    Aggregates are never left to the model: the platform computes them, the caller must hold
    `work:log:view_team`, and the model only phrases the result.
    """
    if not wants_time_facts(question):
        return "(none)", None
    settings = request.app.state.settings
    project = await resolve_project(
        settings, caller_token=caller_token(request), question=question
    )
    if project is None:
        return "(none)", None
    scope.require("work:log:view_team")
    service_token = settings.service_token or settings.bootstrap_token or ""
    totals = await fetch_project_time(
        settings,
        service_token=service_token,
        tenant_id=str(principal.tenant_id),
        project=project,
        question=question,
    )
    names = await resolve_names(
        settings,
        tenant_id=str(principal.tenant_id),
        user_ids=[user.user_id for user in totals.users],
    )
    return facts_block(totals, names), totals.payload(names)


def scope_of(request: Request, principal: Principal) -> CallScope:
    return scope_for(principal, request.app.state.settings.service_permission_set)


def caller_token(request: Request) -> str:
    header = request.headers.get("authorization") or ""
    return header[7:].strip() if header.lower().startswith("bearer ") else ""


async def grounded(
    request: Request,
    scope: CallScope,
    session: AsyncSession,
    question: str,
    *,
    limit: int | None = None,
) -> tuple[Citation, ...]:
    """Retrieve permitted sources for a question; an empty library is a valid answer."""
    embedder = getattr(request.app.state, "embedder", None)
    settings = request.app.state.settings
    if embedder is None:
        return ()
    outcome = await search_library(
        store=SqlLibraryStore(session),
        embedder=embedder,
        scope=scope,
        query=question,
        settings=settings,
        limit=limit,
    )
    return build_citations(
        outcome.hits, limit=settings.ai_context_limit, chars=settings.ai_context_chars
    )


@api_router.get("/ping", tags=["platform"], summary="Service liveness echo")
async def ping() -> dict[str, Any]:
    return {"ping": "pong", "service": "ai"}


@api_router.get("/prompts", summary="Prompts available to the caller")
async def prompts(principal: UsePrincipal, request: Request) -> dict[str, object]:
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
    scope = scope_of(request, principal)
    prompt = get_prompt(payload.prompt_id)
    if prompt.id != "ask":
        raise ApiError(
            422, "prompt_not_allowed", "This endpoint only accepts the 'ask' prompt."
        )
    scope.require(prompt.permission)
    citations = await grounded(request, scope, session, payload.question)
    facts, fact_payload = await project_facts(request, principal, scope, payload.question)
    context_text = context_block(citations)
    if not citations and fact_payload is not None:
        context_text = "(no indexed documents; the facts below answer the question)"
    try:
        answer = await answer_question(
            scope=scope,
            question=payload.question,
            prompt_id=prompt.id,
            provider=provider_for(request, principal),
            store=SqlAiStore(session),
            settings=request.app.state.settings,
            values={"context": context_text, "facts": facts},
            request_id=getattr(request.state, "request_id", None),
            sources=tuple(str(citation.document_id) for citation in citations),
        )
    except ProviderError as exc:
        raise ApiError(503, exc.code, exc.detail) from exc
    await session.commit()
    data = answer.payload()
    data["citations"] = citations_payload(citations)
    if fact_payload is not None:
        data["facts"] = fact_payload
    return envelope(request, data)


@api_router.post("/ask/stream", summary="Ask a question, streamed as server-sent events")
async def ask_stream(
    payload: AskRequest,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> StreamingResponse:
    scope = scope_of(request, principal)
    prompt = get_prompt(payload.prompt_id)
    if prompt.id != "ask":
        raise ApiError(
            422, "prompt_not_allowed", "This endpoint only accepts the 'ask' prompt."
        )
    citations = await grounded(request, scope, session, payload.question)
    facts, fact_payload = await project_facts(request, principal, scope, payload.question)
    context_text = context_block(citations)
    if not citations and fact_payload is not None:
        context_text = "(no indexed documents; the facts below answer the question)"
    provider = provider_for(request, principal, streaming=True)
    settings = request.app.state.settings
    # Everything that can fail with a normal status code happens before the stream starts, so a
    # client never has to parse an error out of an SSE body.
    prepared = await prepare(
        scope=scope,
        question=payload.question,
        prompt_id=prompt.id,
        store=SqlAiStore(session),
        settings=settings,
        values={"context": context_text, "facts": facts},
    )
    if not hasattr(provider, "stream"):
        raise ApiError(
            503, "provider_not_streaming", "This provider cannot stream answers."
        )
    sources = tuple(str(citation.document_id) for citation in citations)

    async def events() -> AsyncIterator[str]:
        yield streaming.meta(
            action=prompt.id,
            prompt_version=prompt.version,
            citations=citations_payload(citations),
        )
        collected: list[str] = []
        try:
            async for chunk in cast(StreamingProvider, provider).stream(
                prepared.messages, max_tokens=settings.llm_max_output_tokens
            ):
                collected.append(chunk)
                yield streaming.token(chunk)
        except ProviderError as exc:
            yield streaming.error(exc.code, exc.detail)
            await session.commit()
            return
        answer = await finish(
            prepared=prepared,
            text="".join(collected),
            usage=None,
            scope=scope,
            provider_name=provider.name,
            store=SqlAiStore(session),
            settings=settings,
            request_id=getattr(request.state, "request_id", None),
            sources=sources,
        )
        await session.commit()
        done = answer.payload()
        done["citations"] = citations_payload(citations)
        if fact_payload is not None:
            done["facts"] = fact_payload
        yield streaming.done(done)

    return StreamingResponse(
        events(), media_type="text/event-stream", headers=streaming.SSE_HEADERS
    )


@api_router.post("/search", summary="Search permitted project data")
async def search(
    payload: SearchRequest,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    """Vector search over the indexed library, filtered by the caller's permissions."""
    outcome = await search_library(
        store=SqlLibraryStore(session),
        embedder=request.app.state.embedder,
        scope=scope_of(request, principal),
        query=payload.query,
        settings=request.app.state.settings,
        limit=payload.limit,
        min_score=payload.min_score,
        sources=frozenset(payload.sources) if payload.sources else None,
    )
    return envelope(request, outcome.payload())


def _window(
    from_date: date | None, to_date: date | None, *, default_days: int
) -> tuple[date, date]:
    end = to_date or datetime.now(tz=UTC).date()
    start = from_date or (end - timedelta(days=default_days - 1))
    if start > end:
        raise ApiError(422, "invalid_period", "The start date is after the end date.")
    return start, end


@api_router.post("/summaries/work", summary="Summarise my logged work for a period")
async def work_summary(
    payload: SummaryRequest,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    scope = scope_of(request, principal)
    settings = request.app.state.settings
    prompt = get_prompt("work_summary")
    scope.require(prompt.permission)

    start, end = _window(payload.from_date, payload.to_date, default_days=7)
    entries = await fetch_entries(
        settings,
        tenant_id=str(principal.tenant_id),
        user_id=str(principal.user_id),
        start=datetime.combine(start, time.min, tzinfo=UTC),
        end=datetime.combine(end + timedelta(days=1), time.min, tzinfo=UTC),
        limit=settings.ai_summary_max_entries,
    )
    period = f"{start.isoformat()} to {end.isoformat()}"
    try:
        answer = await answer_question(
            scope=scope,
            question=payload.focus or f"Summarise my work from {period}.",
            prompt_id=prompt.id,
            provider=provider_for(request, principal),
            store=SqlAiStore(session),
            settings=settings,
            values={"period": period, "entries": format_entries(entries)},
            request_id=getattr(request.state, "request_id", None),
        )
    except ProviderError as exc:
        raise ApiError(503, exc.code, exc.detail) from exc
    await session.commit()
    data = answer.payload()
    data["period"] = {"from": start.isoformat(), "to": end.isoformat()}
    data["entries"] = len(entries)
    return envelope(request, data)


@api_router.post("/summaries/standup", summary="Draft my daily scrum post")
async def standup(
    payload: SummaryRequest,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    scope = scope_of(request, principal)
    settings = request.app.state.settings
    prompt = get_prompt("standup")
    scope.require(prompt.permission)

    today = datetime.now(tz=UTC).date()
    since = today - timedelta(days=1)
    entries = await fetch_entries(
        settings,
        tenant_id=str(principal.tenant_id),
        user_id=str(principal.user_id),
        start=datetime.combine(since, time.min, tzinfo=UTC),
        end=datetime.combine(today + timedelta(days=1), time.min, tzinfo=UTC),
        limit=settings.ai_summary_max_entries,
    )
    try:
        answer = await answer_question(
            scope=scope,
            question=payload.focus or "Draft my standup post.",
            prompt_id=prompt.id,
            provider=provider_for(request, principal),
            store=SqlAiStore(session),
            settings=settings,
            values={"activity": format_entries(entries)},
            request_id=getattr(request.state, "request_id", None),
        )
    except ProviderError as exc:
        raise ApiError(503, exc.code, exc.detail) from exc
    await session.commit()
    data = answer.payload()
    data["entries"] = len(entries)
    return envelope(request, data)


@api_router.post("/drafts/backlog-item", summary="Draft a backlog item (no write)")
async def draft_backlog_item(
    payload: DraftRequest,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    scope = scope_of(request, principal)
    settings = request.app.state.settings
    prompt = get_prompt("backlog_draft")
    scope.require(prompt.permission)
    try:
        answer = await answer_question(
            scope=scope,
            question=payload.brief,
            prompt_id=prompt.id,
            provider=provider_for(request, principal),
            store=SqlAiStore(session),
            settings=settings,
            values={"brief": payload.brief},
            request_id=getattr(request.state, "request_id", None),
        )
    except ProviderError as exc:
        raise ApiError(503, exc.code, exc.detail) from exc

    draft = parse_backlog_draft(answer.text)
    stored = draft.payload()
    if payload.project_id:
        stored["project_id"] = str(payload.project_id)
    expires_at = datetime.now(tz=UTC) + timedelta(minutes=settings.ai_draft_ttl_minutes)
    action_id = await SqlActionStore(session).create(
        tenant_id=principal.tenant_id,
        user_id=principal.user_id,
        kind="backlog_item",
        payload=stored,
        expires_at=expires_at,
        audit_id=answer.audit_id,
    )
    await session.commit()
    return envelope(
        request,
        {
            "action_id": str(action_id),
            "status": "DRAFT",
            "expires_at": expires_at.isoformat(),
            "draft": stored,
            "audit_id": str(answer.audit_id),
        },
    )


@api_router.get("/actions/{action_id}", summary="Read my own draft")
async def read_action(
    action_id: UUID,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    action = await SqlActionStore(session).get(principal.tenant_id, action_id)
    if action is None or action.get("user_id") != str(principal.user_id):
        raise ApiError(404, "not_found", "That draft does not exist.")
    return envelope(request, action)


@api_router.post("/actions/{action_id}/confirm", summary="Create the item from my draft")
async def confirm_action(
    action_id: UUID,
    payload: ConfirmRequest,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    store = SqlActionStore(session)
    action = await store.get(principal.tenant_id, action_id)
    assert_confirmable(action, user_id=principal.user_id)
    assert action is not None  # narrowed by assert_confirmable
    body = create_item_body(
        action, project_id=str(payload.project_id) if payload.project_id else None
    )
    created = await create_item(
        request.app.state.settings,
        caller_token=caller_token(request),
        payload=body,
    )
    result = {"item_id": created.get("id"), "key": created.get("key")}
    await store.set_status(principal.tenant_id, action_id, "CONFIRMED", result=result)
    await session.commit()
    return envelope(request, {"action_id": str(action_id), "status": "CONFIRMED", "item": created})


@api_router.post("/actions/{action_id}/discard", summary="Drop my draft")
async def discard_action(
    action_id: UUID,
    principal: UsePrincipal,
    request: Request,
    session: SessionDep,
) -> dict[str, object]:
    store = SqlActionStore(session)
    action = await store.get(principal.tenant_id, action_id)
    if action is None or action.get("user_id") != str(principal.user_id):
        raise ApiError(404, "not_found", "That draft does not exist.")
    if action.get("status") != "DRAFT":
        raise ApiError(409, "action_not_draft", "That draft is no longer open.")
    await store.set_status(principal.tenant_id, action_id, "DISCARDED")
    await session.commit()
    return envelope(request, {"action_id": str(action_id), "status": "DISCARDED"})


@api_router.get("/usage", summary="AI usage for the caller and workspace")
async def usage(
    principal: UsePrincipal, request: Request, session: SessionDep
) -> dict[str, object]:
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
