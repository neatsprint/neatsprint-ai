"""The answer pipeline (`P3-T01`, `P3-T04`, `P3-T05`, `P3-T09`, `P3-T10`, `P3-T11`).

One place owns the order of operations, because the order *is* the guarantee:

1. global switch, then the tenant switch;
2. prompt selection and the on-behalf-of permission check;
3. scrub every supplied variable;
4. quota check against the ledger (before any spend);
5. call the provider (once, or streamed);
6. scrub the answer;
7. write the audit entry and the usage row together.

`prepare` and `finish` are separate so the streaming path can emit tokens between them while
keeping identical checks; nothing here touches HTTP or SQLAlchemy types.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from neatsprint_lib.errors import ApiError

from neatsprint_ai.prompts import Prompt, get_prompt, render
from neatsprint_ai.providers.base import ChatMessage, Completion, Provider, estimate_tokens
from neatsprint_ai.services import quota
from neatsprint_ai.services.pii import scrub
from neatsprint_ai.services.scope import CallScope, allowed_tools
from neatsprint_ai.services.store import AiStore, AuditDraft
from neatsprint_ai.settings import Settings


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    action: str
    prompt_version: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_micros: int
    redactions: int
    tools: tuple[str, ...]
    sources: tuple[str, ...]
    audit_id: UUID
    latency_ms: int

    def payload(self) -> dict[str, object]:
        return {
            "answer": self.text,
            "action": self.action,
            "prompt_version": self.prompt_version,
            "provider": self.provider,
            "model": self.model,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cost_micros": self.cost_micros,
            },
            "redactions": self.redactions,
            "tools": list(self.tools),
            "sources": list(self.sources),
            "audit_id": str(self.audit_id),
            "latency_ms": self.latency_ms,
        }


@dataclass(frozen=True, slots=True)
class Prepared:
    """Everything checked and scrubbed, ready to spend money on."""

    prompt: Prompt
    messages: list[ChatMessage]
    tools: tuple[str, ...]
    redactions: int
    started: float


def policy_for(settings: Settings, tenant: object) -> quota.QuotaPolicy:
    """Tenant overrides win; the deployment defaults apply otherwise.

    `None` means "no override" — a stored `0` is a real value (it blocks usage), so it must not be
    mistaken for "unset" (found while probing the live service).
    """
    daily = getattr(tenant, "daily_requests", None)
    monthly = getattr(tenant, "monthly_tokens", None)
    return quota.policy_from(
        daily_requests=(
            settings.ai_daily_requests_per_user if daily is None else int(daily)
        ),
        monthly_tokens=(
            settings.ai_monthly_tokens_per_tenant if monthly is None else int(monthly)
        ),
    )


async def prepare(
    *,
    scope: CallScope,
    question: str,
    prompt_id: str,
    store: AiStore,
    settings: Settings,
    values: dict[str, str] | None = None,
    now: datetime | None = None,
) -> Prepared:
    moment = now or datetime.now(tz=UTC)
    if not settings.ai_enabled:
        raise ApiError(409, "ai_disabled", "The AI assistant is switched off platform-wide.")

    tenant = await store.tenant_policy(scope.tenant_id)
    if not tenant.enabled:
        detail = tenant.disabled_reason or "The AI assistant is switched off for this workspace."
        raise ApiError(409, "ai_disabled", detail)

    prompt = get_prompt(prompt_id)
    scope.require(prompt.permission)

    cleaned: dict[str, str] = {}
    redactions = 0
    for key, value in {"question": question, **(values or {})}.items():
        result = scrub(value.strip())
        cleaned[key] = result.text
        redactions += result.redactions
    if "question" in cleaned and not cleaned["question"]:
        raise ApiError(422, "question_required", "Ask a question first.")
    if len(cleaned.get("question", "")) > settings.ai_max_prompt_chars:
        raise ApiError(
            422,
            "question_too_long",
            f"Questions are limited to {settings.ai_max_prompt_chars} characters.",
        )

    messages = render(prompt, cleaned)
    estimated = sum(estimate_tokens(message.content) for message in messages)
    quota.enforce(
        policy_for(settings, tenant),
        user_today=await store.user_totals(scope.tenant_id, scope.user_id, moment.date()),
        tenant_month=await store.tenant_totals(scope.tenant_id, quota.month_start(moment)),
        estimated_tokens=estimated,
    )
    return Prepared(
        prompt=prompt,
        messages=messages,
        tools=allowed_tools(scope),
        redactions=redactions,
        started=time.perf_counter(),
    )


async def finish(
    *,
    prepared: Prepared,
    text: str,
    usage: Completion | None,
    scope: CallScope,
    provider_name: str,
    store: AiStore,
    settings: Settings,
    request_id: str | None,
    sources: tuple[str, ...] = (),
) -> Answer:
    """Scrub the answer, price it, and write the audit and usage rows."""
    latency_ms = int((time.perf_counter() - prepared.started) * 1000)
    answer = scrub(text)
    prompt_tokens = usage.prompt_tokens if usage else estimate_tokens(
        "".join(message.content for message in prepared.messages)
    )
    completion_tokens = usage.completion_tokens if usage else estimate_tokens(text)
    model = usage.model if usage else provider_name
    cost = quota.cost_micros(
        prompt_tokens,
        completion_tokens,
        input_per_mtok=settings.llm_price_input_per_mtok,
        output_per_mtok=settings.llm_price_output_per_mtok,
    )
    audit_id = await store.record(
        AuditDraft(
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            request_id=request_id,
            action=prepared.prompt.id,
            prompt_version=prepared.prompt.version,
            provider=provider_name,
            model=model,
            prompt=prepared.messages[-1].content,
            response=answer.text,
            sources=sources,
            tools=prepared.tools,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_micros=cost,
            latency_ms=latency_ms,
            redactions=prepared.redactions + answer.redactions,
        )
    )
    return Answer(
        text=answer.text,
        action=prepared.prompt.id,
        prompt_version=prepared.prompt.version,
        provider=provider_name,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_micros=cost,
        redactions=prepared.redactions + answer.redactions,
        tools=prepared.tools,
        sources=sources,
        audit_id=audit_id,
        latency_ms=latency_ms,
    )


async def answer_question(
    *,
    scope: CallScope,
    question: str,
    prompt_id: str,
    provider: Provider,
    store: AiStore,
    settings: Settings,
    values: dict[str, str] | None = None,
    request_id: str | None = None,
    now: datetime | None = None,
    sources: tuple[str, ...] = (),
) -> Answer:
    prepared = await prepare(
        scope=scope,
        question=question,
        prompt_id=prompt_id,
        store=store,
        settings=settings,
        values=values,
        now=now,
    )
    completion = await provider.complete(
        prepared.messages, max_tokens=settings.llm_max_output_tokens
    )
    return await finish(
        prepared=prepared,
        text=completion.text,
        usage=completion,
        scope=scope,
        provider_name=provider.name,
        store=store,
        settings=settings,
        request_id=request_id,
        sources=sources,
    )


async def stream_question(
    *,
    scope: CallScope,
    question: str,
    prompt_id: str,
    streamer: AsyncIterator[str],
    provider_name: str,
    store: AiStore,
    settings: Settings,
    values: dict[str, str] | None = None,
    request_id: str | None = None,
    now: datetime | None = None,
    sources: tuple[str, ...] = (),
    prepared: Prepared | None = None,
) -> AsyncIterator[str]:
    """Yield answer chunks, then write the audit row once the answer is complete.

    The audit write happens in `finally`, so a client that disconnects mid-stream still leaves a
    record of what was sent to the provider (and what was returned before the disconnect).
    """
    prepared = prepared or await prepare(
        scope=scope,
        question=question,
        prompt_id=prompt_id,
        store=store,
        settings=settings,
        values=values,
        now=now,
    )
    collected: list[str] = []
    try:
        async for chunk in streamer:
            collected.append(chunk)
            yield chunk
    finally:
        await finish(
            prepared=prepared,
            text="".join(collected),
            usage=None,
            scope=scope,
            provider_name=provider_name,
            store=store,
            settings=settings,
            request_id=request_id,
            sources=sources,
        )
