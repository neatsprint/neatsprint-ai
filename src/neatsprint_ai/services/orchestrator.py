"""The answer pipeline (`P3-T01`, `P3-T04`, `P3-T09`, `P3-T10`, `P3-T11`).

One function owns the order of operations, because the order *is* the guarantee:

1. global switch, then the tenant switch;
2. prompt selection and the on-behalf-of permission check;
3. scrub the prompt;
4. quota check against the ledger (before any spend);
5. call the provider;
6. scrub the answer;
7. write the audit entry and the usage row together.

Nothing here touches HTTP or SQLAlchemy types, so the whole sequence is unit-testable with a stub
provider and an in-memory store.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from neatsprint_lib.errors import ApiError

from neatsprint_ai.prompts import get_prompt, render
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
) -> Answer:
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

    messages: list[ChatMessage] = render(prompt, cleaned)
    estimated = sum(estimate_tokens(message.content) for message in messages)
    limits = policy_for(settings, tenant)
    quota.enforce(
        limits,
        user_today=await store.user_totals(scope.tenant_id, scope.user_id, moment.date()),
        tenant_month=await store.tenant_totals(scope.tenant_id, quota.month_start(moment)),
        estimated_tokens=estimated,
    )

    tools = allowed_tools(scope)
    started = time.perf_counter()
    completion: Completion = await provider.complete(
        messages, max_tokens=settings.llm_max_output_tokens
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    answer = scrub(completion.text)
    cost = quota.cost_micros(
        completion.prompt_tokens,
        completion.completion_tokens,
        input_per_mtok=settings.llm_price_input_per_mtok,
        output_per_mtok=settings.llm_price_output_per_mtok,
    )
    audit_id = await store.record(
        AuditDraft(
            tenant_id=scope.tenant_id,
            user_id=scope.user_id,
            request_id=request_id,
            action=prompt.id,
            prompt_version=prompt.version,
            provider=provider.name,
            model=completion.model,
            prompt=messages[-1].content,
            response=answer.text,
            sources=(),
            tools=tools,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            cost_micros=cost,
            latency_ms=latency_ms,
            redactions=redactions + answer.redactions,
        )
    )
    return Answer(
        text=answer.text,
        action=prompt.id,
        prompt_version=prompt.version,
        provider=provider.name,
        model=completion.model,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        cost_micros=cost,
        redactions=redactions + answer.redactions,
        tools=tools,
        sources=(),
        audit_id=audit_id,
        latency_ms=latency_ms,
    )
