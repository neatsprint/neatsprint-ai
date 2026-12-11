"""The answer pipeline end to end, without HTTP or SQL (`P3-T01/T04/T09/T10/T11`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from uuid import UUID, uuid4

import pytest
from neatsprint_lib.auth import Principal
from neatsprint_lib.errors import ApiError

from neatsprint_ai.providers.registry import build_provider
from neatsprint_ai.services import quota
from neatsprint_ai.services.orchestrator import answer_question
from neatsprint_ai.services.scope import scope_for
from neatsprint_ai.services.store import AuditDraft, TenantPolicy
from neatsprint_ai.settings import Settings

SERVICE = frozenset({"ai:use", "task:item:view", "work:log:view_own"})
NOW = datetime(2026, 12, 11, 9, 30, tzinfo=UTC)


@dataclass
class FakeStore:
    """In-memory stand-in for `SqlAiStore`."""

    policy: TenantPolicy = field(default_factory=TenantPolicy)
    today: quota.Totals = field(default_factory=quota.Totals)
    month: quota.Totals = field(default_factory=quota.Totals)
    drafts: list[AuditDraft] = field(default_factory=list)

    async def user_totals(self, tenant_id: UUID, user_id: UUID, day: date) -> quota.Totals:
        return self.today

    async def tenant_totals(self, tenant_id: UUID, since: datetime) -> quota.Totals:
        return self.month

    async def tenant_policy(self, tenant_id: UUID) -> TenantPolicy:
        return self.policy

    async def record(self, draft: AuditDraft) -> UUID:
        self.drafts.append(draft)
        return uuid4()


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "llm_provider": "stub",
        "ai_enabled": True,
        "ai_max_prompt_chars": 200,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def _scope(*permissions: str) -> object:
    principal = Principal(
        user_id=uuid4(),
        tenant_id=uuid4(),
        session_id=None,
        roles=("MEMBER",),
        permissions=frozenset(permissions),
        jti="test",
    )
    return scope_for(principal, SERVICE)


async def _run(
    store: FakeStore,
    settings: Settings,
    scope: object,
    question: str,
    prompt: str = "ask",
    values: dict[str, str] | None = None,
):
    return await answer_question(
        scope=scope,  # type: ignore[arg-type]
        question=question,
        prompt_id=prompt,
        provider=build_provider(settings),
        store=store,
        settings=settings,
        values=values
        if values is not None
        else {"context": "(no sources)", "facts": "(none)"},
        request_id="req-1",
        now=NOW,
    )


async def test_a_question_answers_and_leaves_one_audit_entry() -> None:
    store = FakeStore()
    answer = await _run(store, _settings(), _scope("ai:use"), "What is in review?")

    assert "What is in review?" in answer.text
    assert answer.provider == "stub"
    assert answer.action == "ask"
    assert answer.prompt_version == "3"
    assert answer.audit_id
    assert len(store.drafts) == 1

    draft = store.drafts[0]
    assert draft.request_id == "req-1"
    assert "What is in review?" in draft.prompt
    assert draft.response == answer.text
    assert draft.status == "OK"


async def test_the_prompt_and_the_answer_are_both_scrubbed() -> None:
    store = FakeStore()
    answer = await _run(
        store, _settings(), _scope("ai:use"), "Email mia.chen@acme-labs.com the summary"
    )

    assert "mia.chen@acme-labs.com" not in store.drafts[0].prompt
    assert "[email]" in store.drafts[0].prompt
    assert "mia.chen@acme-labs.com" not in answer.text
    assert answer.redactions >= 1
    assert store.drafts[0].redactions == answer.redactions


async def test_the_global_switch_blocks_every_request() -> None:
    with pytest.raises(ApiError) as caught:
        await _run(FakeStore(), _settings(ai_enabled=False), _scope("ai:use"), "hello")
    assert caught.value.status == 409
    assert caught.value.code == "ai_disabled"


async def test_the_tenant_switch_explains_itself() -> None:
    store = FakeStore(policy=TenantPolicy(enabled=False, disabled_reason="Pilot paused."))
    with pytest.raises(ApiError) as caught:
        await _run(store, _settings(), _scope("ai:use"), "hello")
    assert caught.value.code == "ai_disabled"
    assert "Pilot paused." in caught.value.detail  # type: ignore[operator]


async def test_the_daily_quota_refuses_before_spending_anything() -> None:
    store = FakeStore(today=quota.Totals(requests=100))
    with pytest.raises(ApiError) as caught:
        await _run(store, _settings(), _scope("ai:use"), "hello")
    assert caught.value.code == "ai_quota_exceeded"
    assert store.drafts == []


async def test_a_prompt_the_caller_cannot_use_is_refused() -> None:
    with pytest.raises(ApiError) as caught:
        await _run(
            FakeStore(),
            _settings(),
            _scope("ai:use"),
            "activity",
            prompt="work_summary",
        )
    assert caught.value.code == "ai_scope_denied"


async def test_an_empty_or_overlong_question_is_rejected() -> None:
    with pytest.raises(ApiError) as blank:
        await _run(FakeStore(), _settings(), _scope("ai:use"), "   ")
    assert blank.value.code == "question_required"

    with pytest.raises(ApiError) as long:
        await _run(FakeStore(), _settings(), _scope("ai:use"), "x" * 201)
    assert long.value.code == "question_too_long"


async def test_a_summary_prompt_can_be_used_when_the_caller_has_the_right() -> None:
    store = FakeStore()
    await _run(
        store,
        _settings(),
        _scope("ai:use", "work:log:view_own"),
        "yesterday",
        prompt="work_summary",
        values={"period": "yesterday", "entries": "3 items done"},
    )
    assert store.drafts[0].action == "work_summary"


async def test_tools_are_recorded_for_the_audit_viewer() -> None:
    store = FakeStore()
    await _run(store, _settings(), _scope("ai:use", "task:item:view"), "what is next?")
    assert store.drafts[0].tools == ("items.read",)

def test_policy_overrides_are_honoured_including_zero() -> None:
    from types import SimpleNamespace

    from neatsprint_ai.services.orchestrator import policy_for

    settings = _settings(ai_daily_requests_per_user=50, ai_monthly_tokens_per_tenant=5000)
    defaults = policy_for(settings, SimpleNamespace(daily_requests=None, monthly_tokens=None))
    assert defaults.daily_requests_per_user == 50
    assert defaults.monthly_tokens_per_tenant == 5000

    overridden = policy_for(settings, SimpleNamespace(daily_requests=0, monthly_tokens=700))
    assert overridden.daily_requests_per_user == 0
    assert overridden.monthly_tokens_per_tenant == 700