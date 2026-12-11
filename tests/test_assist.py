"""Grounded answers, drafts and confirmation (`P3-T05`, `P3-T06`, `P3-T07`)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from neatsprint_lib.errors import ApiError

from neatsprint_ai.services import streaming
from neatsprint_ai.services.citations import (
    NO_SOURCES,
    build_citations,
    citations_payload,
    context_block,
)
from neatsprint_ai.services.confirm import assert_confirmable, create_item_body
from neatsprint_ai.services.drafts import parse_backlog_draft
from neatsprint_ai.services.library_store import Hit
from neatsprint_ai.services.worklog_client import Entry, format_entries


def _hit(
    title: str = "AUTH-12",
    snippet: str = "login fails for SSO users",
    score: float = 0.8,
) -> Hit:
    return Hit(
        document_id=uuid4(),
        source="task.item",
        source_id=uuid4(),
        title=title,
        snippet=snippet,
        score=score,
        permission="task:item:view",
    )


def test_citations_are_numbered_and_carry_the_permission() -> None:
    citations = build_citations([_hit(), _hit(title="AUTH-13")], limit=5, chars=1000)
    assert [citation.index for citation in citations] == [1, 2]
    assert citations[0].permission == "task:item:view"
    assert citations_payload(citations)[1]["title"] == "AUTH-13"


def test_citations_respect_the_limit_and_the_character_budget() -> None:
    hits = [_hit(snippet="x" * 50) for _ in range(10)]
    assert len(build_citations(hits, limit=3, chars=1000)) == 3

    trimmed = build_citations(hits, limit=10, chars=80)
    assert sum(len(citation.snippet) for citation in trimmed) <= 80
    assert len(trimmed) == 2


def test_empty_results_produce_an_honest_context_block() -> None:
    assert context_block(()) == NO_SOURCES
    block = context_block(build_citations([_hit()], limit=5, chars=500))
    assert block.startswith("[1] AUTH-12 (task.item, task:item:view)")


def test_sse_frames_are_named_and_single_line_data() -> None:
    assert streaming.token("hi") == 'event: token\ndata: {"text":"hi"}\n\n'
    assert streaming.error("ai_quota_exceeded", "stop") == (
        'event: error\ndata: {"code":"ai_quota_exceeded","detail":"stop"}\n\n'
    )
    assert streaming.meta(action="ask") == 'event: meta\ndata: {"action":"ask"}\n\n'


def test_a_fenced_json_draft_is_parsed() -> None:
    draft = parse_backlog_draft(
        'Sure!\n```json\n{"title":"Add SSO retry","description":"Retry the IdP call",'
        '"acceptance_criteria":["retries twice","logs the failure"],"estimate_points":3,'
        '"priority":"high"}\n```'
    )
    assert draft.title == "Add SSO retry"
    assert draft.acceptance_criteria == ("retries twice", "logs the failure")
    assert draft.estimate_points == 3.0
    assert draft.priority == "HIGH"


def test_prose_wrapped_json_is_still_parsed() -> None:
    draft = parse_backlog_draft('Here is the item: {"title":"Fix retry"} — hope that helps')
    assert draft.title == "Fix retry"
    assert draft.priority == "MEDIUM"


def test_nonsense_instead_of_json_is_a_clear_failure() -> None:
    with pytest.raises(ApiError) as caught:
        parse_backlog_draft("I cannot help with that.")
    assert caught.value.status == 502
    assert caught.value.code == "draft_unusable"


def test_a_draft_without_a_title_is_rejected() -> None:
    with pytest.raises(ApiError) as caught:
        parse_backlog_draft('{"description":"no title"}')
    assert caught.value.code == "draft_unusable"


def test_bad_numbers_and_priorities_fall_back_to_defaults() -> None:
    draft = parse_backlog_draft(
        '{"title":"T","estimate_points":"lots","priority":"SOMEDAY"}'
    )
    assert draft.estimate_points is None
    assert draft.priority == "MEDIUM"


def _action(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "id": str(uuid4()),
        "kind": "backlog_item",
        "status": "DRAFT",
        "user_id": str(uuid4()),
        "payload": {"title": "Fix retry", "description": "d", "priority": "HIGH"},
        "expires_at": (datetime.now(tz=UTC) + timedelta(minutes=30)).isoformat(),
        "result": None,
    }
    values.update(overrides)
    return values


def test_only_the_creator_can_confirm() -> None:
    action = _action()
    with pytest.raises(ApiError) as caught:
        assert_confirmable(action, user_id=uuid4())
    assert caught.value.status == 404


def test_confirmation_rules() -> None:
    user_id = uuid4()
    assert_confirmable(_action(user_id=str(user_id)), user_id=user_id)

    with pytest.raises(ApiError) as confirmed:
        assert_confirmable(_action(user_id=str(user_id), status="CONFIRMED"), user_id=user_id)
    assert confirmed.value.code == "action_confirmed"

    with pytest.raises(ApiError) as discarded:
        assert_confirmable(_action(user_id=str(user_id), status="DISCARDED"), user_id=user_id)
    assert discarded.value.code == "action_discarded"

    expired = _action(
        user_id=str(user_id),
        expires_at=(datetime.now(tz=UTC) - timedelta(minutes=1)).isoformat(),
    )
    with pytest.raises(ApiError) as late:
        assert_confirmable(expired, user_id=user_id)
    assert late.value.code == "action_expired"


def test_creating_the_item_requires_a_project_and_title() -> None:
    action = _action()
    with pytest.raises(ApiError) as no_project:
        create_item_body(action)
    assert no_project.value.code == "project_required"

    project = uuid4()
    body = create_item_body(action, project_id=str(project))
    assert body["project_id"] == str(project)
    assert body["title"] == "Fix retry"
    assert body["priority"] == "HIGH"


def test_entries_are_formatted_for_the_prompt() -> None:
    entries = (
        Entry(
            item_id="01a2",
            project_id=None,
            started_at=datetime(2026, 12, 10, 9, 0, tzinfo=UTC),
            duration_seconds=3_600 + 300,
            source="TIMER",
        ),
        Entry(
            item_id=None,
            project_id=None,
            started_at=datetime(2026, 12, 10, 11, 0, tzinfo=UTC),
            duration_seconds=600,
            source="MANUAL",
        ),
    )
    text = format_entries(entries)
    assert "2026-12-10 09:00 · 1h 5m · TIMER · item 01a2" in text
    assert "2026-12-10 11:00 · 10m · MANUAL" in text
    assert "item 01a2" in text


def test_empty_or_long_entries_are_handled() -> None:
    assert format_entries(()) == "(no time was logged in this period)"

    entries = tuple(
        Entry(
            item_id=None,
            project_id=None,
            started_at=datetime(2026, 12, 10, 9, 0, tzinfo=UTC),
            duration_seconds=60,
            source="TIMER",
        )
        for _ in range(50)
    )
    text = format_entries(entries, max_chars=120)
    assert len(text) <= 120
    assert text.count("\n") < 5
