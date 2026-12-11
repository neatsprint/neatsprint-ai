"""Time facts for the assistant (`P3-T05` extension).

The wording, the period and the project match are the parts that decide whether the numbers are
right, so they are pure functions with their own tests. The two HTTP calls are covered live.
"""

from __future__ import annotations

from datetime import date, timedelta
from uuid import uuid4

from neatsprint_ai.services.insights import (
    ProjectTime,
    UserTime,
    facts_block,
    match_project,
    resolve_period,
    wants_time_facts,
)

TODAY = date(2026, 12, 11)  # a Friday


def test_time_questions_are_detected_and_text_questions_are_not() -> None:
    assert wants_time_facts("Who worked most this week in FLOWX?")
    assert wants_time_facts("how many hours did we log on FlowX")
    assert wants_time_facts("time spent on the release")
    assert not wants_time_facts("What is blocking AUTH-12?")
    assert not wants_time_facts("Summarise the SSO issue for the release notes")


def test_periods_follow_the_wording() -> None:
    assert resolve_period("today", today=TODAY) == (TODAY, TODAY)
    yesterday = TODAY - timedelta(days=1)
    assert resolve_period("what did we do yesterday", today=TODAY) == (yesterday, yesterday)
    # This week starts on Monday.
    assert resolve_period("who worked most this week", today=TODAY) == (
        TODAY - timedelta(days=4),
        TODAY,
    )
    # Last week is the previous Monday..Sunday.
    assert resolve_period("last week totals", today=TODAY) == (
        TODAY - timedelta(days=11),
        TODAY - timedelta(days=5),
    )
    assert resolve_period("this month", today=TODAY) == (date(2026, 12, 1), TODAY)
    # No wording at all: the last seven days including today.
    assert resolve_period("who worked most", today=TODAY) == (TODAY - timedelta(days=6), TODAY)


def test_a_project_is_matched_by_key_or_name_and_the_longest_match_wins() -> None:
    projects = [
        {"id": "p-auth", "key": "AUTH", "name": "Authentication"},
        {"id": "p-plan", "key": "PLANX", "name": "PlanX"},
        {"id": "p-flow", "key": "FLOWX", "name": "FlowX"},
    ]
    assert match_project(projects, "who worked on flowx") == projects[2]
    assert match_project(projects, "what about PlanX?") == projects[1]
    assert match_project(projects, "nothing relevant here") is None


def test_facts_block_states_hours_per_person_in_order() -> None:
    totals = ProjectTime(
        project_id="p-flow",
        project_name="FlowX",
        start=date(2026, 12, 5),
        end=TODAY,
        total_seconds=3 * 3600,
        users=(
            UserTime(user_id="user-a", seconds=2 * 3600, entries=4),
            UserTime(user_id="user-b", seconds=3600, entries=2),
        ),
    )
    block = facts_block(totals)
    assert "FlowX (p-flow)" in block
    assert "3.0 hours in total" in block
    assert block.index("user-a") < block.index("user-b")
    assert "2.0 hours across 4 entries" in block


def test_facts_block_is_honest_about_an_empty_week() -> None:
    totals = ProjectTime(
        project_id="p-flow",
        project_name="FlowX",
        start=TODAY,
        end=TODAY,
        total_seconds=0,
        users=(),
    )
    assert "had no logged time" in facts_block(totals)


def test_payload_carries_hours_for_the_ui() -> None:
    totals = ProjectTime(
        project_id=str(uuid4()),
        project_name="FlowX",
        start=TODAY,
        end=TODAY,
        total_seconds=5400,
        users=(UserTime(user_id="u1", seconds=5400, entries=3),),
    )
    payload = totals.payload()
    assert payload["total_hours"] == 1.5
    assert payload["users"][0]["hours"] == 1.5  # type: ignore[index]
