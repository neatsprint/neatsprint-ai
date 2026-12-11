"""Project time facts for the assistant (`P3-T05` extension, ADR-044).

"Who worked most this week in FLOWX?" is not a retrieval question: the answer is a `SUM` over time
entries, and a model reading prose would have to guess. So the assistant detects that intent,
fetches the numbers from Worklog's internal API, and gives the model the figures as facts to
phrase — with the same permission the caller would need to open the timesheet themselves.

Everything here is deterministic and pure except the two HTTP calls, so the detection, the period
window and the rendered block are unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import httpx
from neatsprint_lib.errors import ApiError

from neatsprint_ai.settings import Settings

# Phrases that mean "give me numbers over time", not "find me a sentence".
_TIME_PHRASES = (
    "worked",
    "work most",
    "worked most",
    "most work",
    "hours",
    "time spent",
    "spent time",
    "logged",
    "busiest",
    "who worked",
    "how much time",
    "total time",
)


@dataclass(frozen=True, slots=True)
class UserTime:
    user_id: str
    seconds: int
    entries: int

    def payload(self, name: str | None = None) -> dict[str, object]:
        return {
            "user_id": self.user_id,
            "full_name": name,
            "seconds": self.seconds,
            "hours": round(self.seconds / 3600, 2),
            "entries": self.entries,
        }


@dataclass(frozen=True, slots=True)
class ProjectTime:
    project_id: str
    project_name: str
    start: date
    end: date
    total_seconds: int
    users: tuple[UserTime, ...]

    def payload(self, names: dict[str, str] | None = None) -> dict[str, object]:
        return {
            "project_id": self.project_id,
            "project_name": self.project_name,
            "from": self.start.isoformat(),
            "to": self.end.isoformat(),
            "total_seconds": self.total_seconds,
            "total_hours": round(self.total_seconds / 3600, 2),
            "users": [user.payload((names or {}).get(user.user_id)) for user in self.users],
        }


def wants_time_facts(question: str) -> bool:
    """True when the question asks for hours or a ranking, not for a passage."""
    lowered = question.lower()
    return any(phrase in lowered for phrase in _TIME_PHRASES)


def resolve_period(question: str, *, today: date) -> tuple[date, date]:
    """Half-open period from the wording; default is the last seven days including today."""
    lowered = question.lower()
    if "today" in lowered:
        start = today
    elif "yesterday" in lowered:
        start = today - timedelta(days=1)
        today = start
    elif "last week" in lowered:
        start = today - timedelta(days=today.weekday() + 7)
        today = start + timedelta(days=6)
    elif "this week" in lowered or "week" in lowered:
        start = today - timedelta(days=today.weekday())
    elif "month" in lowered:
        start = today.replace(day=1)
    else:
        start = today - timedelta(days=6)
    return start, today


def facts_block(project_time: ProjectTime, names: dict[str, str] | None = None) -> str:
    """The numbers, in the shape the model is asked to phrase — no inference required."""
    if not project_time.users:
        return (
            f"Project {project_time.project_name} ({project_time.project_id}) had no logged time "
            f"between {project_time.start.isoformat()} and {project_time.end.isoformat()}."
        )
    lines = [
        f"Project {project_time.project_name} ({project_time.project_id}) between "
        f"{project_time.start.isoformat()} and {project_time.end.isoformat()}: "
        f"{round(project_time.total_seconds / 3600, 2)} hours in total."
    ]
    for position, user in enumerate(project_time.users, start=1):
        who = (names or {}).get(user.user_id)
        label = f"{who} ({user.user_id})" if who else f"user {user.user_id}"
        lines.append(
            f"{position}. {label}: {round(user.seconds / 3600, 2)} hours "
            f"across {user.entries} entries"
        )
    return "\n".join(lines)


async def _get_json(
    settings: Settings, url: str, *, params: dict[str, str], headers: dict[str, str]
) -> object | None:
    try:
        async with httpx.AsyncClient(timeout=settings.ai_service_http_timeout_seconds) as client:
            response = await client.get(url, params=params, headers=headers)
    except httpx.HTTPError as exc:
        raise ApiError(
            503, "dependency_unavailable", "The project data could not be read right now."
        ) from exc
    if response.status_code != 200:
        return None
    payload = response.json()
    return payload.get("data") if isinstance(payload, dict) else None


def match_project(
    projects: list[dict[str, object]], question: str
) -> dict[str, object] | None:
    """Find the project the question names, by key or name, longest match first."""
    lowered = question.lower()
    best: dict[str, object] | None = None
    best_length = 0
    for project in projects:
        for candidate in (
            str(project.get("key") or "").lower(),
            str(project.get("name") or "").lower(),
        ):
            if candidate and candidate in lowered and len(candidate) > best_length:
                best = project
                best_length = len(candidate)
    return best


async def resolve_project(
    settings: Settings, *, caller_token: str, question: str
) -> dict[str, object] | None:
    """The project the question names, read with the caller's own token."""
    projects = await _get_json(
        settings,
        f"{settings.task_internal_url}/api/v1/tasks/projects",
        params={},
        headers={"Authorization": f"Bearer {caller_token}"},
    )
    if not isinstance(projects, list):
        return None
    rows = [row for row in projects if isinstance(row, dict)]
    return match_project(rows, question)


async def fetch_project_time(
    settings: Settings,
    *,
    service_token: str,
    tenant_id: str,
    project: dict[str, object],
    question: str,
    today: date | None = None,
) -> ProjectTime:
    """Per-user totals for the named project over the period the question implies."""
    start, end = resolve_period(question, today=today or datetime.now(tz=UTC).date())
    payload = await _get_json(
        settings,
        f"{settings.worklog_internal_url}/internal/projects/{project['id']}/time",
        params={
            "tenant_id": tenant_id,
            "started_from": datetime.combine(start, time.min, tzinfo=UTC).isoformat(),
            "started_before": datetime.combine(
                end + timedelta(days=1), time.min, tzinfo=UTC
            ).isoformat(),
        },
        headers={"X-Service-Token": service_token},
    )
    if not isinstance(payload, dict):
        raise ApiError(
            503, "dependency_unavailable", "The project totals could not be read right now."
        )
    users = tuple(
        UserTime(
            user_id=str(row.get("user_id")),
            seconds=int(row.get("seconds") or 0),
            entries=int(row.get("entries") or 0),
        )
        for row in payload.get("users") or []
        if isinstance(row, dict)
    )
    return ProjectTime(
        project_id=str(project["id"]),
        project_name=str(project.get("name") or project.get("key") or ""),
        start=start,
        end=end,
        total_seconds=int(payload.get("total_seconds") or 0),
        users=users,
    )