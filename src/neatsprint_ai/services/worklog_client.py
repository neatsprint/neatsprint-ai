"""Cross-service reads for summaries (`P3-T06`).

The AI service never touches another service's database (ADR-002) and never widens the caller's
reach: it asks Worklog for **one user's** entries inside a half-open window, with the shared
service token, and formats them for the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import httpx
from neatsprint_lib.errors import ApiError

from neatsprint_ai.services.pii import scrub_text
from neatsprint_ai.settings import Settings


@dataclass(frozen=True, slots=True)
class Entry:
    item_id: str | None
    project_id: str | None
    started_at: datetime
    duration_seconds: int
    source: str


async def fetch_entries(
    settings: Settings,
    *,
    tenant_id: str,
    user_id: str,
    start: datetime,
    end: datetime,
    limit: int,
) -> tuple[Entry, ...]:
    token = settings.service_token or settings.bootstrap_token
    if not token:
        raise ApiError(
            503, "dependency_unavailable", "Service-to-service access is not configured."
        )
    params = {
        "tenant_id": tenant_id,
        "user_id": user_id,
        "started_from": start.isoformat(),
        "started_before": end.isoformat(),
        "limit": str(min(limit, 500)),
    }
    try:
        async with httpx.AsyncClient(timeout=settings.ai_service_http_timeout_seconds) as client:
            response = await client.get(
                f"{settings.worklog_internal_url}/internal/entries",
                params=params,
                headers={"X-Service-Token": token},
            )
    except httpx.HTTPError as exc:
        raise ApiError(
            503, "dependency_unavailable", "Worklog could not be read right now."
        ) from exc
    if response.status_code != 200:
        raise ApiError(
            503, "dependency_unavailable", "Worklog could not be read right now."
        )
    rows = response.json().get("data") or []
    entries: list[Entry] = []
    for row in rows:
        try:
            entries.append(
                Entry(
                    item_id=row.get("item_id"),
                    project_id=row.get("project_id"),
                    started_at=datetime.fromisoformat(row["started_at"]),
                    duration_seconds=int(row.get("duration_seconds") or 0),
                    source=str(row.get("source") or "TIMER"),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    return tuple(entries)


def format_entries(entries: tuple[Entry, ...], *, max_chars: int = 6000) -> str:
    """One line per entry, scrubbed and bounded so a long period cannot blow the prompt."""
    lines: list[str] = []
    used = 0
    for entry in entries:
        hours = entry.duration_seconds // 3600
        minutes = (entry.duration_seconds % 3600) // 60
        span = f"{hours}h {minutes}m" if hours else f"{minutes}m"
        stamp = entry.started_at.strftime("%Y-%m-%d %H:%M")
        item = f" · item {entry.item_id}" if entry.item_id else ""
        line = scrub_text(f"{stamp} · {span} · {entry.source}{item}")
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines) if lines else "(no time was logged in this period)"
