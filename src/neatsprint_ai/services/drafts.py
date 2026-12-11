"""Draft extraction and validation (`P3-T07`).

A model asked for JSON will sometimes answer with prose, a code fence or a trailing comma. The
draft is parsed leniently but validated strictly, and anything unusable becomes a clear 502 rather
than an item with a blank title.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from neatsprint_lib.errors import ApiError

PRIORITIES = ("LOW", "MEDIUM", "HIGH", "URGENT")
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class BacklogDraft:
    title: str
    description: str
    acceptance_criteria: tuple[str, ...]
    estimate_points: float | None
    priority: str

    def payload(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "description": self.description,
            "acceptance_criteria": list(self.acceptance_criteria),
            "estimate_points": self.estimate_points,
            "priority": self.priority,
        }


def _json_object(text: str) -> dict[str, Any]:
    candidates: list[str] = []
    fence = _FENCE.search(text)
    if fence:
        candidates.append(fence.group(1))
    candidates.append(text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            payload = json.loads(candidate.strip())
        except ValueError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ApiError(
        502,
        "draft_unusable",
        "The assistant did not return a usable draft. Ask again, or write the item yourself.",
    )


def parse_backlog_draft(text: str) -> BacklogDraft:
    payload = _json_object(text)

    title = str(payload.get("title") or "").strip()
    if not title:
        raise ApiError(
            502, "draft_unusable", "The assistant returned a draft without a title."
        )

    description = str(payload.get("description") or "").strip()
    criteria_raw = payload.get("acceptance_criteria") or []
    criteria = (
        tuple(str(item).strip() for item in criteria_raw if str(item).strip())
        if isinstance(criteria_raw, list)
        else ()
    )

    estimate: float | None
    raw_estimate = payload.get("estimate_points")
    try:
        estimate = None if raw_estimate is None else float(raw_estimate)
    except (TypeError, ValueError):
        estimate = None
    if estimate is not None and not 0 <= estimate <= 1000:
        estimate = None

    priority = str(payload.get("priority") or "MEDIUM").strip().upper()
    if priority not in PRIORITIES:
        priority = "MEDIUM"

    return BacklogDraft(
        title=title[:240],
        description=description[:20000],
        acceptance_criteria=criteria[:20],
        estimate_points=estimate,
        priority=priority,
    )
