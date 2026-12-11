"""Confirmation rules for drafts (`P3-T07`).

These are pure functions because they are the safety boundary: only the creator, only while the
draft is still a draft, and only before it expires. A wrong answer here would let one user accept
another user's suggestion, or re-create the same item twice.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from neatsprint_lib.errors import ApiError


def assert_confirmable(
    action: dict[str, Any] | None, *, user_id: UUID, now: datetime | None = None
) -> None:
    moment = now or datetime.now(tz=UTC)
    if action is None or action.get("user_id") != str(user_id):
        # Someone else's draft is indistinguishable from a missing one.
        raise ApiError(404, "not_found", "That draft does not exist.")
    status = action.get("status")
    if status == "CONFIRMED":
        raise ApiError(409, "action_confirmed", "That draft has already been created.")
    if status == "DISCARDED":
        raise ApiError(409, "action_discarded", "That draft was discarded.")
    expires_at = action.get("expires_at")
    if not isinstance(expires_at, str):
        raise ApiError(409, "action_expired", "That draft has expired. Ask again.")
    if datetime.fromisoformat(expires_at) <= moment:
        raise ApiError(409, "action_expired", "That draft has expired. Ask again.")


def create_item_body(
    action: dict[str, Any], *, project_id: str | None = None
) -> dict[str, Any]:
    """Translate the stored draft into the task service's create payload."""
    payload = action.get("payload") or {}
    body: dict[str, Any] = {
        "title": payload.get("title"),
        "description": payload.get("description"),
        "type": "TASK",
        "priority": payload.get("priority") or "MEDIUM",
    }
    chosen_project = project_id or payload.get("project_id")
    if chosen_project:
        body["project_id"] = chosen_project
    estimate = payload.get("estimate_points")
    if isinstance(estimate, (int, float)):
        body["estimate_points"] = float(estimate)
    if not body.get("title"):
        raise ApiError(502, "draft_unusable", "That draft has no title to create.")
    if not body.get("project_id"):
        raise ApiError(
            422,
            "project_required",
            "Choose a project before creating the item.",
        )
    return body
