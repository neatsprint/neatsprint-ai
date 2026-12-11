"""On-behalf-of authorisation (`P3-T04`)."""

from __future__ import annotations

from uuid import uuid4

import pytest
from neatsprint_lib.auth import Principal
from neatsprint_lib.errors import ApiError

from neatsprint_ai.services.scope import (
    TOOL_PERMISSIONS,
    allowed_tools,
    scope_for,
)

SERVICE = frozenset({"ai:use", "task:item:view", "team:team:view", "work:log:view_own"})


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


def test_a_tool_needs_both_the_caller_and_the_service_account() -> None:
    scope = _scope("task:item:view")
    assert scope.tool_allowed("items.read") is True  # type: ignore[attr-defined]
    # The service account has no chat permission, so the caller's does not help.
    assert scope.tool_allowed("chat.read") is False  # type: ignore[attr-defined]


def test_a_caller_permission_the_service_lacks_stays_unavailable() -> None:
    scope = _scope("report:productivity:view")
    assert scope.tool_allowed("reports.productivity") is False  # type: ignore[attr-defined]
    assert "reports.productivity" not in allowed_tools(scope)  # type: ignore[arg-type]


def test_require_reports_a_clear_denial() -> None:
    scope = _scope("task:item:view")
    with pytest.raises(ApiError) as caught:
        scope.require("work:log:view_team")  # type: ignore[attr-defined]
    assert caught.value.status == 403
    assert caught.value.code == "ai_scope_denied"
    assert "work:log:view_team" in caught.value.detail  # type: ignore[operator]


def test_allowed_tools_are_sorted_and_only_real_tools() -> None:
    scope = _scope("task:item:view", "work:log:view_own", "team:team:view")
    tools = allowed_tools(scope)  # type: ignore[arg-type]
    assert tools == ("items.read", "team.read", "worklog.read")
    assert set(TOOL_PERMISSIONS) >= set(tools)


def test_a_scope_with_nothing_intersecting_gets_no_tools() -> None:
    scope = _scope()
    assert allowed_tools(scope) == ()  # type: ignore[arg-type]
