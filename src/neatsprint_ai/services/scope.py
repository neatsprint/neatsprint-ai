"""On-behalf-of authorisation (`P3-T04`).

The AI never has rights of its own. A tool is usable only when **both** the AI service account
and the calling user hold its permission — the intersection, never the union. A manager without
`report:productivity:view` cannot reach productivity data by asking the assistant, and a
permission granted to the caller but not to the service account is equally unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from neatsprint_lib.auth import Principal
from neatsprint_lib.errors import ApiError

# Tool name -> permission it needs. Tools are the only way the AI reaches platform data.
TOOL_PERMISSIONS: dict[str, str] = {
    "items.read": "task:item:view",
    "worklog.read": "work:log:view_own",
    "worklog.read_team": "work:log:view_team",
    "team.read": "team:team:view",
    "chat.read": "chat:channel:view",
    "reports.productivity": "report:productivity:view",
    "reports.agile": "report:agile:view",
}


@dataclass(frozen=True, slots=True)
class CallScope:
    """The permissions in force for one request."""

    user_id: UUID
    tenant_id: UUID
    caller: frozenset[str]
    service: frozenset[str]

    def has(self, permission: str) -> bool:
        return permission in self.caller and permission in self.service

    def require(self, permission: str) -> None:
        if not self.has(permission):
            raise ApiError(
                403,
                "ai_scope_denied",
                f"The assistant cannot act with '{permission}' on your behalf.",
            )

    def tool_allowed(self, tool: str) -> bool:
        permission = TOOL_PERMISSIONS.get(tool)
        return permission is not None and self.has(permission)


def scope_for(principal: Principal, service_permissions: frozenset[str]) -> CallScope:
    return CallScope(
        user_id=principal.user_id,
        tenant_id=principal.tenant_id,
        caller=principal.permissions,
        service=service_permissions,
    )


def allowed_tools(scope: CallScope) -> tuple[str, ...]:
    """Tools this request may use, sorted so the payload is stable for tests and clients."""
    return tuple(sorted(tool for tool in TOOL_PERMISSIONS if scope.tool_allowed(tool)))
