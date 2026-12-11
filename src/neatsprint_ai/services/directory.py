"""Display names for user ids in facts (`P3-T05` extension).

Worklog reports totals by user id; a person reading "user 01a24484… logged 1.25 hours" learns
nothing. IAM already exposes a batch lookup for internal callers, so the assistant asks it for
names and keeps the id as the fallback. E-mail addresses are deliberately unused: the name is what
belongs in an answer, and the scrubber would remove the rest anyway.
"""

from __future__ import annotations

import httpx

from neatsprint_ai.settings import Settings


async def resolve_names(
    settings: Settings, *, tenant_id: str, user_ids: list[str]
) -> dict[str, str]:
    """Map id → full name; an unavailable directory returns `{}` rather than failing the answer."""
    if not user_ids:
        return {}
    token = settings.service_token or settings.bootstrap_token
    if not token:
        return {}
    try:
        async with httpx.AsyncClient(timeout=settings.ai_service_http_timeout_seconds) as client:
            response = await client.post(
                f"{settings.iam_internal_url}/internal/users/lookup",
                json={"tenant_id": tenant_id, "user_ids": user_ids},
                headers={"X-Bootstrap-Token": token},
            )
    except httpx.HTTPError:
        return {}
    if response.status_code != 200:
        return {}
    payload = response.json()
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return {}
    names: dict[str, str] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("id") and row.get("full_name"):
            names[str(row["id"])] = str(row["full_name"])
    return names



