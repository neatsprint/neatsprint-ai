"""Writing a confirmed draft (`P3-T07`).

The AI never writes. It drafts; the user confirms; and the write is made with the **caller's own
token**, so the task service applies its own permission check and audit to the create. A bug in
this service cannot create an item the caller could not have created by hand.
"""

from __future__ import annotations

from typing import Any

import httpx
from neatsprint_lib.errors import ApiError

from neatsprint_ai.settings import Settings

CREATE_ITEM_PATH = "/api/v1/tasks/backlog"


async def create_item(
    settings: Settings,
    *,
    caller_token: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    if not caller_token:
        raise ApiError(401, "unauthorised", "A confirmed draft needs your own sign-in.")
    try:
        async with httpx.AsyncClient(timeout=settings.ai_service_http_timeout_seconds) as client:
            response = await client.post(
                f"{settings.task_internal_url}{CREATE_ITEM_PATH}",
                json=payload,
                headers={
                    "Authorization": f"Bearer {caller_token}",
                    "X-Request-ID": "ai-draft-confirm",
                },
            )
    except httpx.HTTPError as exc:
        raise ApiError(
            503, "dependency_unavailable", "The backlog could not be reached right now."
        ) from exc

    if response.status_code >= 400:
        raise _upstream_error(response)
    body = response.json()
    data = body.get("data") if isinstance(body, dict) else None
    return data if isinstance(data, dict) else {"raw": body}


def _upstream_error(response: httpx.Response) -> ApiError:
    """Surface the task service's own problem code, so the UI can explain the refusal."""
    code = "dependency_error"
    detail = "The backlog rejected the draft."
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        if isinstance(body.get("code"), str):
            code = body["code"]
        if isinstance(body.get("detail"), str):
            detail = body["detail"]
    # 403/422/409 are about the caller's rights or input; anything else is an upstream failure.
    status = response.status_code if response.status_code < 500 else 503
    return ApiError(status, code, detail)
