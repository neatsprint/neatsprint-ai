"""Server-sent events for `POST /ai/ask/stream` (`P3-T05`).

Wire format is deliberately boring: named events carrying one JSON object. Clients can ignore
event names and only read `data`, and a dropped connection never leaves a half-written frame
because each event is a single `write`.
"""

from __future__ import annotations

import json
from typing import Any

SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    # Traefik honours this and stops buffering, so tokens reach the client as they arrive.
    "X-Accel-Buffering": "no",
}


def event(name: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, separators=(",", ":"), default=str)
    return f"event: {name}\ndata: {payload}\n\n"


def token(text: str) -> str:
    return event("token", {"text": text})


def meta(**fields: Any) -> str:
    return event("meta", dict(fields))


def done(payload: dict[str, Any]) -> str:
    return event("done", payload)


def error(code: str, detail: str) -> str:
    return event("error", {"code": code, "detail": detail})
