"""Provider-agnostic chat completion contract (`P3-T01`).

The adapter exists so the platform never depends on one vendor: the service asks for a
``Completion`` and the deployment decides which provider answers. Cloud providers are added as
their keys and terms are approved (ADR-042); until then ``stub`` keeps the whole pipeline —
scrubbing, quotas, audit — exercisable offline.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, Protocol

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class Completion:
    """What a provider returns, already normalised across vendors."""

    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int


class ProviderError(Exception):
    """A provider failed or is not usable; rendered as a 503 by the router."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


class Provider(Protocol):
    """Minimal contract every provider implements."""

    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    async def complete(
        self, messages: list[ChatMessage], *, max_tokens: int
    ) -> Completion: ...


class StreamingProvider(Protocol):
    """A provider that can also deliver the answer incrementally (`P3-T05` SSE)."""

    @property
    def name(self) -> str: ...

    @property
    def model(self) -> str: ...

    def stream(
        self, messages: list[ChatMessage], *, max_tokens: int
    ) -> AsyncIterator[str]: ...


def estimate_tokens(text: str) -> int:
    """Rough token count (4 characters per token).

    Used only for local accounting before a call; providers return exact counts. Predicting the
    cost of a request must not require a network round trip.
    """
    return max(1, (len(text) + 3) // 4)
