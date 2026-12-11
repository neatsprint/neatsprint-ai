"""OpenAI-compatible chat client (ADR-044, `P3-T05`).

Every mainstream vendor ships this shape — OpenAI, Azure OpenAI, DeepSeek, Groq, Together, a local
vLLM/Ollama server — and so does OpenCode Go for development. One client plus `LLM_BASE_URL`,
`LLM_MODEL` and a key therefore covers all of them, which is what keeps the vendor a configuration
value rather than a rewrite.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx

from neatsprint_ai.providers.base import (
    ChatMessage,
    Completion,
    ProviderError,
    estimate_tokens,
)

# Roles the wire format accepts.
ROLE_KEYS = {"system": "system", "user": "user", "assistant": "assistant"}


@dataclass(frozen=True, slots=True)
class OpenAiCompatibleProvider:
    name: str
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float = 30.0
    temperature: float = 0.2
    user_agent: str = "neatsprint-ai"
    # Stable id per conversation; OpenCode Go documents it for routing and prompt caching and
    # other OpenAI-compatible vendors ignore it.
    session_id: str = ""

    def _url(self) -> str:
        return f"{self.base_url.rstrip('/')}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": self.user_agent,
        }
        if self.session_id:
            headers["x-opencode-session"] = self.session_id
        return headers

    def _body(
        self, messages: list[ChatMessage], *, max_tokens: int, stream: bool
    ) -> dict[str, object]:
        body: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": ROLE_KEYS[message.role], "content": message.content}
                for message in messages
            ],
            "max_tokens": max_tokens,
            "temperature": self.temperature,
        }
        if stream:
            body["stream"] = True
            # Ask for usage on the final chunk; providers that ignore it fall back to estimates.
            body["stream_options"] = {"include_usage": True}
        return body

    async def complete(
        self, messages: list[ChatMessage], *, max_tokens: int
    ) -> Completion:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.post(
                    self._url(),
                    headers=self._headers(),
                    json=self._body(messages, max_tokens=max_tokens, stream=False),
                )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "provider_timeout", "The AI provider did not answer in time."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "provider_unavailable", "The AI provider could not be reached."
            ) from exc

        if response.status_code >= 400:
            raise _error(response)

        payload = response.json()
        try:
            text = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                "provider_bad_response", "The AI provider returned an unreadable answer."
            ) from exc
        usage = payload.get("usage") or {}
        return Completion(
            text=text,
            model=str(payload.get("model") or self.model),
            prompt_tokens=int(usage.get("prompt_tokens") or estimate_tokens(
                "".join(message.content for message in messages)
            )),
            completion_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
        )

    async def stream(
        self, messages: list[ChatMessage], *, max_tokens: int
    ) -> AsyncIterator[str]:
        """Yield answer text as it arrives; the caller keeps the full text for the audit row."""
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                async with client.stream(
                    "POST",
                    self._url(),
                    headers=self._headers(),
                    json=self._body(messages, max_tokens=max_tokens, stream=True),
                ) as response:
                    if response.status_code >= 400:
                        await response.aread()
                        raise _error(response)
                    async for line in response.aiter_lines():
                        chunk = _delta(line)
                        if chunk:
                            yield chunk
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "provider_timeout", "The AI provider did not answer in time."
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "provider_unavailable", "The AI provider could not be reached."
            ) from exc


def _delta(line: str) -> str:
    """Extract the text delta from one SSE line (`data: {...}`); ignore keep-alives and `[DONE]`."""
    text = line.strip()
    if not text.startswith("data:"):
        return ""
    data = text[len("data:") :].strip()
    if not data or data == "[DONE]":
        return ""
    import json

    try:
        payload = json.loads(data)
    except ValueError:
        return ""
    choices = payload.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return content if isinstance(content, str) else ""


def _error(response: httpx.Response) -> ProviderError:
    """A provider error that never leaks the key or the whole prompt."""
    detail = "The AI provider rejected the request."
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            detail = f"{detail} {error['message'][:200]}"
    return ProviderError("provider_error", f"{detail} (status {response.status_code})")
