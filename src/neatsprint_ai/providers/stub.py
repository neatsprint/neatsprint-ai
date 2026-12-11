"""Deterministic provider for development, tests and CI (`P3-T01`).

It never leaves the process, so it is also the only provider that is safe to use before the
vendor and its data-processing terms are approved. Answers are obviously synthetic: the point is
to exercise scrubbing, quotas, audit and the UI, not to produce useful prose.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from neatsprint_ai.providers.base import ChatMessage, Completion, estimate_tokens

STUB_PREFIX = "[stub] "


class StubProvider:
    name = "stub"
    model = "stub-1"

    async def complete(
        self, messages: list[ChatMessage], *, max_tokens: int
    ) -> Completion:
        question = next(
            (message.content for message in reversed(messages) if message.role == "user"),
            "",
        )
        prompt_tokens = sum(estimate_tokens(message.content) for message in messages)
        # The rendered prompt starts with a `[prompt id vN]` marker; echo the body line so the
        # reply is recognisably related to what was asked.
        lines = [line.strip() for line in question.splitlines() if line.strip()]
        body = lines[-1] if lines else "no question"
        text = (
            f"{STUB_PREFIX}no model is configured, so this is an echo of your question: "
            f"{body[:200]}"
        )
        return Completion(
            text=text[: max_tokens * 4],
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=estimate_tokens(text),
        )

    async def stream(
        self, messages: list[ChatMessage], *, max_tokens: int
    ) -> AsyncIterator[str]:
        """Stream the stub answer word by word, so SSE plumbing is exercised without a vendor."""
        completion = await self.complete(messages, max_tokens=max_tokens)
        words = completion.text.split(" ")
        for index, word in enumerate(words):
            yield word if index == 0 else f" {word}"