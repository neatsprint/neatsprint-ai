"""Provider adapter and registry (`P3-T01`, ADR-042)."""

from __future__ import annotations

import pytest

from neatsprint_ai.providers.base import ChatMessage, ProviderError, estimate_tokens
from neatsprint_ai.providers.registry import build_provider
from neatsprint_ai.providers.stub import STUB_PREFIX
from neatsprint_ai.settings import Settings


async def _ask(provider: object) -> str:
    completion = await provider.complete(  # type: ignore[attr-defined]
        [
            ChatMessage(role="system", content="be brief"),
            ChatMessage(role="user", content="How many items are in review?"),
        ],
        max_tokens=100,
    )
    return completion.text


async def test_stub_is_deterministic_and_echoes_the_question() -> None:
    provider = build_provider(Settings(llm_provider="stub"))
    first = await _ask(provider)
    second = await _ask(provider)
    assert first == second
    assert first.startswith(STUB_PREFIX)
    assert "How many items are in review?" in first


async def test_stub_reports_usage_so_quotas_work_offline() -> None:
    provider = build_provider(Settings(llm_provider="stub"))
    completion = await provider.complete(
        [ChatMessage(role="user", content="hello world")], max_tokens=10
    )
    assert completion.prompt_tokens >= 1
    assert completion.completion_tokens >= 1
    assert completion.model == "stub-1"


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ProviderError) as caught:
        build_provider(Settings(llm_provider="mystery"))
    assert caught.value.code == "provider_unknown"


def test_cloud_provider_without_a_key_is_not_configured() -> None:
    with pytest.raises(ProviderError) as caught:
        build_provider(Settings(llm_provider="openai", openai_api_key=None))
    assert caught.value.code == "provider_not_configured"
    assert "OPENAI_API_KEY" in caught.value.detail


def test_training_on_tenant_data_is_refused_outright() -> None:
    with pytest.raises(ProviderError) as caught:
        build_provider(
            Settings(llm_provider="anthropic", anthropic_api_key="k", llm_allow_training=True)
        )
    assert caught.value.code == "provider_terms_rejected"


def test_a_keyed_provider_says_plainly_that_the_client_is_not_built() -> None:
    with pytest.raises(ProviderError) as caught:
        build_provider(Settings(llm_provider="gemini", gemini_api_key="k"))
    assert caught.value.code == "provider_not_implemented"


def test_token_estimate_is_never_zero() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("a" * 8) == 2
