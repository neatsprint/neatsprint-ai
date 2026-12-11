"""Provider selection (`P3-T01`, ADR-042, ADR-044).

The deployment names a provider in ``LLM_PROVIDER``; the registry decides whether that provider is
usable and refuses loudly when it is not. A key that is missing must never fall back to another
vendor silently — that would send a tenant's data somewhere nobody approved.

`openai-compatible` is the general cloud shape: base URL, model and key are configuration, so
OpenAI, Azure, DeepSeek, a local server or the development endpoint are the same client.
"""

from __future__ import annotations

from dataclasses import replace

from neatsprint_ai.providers.base import Provider, ProviderError
from neatsprint_ai.providers.openai_compatible import OpenAiCompatibleProvider
from neatsprint_ai.providers.stub import StubProvider
from neatsprint_ai.settings import Settings

SUPPORTED = ("stub", "openai-compatible", "openai", "anthropic", "gemini")

# Providers that speak the OpenAI wire format and only need a base URL.
_OPENAI_SHAPED = {
    "openai-compatible": None,
    "openai": "https://api.openai.com/v1",
}

_KEY_FIELDS = {
    "openai": "openai_api_key",
    "openai-compatible": "openai_api_key",
    "anthropic": "anthropic_api_key",
    "gemini": "gemini_api_key",
}


def with_session(provider: Provider, session_id: str) -> Provider:
    """Return the provider with a per-conversation session id, when it supports one."""
    if isinstance(provider, OpenAiCompatibleProvider) and provider.session_id != session_id:
        return replace(provider, session_id=session_id)
    return provider


def provider_names() -> tuple[str, ...]:
    return SUPPORTED


def build_provider(settings: Settings) -> Provider:
    """Return the configured provider or raise a clear `ProviderError`.

    Native Anthropic and Gemini clients are intentionally absent until a vendor is chosen and its
    zero-retention terms are accepted (ADR-042); asking for one fails instead of degrading.
    """
    name = (settings.llm_provider or "stub").strip().lower()
    if name not in SUPPORTED:
        raise ProviderError(
            "provider_unknown",
            f"LLM_PROVIDER '{name}' is not one of: {', '.join(SUPPORTED)}.",
        )
    if name == "stub":
        return StubProvider()

    field = _KEY_FIELDS[name]
    if not getattr(settings, field):
        raise ProviderError(
            "provider_not_configured",
            f"LLM_PROVIDER is '{name}' but {field.upper()} is not set.",
        )
    if settings.llm_allow_training:
        raise ProviderError(
            "provider_terms_rejected",
            "LLM_ALLOW_TRAINING must stay false: the platform only uses zero-retention providers.",
        )

    base_url = settings.llm_base_url or _OPENAI_SHAPED.get(name)
    if name in _OPENAI_SHAPED:
        if not base_url:
            raise ProviderError(
                "provider_not_configured",
                f"LLM_PROVIDER is '{name}' but LLM_BASE_URL is not set.",
            )
        if not settings.llm_model:
            raise ProviderError(
                "provider_not_configured",
                "LLM_MODEL is required for a hosted provider.",
            )
        return OpenAiCompatibleProvider(
            name=name,
            base_url=base_url,
            api_key=str(getattr(settings, field)),
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            user_agent=settings.llm_user_agent,
        )

    raise ProviderError(
        "provider_not_implemented",
        f"The native {name} client is not built; use `openai-compatible` (ADR-044).",
    )
