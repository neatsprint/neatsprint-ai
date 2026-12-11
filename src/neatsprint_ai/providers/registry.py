"""Provider selection (`P3-T01`, ADR-042).

The deployment names a provider in ``LLM_PROVIDER``; the registry decides whether that provider
is usable and refuses loudly when it is not. A key that is missing must never fall back to
another vendor silently — that would send a tenant's data somewhere nobody approved.
"""

from __future__ import annotations

from neatsprint_ai.providers.base import Provider, ProviderError
from neatsprint_ai.providers.stub import StubProvider
from neatsprint_ai.settings import Settings

SUPPORTED = ("stub", "openai", "anthropic", "gemini")

# Which settings field holds each provider's credential.
_KEY_FIELDS = {
    "openai": "openai_api_key",
    "anthropic": "anthropic_api_key",
    "gemini": "gemini_api_key",
}


def provider_names() -> tuple[str, ...]:
    return SUPPORTED


def build_provider(settings: Settings) -> Provider:
    """Return the configured provider or raise ``provider_not_configured``.

    Cloud clients are intentionally absent until a vendor is chosen and its zero-retention terms
    are accepted (ADR-042, decision 1). Asking for one now fails clearly instead of degrades.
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
    raise ProviderError(
        "provider_not_implemented",
        f"The {name} client is not built yet; it lands with the vendor decision (ADR-042).",
    )
