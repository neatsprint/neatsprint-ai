"""AI service settings (ADR-042).

Every knob that can spend money, leak data or disable the feature lives here so the deployment
can be locked down without a code change.
"""

from __future__ import annotations

from neatsprint_lib.settings import ServiceSettings


class Settings(ServiceSettings):
    service_name: str = "ai"
    api_prefix: str = "ai"

    # Service-to-service identity for tool calls (P3-T04).
    bootstrap_token: str | None = None
    service_token: str | None = None

    # Provider adapter (P3-T01). `stub` is deterministic, needs no key and never leaves the
    # platform, so local development and CI exercise the full pipeline without a vendor.
    llm_provider: str = "stub"
    llm_model: str | None = None
    llm_timeout_seconds: float = 30.0
    llm_max_output_tokens: int = 800
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    gemini_api_key: str | None = None

    # Zero-retention is a hard rule (`SECURITY.md`): providers must not train on our data.
    # A cloud provider is only used when this stays True and the deployment accepted the terms.
    llm_allow_training: bool = False

    # USD per million tokens, used for audit and quota accounting (P3-T11). The stub is free;
    # the deployment sets real prices when a provider is chosen.
    llm_price_input_per_mtok: float = 0.0
    llm_price_output_per_mtok: float = 0.0

    # Kill switch and quotas (P3-T11). `AI_ENABLED=false` turns the whole service into 503 for
    # every non-admin route, globally, without touching a tenant row.
    ai_enabled: bool = True
    ai_daily_requests_per_user: int = 100
    ai_monthly_tokens_per_tenant: int = 2_000_000
    ai_max_prompt_chars: int = 8000

    # Audit (P3-T09). Entries are append-only; retention is a policy, not a delete job.
    ai_audit_retention_days: int = 365
    ai_audit_page_size: int = 50

    # The AI service account's own permissions (P3-T04). A tool needs the intersection of these
    # and the caller's permissions, so leaving one out here disables that capability everywhere.
    # `report:productivity:view` is deliberately absent until reports expose an internal route.
    ai_service_permissions: str = (
        "ai:use,task:item:view,team:team:view,work:log:view_own,chat:channel:view"
    )

    @property
    def service_permission_set(self) -> frozenset[str]:
        return frozenset(
            code.strip() for code in self.ai_service_permissions.split(",") if code.strip()
        )

    # Embeddings and retrieval (P3-T02/T03).
    embedding_provider: str = "stub"
    embedding_dimension: int = 384
    embedding_chunk_chars: int = 900
    embedding_chunk_overlap: int = 120
    ai_search_limit: int = 8
    ai_search_min_score: float = 0.15
    # Sources the library accepts; a document from anywhere else is refused, so a caller cannot
    # invent a source that skips a permission check.
    ai_document_sources: str = "task.item,task.comment,worklog.entry,chat.message"

    @property
    def document_source_set(self) -> frozenset[str]:
        return frozenset(
            source.strip() for source in self.ai_document_sources.split(",") if source.strip()
        )


settings = Settings()
