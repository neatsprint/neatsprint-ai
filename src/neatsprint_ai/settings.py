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
    # Base URL for `openai-compatible` (OpenAI, Azure, DeepSeek, vLLM, the development endpoint).
    llm_base_url: str | None = None
    llm_temperature: float = 0.2
    llm_user_agent: str = "neatsprint-ai"
    # Send `x-opencode-session` (documented by OpenCode Go; ignored by other vendors) so the
    # development endpoint can route and cache per conversation.
    llm_send_session_header: bool = True
    llm_timeout_seconds: float = 30.0
    llm_max_output_tokens: int = 1600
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

    # Retrieval grounding for answers (P3-T05).
    ai_context_limit: int = 5
    ai_context_chars: int = 1200

    # Cross-service reads used by summaries and drafts (P3-T06/T07).
    worklog_internal_url: str = "http://neatsprint-worklog:8000"
    task_internal_url: str = "http://neatsprint-task:8000"
    iam_internal_url: str = "http://neatsprint-iam:8000"
    ai_service_http_timeout_seconds: float = 5.0
    ai_summary_max_entries: int = 200
    ai_draft_ttl_minutes: int = 60

    # The AI service account's own permissions (P3-T04). A tool needs the intersection of these
    # and the caller's permissions, so leaving one out here disables that capability everywhere.
    # `report:productivity:view` is deliberately absent until reports expose an internal route.
    ai_service_permissions: str = (
        "ai:use,task:item:view,task:item:create,task:project:view,task:sprint:view,team:team:view,work:log:view_own,work:log:view_team,chat:channel:view"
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
    ai_document_sources: str = (
        "task.item,task.comment,task.project,task.sprint,worklog.entry,team.team,chat.message"
    )

    @property
    def document_source_set(self) -> frozenset[str]:
        return frozenset(
            source.strip() for source in self.ai_document_sources.split(",") if source.strip()
        )


settings = Settings()
