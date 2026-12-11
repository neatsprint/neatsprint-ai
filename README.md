# neatsprint-ai

AI service for NeatSprint: a permission-mirroring assistant that answers questions over the data
the *caller* may see, with every prompt and answer audited.

Status: **P3 core value** (`P3-T01`–`T07`, `T09`–`T11`): grounded answers with citations and SSE
streaming, work summaries, standup drafts, and confirmation-gated backlog drafts.

## Guarantees

| Guarantee | Where |
| :--- | :--- |
| The AI never exceeds the caller's permissions (intersection with the service account) | `services/scope.py` |
| One audit row per request: prompt, sources, tools, response, model, tokens, cost, latency | `services/store.py`, `db/models.py` |
| The audit table is append-only (a trigger rejects `UPDATE`/`DELETE`) | `migrations/versions/ai0001_*` |
| PII and secrets are redacted before the prompt leaves the process and before the answer is stored | `services/pii.py` |
| Daily request and monthly token caps are enforced *before* spending | `services/quota.py` |
| Global and per-tenant kill switches; a disabled workspace explains itself | `settings.ai_enabled`, `ai_tenant_state` |
| Providers are swappable and zero-retention only; no silent vendor fallback | `providers/` |
| Retrieval returns only documents whose permission the caller and service both hold | `services/library.py`, `services/library_store.py` |
| Ingestion is idempotent by content hash and deletes purge embeddings immediately | `services/library.py` |

## Endpoints (`/api/v1/ai`)

| Method | Path | Permission | Purpose |
| :--- | :--- | :--- | :--- |
| `POST` | `/ask` | `ai:use` + the prompt's own permission | Ask a question; writes one audit row |
| `POST` | `/search` | `ai:use` | Vector search over indexed text, permission-filtered |
| `POST` | `/ask/stream` | `ai:use` | The same answer as server-sent events |
| `POST` | `/summaries/work` | `work:log:view_own` | Summary of my own logged work |
| `POST` | `/summaries/standup` | `work:log:view_own` | My daily scrum draft |
| `POST` | `/drafts/backlog-item` | `task:item:create` | Draft an item; nothing is written |
| `GET` | `/actions/{id}` | `ai:use` | My own draft |
| `POST` | `/actions/{id}/confirm` | `task:item:create` | Create the item with my own token |
| `POST` | `/actions/{id}/discard` | `ai:use` | Drop my draft |
| `GET` | `/prompts` | `ai:use` | Prompts this caller may use (no template text) |
| `GET` | `/usage` | `ai:use` | Today's requests/tokens and the workspace month |
| `GET` | `/audit` | `ai:audit:view` | Audit log, newest first, paged |
| `GET` | `/admin/state` | `core:tenant:update` | Workspace switch and any quota overrides |
| `POST` | `/admin/state` | `core:tenant:update` | Turn the assistant on/off with a reason |

Internal (mounted outside `/api/v1`, `X-Service-Token`, never exposed by the gateway):

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `POST` | `/internal/documents` | Index or re-index a permitted document |
| `DELETE` | `/internal/documents/{source}/{id}?tenant_id=…` | Purge a document and its chunks |

Errors are RFC 7807 problem details with a stable `code`: `ai_disabled`, `ai_quota_exceeded`,
`ai_scope_denied`, `prompt_unknown`, `question_required`, `question_too_long`, `unknown_source`,
`document_empty`, `permission_required`, `provider_not_configured`, `provider_terms_rejected`,
`provider_not_implemented`.

## Providers

`LLM_PROVIDER` selects the adapter:

- `stub` (default) — deterministic, in-process, free. Used by local development, tests and CI, and
  the only safe choice before a vendor's terms are accepted.
- `openai`, `anthropic`, `gemini` — accepted names; a request fails with
  `provider_not_configured` until the matching `*_API_KEY` is set, and with
  `provider_not_implemented` until the client is built (ADR-042, decision 1).

`LLM_ALLOW_TRAINING` must stay `false`. Setting it to `true` makes the service refuse to build a
cloud provider: the platform only accepts zero-retention terms.

## Quotas and cost

`AI_DAILY_REQUESTS_PER_USER` and `AI_MONTHLY_TOKENS_PER_TENANT` are the defaults; a tenant row in
`ai_tenant_state` can override both. Cost is `LLM_PRICE_INPUT_PER_MTOK` /
`LLM_PRICE_OUTPUT_PER_MTOK`, stored as integer micro-USD alongside the tokens, so a cost report is
a `SUM`, not a reconstruction.

## Retrieval (P3-T02/T03)

Embeddings live in `ai_documents` / `ai_chunks` with a pgvector HNSW cosine index.
Other services push text through the internal endpoints with the permission a reader needs;
`POST /ai/search` returns the best chunk per document whose `required_permission` is in the
caller ∩ service intersection. `EMBEDDING_PROVIDER=stub` hashes tokens into a fixed vector, so the
pipeline runs offline; changing provider means a re-embed and a new `embedding_dimension`.

## Local development

```bash
uv sync --all-extras
uv run pytest
uv run ruff check . && uv run mypy src
alembic upgrade head          # against DATABASE_URL
uv run uvicorn neatsprint_ai.main:app --port 8009
```

The full stack builds it as `neatsprint-ai` (host port 8009) and the gateway routes
`/api/v1/ai` to it.

## Design notes

- The answer pipeline is a plain function over a `Provider` and an `AiStore` protocol
  (`services/orchestrator.py`), so the ordering guarantees are unit-tested without HTTP or SQL.
- Tool access is a table, not a prompt: `TOOL_PERMISSIONS` maps a tool to the permission it needs,
  and `CallScope.has` requires both sides to hold it.
- Redaction runs on every supplied variable, not just the question, so a future summary prompt
  cannot bypass it.

## Licence

AGPL-3.0-or-later.
