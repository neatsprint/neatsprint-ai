"""Ingestion and retrieval behaviour (`P3-T02`, `P3-T03`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID, uuid4

import pytest
from neatsprint_lib.auth import Principal
from neatsprint_lib.errors import ApiError

from neatsprint_ai.providers.embeddings import StubEmbedder
from neatsprint_ai.services.library import (
    allowed_permissions,
    delete_document,
    ingest_document,
    search_library,
)
from neatsprint_ai.services.library_store import ChunkDraft, DocumentDraft, Hit
from neatsprint_ai.services.scope import scope_for
from neatsprint_ai.settings import Settings

SERVICE = frozenset({"ai:use", "task:item:view", "team:team:view", "work:log:view_own"})


@dataclass
class FakeLibrary:
    documents: dict[tuple[str, UUID], tuple[UUID, str]] = field(default_factory=dict)
    drafts: list[DocumentDraft] = field(default_factory=list)
    chunks: dict[UUID, list[ChunkDraft]] = field(default_factory=dict)
    deleted: list[tuple[str, UUID]] = field(default_factory=list)
    embed_calls: int = 0
    last_permissions: frozenset[str] = frozenset()
    last_owner: str | None = None
    last_sources: frozenset[str] = frozenset()
    hits: list[Hit] = field(default_factory=list)
    marks: list[tuple[UUID, str]] = field(default_factory=list)

    async def find_document(
        self, tenant_id: UUID, source: str, source_id: UUID
    ) -> tuple[UUID, str] | None:
        return self.documents.get((source, source_id))

    async def upsert_document(self, draft: DocumentDraft) -> UUID:
        document_id = uuid4()
        self.documents[(draft.source, draft.source_id)] = (document_id, draft.content_hash)
        self.drafts.append(draft)
        return document_id

    async def replace_chunks(
        self, *, tenant_id: UUID, document_id: UUID, chunks: list[ChunkDraft]
    ) -> None:
        self.embed_calls += 1
        self.chunks[document_id] = list(chunks)

    async def mark_embedded(self, document_id: UUID, model: str) -> None:
        self.marks.append((document_id, model))

    async def delete_document(
        self, tenant_id: UUID, source: str, source_id: UUID
    ) -> bool:
        self.deleted.append((source, source_id))
        return self.documents.pop((source, source_id), None) is not None

    async def search(
        self,
        *,
        tenant_id: UUID,
        permissions: frozenset[str],
        embedding: list[float],
        limit: int,
        min_score: float,
        sources: frozenset[str],
        owner_id: object,
    ) -> list[Hit]:
        self.last_permissions = permissions
        self.last_sources = sources
        self.last_owner = str(owner_id)
        return self.hits


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "embedding_chunk_chars": 200,
        "embedding_chunk_overlap": 40,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def _scope(*permissions: str, service: frozenset[str] = SERVICE) -> object:
    principal = Principal(
        user_id=uuid4(),
        tenant_id=uuid4(),
        session_id=None,
        roles=("MEMBER",),
        permissions=frozenset(permissions),
        jti="test",
    )
    return scope_for(principal, service)


async def _ingest(store: FakeLibrary, content: str, **overrides: object):
    values: dict[str, object] = {
        "source": "task.item",
        "source_id": uuid4(),
        "content": content,
        "required_permission": "task:item:view",
        "title": "AUTH-12",
    }
    values.update(overrides)
    return await ingest_document(
        store=store,
        embedder=StubEmbedder(dimension=32),
        settings=_settings(),
        tenant_id=uuid4(),
        **values,  # type: ignore[arg-type]
    )


async def test_ingesting_scrubs_stores_and_embeds() -> None:
    store = FakeLibrary()
    outcome = await _ingest(store, "AUTH-12 blocked. Contact mia.chen@acme-labs.com.")

    assert outcome.changed is True
    assert outcome.chunks == 1
    assert outcome.redactions == 1
    assert "[email]" in store.drafts[0].content
    assert store.drafts[0].required_permission == "task:item:view"
    assert store.chunks[outcome.document_id][0].model == "stub-embed-1"


async def test_unchanged_content_is_not_re_embedded() -> None:
    store = FakeLibrary()
    same = uuid4()
    first = await _ingest(store, "AUTH-12 is blocked.", source_id=same)
    second = await _ingest(store, "AUTH-12 is blocked.", source_id=same)

    assert first.changed is True
    assert second.changed is False
    assert store.embed_calls == 1


async def test_changed_content_replaces_the_chunks() -> None:
    store = FakeLibrary()
    await _ingest(store, "AUTH-12 is blocked.")
    await _ingest(store, "AUTH-12 is blocked on the identity provider.")
    assert store.embed_calls == 2


async def test_long_content_is_chunked() -> None:
    store = FakeLibrary()
    outcome = await _ingest(store, " ".join(f"word{index}" for index in range(600)))
    assert outcome.chunks > 1
    assert len(store.chunks[outcome.document_id]) == outcome.chunks


async def test_unknown_sources_are_refused() -> None:
    with pytest.raises(ApiError) as caught:
        await _ingest(FakeLibrary(), "text", source="secrets.vault")
    assert caught.value.code == "unknown_source"


async def test_empty_content_is_refused() -> None:
    with pytest.raises(ApiError) as caught:
        await _ingest(FakeLibrary(), "   ")
    assert caught.value.code == "document_empty"


async def test_a_document_must_name_its_permission() -> None:
    with pytest.raises(ApiError) as caught:
        await _ingest(FakeLibrary(), "text", required_permission="  ")
    assert caught.value.code == "permission_required"


async def test_deleting_purges_the_document() -> None:
    store = FakeLibrary()
    await _ingest(store, "AUTH-12 is blocked.")
    removed = await delete_document(
        store=store,
        tenant_id=uuid4(),
        source="task.item",
        source_id=store.drafts[0].source_id,
        settings=_settings(),
    )
    assert removed is True
    assert store.deleted


async def test_search_passes_only_the_intersection_of_permissions() -> None:
    store = FakeLibrary()
    scope = _scope("task:item:view", "work:log:view_team", "ai:use")
    await search_library(
        store=store,
        embedder=StubEmbedder(dimension=32),
        scope=scope,  # type: ignore[arg-type]
        query="blocked items",
        settings=_settings(),
    )
    # The service account has task:item:view but not work:log:view_team.
    assert store.last_permissions == frozenset({"task:item:view", "ai:use"})
    assert allowed_permissions(scope) == store.last_permissions  # type: ignore[arg-type]


async def test_search_never_runs_without_a_shared_permission() -> None:
    store = FakeLibrary()
    outcome = await search_library(
        store=store,
        embedder=StubEmbedder(dimension=32),
        scope=_scope("report:productivity:view"),  # type: ignore[arg-type]
        query="anything",
        settings=_settings(),
    )
    assert outcome.hits == ()
    assert store.last_permissions == frozenset()


async def test_search_rejects_an_empty_query_and_unknown_sources() -> None:
    store = FakeLibrary()
    with pytest.raises(ApiError) as blank:
        await search_library(
            store=store,
            embedder=StubEmbedder(dimension=32),
            scope=_scope("task:item:view"),  # type: ignore[arg-type]
            query="   ",
            settings=_settings(),
        )
    assert blank.value.code == "question_required"

    with pytest.raises(ApiError) as unknown:
        await search_library(
            store=store,
            embedder=StubEmbedder(dimension=32),
            scope=_scope("task:item:view"),  # type: ignore[arg-type]
            query="text",
            settings=_settings(),
            sources=frozenset({"secrets.vault"}),
        )
    assert unknown.value.code == "unknown_source"


async def test_search_returns_citations() -> None:
    hit = Hit(
        document_id=uuid4(),
        source="task.item",
        source_id=uuid4(),
        title="AUTH-12",
        snippet="blocked on the identity provider",
        score=0.82,
        permission="task:item:view",
        project_id=uuid4(),
    )
    store = FakeLibrary(hits=[hit])
    outcome = await search_library(
        store=store,
        embedder=StubEmbedder(dimension=32),
        scope=_scope("task:item:view"),  # type: ignore[arg-type]
        query="what is blocked?",
        settings=_settings(),
    )
    payload = outcome.payload()
    assert payload["results"][0]["source_id"] == str(hit.source_id)
    assert payload["results"][0]["score"] == 0.82
    assert "task:item:view" in payload["permissions"]  # type: ignore[operator]


async def test_search_is_scoped_to_the_caller_for_personal_documents() -> None:
    store = FakeLibrary()
    scope = _scope("task:item:view")
    await search_library(
        store=store,
        embedder=StubEmbedder(dimension=32),
        scope=scope,  # type: ignore[arg-type]
        query="what did I do",
        settings=_settings(),
    )
    assert store.last_owner == str(scope.user_id)  # type: ignore[attr-defined]