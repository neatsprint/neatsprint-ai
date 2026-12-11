"""AI service models (`P3-T09`, `P3-T11`, ADR-042).

Three tables, each with one job: the append-only audit trail, the usage ledger that quotas and
cost reports read, and the per-tenant switch that lets an admin turn the assistant off without a
deployment.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from neatsprint_lib.db import Base, TenantMixin, TimestampMixin
from neatsprint_lib.ids import new_id
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

AUDIT_STATUSES = ("OK", "FAILED", "REFUSED")


class AiAuditEntry(Base, TenantMixin, TimestampMixin):
    """One prompt, its sources and its answer (FR-AI-06).

    Rows are never updated or deleted by the service: a database trigger rejects both, so the
    trail stays append-only even if a bug tries (NFR-SEC-05).
    """

    __tablename__ = "ai_audit_entries"

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=new_id
    )
    user_id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    request_id: Mapped[str | None] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(40), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="OK")
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    response: Mapped[str] = mapped_column(Text, nullable=False, default="")
    sources: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    tools: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_micros: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    redactions: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class AiUsageDaily(Base, TenantMixin, TimestampMixin):
    """Requests, tokens and cost per tenant, per user, per UTC day."""

    __tablename__ = "ai_usage_daily"
    __table_args__ = (
        UniqueConstraint("tenant_id", "user_id", "day", name="uq_ai_usage_daily_user_day"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=new_id
    )
    user_id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    day: Mapped[date] = mapped_column(Date, nullable=False)
    requests: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    prompt_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    completion_tokens: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    cost_micros: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)


class AiTenantState(Base, TenantMixin, TimestampMixin):
    """Per-tenant switch and quota overrides (absent row means enabled, defaults in force)."""

    __tablename__ = "ai_tenant_state"
    __table_args__ = (
        UniqueConstraint("tenant_id", name="uq_ai_tenant_state_tenant"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=new_id
    )
    enabled: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default="true"
    )
    daily_requests: Mapped[int | None] = mapped_column(Integer)
    monthly_tokens: Mapped[int | None] = mapped_column(BigInteger)
    updated_by: Mapped[uuid.UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    disabled_reason: Mapped[str | None] = mapped_column(Text)
    disabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AiDocument(Base, TenantMixin, TimestampMixin):
    """A permitted unit of text that may be retrieved (`P3-T02`).

    `required_permission` is the single right a reader needs to see this document. Retrieval
    filters on the intersection of the caller's and the service's permissions, so a document is
    only ever reachable by someone who could open the underlying item in the product.
    """

    __tablename__ = "ai_documents"
    __table_args__ = (
        UniqueConstraint(
            "tenant_id", "source", "source_id", name="uq_ai_documents_source"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=new_id
    )
    source: Mapped[str] = mapped_column(String(40), nullable=False)
    source_id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    project_id: Mapped[uuid.UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    owner_id: Mapped[uuid.UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    title: Mapped[str] = mapped_column(String(300), nullable=False, default="")
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    required_permission: Mapped[str] = mapped_column(String(64), nullable=False)
    embedding_model: Mapped[str | None] = mapped_column(String(64))
    embedded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AiChunk(Base, TenantMixin, TimestampMixin):
    """One embedded slice of a document; the unit vector search returns."""

    __tablename__ = "ai_chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "index", name="uq_ai_chunks_document_index"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=new_id
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey("ai_documents.id", name="fk_ai_chunks_document_id_ai_documents"),
        nullable=False,
    )
    index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(384), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(64), nullable=False)


class AiAction(Base, TenantMixin, TimestampMixin):
    """A draft the assistant produced and the user has not yet accepted (`P3-T07`).

    The AI never writes. A draft is stored here with an expiry, and only its creator can confirm
    it; the write itself is made with the creator's own token, so the target service still applies
    its own permission check.
    """

    __tablename__ = "ai_actions"

    id: Mapped[uuid.UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=new_id
    )
    user_id: Mapped[uuid.UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    kind: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="DRAFT")
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    audit_id: Mapped[uuid.UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))