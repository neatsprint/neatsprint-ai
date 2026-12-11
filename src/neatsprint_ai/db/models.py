"""AI service models (`P3-T09`, `P3-T11`, ADR-042).

Three tables, each with one job: the append-only audit trail, the usage ledger that quotas and
cost reports read, and the per-tenant switch that lets an admin turn the assistant off without a
deployment.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime

from neatsprint_lib.db import Base, TenantMixin, TimestampMixin
from neatsprint_lib.ids import new_id
from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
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
