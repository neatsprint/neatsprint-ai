"""AI audit, usage ledger and per-tenant switch (P3-T09, P3-T11).

Revision ID: ai0001
Revises:
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "ai0001"
down_revision = None
branch_labels = None
depends_on = None

POLICY = (
    "(nullif(current_setting('app.tenant_id', true), '') IS NULL OR "
    "tenant_id = nullif(current_setting('app.tenant_id', true), '')::uuid)"
)

TABLES = ("ai_audit_entries", "ai_usage_daily", "ai_tenant_state")

APPEND_ONLY = """
CREATE OR REPLACE FUNCTION ai_audit_append_only() RETURNS trigger AS $$
BEGIN
    RAISE EXCEPTION 'ai_audit_entries is append-only';
END;
$$ LANGUAGE plpgsql;
"""


def upgrade() -> None:
    op.create_table(
        "ai_audit_entries",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("request_id", sa.String(length=64), nullable=True),
        sa.Column("action", sa.String(length=40), nullable=False),
        sa.Column("prompt_version", sa.String(length=16), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="OK"),
        sa.Column("provider", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=64), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("response", sa.Text(), nullable=False, server_default=""),
        sa.Column(
            "sources",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column(
            "tools",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_micros", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("redactions", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("updated_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_ai_audit_entries"),
        sa.CheckConstraint(
            "status IN ('OK','FAILED','REFUSED')", name="ck_ai_audit_entries_status"
        ),
    )
    op.create_index("ix_ai_audit_entries_tenant_id", "ai_audit_entries", ["tenant_id"])
    op.create_index(
        "ix_ai_audit_entries_tenant_created",
        "ai_audit_entries",
        ["tenant_id", sa.text("created_at DESC")],
    )
    op.create_index(
        "ix_ai_audit_entries_user", "ai_audit_entries", ["tenant_id", "user_id"]
    )

    op.create_table(
        "ai_usage_daily",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("day", sa.Date(), nullable=False),
        sa.Column("requests", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("prompt_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("cost_micros", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("updated_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_ai_usage_daily"),
        sa.UniqueConstraint(
            "tenant_id", "user_id", "day", name="uq_ai_usage_daily_user_day"
        ),
    )
    op.create_index("ix_ai_usage_daily_tenant_id", "ai_usage_daily", ["tenant_id"])
    op.create_index("ix_ai_usage_daily_tenant_day", "ai_usage_daily", ["tenant_id", "day"])

    op.create_table(
        "ai_tenant_state",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default="true"),
        sa.Column("daily_requests", sa.Integer(), nullable=True),
        sa.Column("monthly_tokens", sa.BigInteger(), nullable=True),
        sa.Column("updated_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("disabled_reason", sa.Text(), nullable=True),
        sa.Column("disabled_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_ai_tenant_state"),
        sa.UniqueConstraint("tenant_id", name="uq_ai_tenant_state_tenant"),
    )
    op.create_index("ix_ai_tenant_state_tenant_id", "ai_tenant_state", ["tenant_id"])

    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation ON {table} "
            f"USING ({POLICY}) WITH CHECK ({POLICY})"
        )

    # The audit trail must survive a buggy update or delete (NFR-SEC-05).
    op.execute(APPEND_ONLY)
    op.execute(
        "CREATE TRIGGER ai_audit_entries_append_only "
        "BEFORE UPDATE OR DELETE ON ai_audit_entries "
        "FOR EACH ROW EXECUTE FUNCTION ai_audit_append_only()"
    )


def downgrade() -> None:
    op.execute(
        "DROP TRIGGER IF EXISTS ai_audit_entries_append_only ON ai_audit_entries"
    )
    op.execute("DROP FUNCTION IF EXISTS ai_audit_append_only()")
    for table in TABLES:
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.drop_index("ix_ai_tenant_state_tenant_id", table_name="ai_tenant_state")
    op.drop_table("ai_tenant_state")
    op.drop_index("ix_ai_usage_daily_tenant_day", table_name="ai_usage_daily")
    op.drop_index("ix_ai_usage_daily_tenant_id", table_name="ai_usage_daily")
    op.drop_table("ai_usage_daily")
    op.drop_index("ix_ai_audit_entries_user", table_name="ai_audit_entries")
    op.drop_index("ix_ai_audit_entries_tenant_created", table_name="ai_audit_entries")
    op.drop_index("ix_ai_audit_entries_tenant_id", table_name="ai_audit_entries")
    op.drop_table("ai_audit_entries")
