"""Draft actions for confirmation-gated writes (P3-T07).

Revision ID: ai0003
Revises: ai0002
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "ai0003"
down_revision = "ai0002"
branch_labels = None
depends_on = None

POLICY = (
    "(nullif(current_setting('app.tenant_id', true), '') IS NULL OR "
    "tenant_id = nullif(current_setting('app.tenant_id', true), '')::uuid)"
)


def upgrade() -> None:
    op.create_table(
        "ai_actions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("kind", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="DRAFT"),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("audit_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("confirmed_at", sa.DateTime(timezone=True), nullable=True),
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
        sa.PrimaryKeyConstraint("id", name="pk_ai_actions"),
        sa.CheckConstraint(
            "status IN ('DRAFT','CONFIRMED','DISCARDED')", name="ck_ai_actions_status"
        ),
        sa.CheckConstraint("kind IN ('backlog_item')", name="ck_ai_actions_kind"),
    )
    op.create_index("ix_ai_actions_tenant_id", "ai_actions", ["tenant_id"])
    op.create_index("ix_ai_actions_user", "ai_actions", ["tenant_id", "user_id"])

    op.execute("ALTER TABLE ai_actions ENABLE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE ai_actions FORCE ROW LEVEL SECURITY")
    op.execute(
        f"CREATE POLICY tenant_isolation ON ai_actions USING ({POLICY}) WITH CHECK ({POLICY})"
    )


def downgrade() -> None:
    op.execute("DROP POLICY IF EXISTS tenant_isolation ON ai_actions")
    op.execute("ALTER TABLE ai_actions NO FORCE ROW LEVEL SECURITY")
    op.execute("ALTER TABLE ai_actions DISABLE ROW LEVEL SECURITY")
    op.drop_index("ix_ai_actions_user", table_name="ai_actions")
    op.drop_index("ix_ai_actions_tenant_id", table_name="ai_actions")
    op.drop_table("ai_actions")
