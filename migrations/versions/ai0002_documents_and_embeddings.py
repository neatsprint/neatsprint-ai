"""Vector storage for retrieval (P3-T02).

Revision ID: ai0002
Revises: ai0001
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

revision = "ai0002"
down_revision = "ai0001"
branch_labels = None
depends_on = None

POLICY = (
    "(nullif(current_setting('app.tenant_id', true), '') IS NULL OR "
    "tenant_id = nullif(current_setting('app.tenant_id', true), '')::uuid)"
)

TABLES = ("ai_documents", "ai_chunks")
EMBEDDING_DIMENSION = 384


def upgrade() -> None:
    # pgvector ships with the `pgvector/pgvector:pg16` image; the extension lives in db_ai only.
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "ai_documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("source", sa.String(length=40), nullable=False),
        sa.Column("source_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("project_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column("title", sa.String(length=300), nullable=False, server_default=""),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("required_permission", sa.String(length=64), nullable=False),
        sa.Column("embedding_model", sa.String(length=64), nullable=True),
        sa.Column("embedded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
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
        sa.PrimaryKeyConstraint("id", name="pk_ai_documents"),
        sa.UniqueConstraint(
            "tenant_id", "source", "source_id", name="uq_ai_documents_source"
        ),
    )
    op.create_index("ix_ai_documents_tenant_id", "ai_documents", ["tenant_id"])
    op.create_index(
        "ix_ai_documents_tenant_source", "ai_documents", ["tenant_id", "source"]
    )
    op.create_index(
        "ix_ai_documents_permission", "ai_documents", ["tenant_id", "required_permission"]
    )

    op.create_table(
        "ai_chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSION), nullable=False),
        sa.Column("embedding_model", sa.String(length=64), nullable=False),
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
        sa.PrimaryKeyConstraint("id", name="pk_ai_chunks"),
        sa.ForeignKeyConstraint(
            ["document_id"],
            ["ai_documents.id"],
            name="fk_ai_chunks_document_id_ai_documents",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("document_id", "index", name="uq_ai_chunks_document_index"),
    )
    op.create_index("ix_ai_chunks_tenant_id", "ai_chunks", ["tenant_id"])
    op.create_index("ix_ai_chunks_document", "ai_chunks", ["document_id"])
    # HNSW needs no training set, which suits a library that grows one document at a time.
    op.execute(
        "CREATE INDEX ix_ai_chunks_embedding ON ai_chunks "
        "USING hnsw (embedding vector_cosine_ops)"
    )

    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation ON {table} "
            f"USING ({POLICY}) WITH CHECK ({POLICY})"
        )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_ai_chunks_embedding")
    for table in TABLES:
        op.execute(f"DROP POLICY IF EXISTS tenant_isolation ON {table}")
        op.execute(f"ALTER TABLE {table} NO FORCE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
    op.drop_index("ix_ai_chunks_document", table_name="ai_chunks")
    op.drop_index("ix_ai_chunks_tenant_id", table_name="ai_chunks")
    op.drop_table("ai_chunks")
    op.drop_index("ix_ai_documents_permission", table_name="ai_documents")
    op.drop_index("ix_ai_documents_tenant_source", table_name="ai_documents")
    op.drop_index("ix_ai_documents_tenant_id", table_name="ai_documents")
    op.drop_table("ai_documents")
