"""add parent_chunks, chunks.parent_id, and pg_jieba gin index

Revision ID: a8c4e2f91b30
Revises: 17925b6e1dbf
Create Date: 2026-12-09 10:56:00.000000

"""
from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a8c4e2f91b30"
down_revision: str | Sequence[str] | None = "17925b6e1dbf"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema to match Parent-Child chunking and pg_jieba full-text search."""
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_jieba")

    op.create_table(
        "parent_chunks",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("knowledge_base_id", sa.Integer(), nullable=False),
        sa.Column("seq", sa.Integer(), server_default="0", nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("meta", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["knowledge_base_id"], ["knowledge_bases.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_parent_chunks_document_id"), "parent_chunks", ["document_id"], unique=False)
    op.create_index(
        op.f("ix_parent_chunks_knowledge_base_id"),
        "parent_chunks",
        ["knowledge_base_id"],
        unique=False,
    )

    op.add_column("chunks", sa.Column("parent_id", sa.Integer(), nullable=True))
    op.create_foreign_key(
        "fk_chunks_parent_id_parent_chunks",
        "chunks",
        "parent_chunks",
        ["parent_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_index(op.f("ix_chunks_parent_id"), "chunks", ["parent_id"], unique=False)

    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_chunks_content_jieba "
        "ON chunks USING gin (to_tsvector('jiebacfg', content))"
    )


def downgrade() -> None:
    """Revert Parent-Child chunking and pg_jieba full-text index."""
    op.execute("DROP INDEX IF EXISTS idx_chunks_content_jieba")
    op.drop_index(op.f("ix_chunks_parent_id"), table_name="chunks")
    op.drop_constraint("fk_chunks_parent_id_parent_chunks", "chunks", type_="foreignkey")
    op.drop_column("chunks", "parent_id")
    op.drop_index(op.f("ix_parent_chunks_knowledge_base_id"), table_name="parent_chunks")
    op.drop_index(op.f("ix_parent_chunks_document_id"), table_name="parent_chunks")
    op.drop_table("parent_chunks")
