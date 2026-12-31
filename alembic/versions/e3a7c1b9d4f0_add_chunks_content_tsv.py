"""add chunks.content_tsv stored generated tsvector column and GIN index

Revision ID: e3a7c1b9d4f0
Revises: d8f2a9c4e1b7
Create Date: 2026-12-31 21:00:00.000000

关键词检索原先在 WHERE 与 ORDER BY ts_rank 中对每个命中行实时计算
to_tsvector('jiebacfg', content)，5 万 chunk 规模下占查询耗时约 98%。
本迁移把分词结果持久化为 STORED 生成列 content_tsv，并在其上建 GIN 索引。
旧表达式索引 idx_chunks_content_jieba 只服务于 to_tsvector('jiebacfg', content) 表达式，
检索代码改为读取 content_tsv 后不再有查询使用它，因此删除以节省空间和写入开销；
downgrade 会完整恢复该表达式索引。
"""
from collections.abc import Sequence

from alembic import op

revision: str = "e3a7c1b9d4f0"
down_revision: str | Sequence[str] | None = "d8f2a9c4e1b7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_jieba")
    op.execute(
        "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('jiebacfg', content)) STORED"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv ON chunks USING gin (content_tsv)"
    )
    op.execute("DROP INDEX IF EXISTS idx_chunks_content_jieba")


def downgrade() -> None:
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_chunks_content_jieba "
        "ON chunks USING gin (to_tsvector('jiebacfg', content))"
    )
    op.execute("DROP INDEX IF EXISTS idx_chunks_content_tsv")
    op.execute("ALTER TABLE chunks DROP COLUMN IF EXISTS content_tsv")
