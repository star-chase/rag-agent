"""文本分块模型：携带 embedding 向量，是向量检索的基本单元；支持可选父子块（Small-to-Big）。"""
from pgvector.sqlalchemy import HALFVEC, Vector
from sqlalchemy import Computed, ForeignKey, Index, Integer, Text
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.config import settings
from app.db.base import Base, TimestampMixin


class _PgOnlyComputed(Computed):
    """PostgreSQL 上渲染为 GENERATED ALWAYS AS (...) STORED；SQLite 单测库没有 to_tsvector，退化为普通列。"""


@compiles(_PgOnlyComputed, "sqlite")
def _compile_pg_only_computed_sqlite(element, compiler, **kw):  # noqa: ANN001, ANN202
    return ""


def embedding_column():
    """vector 的 HNSW 最多 2000 维。本项目 1024，用 vector。"""
    dim = settings.embedding_dim
    if dim > 2000:
        return HALFVEC(dim)
    return Vector(dim)


class ParentChunk(TimestampMixin, Base):
    """父块模型：保存完整大粒度上下文供精排与 LLM 生成，不存向量、不进入 HNSW/GIN 索引。"""

    __tablename__ = "parent_chunks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    knowledge_base_id: Mapped[int] = mapped_column(
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"), index=True, nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    meta: Mapped[dict | None] = mapped_column(JSONB, nullable=True)

    document = relationship("Document", back_populates="parent_chunks")
    children = relationship("Chunk", back_populates="parent", cascade="all, delete-orphan")

    def __repr__(self) -> str:
        return f"<ParentChunk {self.id} doc={self.document_id} seq={self.seq}>"


class Chunk(TimestampMixin, Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False
    )
    knowledge_base_id: Mapped[int] = mapped_column(
        ForeignKey("knowledge_bases.id", ondelete="CASCADE"), index=True, nullable=False
    )
    parent_id: Mapped[int | None] = mapped_column(
        ForeignKey("parent_chunks.id", ondelete="CASCADE"), index=True, nullable=True
    )
    seq: Mapped[int] = mapped_column(Integer, default=0, nullable=False)  # 块在文档中的顺序
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(embedding_column(), nullable=True)
    meta: Mapped[dict | None] = mapped_column(JSONB, nullable=True)  # 页码/标题/父子块等元数据
    # pg_jieba 分词结果持久化列，关键词检索的 @@ 与 ts_rank 直接读取，避免逐行重新分词
    content_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR().with_variant(Text(), "sqlite"),
        _PgOnlyComputed("to_tsvector('jiebacfg', content)", persisted=True),
        nullable=True,
    )

    __table_args__ = (Index("idx_chunks_content_tsv", "content_tsv", postgresql_using="gin"),)

    document = relationship("Document", back_populates="chunks")
    parent = relationship("ParentChunk", back_populates="children")

    def __repr__(self) -> str:
        return f"<Chunk {self.id} doc={self.document_id} seq={self.seq}>"
