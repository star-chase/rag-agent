"""process_document 异常分支事务回滚与状态回写回归测试。

使用内存/临时文件 SQLite + aiosqlite 驱动真实 SQLAlchemy AsyncSession，
无需外部 PostgreSQL 即可验证事务回滚、PendingRollbackError 恢复与孤儿父块防护。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from pgvector.sqlalchemy import HALFVEC, Vector
from sqlalchemy import event, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import NullPool

from app.config import settings
from app.db.models import Chunk, Document, KnowledgeBase, ParentChunk, User
from app.db.models.document import (
    DOC_STATUS_FAILED,
    DOC_STATUS_PENDING,
    DOC_STATUS_READY,
)
from app.services import chat_service, embedding_service, ingest_service


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type, _compiler, **_kw) -> str:
    return "JSON"


@compiles(Vector, "sqlite")
@compiles(HALFVEC, "sqlite")
def _compile_vector_sqlite(_type, _compiler, **_kw) -> str:
    return "TEXT"


_INGEST_TABLES = [
    User.__table__,
    KnowledgeBase.__table__,
    Document.__table__,
    ParentChunk.__table__,
    Chunk.__table__,
]


@asynccontextmanager
async def _sqlite_session_factory(
    db_path: Path | None = None,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    url = f"sqlite+aiosqlite:///{db_path}" if db_path is not None else "sqlite+aiosqlite:///:memory:"
    engine_kwargs: dict = {}
    if db_path is not None:
        engine_kwargs["poolclass"] = NullPool
    engine = create_async_engine(url, **engine_kwargs)

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_fk(dbapi_conn, _connection_record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as conn:
        await conn.run_sync(lambda sync_conn: [table.create(sync_conn) for table in _INGEST_TABLES])

    factory = async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    try:
        yield factory
    finally:
        await engine.dispose()


async def _seed_document(
    factory: async_sessionmaker[AsyncSession],
    *,
    status: str = DOC_STATUS_PENDING,
    chunk_count: int = 0,
    with_existing_chunks: bool = False,
) -> tuple[int, int]:
    async with factory() as db:
        user = User(email="rollback@test.com", hashed_password="x", name="tester")  # noqa: S106
        db.add(user)
        await db.flush()

        kb = KnowledgeBase(name="rollback-kb", owner_id=user.id)
        db.add(kb)
        await db.flush()

        doc = Document(
            knowledge_base_id=kb.id,
            filename="policy.md",
            storage_key=f"kb/{kb.id}/k1/policy.md",
            file_type="md",
            file_size=128,
            status=status,
            chunk_count=chunk_count,
        )
        db.add(doc)
        await db.flush()

        if with_existing_chunks:
            parent = ParentChunk(
                document_id=doc.id,
                knowledge_base_id=kb.id,
                seq=0,
                content="旧父块内容",
                meta={"strategy": "parent_child"},
            )
            db.add(parent)
            await db.flush()
            db.add(
                Chunk(
                    document_id=doc.id,
                    knowledge_base_id=kb.id,
                    parent_id=parent.id,
                    seq=0,
                    content="旧子块内容",
                    embedding=[0.1, 0.2],
                    meta={"strategy": "parent_child"},
                )
            )

        await db.commit()
        return kb.id, doc.id


class _FakeStorage:
    def __init__(self, payload: bytes = b"# Title\n\nBody text.", error: Exception | None = None) -> None:
        self._payload = payload
        self._error = error

    async def download(self, _key: str) -> bytes:
        if self._error is not None:
            raise self._error
        return self._payload


async def test_process_document_rolls_back_parent_child_partial_writes_and_preserves_old_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """重新摄入在 parent_child flush 新父块后向量化失败：
    必须回滚旧块 DELETE 与新父块 INSERT，仅提交 failed 状态，不留孤儿父块、不丢失旧块。
    """
    invalidated: list[int] = []

    async def fake_invalidate(kb_id: int) -> None:
        invalidated.append(kb_id)

    async def failing_embed(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding upstream timeout")

    monkeypatch.setattr(settings, "chunk_strategy", "parent_child")
    monkeypatch.setattr(
        ingest_service,
        "get_storage",
        lambda: _FakeStorage(b"## New Section\n\nNew content for re-ingestion."),
    )
    monkeypatch.setattr(embedding_service, "embed_texts", failing_embed)
    monkeypatch.setattr(chat_service, "invalidate_kb_cache", fake_invalidate)

    async with _sqlite_session_factory() as factory:
        _kb_id, doc_id = await _seed_document(
            factory,
            status=DOC_STATUS_READY,
            chunk_count=1,
            with_existing_chunks=True,
        )

        with pytest.raises(RuntimeError, match="embedding upstream timeout"):
            await ingest_service.process_document(doc_id, session_factory=factory)

        async with factory() as verify_db:
            doc = await verify_db.get(Document, doc_id)
            assert doc is not None
            assert doc.status == DOC_STATUS_FAILED
            assert doc.error_message == "embedding upstream timeout"
            assert doc.chunk_count == 1

            parents = list(
                await verify_db.scalars(select(ParentChunk).where(ParentChunk.document_id == doc_id))
            )
            chunks = list(
                await verify_db.scalars(select(Chunk).where(Chunk.document_id == doc_id))
            )
            assert [p.content for p in parents] == ["旧父块内容"]
            assert [c.content for c in chunks] == ["旧子块内容"]

        assert invalidated == []


async def test_process_document_rolls_back_new_doc_flushed_parent_chunks_on_embedding_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """全新文档在 parent_child flush 父块后向量化失败：回滚后数据库中不得残留任何孤儿父块。"""
    async def failing_embed(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embed api 503")

    monkeypatch.setattr(settings, "chunk_strategy", "parent_child")
    monkeypatch.setattr(
        ingest_service,
        "get_storage",
        lambda: _FakeStorage(b"## Policy\n\nSome markdown paragraph content."),
    )
    monkeypatch.setattr(embedding_service, "embed_texts", failing_embed)

    async with _sqlite_session_factory() as factory:
        _kb_id, doc_id = await _seed_document(factory, status=DOC_STATUS_PENDING, chunk_count=0)

        with pytest.raises(RuntimeError, match="embed api 503"):
            await ingest_service.process_document(doc_id, session_factory=factory)

        async with factory() as verify_db:
            doc = await verify_db.get(Document, doc_id)
            assert doc is not None
            assert doc.status == DOC_STATUS_FAILED
            assert doc.error_message == "embed api 503"
            assert doc.chunk_count == 0

            parents = list(
                await verify_db.scalars(select(ParentChunk).where(ParentChunk.document_id == doc_id))
            )
            chunks = list(
                await verify_db.scalars(select(Chunk).where(Chunk.document_id == doc_id))
            )
            assert parents == []
            assert chunks == []


async def test_process_document_recovers_from_db_integrity_error_via_rollback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """写库阶段发生 IntegrityError 导致会话进入 PendingRollbackError 状态时：
    except 分支必须先 rollback 清理坏事务，再成功持久化 failed 状态并原样抛出 IntegrityError。
    """
    async def broken_persist(db: AsyncSession, doc: Document, _text: str) -> int:
        # 故意使用不存在的外键 parent_id 触发真实 SQLAlchemy IntegrityError
        db.add(
            Chunk(
                document_id=doc.id,
                knowledge_base_id=doc.knowledge_base_id,
                parent_id=999_999,
                seq=0,
                content="bad fk chunk",
                embedding=[0.1, 0.2],
            )
        )
        await db.flush()
        return 1

    monkeypatch.setattr(ingest_service, "get_storage", lambda: _FakeStorage(b"valid text"))
    monkeypatch.setattr(ingest_service, "persist_document_chunks", broken_persist)

    async with _sqlite_session_factory() as factory:
        _kb_id, doc_id = await _seed_document(factory, status=DOC_STATUS_PENDING, chunk_count=0)

        with pytest.raises(IntegrityError):
            await ingest_service.process_document(doc_id, session_factory=factory)

        async with factory() as verify_db:
            doc = await verify_db.get(Document, doc_id)
            assert doc is not None
            assert doc.status == DOC_STATUS_FAILED
            assert doc.error_message is not None and len(doc.error_message) > 0
            assert doc.chunk_count == 0

            chunks = list(
                await verify_db.scalars(select(Chunk).where(Chunk.document_id == doc_id))
            )
            assert chunks == []


async def test_process_document_except_calls_rollback_before_commit_and_truncates_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """校验 except 分支严格先 rollback 再重新读取并 commit，且超长错误信息截断至 1000 字符。"""
    events: list[str] = []
    fake_doc = Document(
        id=11,
        knowledge_base_id=3,
        filename="broken.md",
        storage_key="kb/3/u1/broken.md",
        file_type="md",
        file_size=64,
        status=DOC_STATUS_PENDING,
    )

    class TrackingSession:
        async def __aenter__(self) -> TrackingSession:
            return self

        async def __aexit__(self, _exc_type, _exc, _tb) -> None:
            return None

        async def get(self, _model, _pk):
            events.append("get")
            return fake_doc

        async def flush(self) -> None:
            events.append("flush")

        async def rollback(self) -> None:
            events.append("rollback")

        async def commit(self) -> None:
            events.append("commit")

    invalidated: list[int] = []

    async def fake_invalidate(kb_id: int) -> None:
        invalidated.append(kb_id)

    long_err = "E" * 1500
    monkeypatch.setattr(ingest_service, "get_storage", lambda: _FakeStorage(error=ValueError(long_err)))
    monkeypatch.setattr(chat_service, "invalidate_kb_cache", fake_invalidate)

    with pytest.raises(ValueError, match="^E{1500}$"):
        await ingest_service.process_document(11, session_factory=TrackingSession)

    assert events == ["get", "flush", "rollback", "get", "commit"]
    assert fake_doc.status == DOC_STATUS_FAILED
    assert fake_doc.error_message == "E" * 1000
    assert invalidated == []


async def test_process_document_preserves_original_exception_when_mark_failed_commit_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """若回写 failed 状态的 commit 本身也因数据库故障报错，不能掩盖原始摄入异常。"""
    events: list[str] = []
    fake_doc = Document(
        id=12,
        knowledge_base_id=3,
        filename="broken.md",
        storage_key="kb/3/u2/broken.md",
        file_type="md",
        file_size=64,
        status=DOC_STATUS_PENDING,
    )

    class BrokenCommitSession:
        async def __aenter__(self) -> BrokenCommitSession:
            return self

        async def __aexit__(self, _exc_type, _exc, _tb) -> None:
            return None

        async def get(self, _model, _pk):
            events.append("get")
            return fake_doc

        async def flush(self) -> None:
            events.append("flush")

        async def rollback(self) -> None:
            events.append("rollback")

        async def commit(self) -> None:
            events.append("commit")
            raise OSError("db connection lost")

    monkeypatch.setattr(
        ingest_service,
        "get_storage",
        lambda: _FakeStorage(error=RuntimeError("original download failure")),
    )

    with pytest.raises(RuntimeError, match="original download failure"):
        await ingest_service.process_document(12, session_factory=BrokenCommitSession)

    assert events == ["get", "flush", "rollback", "get", "commit", "rollback"]


async def test_process_document_handles_concurrent_delete_after_rollback_without_stale_data_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回滚后若文档已被并发删除，re-fetch 返回 None 应跳过状态更新且原样抛出原始异常，不触发 StaleDataError。"""
    monkeypatch.setattr(
        ingest_service,
        "get_storage",
        lambda: _FakeStorage(error=RuntimeError("storage unavailable")),
    )

    db_file = tmp_path / "concurrent_delete.db"
    async with _sqlite_session_factory(db_file) as factory:
        _kb_id, doc_id = await _seed_document(factory, status=DOC_STATUS_PENDING, chunk_count=0)

        class DeletingAfterRollbackSession:
            def __init__(self) -> None:
                self._inner = factory()

            async def __aenter__(self) -> DeletingAfterRollbackSession:
                await self._inner.__aenter__()
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return await self._inner.__aexit__(exc_type, exc, tb)

            async def get(self, model, pk):
                return await self._inner.get(model, pk)

            async def flush(self) -> None:
                await self._inner.flush()

            async def commit(self) -> None:
                await self._inner.commit()

            async def rollback(self) -> None:
                await self._inner.rollback()
                # 模拟回滚释放行锁后，另一并发请求恰好删除了该文档
                async with factory() as other_db:
                    other_doc = await other_db.get(Document, doc_id)
                    if other_doc is not None:
                        await other_db.delete(other_doc)
                        await other_db.commit()

        with pytest.raises(RuntimeError, match="storage unavailable"):
            await ingest_service.process_document(doc_id, session_factory=DeletingAfterRollbackSession)

        async with factory() as verify_db:
            assert await verify_db.get(Document, doc_id) is None


async def test_process_document_cache_invalidation_error_does_not_overwrite_ready_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """commit 成功后再清理缓存；即便缓存清理意外抛错，已提交的 ready 文档也不会被翻转为 failed。"""
    async def fake_embed(texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]

    async def exploding_invalidate(_kb_id: int) -> None:
        raise RuntimeError("redis down")

    monkeypatch.setattr(settings, "chunk_strategy", "recursive")
    monkeypatch.setattr(
        ingest_service,
        "get_storage",
        lambda: _FakeStorage(b"# Heading\n\nValid body text."),
    )
    monkeypatch.setattr(embedding_service, "embed_texts", fake_embed)
    monkeypatch.setattr(chat_service, "invalidate_kb_cache", exploding_invalidate)

    async with _sqlite_session_factory() as factory:
        _kb_id, doc_id = await _seed_document(factory, status=DOC_STATUS_PENDING, chunk_count=0)

        with pytest.raises(RuntimeError, match="redis down"):
            await ingest_service.process_document(doc_id, session_factory=factory)

        async with factory() as verify_db:
            doc = await verify_db.get(Document, doc_id)
            assert doc is not None
            assert doc.status == DOC_STATUS_READY
            assert doc.chunk_count >= 1
            assert doc.error_message is None
