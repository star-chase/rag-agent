"""P1-1 Python 消费端幂等测试：Redis event_key 去重、Worker 原子状态机抢占与 Celery 中间重试不提前标记 failed。"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes import internal as internal_routes
from app.config import settings
from app.core.storage import get_storage
from app.db.models import Document
from app.db.models.document import (
    DOC_STATUS_FAILED,
    DOC_STATUS_PENDING,
    DOC_STATUS_PROCESSING,
    DOC_STATUS_READY,
)
from app.services import embedding_service, ingest_service
from app.services.ingest_service import make_storage_key, process_document


def _internal_headers() -> dict[str, str]:
    return {
        "X-Internal-Token": settings.internal_api_token,
        "X-Request-Id": "req-outbox-idem-1",
    }


@pytest.mark.asyncio
async def test_internal_async_ingest_dedups_duplicate_event_key(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_resp = await client.post(
        "/api/v1/knowledge-bases",
        json={"name": "outbox-dedup-kb"},
        headers=auth_headers,
    )
    kb = kb_resp.json()
    doc = Document(
        knowledge_base_id=kb["id"],
        filename="dedup.md",
        storage_key=make_storage_key(kb["id"], "dedup.md"),
        file_type="md",
        file_size=16,
        status=DOC_STATUS_PENDING,
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    enqueued: list[tuple] = []
    fake_task = MagicMock()
    fake_task.id = "celery-task-1"

    def fake_delay(*args, **kwargs):
        enqueued.append((args, kwargs))
        return fake_task

    seen_keys: set[str] = set()

    class FakeRedis:
        async def set(self, key: str, value: str, nx: bool = False, ex: int | None = None):
            if nx and key in seen_keys:
                return False
            seen_keys.add(key)
            return True

    monkeypatch.setattr(internal_routes.process_document_task, "delay", fake_delay)
    monkeypatch.setattr(internal_routes, "get_redis", lambda: FakeRedis())

    body = {"user_id": kb["owner_id"], "sync": False, "event_key": f"ingest:doc:{doc.id}:fixed"}
    r1 = await client.post(f"/internal/v1/ingest/documents/{doc.id}", json=body, headers=_internal_headers())
    assert r1.status_code == 202
    assert r1.json()["status"] == "queued"

    # 同一 event_key 重复投递：幂等返回 already_queued，不重复入队 Celery
    r2 = await client.post(f"/internal/v1/ingest/documents/{doc.id}", json=body, headers=_internal_headers())
    assert r2.status_code == 200
    assert r2.json()["status"] == "already_queued"
    assert len(enqueued) == 1
    assert enqueued[0][1]["request_id"] == "req-outbox-idem-1"
    assert enqueued[0][1]["event_key"] == body["event_key"]


@pytest.mark.asyncio
async def test_process_document_idempotent_claim_and_intermediate_retry_keeps_processing(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kb_resp = await client.post(
        "/api/v1/knowledge-bases",
        json={"name": "worker-idem-kb"},
        headers=auth_headers,
    )
    kb = kb_resp.json()
    content = "# 幂等测试\n这是一段用于测试消费端原子状态机的文档。".encode()
    storage_key = make_storage_key(kb["id"], "idem.md")
    await get_storage().upload(storage_key, content, content_type="text/markdown")

    doc = Document(
        knowledge_base_id=kb["id"],
        filename="idem.md",
        storage_key=storage_key,
        file_type="md",
        file_size=len(content),
        status=DOC_STATUS_PENDING,
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)
    doc_id = doc.id

    # 1) 首次处理（带 event_key）正常完成 -> ready
    await process_document(doc_id, event_key="ev-1")
    await db_session.refresh(doc)
    assert doc.status == DOC_STATUS_READY
    first_count = doc.chunk_count
    assert first_count >= 1

    # 2) 重复投递（带 event_key）：状态已是 ready，原子条件更新命中 0 行，直接幂等跳过（不调 embedding）
    embed_calls = 0

    async def spy_embed(texts: list[str]):
        nonlocal embed_calls
        embed_calls += 1
        return [[0.0] * settings.embedding_dim for _ in texts]

    monkeypatch.setattr(embedding_service, "embed_texts", spy_embed)
    await process_document(doc_id, event_key="ev-1")
    assert embed_calls == 0

    # 3) 中间重试（is_final_attempt=False）失败时不提前闪回 failed，末次重试（is_final_attempt=True）才标 failed
    doc.status = DOC_STATUS_PENDING
    await db_session.commit()

    async def broken_embed(_texts: list[str]):
        raise RuntimeError("transient embed failure")

    monkeypatch.setattr(embedding_service, "embed_texts", broken_embed)
    with pytest.raises(RuntimeError, match="transient embed failure"):
        await process_document(doc_id, event_key="ev-2", is_retry=False, is_final_attempt=False)

    db_session.expire_all()
    refreshed = await db_session.get(Document, doc_id)
    assert refreshed is not None
    assert refreshed.status == DOC_STATUS_PROCESSING  # 仍保持 processing，避免被外部误重试

    # 末次耗尽重试：is_retry=True, is_final_attempt=True -> 正式标记 failed
    with pytest.raises(RuntimeError, match="transient embed failure"):
        await process_document(doc_id, event_key="ev-2", is_retry=True, is_final_attempt=True)

    db_session.expire_all()
    refreshed = await db_session.get(Document, doc_id)
    assert refreshed is not None
    assert refreshed.status == DOC_STATUS_FAILED
    assert refreshed.error_message and "transient embed failure" in refreshed.error_message
    assert ingest_service.DOC_STATUS_FAILED == DOC_STATUS_FAILED
