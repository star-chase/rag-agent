"""P0-2 Python 可观测性测试：RequestIdMiddleware、/metrics 指标暴露、精排降级指标与 Badcase 导出。"""
from __future__ import annotations

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import Conversation, KnowledgeBase, Message, MessageFeedback, QaTrace, User
from app.services import rag_service, rerank_service
from evals.export_badcases import export_badcases


@pytest.mark.asyncio
async def test_request_id_echoed_and_metrics_exposed(client: AsyncClient) -> None:
    resp = await client.get("/api/v1/health", headers={"X-Request-Id": "obs-py-req-1"})
    assert resp.status_code == 200
    assert resp.headers.get("X-Request-Id") == "obs-py-req-1"

    # 不带请求头时自动生成安全 16 位十六进制 ID
    resp_auto = await client.get("/api/v1/health")
    assert resp_auto.status_code == 200
    auto_id = resp_auto.headers.get("X-Request-Id")
    assert auto_id and len(auto_id) == 16

    # /metrics 暴露 Prometheus 文本格式及核心指标名
    metrics_resp = await client.get("/metrics")
    assert metrics_resp.status_code == 200
    text = metrics_resp.text
    assert "ai_stage_duration_seconds" in text
    assert "ai_rerank_fallback_total" in text
    assert "ai_llm_requests_total" in text
    assert "ai_ingest_documents_total" in text


@pytest.mark.asyncio
async def test_rerank_fallback_increments_metric(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "rerank_mode", "cross_encoder")
    monkeypatch.setattr(settings, "rerank_provider", "remote")

    class _FakeChunk:
        id = 1
        content = "doc text"

    cand = rag_service.RetrievedChunk(chunk=_FakeChunk(), score=0.5)  # type: ignore[arg-type]

    async def broken_scorer(_q: str, _docs: list[str]):
        raise RuntimeError("reranker down")

    items = await rerank_service.rerank("q", [cand], top_k=1, scorer=broken_scorer)
    assert len(items) == 1
    assert items[0].fallback_applied is True


@pytest.mark.asyncio
async def test_export_badcases_filters_and_redacts_pii(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
) -> None:
    user = await db_session.scalar(select(User).where(User.email == "u1@test.com"))
    assert user is not None
    kb = KnowledgeBase(name="badcase-kb", owner_id=user.id)
    db_session.add(kb)
    await db_session.flush()
    conv = Conversation(user_id=user.id, knowledge_base_id=kb.id, title="t")
    db_session.add(conv)
    await db_session.flush()
    msg = Message(conversation_id=conv.id, role="assistant", content="测试回答 [5]")
    db_session.add(msg)
    await db_session.flush()

    trace = QaTrace(
        request_id="req-badcase-1",
        user_id=user.id,
        conversation_id=conv.id,
        message_id=msg.id,
        knowledge_base_id=kb.id,
        path="rag",
        question="联系 13812345678 或 test@corp.com 查一下",
        rewritten_query="联系方式查询",
        retrieved_chunks=[{"chunk_id": 1, "document_id": 42, "score": 0.6}],
        answer_preview="测试回答 [5]",
        model="primary-m",
        model_target="primary",
        fallback_used=False,
        cached=False,
        refused=False,
        rerank_fallback=False,
        citation_valid=False,
    )
    db_session.add(trace)
    fb = MessageFeedback(
        message_id=msg.id,
        user_id=user.id,
        conversation_id=conv.id,
        rating="down",
        reason_code="bad_citation",
        comment="手机号 13900001111 别泄露",
    )
    db_session.add(fb)
    await db_session.commit()

    exported = await export_badcases(since_days=7, limit=50)
    matched = [item for item in exported if item["request_id"] == "req-badcase-1"]
    assert len(matched) == 1
    row = matched[0]
    assert row["retrieved_doc_ids"] == [42]
    assert row["citation_valid"] is False
    assert "[PHONE]" in row["query"] and "13812345678" not in row["query"]
    assert "[EMAIL]" in row["query"] and "test@corp.com" not in row["query"]
    assert row["feedback"]["rating"] == "down"
    assert "[PHONE]" in row["feedback"]["comment"]
