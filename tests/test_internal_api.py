"""Python 内部 AI 接口（/internal/v1/*）测试：鉴权、健康检查、摄入调度、指代补全、非流式与流式问答。"""

from __future__ import annotations

import json

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.storage import get_storage
from app.db.models import Document, Message
from app.services.ingest_service import make_storage_key
from app.services.rag_service import REFUSAL_TEXT


def _internal_headers(token: str | None = None) -> dict[str, str]:
    headers = {"X-Request-Id": "test-req-123"}
    if token is not None:
        headers["X-Internal-Token"] = token
    else:
        headers["X-Internal-Token"] = settings.internal_api_token
    return headers


@pytest.mark.asyncio
async def test_internal_auth_rejected_without_or_wrong_token(client: AsyncClient) -> None:
    resp_missing = await client.get("/internal/v1/health")
    assert resp_missing.status_code == 401

    resp_wrong = await client.get("/internal/v1/health", headers=_internal_headers("wrong-token"))
    assert resp_wrong.status_code == 401


@pytest.mark.asyncio
async def test_internal_health_returns_ai_config(client: AsyncClient) -> None:
    resp = await client.get("/internal/v1/health", headers=_internal_headers())
    assert resp.status_code == 200
    body = resp.json()
    assert body["checks"]["db"] == "ok"
    assert "ai_config" in body
    assert body["ai_config"]["llm_mode"] == "fake"
    assert body["ai_config"]["embedding_mode"] == "fake"


@pytest.mark.asyncio
async def test_internal_ingest_and_rag_ask_pure_compute(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
) -> None:
    # 1. 创建知识库（模拟 Java 业务层先落库与存文件）
    kb_resp = await client.post(
        "/api/v1/knowledge-bases",
        json={"name": "internal-test-kb", "description": "for internal api test"},
        headers=auth_headers,
    )
    assert kb_resp.status_code == 201
    kb_id = kb_resp.json()["id"]

    content = "# 请假制度\n\n员工入职满一年享有 5 天年假，需提前 3 个工作日在 OA 系统提交申请。".encode()
    storage_key = make_storage_key(kb_id, "leave.md")
    await get_storage().upload(storage_key, content, content_type="text/markdown")

    doc = Document(
        knowledge_base_id=kb_id,
        filename="leave.md",
        storage_key=storage_key,
        file_type="md",
        file_size=len(content),
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)

    # 2. 调用内部摄入接口（同步模式）
    ingest_resp = await client.post(
        f"/internal/v1/ingest/documents/{doc.id}",
        json={"sync": True},
        headers=_internal_headers(),
    )
    assert ingest_resp.status_code == 200
    ingest_body = ingest_resp.json()
    assert ingest_body["document_id"] == doc.id
    assert ingest_body["mode"] == "sync"
    assert ingest_body["status"] == "ready"
    assert ingest_body["chunk_count"] >= 1

    # 记录调用前 messages 数量，验证内部 RAG 接口不污染业务表
    before_msg_count = await db_session.scalar(select(func.count(Message.id)))

    # 3. 非流式纯计算 RAG 问答
    ask_resp = await client.post(
        "/internal/v1/rag/ask",
        json={"kb_id": kb_id, "question": "年假有几天？"},
        headers=_internal_headers(),
    )
    assert ask_resp.status_code == 200
    ask_body = ask_resp.json()
    assert ask_body["refused"] is False
    assert len(ask_body["sources"]) >= 1
    assert ask_body["sources"][0]["filename"] == "leave.md"
    assert "参考资料" in ask_body["answer"]

    # 4. 流式纯计算 RAG 问答
    stream_resp = await client.post(
        "/internal/v1/rag/ask-stream",
        json={"kb_id": kb_id, "question": "年假怎么申请？"},
        headers=_internal_headers(),
    )
    assert stream_resp.status_code == 200
    events = []
    for line in stream_resp.text.splitlines():
        if line.startswith("data:"):
            events.append(json.loads(line[len("data:") :].strip()))

    assert events[0]["type"] == "sources"
    assert len(events[0]["sources"]) >= 1
    assert any(ev["type"] == "delta" for ev in events)
    assert events[-1]["type"] == "done"
    assert events[-1]["refused"] is False

    # 5. 验证 messages 表未被内部接口写入
    after_msg_count = await db_session.scalar(select(func.count(Message.id)))
    assert after_msg_count == before_msg_count


@pytest.mark.asyncio
async def test_internal_rag_refusal_on_empty_kb(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
) -> None:
    kb_resp = await client.post(
        "/api/v1/knowledge-bases",
        json={"name": "empty-internal-kb"},
        headers=auth_headers,
    )
    kb_id = kb_resp.json()["id"]

    # 非流式拒答
    ask_resp = await client.post(
        "/internal/v1/rag/ask",
        json={"kb_id": kb_id, "question": "任何问题"},
        headers=_internal_headers(),
    )
    assert ask_resp.status_code == 200
    body = ask_resp.json()
    assert body["refused"] is True
    assert body["answer"] == REFUSAL_TEXT
    assert body["sources"] == []

    # 流式拒答
    stream_resp = await client.post(
        "/internal/v1/rag/ask-stream",
        json={"kb_id": kb_id, "question": "任何问题"},
        headers=_internal_headers(),
    )
    assert stream_resp.status_code == 200
    events = [
        json.loads(line[len("data:") :].strip())
        for line in stream_resp.text.splitlines()
        if line.startswith("data:")
    ]
    assert events[0] == {"type": "sources", "sources": []}
    assert events[1] == {"type": "delta", "text": REFUSAL_TEXT}
    assert events[2]["type"] == "done"
    assert events[2]["refused"] is True


@pytest.mark.asyncio
async def test_internal_contextualize_endpoint(client: AsyncClient) -> None:
    # 无历史：非追问
    resp_single = await client.post(
        "/internal/v1/rag/contextualize",
        json={"question": "年假怎么申请？", "history": []},
        headers=_internal_headers(),
    )
    assert resp_single.status_code == 200
    assert resp_single.json() == {"context_dependent": False, "standalone_query": None}

    # 有历史 + 指代词（fake 模式下不调用真实 LLM，返回 context_dependent=True, standalone_query=None）
    resp_followup = await client.post(
        "/internal/v1/rag/contextualize",
        json={
            "question": "那怎么申请？",
            "history": [
                {"role": "user", "content": "年假有几天？"},
                {"role": "assistant", "content": "入职满一年有 5 天年假。"},
            ],
        },
        headers=_internal_headers(),
    )
    assert resp_followup.status_code == 200
    assert resp_followup.json() == {"context_dependent": True, "standalone_query": None}


@pytest.mark.asyncio
async def test_internal_ingest_not_found(client: AsyncClient) -> None:
    resp = await client.post(
        "/internal/v1/ingest/documents/999999",
        json={"sync": True},
        headers=_internal_headers(),
    )
    assert resp.status_code == 404
