"""Java Agent 层的 Python 侧支撑：纯检索内部接口 /internal/v1/rag/search 与 Agent 表迁移。"""

from __future__ import annotations

from pathlib import Path

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.storage import get_storage
from app.db.models import Document, Message
from app.services.ingest_service import make_storage_key


def _internal_headers(token: str | None = None) -> dict[str, str]:
    return {
        "X-Request-Id": "agent-search-test",
        "X-Internal-Token": token if token is not None else settings.internal_api_token,
    }


async def _create_ingested_kb(client: AsyncClient, db_session: AsyncSession, auth_headers: dict[str, str]):
    kb_resp = await client.post(
        "/api/v1/knowledge-bases",
        json={"name": "agent-search-kb"},
        headers=auth_headers,
    )
    assert kb_resp.status_code == 201
    kb = kb_resp.json()
    content = "# 报销制度\n\n差旅报销需在出差结束后 30 天内提交，超期需部门负责人审批。".encode()
    storage_key = make_storage_key(kb["id"], "expense.md")
    await get_storage().upload(storage_key, content, content_type="text/markdown")
    doc = Document(
        knowledge_base_id=kb["id"],
        filename="expense.md",
        storage_key=storage_key,
        file_type="md",
        file_size=len(content),
    )
    db_session.add(doc)
    await db_session.commit()
    await db_session.refresh(doc)
    ingest = await client.post(
        f"/internal/v1/ingest/documents/{doc.id}",
        json={"user_id": kb["owner_id"], "sync": True},
        headers=_internal_headers(),
    )
    assert ingest.status_code == 200
    assert ingest.json()["status"] == "ready"
    return kb, doc


@pytest.mark.asyncio
async def test_internal_rag_search_returns_chunks_without_llm_or_writes(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
) -> None:
    kb, doc = await _create_ingested_kb(client, db_session, auth_headers)
    before = await db_session.scalar(select(func.count(Message.id)))

    resp = await client.post(
        "/internal/v1/rag/search",
        json={"kb_id": kb["id"], "user_id": kb["owner_id"], "query": "差旅报销多久内提交", "max_chars_per_chunk": 100},
        headers=_internal_headers(),
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["chunks"]) >= 1
    first = body["chunks"][0]
    assert first["index"] == 1
    assert first["document_id"] == doc.id
    assert first["filename"] == "expense.md"
    assert len(first["content"]) <= 100
    assert len(body["sources"]) == len(body["chunks"])
    assert body["sources"][0]["document_id"] == doc.id

    after = await db_session.scalar(select(func.count(Message.id)))
    assert after == before


@pytest.mark.asyncio
async def test_internal_rag_search_tenant_auth_and_validation(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
) -> None:
    kb_resp = await client.post("/api/v1/knowledge-bases", json={"name": "agent-empty-kb"}, headers=auth_headers)
    kb = kb_resp.json()
    payload = {"kb_id": kb["id"], "user_id": kb["owner_id"], "query": "任何问题"}

    # 无凭证 / 错误凭证
    assert (await client.post("/internal/v1/rag/search", json=payload)).status_code == 401
    assert (
        await client.post("/internal/v1/rag/search", json=payload, headers=_internal_headers("wrong"))
    ).status_code == 401

    # 空知识库：返回空结果而不是拒答文本（是否拒答由 Agent 决定）
    empty = await client.post("/internal/v1/rag/search", json=payload, headers=_internal_headers())
    assert empty.status_code == 200
    assert empty.json()["chunks"] == []
    assert empty.json()["sources"] == []

    # 跨租户统一 404
    cross = dict(payload, user_id=kb["owner_id"] + 99999)
    assert (await client.post("/internal/v1/rag/search", json=cross, headers=_internal_headers())).status_code == 404

    # 参数校验：空白 query / 越界 top_k
    blank = dict(payload, query="   ")
    assert (await client.post("/internal/v1/rag/search", json=blank, headers=_internal_headers())).status_code == 422
    big_k = dict(payload, top_k=50)
    assert (await client.post("/internal/v1/rag/search", json=big_k, headers=_internal_headers())).status_code == 422


def test_alembic_agent_tables_migration_is_head() -> None:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    root = Path(__file__).resolve().parents[1]
    script = ScriptDirectory.from_config(Config(str(root / "alembic.ini")))
    assert script.get_heads() == ["c5e1d7a3b9f2"]
    rev = script.get_revision("c5e1d7a3b9f2")
    assert rev is not None
    assert rev.down_revision == "a8c4e2f91b30"
    src = Path(rev.path).read_text(encoding="utf-8")
    for table in ("agent_runs", "agent_pending_actions", "audit_logs", "uq_agent_pending_actions_open"):
        assert table in src


@pytest.mark.asyncio
async def test_orm_declares_partial_unique_index_for_open_pending_actions(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
) -> None:
    """create_all 建出的库也带部分唯一索引：同一用户/工具/资源只能有一条 pending，非 pending 不受限。"""
    from datetime import datetime, timedelta, timezone

    from sqlalchemy.exc import IntegrityError

    from app.db.models import AgentPendingAction

    idx = {i.name: i for i in AgentPendingAction.__table__.indexes}
    assert "uq_agent_pending_actions_open" in idx
    assert idx["uq_agent_pending_actions_open"].unique

    kb_resp = await client.post("/api/v1/knowledge-bases", json={"name": "idx-kb"}, headers=auth_headers)
    assert kb_resp.status_code == 201
    user_id = kb_resp.json()["owner_id"]
    expires = datetime.now(timezone.utc) + timedelta(minutes=10)

    def _row(token: str, status: str) -> AgentPendingAction:
        return AgentPendingAction(
            action_token=token,
            user_id=user_id,
            tool_name="retry_failed_document",
            resource_type="document",
            resource_id=424242,
            status=status,
            expires_at=expires,
        )

    db_session.add(_row("a" * 32, "pending"))
    db_session.add(_row("b" * 32, "executed"))
    await db_session.commit()
    db_session.add(_row("c" * 32, "pending"))
    with pytest.raises(IntegrityError):
        await db_session.commit()
    await db_session.rollback()

