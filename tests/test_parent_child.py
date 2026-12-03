"""Parent-Child（Small-to-Big）父子块切分、入库、检索回溯与去重测试。"""
import uuid

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import Chunk, Document, KnowledgeBase, ParentChunk, User
from app.services import rag_service, rerank_service
from app.services.ingest_service import (
    chunk_document_parent_child,
    persist_document_chunks,
)


def test_parent_child_chunking_splits_into_dense_children_preserving_sections():
    """父块保持完整章节边界与大上下文，子块在父块内细粒度切分且不重复拼接章节前缀。"""
    clauses = [
        f"第{i}条规则明确要求灰度发布在错误率超过千分之五时必须自动触发回滚并通知值班负责人。"
        for i in range(1, 16)
    ]
    doc = (
        "# 工程手册\n\n"
        "## 灰度发布规范\n\n"
        + "".join(clauses)
        + "\n\n## 值班响应\n\n"
        "P0 故障要求 5 分钟内响应。"
    )

    bundles = chunk_document_parent_child(
        doc,
        parent_size=600,
        parent_overlap=80,
        child_size=180,
        child_overlap=40,
    )
    assert len(bundles) >= 2

    # 最后一个短章节「值班响应」无需拆成多个子块
    last_bundle = bundles[-1]
    assert last_bundle.parent.section == "工程手册 > 值班响应"
    assert len(last_bundle.children) == 1
    assert "P0 故障" in last_bundle.children[0].content

    # 长章节被拆为多个细粒度子块，且无重复 [章节: ...] 前缀、无跨章节混杂
    publish_bundles = [b for b in bundles if b.parent.section == "工程手册 > 灰度发布规范"]
    assert publish_bundles
    assert any(len(b.children) >= 2 for b in publish_bundles)
    for b in publish_bundles:
        assert len(b.parent.content) <= 600
        assert "P0 故障" not in b.parent.content
        for child in b.children:
            assert len(child.content) <= 180
            assert child.section == "工程手册 > 灰度发布规范"
            assert child.content.count("[章节:") <= 1


def test_parent_child_rejects_child_larger_than_parent():
    with pytest.raises(ValueError, match="child_chunk_size"):
        chunk_document_parent_child("测试文本", parent_size=200, parent_overlap=20, child_size=300, child_overlap=20)


async def test_parent_child_persist_expand_and_dedup_siblings(db_session: AsyncSession):
    """端到端验证：子块建向量/全文索引 → 命中同父块多个兄弟子块 → 合并去重并回溯完整父块给 LLM 与 Rerank。"""
    user = User(
        email=f"pc-{uuid.uuid4().hex[:8]}@test.com",
        hashed_password="x",  # noqa: S106
        name="pc",
    )
    db_session.add(user)
    await db_session.flush()
    kb = KnowledgeBase(name="parent-child-kb", owner_id=user.id)
    db_session.add(kb)
    await db_session.flush()
    doc = Document(
        knowledge_base_id=kb.id,
        filename="reimbursement.md",
        storage_key=f"test/{uuid.uuid4().hex}/reimbursement.md",
        file_type="md",
        file_size=1024,
        status="ready",
    )
    db_session.add(doc)
    await db_session.flush()

    # 同一父块内的前半段含「差旅报销审批单」「量子核销码」，后半段含远距离前置条件「必须附带登机牌原件与发票联」
    long_section = (
        "## 差旅报销细则\n\n"
        "员工提交差旅报销审批单时需先在 OA 录入量子核销码并选择成本中心。\n\n"
        + "常规差旅住宿标准遵循一线城市上限六百元、二线城市上限四百五十元的既定核算口径执行。\n\n" * 6
        + "特别补充说明：所有机票与高铁票的量子核销码审核都必须附带登机牌原件与纸质发票联，否则财务退单。"
    )

    old_strategy = settings.chunk_strategy
    old_p_size, old_p_ov = settings.parent_chunk_size, settings.parent_chunk_overlap
    old_c_size, old_c_ov = settings.child_chunk_size, settings.child_chunk_overlap
    settings.chunk_strategy = "parent_child"
    settings.parent_chunk_size = 1000
    settings.parent_chunk_overlap = 100
    settings.child_chunk_size = 180
    settings.child_chunk_overlap = 30
    try:
        child_count = await persist_document_chunks(db_session, doc, long_section)
        await db_session.commit()

        parents = list(
            await db_session.scalars(select(ParentChunk).where(ParentChunk.document_id == doc.id))
        )
        children = list(
            await db_session.scalars(select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.seq))
        )
        assert len(parents) == 1
        assert len(children) == child_count >= 3
        assert all(c.parent_id == parents[0].id for c in children)
        assert all(c.embedding is not None for c in children)

        # 检索命中同一父块下的首尾两个兄弟子块（均含「量子核销码」）
        hits = await rag_service.search_knowledge_base(db_session, kb.id, "量子核销码", top_k=5)
        assert len(hits) == 1, "同一父块下的多个兄弟子块应合并去重为 1 条父块上下文"
        hit = hits[0]
        assert hit.parent_id == parents[0].id
        assert hit.matched_child_count >= 2
        assert hit.parent_content == parents[0].content
        # 喂给 LLM 的消息必须包含完整父块（同时含前后半段），而 sources 摘要保留精准子块 + 父块元信息
        messages = rag_service.build_messages("量子核销码要求？", hits)
        system_prompt = messages[0]["content"]
        assert "OA 录入量子核销码" in system_prompt
        assert "必须附带登机牌原件与纸质发票联" in system_prompt

        sources = rag_service.format_sources(hits)
        assert len(sources) == 1
        assert sources[0]["parent_id"] == parents[0].id
        assert sources[0]["matched_child_count"] == hit.matched_child_count
        assert len(sources[0]["snippet"]) <= 200

        # Rerank 打分器拿到的应是完整父块文本（context_content）
        seen_contents: list[str] = []

        async def _capture_scorer(query: str, contents: list[str]) -> list[float]:
            seen_contents.extend(contents)
            return [9.5 for _ in contents]

        old_rerank = settings.rerank_mode
        settings.rerank_mode = "llm"
        try:
            await rerank_service.rerank("量子核销码", hits, top_k=1, scorer=_capture_scorer)
        finally:
            settings.rerank_mode = old_rerank
        assert seen_contents == [parents[0].content]

        # 重新摄入同文档：旧子块与旧父块均被干净替换，无残留孤儿父块
        await persist_document_chunks(db_session, doc, "## 新章节\n\n仅一条短正文。")
        await db_session.commit()
        new_parents = list(
            await db_session.scalars(select(ParentChunk).where(ParentChunk.document_id == doc.id))
        )
        assert len(new_parents) == 1
        assert "仅一条短正文" in new_parents[0].content
    finally:
        settings.chunk_strategy = old_strategy
        settings.parent_chunk_size, settings.parent_chunk_overlap = old_p_size, old_p_ov
        settings.child_chunk_size, settings.child_chunk_overlap = old_c_size, old_c_ov


async def test_parent_child_upload_api_exposes_parent_id_and_cascades_delete(
    client: AsyncClient,
    auth_headers: dict,
    db_session: AsyncSession,
):
    """HTTP 上传在 CHUNK_STRATEGY=parent_child 下返回带 parent_id 的分块，删除文档时级联清理父子块。"""
    resp = await client.post("/api/v1/knowledge-bases", json={"name": "PC API库"}, headers=auth_headers)
    assert resp.status_code == 201
    kb_id = resp.json()["id"]

    body = "## 制度总则\n\n" + ("本条款规定年度考核结果与晋升周期直接挂钩，需经三级评审确认。\n\n" * 12)
    old_strategy = settings.chunk_strategy
    old_c_size, old_c_ov = settings.child_chunk_size, settings.child_chunk_overlap
    settings.chunk_strategy = "parent_child"
    settings.child_chunk_size = 160
    settings.child_chunk_overlap = 30
    try:
        up = await client.post(
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            headers=auth_headers,
            files={"file": ("pc-policy.md", body.encode("utf-8"), "text/markdown")},
        )
        assert up.status_code == 201
        doc_id = up.json()["id"]

        chunks_resp = await client.get(f"/api/v1/documents/{doc_id}/chunks", headers=auth_headers)
        assert chunks_resp.status_code == 200
        chunks = chunks_resp.json()
        assert len(chunks) >= 3
        assert all(c["parent_id"] is not None for c in chunks)

        del_resp = await client.delete(f"/api/v1/documents/{doc_id}", headers=auth_headers)
        assert del_resp.status_code == 204

        remaining_parents = list(
            await db_session.scalars(select(ParentChunk).where(ParentChunk.document_id == doc_id))
        )
        assert remaining_parents == []
    finally:
        settings.chunk_strategy = old_strategy
        settings.child_chunk_size, settings.child_chunk_overlap = old_c_size, old_c_ov
