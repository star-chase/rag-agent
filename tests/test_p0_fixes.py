"""P0 架构隐患回归测试：
- P0-2: Celery 任务跨独立事件循环（多次 asyncio.run）安全使用 DB 与 Redis，不复现跨 loop 崩溃
- P0-3: 流式问答 ask_stream_isolated 在 LLM 流式生成期间零 DB 会话占用，且两段短事务均正确提交
- P0-4: 多轮追问指代消解 + 上下文隔离缓存键，避免不同对话上文下的同名追问串答
"""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import select

from app.core.redis import close_redis, get_redis
from app.db.models import Document, Message
from app.db.session import AsyncSessionLocal
from app.services import chat_service, llm_service, rag_service
from app.services.query_rewrite_service import (
    is_context_dependent_followup,
    parse_and_validate_contextualized,
)
from app.workers.ingest_tasks import _run_process_document_isolated


def test_p0_2_redis_pool_rotates_cleanly_across_separate_event_loops():
    """在两个独立 asyncio.run() 事件循环中连续调用 get_redis()，连接池应自动重建而不报 loop closed。"""

    def run_in_fresh_loop(key: str, value: str) -> str:
        async def _op() -> str:
            r = get_redis()
            await r.set(key, value, ex=30)
            got = await r.get(key)
            await r.delete(key)
            await close_redis()
            return str(got)

        return asyncio.run(_op())

    with ThreadPoolExecutor(max_workers=1) as pool:
        assert pool.submit(run_in_fresh_loop, "p0:loop:1", "v1").result() == "v1"
        assert pool.submit(run_in_fresh_loop, "p0:loop:2", "v2").result() == "v2"


async def test_p0_2_celery_isolated_runner_survives_consecutive_event_loops(client, auth_headers, db_session):
    """连续两次在独立新事件循环中执行 _run_process_document_isolated，验证不触发跨 loop asyncpg 报错。"""
    kb_resp = await client.post("/api/v1/knowledge-bases", json={"name": "Celery跨Loop库"}, headers=auth_headers)
    kb_id = kb_resp.json()["id"]

    doc_ids: list[int] = []
    for idx in (1, 2):
        up = await client.post(
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            headers=auth_headers,
            files={"file": (f"doc-{idx}.txt", f"第 {idx} 篇制度：弹性打卡九点到十点。".encode(), "text/plain")},
        )
        assert up.status_code == 201
        doc_ids.append(up.json()["id"])

    # 在独立工作线程中先后运行两个全新 asyncio.run() 事件循环（模拟 Celery prefork 连续消费两篇文档）
    with ThreadPoolExecutor(max_workers=1) as pool:
        for doc_id in doc_ids:
            pool.submit(lambda d=doc_id: asyncio.run(_run_process_document_isolated(d))).result()

    for doc_id in doc_ids:
        db_session.expire_all()
        doc = await db_session.get(Document, doc_id)
        assert doc is not None
        assert doc.status == "ready"
        assert doc.chunk_count > 0


async def test_p0_3_ask_stream_holds_zero_db_sessions_during_llm_streaming(
    client, auth_headers, db_session, monkeypatch
):
    """LLM 流式输出期间活跃 DB 会话数必须为 0，且流前后两段短事务均已正确落库。"""
    kb_resp = await client.post("/api/v1/knowledge-bases", json={"name": "流式短事务库"}, headers=auth_headers)
    kb_id = kb_resp.json()["id"]
    await client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        headers=auth_headers,
        files={"file": ("stream.txt", "年假每年十天，入职满一年即可申请。".encode(), "text/plain")},
    )
    conv_id = (
        await client.post("/api/v1/conversations", json={"knowledge_base_id": kb_id}, headers=auth_headers)
    ).json()["id"]

    await chat_service.invalidate_kb_cache(kb_id)

    active_sessions = 0
    sessions_opened = 0

    class TrackingSessionCtx:
        def __init__(self):
            self._inner = AsyncSessionLocal()

        async def __aenter__(self):
            nonlocal active_sessions, sessions_opened
            active_sessions += 1
            sessions_opened += 1
            return await self._inner.__aenter__()

        async def __aexit__(self, exc_type, exc, tb):
            nonlocal active_sessions
            try:
                return await self._inner.__aexit__(exc_type, exc, tb)
            finally:
                active_sessions -= 1

    observed_during_llm: list[int] = []

    async def fake_chat_stream(_messages):
        observed_during_llm.append(active_sessions)
        yield "年假每年"
        observed_during_llm.append(active_sessions)
        yield "十天 [1]。"

    monkeypatch.setattr(llm_service, "chat_stream", fake_chat_stream)

    conv_row = await db_session.execute(select(Document).where(Document.knowledge_base_id == kb_id))
    assert conv_row.first() is not None

    # 拿到当前用户 id
    from app.db.models import Conversation

    conv = await db_session.get(Conversation, conv_id)
    assert conv is not None

    events: list[dict] = []
    async for raw in chat_service.ask_stream_isolated(
        conv.user_id,
        conv_id,
        kb_id,
        "年假有几天？",
        session_factory=TrackingSessionCtx,
    ):
        events.append(json.loads(raw))

    assert observed_during_llm == [0, 0], f"LLM 流式期间仍持有 DB 会话: {observed_during_llm}"
    assert sessions_opened == 2, "应仅开启两段短会话（检索写 user + 结束写 assistant）"
    assert active_sessions == 0
    assert events[0]["type"] == "sources"
    assert events[-1]["type"] == "done"

    # 验证 user 与 assistant 消息均已独立提交落库
    msgs = list(
        await db_session.scalars(
            select(Message).where(Message.conversation_id == conv_id).order_by(Message.id)
        )
    )
    assert [m.role for m in msgs] == ["user", "assistant"]
    assert msgs[1].content == "年假每年十天 [1]。"


def test_p0_4_followup_detection_and_parser():
    """区分独立自包含问题与依赖上文的追问，避免误伤常规热点缓存。"""
    assert is_context_dependent_followup("每周工作几天？") is False
    assert is_context_dependent_followup("出差补贴是多少？") is False
    assert is_context_dependent_followup("弹性打卡时间是？") is False

    assert is_context_dependent_followup("怎么申请？") is True
    assert is_context_dependent_followup("那报销呢？") is True
    assert is_context_dependent_followup("它多少钱？") is True
    assert is_context_dependent_followup("具体标准是多少？") is True
    assert is_context_dependent_followup("对比一下两者") is True

    assert parse_and_validate_contextualized("怎么申请？", '{"standalone": "年假怎么申请？"}') == "年假怎么申请？"
    assert parse_and_validate_contextualized("怎么申请？", '{"standalone": "怎么申请？"}') is None


async def test_p0_4_multiturn_followup_cache_isolation_and_contextualization(
    client, auth_headers, db_session, monkeypatch
):
    """同库两个不同上文会话先后追问「怎么申请？」：
    1. 未开改写时因历史指纹不同绝不串缓存；
    2. 注入指代消解器时按独立补全句检索各自文档，且数据库仍保留用户原追问。
    """
    kb_resp = await client.post("/api/v1/knowledge-bases", json={"name": "多轮隔离库"}, headers=auth_headers)
    kb_id = kb_resp.json()["id"]

    await client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        headers=auth_headers,
        files={"file": ("leave.md", "# 年假\n\n年假需提前 3 天在 OA 系统提交年假申请。".encode(), "text/plain")},
    )
    await client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        headers=auth_headers,
        files={"file": ("travel.md", "# 出差\n\n出差需提前 5 天在飞书提交差旅申请。".encode(), "text/plain")},
    )
    await chat_service.invalidate_kb_cache(kb_id)

    conv_leave = (
        await client.post("/api/v1/conversations", json={"knowledge_base_id": kb_id}, headers=auth_headers)
    ).json()["id"]
    conv_travel = (
        await client.post("/api/v1/conversations", json={"knowledge_base_id": kb_id}, headers=auth_headers)
    ).json()["id"]

    # 各自先聊不同主题作为第 1 轮历史
    r1 = await client.post(
        f"/api/v1/conversations/{conv_leave}/ask", json={"question": "年假政策是什么？"}, headers=auth_headers
    )
    r2 = await client.post(
        f"/api/v1/conversations/{conv_travel}/ask", json={"question": "出差政策是什么？"}, headers=auth_headers
    )
    assert r1.status_code == 200 and r2.status_code == 200

    # 第 2 轮：两个会话都追问相同的「怎么申请？」（fake 模式下不调外部 LLM，走历史指纹隔离）
    f1 = (
        await client.post(
            f"/api/v1/conversations/{conv_leave}/ask", json={"question": "怎么申请？"}, headers=auth_headers
        )
    ).json()
    f2 = (
        await client.post(
            f"/api/v1/conversations/{conv_travel}/ask", json={"question": "怎么申请？"}, headers=auth_headers
        )
    ).json()
    assert f1["cached"] is False
    assert f2["cached"] is False, "不同上文会话的同名追问绝不能跨会话命中彼此缓存"

    # 测试指代消解链路：注入 contextualizer 把「怎么申请？」按上文补全并用于检索，同时保留用户原问
    from app.db.models import Conversation, User

    conv_obj = await db_session.get(Conversation, conv_travel)
    user_obj = await db_session.get(User, conv_obj.user_id)
    assert conv_obj is not None and user_obj is not None

    seen_retrieval_queries: list[str] = []
    orig_search = rag_service.search_knowledge_base

    async def spy_search(db, target_kb_id, query, top_k=None):
        seen_retrieval_queries.append(query)
        return await orig_search(db, target_kb_id, query, top_k=top_k)

    monkeypatch.setattr(rag_service, "search_knowledge_base", spy_search)

    async def stub_contextualizer(question: str, history: list[dict]) -> str | None:
        if any("出差" in m["content"] for m in history):
            return "出差怎么申请？"
        return None

    res = await chat_service.ask(
        db_session,
        user_obj,
        conv_obj,
        "具体怎么申请？",
        contextualizer=stub_contextualizer,
    )
    await db_session.commit()
    assert seen_retrieval_queries == ["出差怎么申请？"]
    assert any(s["filename"] == "travel.md" for s in res["sources"])

    # 校验落库仍保留用户原始追问而非改写句
    msgs = await chat_service.list_messages(db_session, conv_obj)
    user_msgs = [m.content for m in msgs if m.role == "user"]
    assert user_msgs[-1] == "具体怎么申请？"


def test_history_fingerprint_matches_java_compact_json_vector():
    """Python 与 Java 对多轮历史指纹必须采用一致的紧凑 JSON 序列化，保证缓存键互通。"""
    history = [
        {"role": "user", "content": "  年假有几天？ "},
        {"role": "assistant", "content": "入职满一年有 5 天年假。"},
    ]
    assert chat_service._history_fingerprint(history) == "243ba5f08ff9"


async def test_delete_document_runs_side_effects_only_after_commit(monkeypatch):
    """删除文档在数据库 commit 失败时，绝不能提前删除对象存储文件或清缓存。"""
    import pytest

    from app.api.routes import documents as doc_routes

    deleted_keys: list[str] = []
    invalidated_kbs: list[int] = []

    class FakeStorage:
        async def delete(self, key: str) -> None:
            deleted_keys.append(key)

    class FailingCommitSession:
        def __init__(self) -> None:
            self.deleted = []

        async def delete(self, obj) -> None:
            self.deleted.append(obj)

        async def commit(self) -> None:
            raise RuntimeError("simulated db commit failure")

    async def fake_invalidate(kb_id: int) -> None:
        invalidated_kbs.append(kb_id)

    monkeypatch.setattr(doc_routes, "get_storage", lambda: FakeStorage())
    monkeypatch.setattr(doc_routes, "invalidate_kb_cache", fake_invalidate)

    fake_doc = Document(
        knowledge_base_id=42,
        filename="rollback.md",
        storage_key="kb/42/u1/rollback.md",
        file_type="md",
        file_size=10,
    )
    fake_db = FailingCommitSession()

    with pytest.raises(RuntimeError, match="simulated db commit failure"):
        await doc_routes.delete_document(doc=fake_doc, db=fake_db)

    assert len(fake_db.deleted) == 1
    assert deleted_keys == []
    assert invalidated_kbs == []


async def test_delete_kb_runs_side_effects_only_after_commit(monkeypatch):
    """删除知识库在数据库 commit 失败时，绝不能提前删除对象存储文件或清缓存。"""
    import pytest

    from app.api.routes import knowledge_bases as kb_routes
    from app.db.models import KnowledgeBase

    deleted_keys: list[str] = []
    invalidated_kbs: list[int] = []

    class FakeStorage:
        async def delete(self, key: str) -> None:
            deleted_keys.append(key)

    class FailingCommitSession:
        def __init__(self) -> None:
            self.deleted = []

        async def scalars(self, _stmt):
            return ["kb/99/u1/a.md", "kb/99/u2/b.md"]

        async def delete(self, obj) -> None:
            self.deleted.append(obj)

        async def flush(self) -> None:
            pass

        async def commit(self) -> None:
            raise RuntimeError("simulated kb commit failure")

    async def fake_invalidate(kb_id: int) -> None:
        invalidated_kbs.append(kb_id)

    monkeypatch.setattr(kb_routes, "get_storage", lambda: FakeStorage())
    monkeypatch.setattr(kb_routes, "invalidate_kb_cache", fake_invalidate)

    fake_kb = KnowledgeBase(id=99, name="rollback-kb", owner_id=1)
    fake_db = FailingCommitSession()

    with pytest.raises(RuntimeError, match="simulated kb commit failure"):
        await kb_routes.delete_kb(kb=fake_kb, db=fake_db)

    assert len(fake_db.deleted) == 1
    assert deleted_keys == []
    assert invalidated_kbs == []


async def test_upload_document_cleans_up_orphan_file_when_commit_fails(monkeypatch):
    """S2: 上传文档写库/提交失败时，必须清理已写入对象存储的文件，不留孤儿文件。"""
    import io

    import pytest
    from fastapi import Response, UploadFile

    from app.api.routes import documents as doc_routes
    from app.db.models import KnowledgeBase

    uploaded_keys: list[str] = []
    deleted_keys: list[str] = []

    class FakeStorage:
        async def upload(self, key: str, data: bytes, content_type: str | None = None) -> None:
            uploaded_keys.append(key)

        async def delete(self, key: str) -> None:
            deleted_keys.append(key)

    class FailingCommitSession:
        def __init__(self) -> None:
            self.rolled_back = False

        def add(self, _obj) -> None:
            pass

        async def flush(self) -> None:
            pass

        async def commit(self) -> None:
            raise RuntimeError("simulated upload commit failure")

        async def rollback(self) -> None:
            self.rolled_back = True

    monkeypatch.setattr(doc_routes, "get_storage", lambda: FakeStorage())
    fake_kb = KnowledgeBase(id=77, name="s2-kb", owner_id=1)
    fake_db = FailingCommitSession()
    upload = UploadFile(filename="orphan.md", file=io.BytesIO(b"# orphan"))

    with pytest.raises(RuntimeError, match="simulated upload commit failure"):
        await doc_routes.upload_document(kb_id=77, response=Response(), file=upload, kb=fake_kb, db=fake_db)

    assert fake_db.rolled_back is True
    assert len(uploaded_keys) == 1
    assert deleted_keys == uploaded_keys


async def test_lookup_cache_or_resolve_skips_contextualize_on_hist_cache_hit(monkeypatch):
    """S6: 同上下文追问命中本地 hist 缓存时，直接返回缓存结果，不再调用 contextualize LLM。"""
    store: dict[str, dict] = {}

    async def fake_get(key: str):
        return store.get(key)

    async def fake_set(key: str, answer: str, sources: list[dict], ttl: int = 3600):
        store[key] = {"answer": answer, "sources": sources}

    monkeypatch.setattr(chat_service, "_get_cached_answer", fake_get)
    monkeypatch.setattr(chat_service, "_set_cached_answer", fake_set)

    calls = 0

    async def spy_contextualizer(_q: str, _history: list[dict]) -> str | None:
        nonlocal calls
        calls += 1
        return "年假怎么申请？"

    history = [
        {"role": "user", "content": "年假有几天？"},
        {"role": "assistant", "content": "入职满一年有 5 天年假。"},
    ]
    # 首次未命中：调用一次 contextualizer，返回 ctx + hist 双键
    cached1, query1, keys1 = await chat_service.lookup_cache_or_resolve(
        7, "那怎么申请？", history, contextualizer=spy_contextualizer
    )
    assert cached1 is None
    assert query1 == "年假怎么申请？"
    assert calls == 1
    await chat_service._set_cached_answer_keys(keys1, "提前 3 天在 OA 申请。", [])

    # 第二次相同追问与历史：直接命中 hist 缓存，contextualizer 调用次数保持为 1
    cached2, _query2, _keys2 = await chat_service.lookup_cache_or_resolve(
        7, "那怎么申请？", history, contextualizer=spy_contextualizer
    )
    assert cached2 is not None
    assert cached2["answer"] == "提前 3 天在 OA 申请。"
    assert calls == 1


async def test_get_history_returns_only_latest_ten_in_chronological_order(client, auth_headers, db_session):
    """S8: get_history 仅通过 SQL ORDER BY id DESC LIMIT 10 返回最近 10 条并按时间正序排列。"""
    from app.db.models import Conversation

    kb_id = (
        await client.post("/api/v1/knowledge-bases", json={"name": "s8-hist-kb"}, headers=auth_headers)
    ).json()["id"]
    conv_id = (
        await client.post("/api/v1/conversations", json={"knowledge_base_id": kb_id}, headers=auth_headers)
    ).json()["id"]

    conv = await db_session.get(Conversation, conv_id)
    assert conv is not None
    for i in range(1, 16):
        db_session.add(
            Message(conversation_id=conv_id, role="user" if i % 2 else "assistant", content=f"msg-{i}")
        )
    await db_session.commit()

    history = await chat_service.get_history(db_session, conv)
    assert len(history) == 10
    assert [h["content"] for h in history] == [f"msg-{i}" for i in range(6, 16)]


async def test_upload_dispatch_failure_returns_202_and_retry_succeeds(client, auth_headers, monkeypatch):
    """N10: 文档落库后触发摄入失败返回 202 + failed，用户可通过 /documents/{id}/retry 重试而非重复上传。"""
    from app.api.routes import documents as doc_routes

    kb_id = (
        await client.post("/api/v1/knowledge-bases", json={"name": "n10-retry-kb"}, headers=auth_headers)
    ).json()["id"]

    real_process = doc_routes.process_document
    should_fail = True

    async def flaky_process(doc_id: int) -> None:
        if should_fail:
            raise RuntimeError("simulated ingest dispatch error")
        await real_process(doc_id)

    monkeypatch.setattr(doc_routes, "process_document", flaky_process)

    upload_resp = await client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        headers=auth_headers,
        files={"file": ("retry.md", "# 重试文档\n\n测试重试摄入。".encode(), "text/markdown")},
    )
    assert upload_resp.status_code == 202
    doc = upload_resp.json()
    assert doc["status"] == "failed"
    assert "simulated ingest dispatch error" in (doc["error_message"] or "")

    # 修复故障后调用重试接口成功变为 ready
    should_fail = False
    retry_resp = await client.post(f"/api/v1/documents/{doc['id']}/retry", headers=auth_headers)
    assert retry_resp.status_code == 200
    retried = retry_resp.json()
    assert retried["status"] == "ready"
    assert retried["error_message"] is None
    assert retried["chunk_count"] >= 1

    # 已 ready 文档再次调用 retry 返回 409
    again_resp = await client.post(f"/api/v1/documents/{doc['id']}/retry", headers=auth_headers)
    assert again_resp.status_code == 409

    # PATCH 知识库同样刷新 updated_at 且不会触发 DetachedInstanceError / MissingGreenlet
    patch_resp = await client.patch(
        f"/api/v1/knowledge-bases/{kb_id}",
        json={"name": "n10-retry-kb-renamed"},
        headers=auth_headers,
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["name"] == "n10-retry-kb-renamed"


def test_alembic_migrations_cover_parent_chunks_and_jieba_index():
    """N16: Alembic 迁移链保持单头且包含 parent_chunks、chunks.parent_id 与 pg_jieba GIN 索引。"""
    from pathlib import Path

    from alembic.config import Config
    from alembic.script import ScriptDirectory

    root = Path(__file__).resolve().parents[1]
    script = ScriptDirectory.from_config(Config(str(root / "alembic.ini")))
    heads = script.get_heads()
    # 迁移链保持单头；Java Agent 层表（c5e1d7a3b9f2）追加在 a8c4e2f91b30 之后
    assert len(heads) == 1

    head_rev = script.get_revision("a8c4e2f91b30")
    assert head_rev is not None
    assert head_rev.down_revision == "17925b6e1dbf"
    src = Path(head_rev.path).read_text(encoding="utf-8")
    assert "parent_chunks" in src
    assert "parent_id" in src
    assert "pg_jieba" in src
    assert "idx_chunks_content_jieba" in src
