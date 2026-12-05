"""条件受限 Query Rewrite 单测与真实 PG 检索集成测试。"""

from __future__ import annotations

import pytest

from app.config import settings
from app.services import chat_service, rag_service
from app.services.query_rewrite_service import parse_and_validate_rewrite, rewrite_query
from app.services.rag_service import RetrievedChunk, _merge_candidates


def test_parse_and_validate_rewrite_guards():
    assert parse_and_validate_rewrite("年价几天？", '{"rewritten": "年假几天？"}') == "年假几天？"
    assert (
        parse_and_validate_rewrite("保销多久打款", '好的：{"rewritten": "报销多久打款"}')
        == "报销多久打款"
    )
    assert parse_and_validate_rewrite("年假几天？", '{"rewritten": "年假几天"}') is None
    long_text = "公司年假和病假以及婚假产假陪产假丧假调休和加班补贴全部规则详细说明" * 2
    assert parse_and_validate_rewrite("年价几天", f'{{"rewritten": "{long_text}"}}') is None
    assert parse_and_validate_rewrite("年价几天", '{"rewritten": "年假几天\\n补充说明"}') is None
    assert parse_and_validate_rewrite("年价几天", "直接返回纯文本") is None


async def test_rewrite_query_skips_in_fake_mode_without_injected_rewriter(monkeypatch):
    monkeypatch.setattr(settings, "llm_mode", "fake")
    monkeypatch.setattr(settings, "query_rewrite_enabled", True)
    assert await rewrite_query("年价几天") is None


async def test_rewrite_query_fail_soft_on_exception(monkeypatch):
    monkeypatch.setattr(settings, "query_rewrite_enabled", True)

    async def broken(_query: str) -> str | None:
        raise RuntimeError("upstream timeout")

    assert await rewrite_query("年价几天", rewriter=broken) is None


async def test_rewrite_query_respects_disabled_flag(monkeypatch):
    monkeypatch.setattr(settings, "query_rewrite_enabled", False)
    called = False

    async def stub(_query: str) -> str | None:
        nonlocal called
        called = True
        return "年假几天"

    assert await rewrite_query("年价几天", rewriter=stub) is None
    assert called is False


def test_merge_candidates_dedups_and_keeps_best_score():
    from types import SimpleNamespace

    c1 = SimpleNamespace(id=1, content="A")
    c2 = SimpleNamespace(id=2, content="B")
    c3 = SimpleNamespace(id=3, content="C")

    merged = _merge_candidates(
        [RetrievedChunk(chunk=c1, score=0.02, similarity=0.40), RetrievedChunk(chunk=c2, score=0.01, similarity=0.36)],
        [RetrievedChunk(chunk=c2, score=0.03, similarity=0.65), RetrievedChunk(chunk=c3, score=0.025, similarity=0.55)],
        limit=5,
    )
    assert [item.chunk.id for item in merged] == [2, 3, 1]
    assert merged[0].score == pytest.approx(0.03)
    assert merged[0].similarity == pytest.approx(0.65)


async def _seed_policy_kb(client, auth_headers) -> int:
    resp = await client.post(
        "/api/v1/knowledge-bases", json={"name": "改写测试库"}, headers=auth_headers
    )
    kb_id = resp.json()["id"]
    content = "# 年假制度\n\n员工入职满一年后享有年假，标准为每年 10 天，未休完可结转至次年 3 月 31 日。"
    resp = await client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        headers=auth_headers,
        files={"file": ("leave-policy.md", content.encode(), "text/plain")},
    )
    assert resp.status_code == 201
    return kb_id


async def test_conditional_rewrite_skips_when_first_pass_hits(client, auth_headers, db_session):
    """首轮命中时不触发改写，保证常规查询零额外延迟。"""
    kb_id = await _seed_policy_kb(client, auth_headers)
    calls = 0

    async def counting_rewriter(q: str) -> str | None:
        nonlocal calls
        calls += 1
        return q + "改写"

    res = await rag_service.search_knowledge_base_with_meta(
        db_session, kb_id, "年假", top_k=3, rewriter=counting_rewriter
    )
    assert res.chunks
    assert res.rewrite_llm_called is False
    assert res.rewrite_applied is False
    assert res.rewrite_triggered is False
    assert res.rewritten_query is None
    assert calls == 0


async def test_conditional_rewrite_recovers_empty_first_pass_and_preserves_original_question(
    client, auth_headers, db_session, monkeypatch
):
    """首轮无结果时最多改写 1 次并再检索；若仍无结果则拒答，且落库始终保留原问题。"""
    kb_id = await _seed_policy_kb(client, auth_headers)

    orig_retrieve_once = rag_service._retrieve_once
    seen_queries: list[str] = []

    async def fake_retrieve_once(db, target_kb_id, query, top_k):
        seen_queries.append(query)
        if "年价" in query:
            return [], 0
        return await orig_retrieve_once(db, target_kb_id, query, top_k)

    monkeypatch.setattr(rag_service, "_retrieve_once", fake_retrieve_once)

    rewrite_calls = 0

    async def typo_rewriter(q: str) -> str | None:
        nonlocal rewrite_calls
        rewrite_calls += 1
        return q.replace("年价", "年假")

    res = await rag_service.search_knowledge_base_with_meta(
        db_session, kb_id, "年价有多少天？", top_k=3, rewriter=typo_rewriter
    )
    assert rewrite_calls == 1
    assert res.rewrite_llm_called is True
    assert res.rewrite_applied is True
    assert res.rewrite_triggered is True
    assert res.rewritten_query == "年假有多少天？"
    assert seen_queries == ["年价有多少天？", "年假有多少天？"]
    assert res.chunks and "年假" in res.chunks[0].chunk.content

    # 验证「调用了改写器但未采纳（返回原问或 None）」时两个口径严格区分
    noop_calls = 0

    async def unchanged_rewriter(q: str) -> str | None:
        nonlocal noop_calls
        noop_calls += 1
        return q

    res_noop = await rag_service.search_knowledge_base_with_meta(
        db_session, kb_id, "年价有多少天？", top_k=3, rewriter=unchanged_rewriter
    )
    assert noop_calls == 1
    assert res_noop.rewrite_llm_called is True
    assert res_noop.rewrite_applied is False
    assert res_noop.rewrite_triggered is False
    assert res_noop.rewritten_query is None

    async def noop_empty_retrieve(db, target_kb_id, query, top_k):
        return [], 0

    monkeypatch.setattr(rag_service, "_retrieve_once", noop_empty_retrieve)

    conv_resp = await client.post(
        "/api/v1/conversations",
        json={"knowledge_base_id": kb_id, "title": "错别字拒答"},
        headers=auth_headers,
    )
    conv_id = conv_resp.json()["id"]
    ask_resp = await client.post(
        f"/api/v1/conversations/{conv_id}/ask",
        json={"question": "公司有通勒班车吗？"},
        headers=auth_headers,
    )
    assert ask_resp.status_code == 200
    assert ask_resp.json()["answer"] == rag_service.REFUSAL_TEXT
    assert ask_resp.json()["sources"] == []

    msgs = (await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=auth_headers)).json()
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "公司有通勒班车吗？"
    assert chat_service._cache_key(kb_id, "公司有通勒班车吗？") != chat_service._cache_key(
        kb_id, "公司有通勤班车吗？"
    )
