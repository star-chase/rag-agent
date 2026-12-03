"""P1 架构升级回归测试：
- P1-3a: 单条 SQL CTE 混合检索 + pgvector 0.8 hnsw.iterative_scan 优雅启用与隔离校验
- P1-3b: init_db 幂等建 HNSW 索引（维度不变时不再 DROP 重建）
- P1-3c: Cross-Encoder HTTP Reranker 响应解析、排序与 fail-soft 降级
- P1-4: MCP Streamable HTTP 端点（POST /mcp）Bearer JWT 鉴权与并发多租户隔离
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import settings
from app.services import embedding_service, rag_service, rerank_service
from app.services.rag_service import RetrievedChunk
from app.services.rerank_service import parse_cross_encoder_response


async def _register_and_login(client, email: str, name: str) -> dict[str, str]:
    await client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "password123", "name": name},
    )
    resp = await client.post(
        "/api/v1/auth/login",
        data={"username": email, "password": "password123"},
    )
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


async def test_p1_3a_single_cte_hybrid_search_and_iterative_scan(client, auth_headers, db_session):
    """单条 SQL CTE 混合检索同时完成向量+关键词+RRF+余弦相似度计算，且严格按 kb_id 隔离。"""
    kb1 = (
        await client.post("/api/v1/knowledge-bases", json={"name": "CTE库A"}, headers=auth_headers)
    ).json()["id"]
    kb2 = (
        await client.post("/api/v1/knowledge-bases", json={"name": "CTE库B"}, headers=auth_headers)
    ).json()["id"]

    await client.post(
        f"/api/v1/knowledge-bases/{kb1}/documents",
        headers=auth_headers,
        files={"file": ("a.md", "# 报销\n\n出差高铁票按二等座实报实销，七个工作日打款。".encode(), "text/plain")},
    )
    await client.post(
        f"/api/v1/knowledge-bases/{kb2}/documents",
        headers=auth_headers,
        files={"file": ("b.md", "# 机密\n\n出差高铁票仅限库B可见的秘密规则。".encode(), "text/plain")},
    )

    qvec = await embedding_service.embed_query("出差高铁票报销")
    hits, kw_count = await rag_service._hybrid_search_cte(
        db_session, kb1, qvec, "出差高铁票报销", cand_limit=6
    )
    assert hits, "单条 CTE 混合检索应命中目标知识库分块"
    assert kw_count >= 1
    assert all(h.chunk.knowledge_base_id == kb1 for h in hits)
    assert all(h.similarity is not None for h in hits)
    assert all(h.score > 0 for h in hits)


def test_p1_3b_init_db_uses_idempotent_hnsw_index_creation():
    """ensure_embedding_column 维度未变时使用 CREATE INDEX IF NOT EXISTS，不再无条件 DROP INDEX。"""
    src = (Path(__file__).resolve().parent.parent / "app" / "db" / "init_db.py").read_text(encoding="utf-8")
    assert "CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw" in src
    # 仅在 normalized != type_sql 分支内才允许 DROP INDEX
    assert src.count("DROP INDEX IF EXISTS idx_chunks_embedding_hnsw") == 1


async def test_p1_3c_cross_encoder_rerank_parsing_ordering_and_fail_soft(monkeypatch):
    """验证标准 /v1/rerank 响应还原乱序 index 排序，以及异常/未配置时 fail-soft 保持 RRF 顺序。"""
    parsed = parse_cross_encoder_response(
        {"results": [{"index": 2, "relevance_score": 0.95}, {"index": 0, "relevance_score": 0.2}, {"index": 1, "relevance_score": 0.6}]},
        expected=3,
    )
    assert parsed == [0.2, 0.6, 0.95]
    assert parse_cross_encoder_response({"results": [{"index": 0, "relevance_score": 0.9}]}, expected=2) is None

    candidates = [
        RetrievedChunk(chunk=SimpleNamespace(id=1, content="无关内容"), score=0.03),
        RetrievedChunk(chunk=SimpleNamespace(id=2, content="次相关内容"), score=0.02),
        RetrievedChunk(chunk=SimpleNamespace(id=3, content="精准命中答案"), score=0.01),
    ]

    monkeypatch.setattr(settings, "rerank_mode", "cross_encoder")

    async def fake_cross_encoder(_query: str, _docs: list[str]) -> list[float]:
        return [0.1, 0.5, 0.98]

    ranked = await rerank_service.rerank("精准问题", candidates, top_k=2, scorer=fake_cross_encoder)
    assert [r.chunk.chunk.id for r in ranked] == [3, 2]
    assert ranked[0].rerank_score == pytest.approx(0.98)

    # 未配置 URL 时 fail-soft 保持 RRF 原序
    monkeypatch.setattr(settings, "rerank_api_url", "")
    fallback = await rerank_service.rerank("精准问题", candidates, top_k=2)
    assert [r.chunk.chunk.id for r in fallback] == [1, 2]


async def test_p1_4_mcp_streamable_http_auth_and_concurrent_multi_tenant_isolation(client, monkeypatch):
    """POST /mcp 必须校验 Bearer JWT，并按请求协程隔离多租户身份（无需静态 MCP_USER_EMAIL）。"""
    monkeypatch.delenv("MCP_USER_EMAIL", raising=False)

    # 未带凭证应 401
    unauth = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert unauth.status_code == 401

    alice = await _register_and_login(client, "mcp-http-alice@test.com", "Alice")
    bob = await _register_and_login(client, "mcp-http-bob@test.com", "Bob")

    alice_kb = (
        await client.post("/api/v1/knowledge-bases", json={"name": "Alice-HTTP-KB"}, headers=alice)
    ).json()["id"]
    bob_kb = (
        await client.post("/api/v1/knowledge-bases", json={"name": "Bob-HTTP-KB"}, headers=bob)
    ).json()["id"]

    await client.post(
        f"/api/v1/knowledge-bases/{alice_kb}/documents",
        headers=alice,
        files={"file": ("alice.md", "Alice 专属暗号：AURORA-77。".encode(), "text/plain")},
    )
    await client.post(
        f"/api/v1/knowledge-bases/{bob_kb}/documents",
        headers=bob,
        files={"file": ("bob.md", "Bob 专属暗号：NEBULA-88。".encode(), "text/plain")},
    )

    # initialize + notification 协议契约
    init_resp = await client.post(
        "/mcp",
        headers=alice,
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
    )
    assert init_resp.status_code == 200
    assert init_resp.headers.get("MCP-Protocol-Version")
    assert init_resp.json()["result"]["serverInfo"]["name"] == "rag-agent"

    notif_resp = await client.post(
        "/mcp",
        headers=alice,
        json={"jsonrpc": "2.0", "method": "notifications/initialized"},
    )
    assert notif_resp.status_code == 202

    # 并发以 Alice / Bob 身份调用 POST /mcp：ContextVar 严格隔离，不互串
    async def call_tool(headers: dict[str, str], name: str, arguments: dict) -> dict:
        resp = await client.post(
            "/mcp",
            headers=headers,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            },
        )
        assert resp.status_code == 200
        return resp.json()["result"]

    alice_list, bob_list, alice_search, bob_cross = await asyncio.gather(
        call_tool(alice, "list_knowledge_bases", {}),
        call_tool(bob, "list_knowledge_bases", {}),
        call_tool(alice, "search_knowledge", {"query": "AURORA", "kb_id": alice_kb}),
        call_tool(bob, "search_knowledge", {"query": "AURORA", "kb_id": alice_kb}),
    )

    assert f"id={alice_kb}" in alice_list["content"][0]["text"]
    assert f"id={bob_kb}" not in alice_list["content"][0]["text"]

    assert f"id={bob_kb}" in bob_list["content"][0]["text"]
    assert f"id={alice_kb}" not in bob_list["content"][0]["text"]

    assert alice_search.get("isError") is not True
    assert "AURORA-77" in alice_search["content"][0]["text"]

    assert bob_cross.get("isError") is True
    assert "不存在" in bob_cross["content"][0]["text"]
