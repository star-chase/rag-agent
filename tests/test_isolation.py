"""多租户与跨知识库隔离测试：覆盖 HTTP 全端点、检索双路、缓存键与 MCP 工具。"""

from __future__ import annotations

import pytest

from app.mcp.tools import ToolError, ask_knowledge, list_knowledge_bases, search_knowledge, upload_document
from app.services import chat_service, embedding_service, rag_service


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


async def _create_kb_with_doc(
    client,
    headers: dict[str, str],
    kb_name: str,
    filename: str,
    content: str,
) -> tuple[int, int]:
    kb_resp = await client.post("/api/v1/knowledge-bases", json={"name": kb_name}, headers=headers)
    assert kb_resp.status_code == 201
    kb_id = kb_resp.json()["id"]

    doc_resp = await client.post(
        f"/api/v1/knowledge-bases/{kb_id}/documents",
        headers=headers,
        files={"file": (filename, content.encode("utf-8"), "text/plain")},
    )
    assert doc_resp.status_code == 201
    return kb_id, doc_resp.json()["id"]


async def test_cross_user_http_endpoints_return_404_and_preserve_owner_data(client):
    """User B 对 User A 的知识库、文档、会话执行全部读写删操作，一律返回 404 不泄露存在性。"""
    alice = await _register_and_login(client, "iso-alice@test.com", "Alice")
    bob = await _register_and_login(client, "iso-bob@test.com", "Bob")

    kb_id, doc_id = await _create_kb_with_doc(
        client,
        alice,
        "Alice 私密库",
        "secret.txt",
        "阿尔法项目代号：A-9901，仅限 Alice 查阅。",
    )
    conv_resp = await client.post(
        "/api/v1/conversations",
        json={"knowledge_base_id": kb_id, "title": "Alice 会话"},
        headers=alice,
    )
    assert conv_resp.status_code == 201
    conv_id = conv_resp.json()["id"]

    # 知识库 CRUD 越权
    assert (await client.get(f"/api/v1/knowledge-bases/{kb_id}", headers=bob)).status_code == 404
    assert (
        await client.patch(f"/api/v1/knowledge-bases/{kb_id}", json={"name": "篡改"}, headers=bob)
    ).status_code == 404
    assert (await client.delete(f"/api/v1/knowledge-bases/{kb_id}", headers=bob)).status_code == 404

    # 文档上传 / 列表 / 详情 / 状态 / 分块 / 删除 越权
    assert (
        await client.post(
            f"/api/v1/knowledge-bases/{kb_id}/documents",
            headers=bob,
            files={"file": ("evil.txt", b"inject", "text/plain")},
        )
    ).status_code == 404
    assert (await client.get(f"/api/v1/knowledge-bases/{kb_id}/documents", headers=bob)).status_code == 404
    assert (await client.get(f"/api/v1/documents/{doc_id}", headers=bob)).status_code == 404
    assert (await client.get(f"/api/v1/documents/{doc_id}/status", headers=bob)).status_code == 404
    assert (await client.get(f"/api/v1/documents/{doc_id}/chunks", headers=bob)).status_code == 404
    assert (await client.delete(f"/api/v1/documents/{doc_id}", headers=bob)).status_code == 404

    # 会话创建（绑定他人 kb_id）、消息读取、非流式问答、流式问答、删除 越权
    assert (
        await client.post("/api/v1/conversations", json={"knowledge_base_id": kb_id}, headers=bob)
    ).status_code == 404
    assert (await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=bob)).status_code == 404
    assert (
        await client.post(
            f"/api/v1/conversations/{conv_id}/ask",
            json={"question": "阿尔法项目代号是什么？"},
            headers=bob,
        )
    ).status_code == 404
    assert (
        await client.post(
            f"/api/v1/conversations/{conv_id}/ask-stream",
            json={"question": "阿尔法项目代号是什么？"},
            headers=bob,
        )
    ).status_code == 404
    assert (await client.delete(f"/api/v1/conversations/{conv_id}", headers=bob)).status_code == 404

    # 越权删除尝试后，Alice 的资源仍完好可读
    assert (await client.get(f"/api/v1/knowledge-bases/{kb_id}", headers=alice)).status_code == 200
    assert (await client.get(f"/api/v1/documents/{doc_id}", headers=alice)).status_code == 200
    assert (await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=alice)).status_code == 200


async def test_same_user_cross_kb_retrieval_and_cache_isolation(client, db_session):
    """同一用户下两个知识库的向量检索、关键词检索、混合检索与 Redis 问答缓存互不串扰。"""
    headers = await _register_and_login(client, "iso-multikb@test.com", "MultiKB")

    kb_a, _ = await _create_kb_with_doc(
        client,
        headers,
        "火星制度库",
        "mars-rules.md",
        "# 火星补贴\n\n火星基地出差补贴为每日 888 元，审批人：火星站长。",
    )
    kb_b, _ = await _create_kb_with_doc(
        client,
        headers,
        "木星制度库",
        "jupiter-rules.md",
        "# 木星补贴\n\n木星基地出差补贴为每日 666 元，审批人：木星舰长。",
    )

    qvec = await embedding_service.embed_query("木星基地出差补贴")
    vec_a = await rag_service._vector_search(db_session, kb_a, qvec, limit=10)
    kw_a = await rag_service._keyword_search(db_session, kb_a, "木星基地出差补贴", limit=10)
    hybrid_a = await rag_service.search_knowledge_base(db_session, kb_a, "木星基地出差补贴", top_k=5)

    assert vec_a and all(c.knowledge_base_id == kb_a for c in vec_a)
    assert all(c.knowledge_base_id == kb_a for c in kw_a)
    assert all(item.chunk.knowledge_base_id == kb_a for item in hybrid_a)
    assert all("木星舰长" not in item.chunk.content for item in hybrid_a)

    conv_a = (
        await client.post("/api/v1/conversations", json={"knowledge_base_id": kb_a}, headers=headers)
    ).json()["id"]
    conv_b = (
        await client.post("/api/v1/conversations", json={"knowledge_base_id": kb_b}, headers=headers)
    ).json()["id"]

    await chat_service.invalidate_kb_cache(kb_a)
    await chat_service.invalidate_kb_cache(kb_b)

    same_question = "出差补贴是多少？"
    ans_a1 = (
        await client.post(f"/api/v1/conversations/{conv_a}/ask", json={"question": same_question}, headers=headers)
    ).json()
    ans_b1 = (
        await client.post(f"/api/v1/conversations/{conv_b}/ask", json={"question": same_question}, headers=headers)
    ).json()

    assert ans_a1["cached"] is False
    assert ans_b1["cached"] is False
    assert any(s["filename"] == "mars-rules.md" for s in ans_a1["sources"])
    assert all(s["filename"] != "jupiter-rules.md" for s in ans_a1["sources"])
    assert any(s["filename"] == "jupiter-rules.md" for s in ans_b1["sources"])
    assert all(s["filename"] != "mars-rules.md" for s in ans_b1["sources"])

    up_resp = await client.post(
        f"/api/v1/knowledge-bases/{kb_a}/documents",
        headers=headers,
        files={"file": ("mars-extra.txt", "火星补充说明：交通实报实销。".encode(), "text/plain")},
    )
    assert up_resp.status_code == 201

    ans_a2 = (
        await client.post(f"/api/v1/conversations/{conv_a}/ask", json={"question": same_question}, headers=headers)
    ).json()
    ans_b2 = (
        await client.post(f"/api/v1/conversations/{conv_b}/ask", json={"question": same_question}, headers=headers)
    ).json()
    assert ans_a2["cached"] is False
    assert ans_b2["cached"] is True


async def test_mcp_real_cross_user_and_cross_kb_isolation(client, monkeypatch):
    """MCP 入口：真实双用户越权访问对方存在的 kb_id 一律报不存在；同用户双库检索互不串库。"""
    alice = await _register_and_login(client, "iso-mcp-alice@test.com", "McpAlice")
    bob = await _register_and_login(client, "iso-mcp-bob@test.com", "McpBob")

    alice_kb1, _ = await _create_kb_with_doc(
        client, alice, "Alice-KB1", "a1.md", "量子密钥仅存在于 Alice-KB1。"
    )
    alice_kb2, _ = await _create_kb_with_doc(
        client, alice, "Alice-KB2", "a2.md", "光子通道仅存在于 Alice-KB2。"
    )
    bob_kb, _ = await _create_kb_with_doc(
        client, bob, "Bob-KB", "b1.md", "Bob 专属文档内容。"
    )

    monkeypatch.setenv("MCP_USER_EMAIL", "iso-mcp-bob@test.com")
    monkeypatch.setenv("MCP_ALLOW_WRITE", "1")
    for fn, args in (
        (search_knowledge, {"query": "量子密钥", "kb_id": alice_kb1}),
        (ask_knowledge, {"question": "量子密钥在哪？", "kb_id": alice_kb1}),
        (upload_document, {"filename": "hack.md", "content": "x", "kb_id": alice_kb1}),
    ):
        with pytest.raises(ToolError) as excinfo:
            await fn(args)
        assert "不存在" in str(excinfo.value)

    bob_list = await list_knowledge_bases({})
    assert f"id={bob_kb}" in bob_list
    assert f"id={alice_kb1}" not in bob_list
    assert f"id={alice_kb2}" not in bob_list

    monkeypatch.setenv("MCP_USER_EMAIL", "iso-mcp-alice@test.com")
    hit_kb1 = await search_knowledge({"query": "量子密钥", "kb_id": alice_kb1})
    assert "a1.md" in hit_kb1 and "a2.md" not in hit_kb1

    hit_kb2 = await search_knowledge({"query": "光子通道", "kb_id": alice_kb2})
    assert "a2.md" in hit_kb2 and "a1.md" not in hit_kb2
