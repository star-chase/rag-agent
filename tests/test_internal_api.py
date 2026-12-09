"""Python 内部 AI 接口（/internal/v1/*）测试：鉴权、健康检查、摄入调度、指代补全、非流式与流式问答。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from httpx import AsyncClient
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import DEFAULT_DEV_JWT_SECRET, Settings, settings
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
    kb_data = kb_resp.json()
    kb_id = kb_data["id"]
    owner_id = kb_data["owner_id"]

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
        json={"user_id": owner_id, "sync": True},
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
        json={"kb_id": kb_id, "user_id": owner_id, "question": "年假有几天？"},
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
        json={"kb_id": kb_id, "user_id": owner_id, "question": "年假怎么申请？"},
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

    # 6. 纵深防御：跨租户 user_id 调用内部接口统一返回 404（不泄露存在性）
    other_user_id = owner_id + 99999
    assert (
        await client.post(
            f"/internal/v1/ingest/documents/{doc.id}",
            json={"user_id": other_user_id, "sync": True},
            headers=_internal_headers(),
        )
    ).status_code == 404
    assert (
        await client.post(
            "/internal/v1/rag/ask",
            json={"kb_id": kb_id, "user_id": other_user_id, "question": "年假有几天？"},
            headers=_internal_headers(),
        )
    ).status_code == 404
    assert (
        await client.post(
            "/internal/v1/rag/ask-stream",
            json={"kb_id": kb_id, "user_id": other_user_id, "question": "年假有几天？"},
            headers=_internal_headers(),
        )
    ).status_code == 404
    # 缺少 user_id 直接 422 拦截
    assert (
        await client.post(
            "/internal/v1/rag/ask",
            json={"kb_id": kb_id, "question": "年假有几天？"},
            headers=_internal_headers(),
        )
    ).status_code == 422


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
    kb_data = kb_resp.json()
    kb_id = kb_data["id"]
    owner_id = kb_data["owner_id"]

    # 非流式拒答
    ask_resp = await client.post(
        "/internal/v1/rag/ask",
        json={"kb_id": kb_id, "user_id": owner_id, "question": "任何问题"},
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
        json={"kb_id": kb_id, "user_id": owner_id, "question": "任何问题"},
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
        json={"user_id": 1, "sync": True},
        headers=_internal_headers(),
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_verify_internal_token_fails_closed_when_empty(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "internal_api_token", "")
    resp = await client.get("/internal/v1/health")
    assert resp.status_code == 401


def test_non_test_requires_strong_internal_api_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TESTING", raising=False)
    monkeypatch.delenv("INTERNAL_API_TOKEN", raising=False)
    monkeypatch.delenv("JWT_SECRET", raising=False)

    # N1: 即使 ENV=dev，配置旧默认令牌或弱令牌也直接被拒绝；空值在 HTTP 启动 require_strong_internal_api_token 时同样被拒绝
    for bad_token in ("rag-internal-dev-token", "short-token-1234", "a" * 40):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, env="dev", internal_api_token=bad_token)

    dev_empty = Settings(_env_file=None, env="dev", internal_api_token="")
    with pytest.raises(ValueError, match="INTERNAL_API_TOKEN"):
        dev_empty.require_strong_internal_api_token()

    strong_jwt = "prod-jwt-secret-key-0123456789abcdef"
    for bad_token in ("", "   ", "rag-internal-dev-token", "short-token-1234", "a" * 40):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, env="prod", internal_api_token=bad_token, jwt_secret=strong_jwt)

    # N11: 即使设置 TESTING=1，在 ENV=prod 下也绝不能跳过强密钥校验
    monkeypatch.setenv("TESTING", "1")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, env="prod", internal_api_token="rag-internal-dev-token", jwt_secret=strong_jwt)

    # N4: 非开发环境也拒绝默认占位符或弱 JWT_SECRET
    for bad_jwt in ("", DEFAULT_DEV_JWT_SECRET, "please-change-me", "short-jwt-key", "z" * 40):
        with pytest.raises(ValidationError):
            Settings(
                _env_file=None,
                env="prod",
                internal_api_token="prod-internal-secret-9f8e7d6c5b4a3210",
                jwt_secret=bad_jwt,
            )

    strong_cfg = Settings(
        _env_file=None,
        env="prod",
        internal_api_token="prod-internal-secret-9f8e7d6c5b4a3210",
        jwt_secret=strong_jwt,
    )
    strong_cfg.require_strong_internal_api_token()
    strong_cfg.require_strong_jwt_secret()
    assert strong_cfg.internal_api_token == "prod-internal-secret-9f8e7d6c5b4a3210"


def test_default_jwt_secret_matches_java_and_env_example(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JWT_SECRET", raising=False)
    cfg = Settings(_env_file=None, env="test")
    assert cfg.jwt_secret == DEFAULT_DEV_JWT_SECRET == "please-change-me-to-a-long-random-string"


def test_docker_compose_requires_internal_token_and_does_not_publish_python_port() -> None:
    compose = (Path(__file__).resolve().parents[1] / "docker-compose.yml").read_text(encoding="utf-8")
    api_block = compose.split("\n  api:\n", 1)[1].split("\n  worker:\n", 1)[0]
    assert "expose:" in api_block
    assert '"8000"' in api_block
    assert "ports:" not in api_block
    assert "${INTERNAL_API_TOKEN:?" in api_block
    assert "rag-internal-dev-token" not in compose
