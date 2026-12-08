"""内部 AI 计算接口 Schema：供 Java 业务层通过 /internal/v1/* 调用。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HistoryTurn(BaseModel):
    """单轮对话历史片段（仅用于上下文指代补全与模型多轮对话）。"""

    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class InternalIngestRequest(BaseModel):
    """触发单篇文档摄入的参数：必须携带 user_id 校验文档所属知识库归属。"""

    user_id: int = Field(gt=0)
    sync: bool | None = None


class InternalIngestResponse(BaseModel):
    """文档摄入触发结果。"""

    document_id: int
    mode: Literal["sync", "async"]
    status: str
    task_id: str | None = None
    chunk_count: int = 0
    error_message: str | None = None


class InternalContextualizeRequest(BaseModel):
    """多轮追问指代消解请求。"""

    question: str = Field(min_length=1, max_length=4000)
    history: list[HistoryTurn] = Field(default_factory=list)


class InternalContextualizeResponse(BaseModel):
    """多轮追问指代消解结果。"""

    context_dependent: bool
    standalone_query: str | None = None


class InternalRagAskRequest(BaseModel):
    """纯计算 RAG 问答请求（检索 + 可选改写 + 精排 + LLM 生成，不写业务表）；必须校验 kb 归属。"""

    kb_id: int = Field(gt=0)
    user_id: int = Field(gt=0)
    question: str = Field(min_length=1, max_length=4000)
    retrieval_query: str | None = Field(default=None, max_length=4000)
    history: list[HistoryTurn] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=20)


class InternalRagAskResponse(BaseModel):
    """非流式 RAG 问答结果。"""

    answer: str
    sources: list[dict[str, Any]]
    refused: bool = False
    rewrite_applied: bool = False
    rewritten_query: str | None = None


class InternalHealthResponse(BaseModel):
    """Python AI 服务内部健康检查响应。"""

    status: str
    checks: dict[str, str]
    ai_config: dict[str, Any]
