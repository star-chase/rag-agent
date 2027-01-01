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
    event_key: str | None = Field(default=None, max_length=64)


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
    model_tier: Literal["primary", "fast"] = "primary"


class InternalTokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class InternalStageTimingsMs(BaseModel):
    retrieval_ms: int | None = None
    rerank_ms: int | None = None
    ttft_ms: int | None = None
    llm_ms: int | None = None
    total_ms: int | None = None


class InternalRagAskResponse(BaseModel):
    """非流式 RAG 问答结果（兼容旧字段，增量补充模型路由、用量与阶段耗时元数据）。"""

    answer: str
    sources: list[dict[str, Any]]
    refused: bool = False
    rewrite_applied: bool = False
    rewritten_query: str | None = None
    model: str | None = None
    model_target: str | None = None
    fallback_used: bool = False
    rerank_fallback: bool = False
    usage: InternalTokenUsage | None = None
    timings_ms: InternalStageTimingsMs | None = None


class InternalRagSearchRequest(BaseModel):
    """纯检索请求（默认不调用 LLM）：供 Java Agent 层的 search_knowledge_base 工具使用；必须校验 kb 归属。"""

    kb_id: int = Field(gt=0)
    user_id: int = Field(gt=0)
    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    max_chars_per_chunk: int = Field(default=800, ge=100, le=4000)
    allow_rewrite: bool = False


class InternalSearchChunk(BaseModel):
    """单条检索结果：content 为喂给 LLM 的上下文（父子块模式下为父块全文，按 max_chars_per_chunk 截断）。"""

    index: int
    chunk_id: int
    document_id: int
    filename: str
    content: str
    score: float


class InternalRagSearchResponse(BaseModel):
    """纯检索结果：chunks 给 Agent 作为工具观察，sources 与问答接口同构，便于 Java 侧落库引用。"""

    chunks: list[InternalSearchChunk]
    sources: list[dict[str, Any]]
    rewrite_applied: bool = False
    rewritten_query: str | None = None


class InternalHealthResponse(BaseModel):
    """Python AI 服务内部健康检查响应。"""

    status: str
    checks: dict[str, str]
    ai_config: dict[str, Any]
