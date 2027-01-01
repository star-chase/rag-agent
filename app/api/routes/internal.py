"""内部 AI / 模型计算路由（/internal/v1/*）：专供 Java 业务层调用。

职责边界：
- 仅执行文档摄入调度、多轮指代消解、混合检索、精排（含供 Java Agent 工具调用的纯检索接口）与 LLM 普通/流式生成；
- 检索与流式生成均采用短会话模式，LLM 调用期间零数据库连接占用；
- 不写 users / knowledge_bases / conversations / messages 业务表，不直接管理业务会话缓存；
- 统一由 X-Internal-Token 共享密钥保护，并记录 X-Request-Id 便于跨服务追踪。
"""

from __future__ import annotations

import hmac
import json
import re
import time

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Request, Response, status
from fastapi.responses import StreamingResponse
from loguru import logger
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.redis import get_redis
from app.db.models import Document, KnowledgeBase
from app.db.session import AsyncSessionLocal
from app.schemas.internal import (
    InternalContextualizeRequest,
    InternalContextualizeResponse,
    InternalHealthResponse,
    InternalIngestRequest,
    InternalIngestResponse,
    InternalRagAskRequest,
    InternalRagAskResponse,
    InternalRagSearchRequest,
    InternalRagSearchResponse,
    InternalSearchChunk,
    InternalStageTimingsMs,
    InternalTokenUsage,
)
from app.services import embedding_service, llm_service, query_rewrite_service, rag_service, rerank_service
from app.services.ingest_service import process_document
from app.services.rag_service import REFUSAL_TEXT
from app.workers.ingest_tasks import process_document_task

router = APIRouter(prefix="/internal/v1", tags=["internal-ai"])


def verify_internal_token(
    x_internal_token: str | None = Header(default=None, alias="X-Internal-Token"),
) -> None:
    """校验 Java 业务层传入的内部共享密钥；未配置密钥时默认拒绝（fail-closed）。"""
    expected = (settings.internal_api_token or "").strip()
    provided = (x_internal_token or "").strip()
    if not expected or not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的内部服务凭证",
        )


_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _request_id(request: Request) -> str:
    raw = (request.headers.get("X-Request-Id") or "").strip()
    return raw if _SAFE_REQUEST_ID_RE.match(raw) else "-"


async def _require_owned_kb(db: AsyncSession, kb_id: int, user_id: int) -> int:
    """内部接口纵深防御：再次校验知识库归属，越权与不存在统一返回 404。"""
    owned = await db.scalar(
        select(KnowledgeBase.id).where(KnowledgeBase.id == kb_id, KnowledgeBase.owner_id == user_id)
    )
    if owned is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
    return int(owned)


async def _require_owned_document(db: AsyncSession, doc_id: int, user_id: int) -> Document:
    """内部接口纵深防御：通过知识库归属校验文档所有权，越权与不存在统一返回 404。"""
    doc = await db.scalar(
        select(Document)
        .join(KnowledgeBase, KnowledgeBase.id == Document.knowledge_base_id)
        .where(Document.id == doc_id, KnowledgeBase.owner_id == user_id)
    )
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
    return doc


@router.get("/health", response_model=InternalHealthResponse, dependencies=[Depends(verify_internal_token)])
async def internal_health() -> InternalHealthResponse:
    """内部 AI 引擎健康检查：返回 DB/Redis 状态与当前模型/检索运行时配置。"""
    checks: dict[str, str] = {"db": "ok", "redis": "ok"}

    try:
        async with AsyncSessionLocal() as db:
            await db.execute(text("SELECT 1"))
    except Exception:  # noqa: BLE001
        checks["db"] = "error"

    try:
        await get_redis().ping()
    except Exception:  # noqa: BLE001
        checks["redis"] = "error"

    overall = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return InternalHealthResponse(
        status=overall,
        checks=checks,
        ai_config={
            "llm_mode": settings.llm_mode,
            "llm_model": settings.llm_model,
            "embedding_mode": settings.embedding_mode,
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "rerank_mode": settings.rerank_mode,
            "chunk_strategy": settings.chunk_strategy,
            "celery_always_eager": settings.celery_task_always_eager,
        },
    )


@router.post(
    "/ingest/documents/{doc_id}",
    response_model=InternalIngestResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def internal_ingest_document(
    doc_id: int,
    request: Request,
    response: Response,
    data: InternalIngestRequest = Body(...),
) -> InternalIngestResponse:
    """触发文档摄入：Java 完成对象存储与 Document 落库后调用本端点执行解析/分块/向量化。"""
    req_id = _request_id(request)
    async with AsyncSessionLocal() as db:
        await _require_owned_document(db, doc_id, data.user_id)

    run_sync = data.sync if data.sync is not None else settings.celery_task_always_eager
    if run_sync:
        logger.info("[req={}] internal sync ingest start doc_id={} event_key={}", req_id, doc_id, data.event_key or "-")
        try:
            await process_document(doc_id, event_key=data.event_key)
        except Exception as exc:  # noqa: BLE001
            # process_document 已将文档状态标记为 failed 并记录 error_message，这里回读最新状态返回给业务层
            logger.warning("[req={}] internal sync ingest failed doc_id={}: {}", req_id, doc_id, exc)

        async with AsyncSessionLocal() as db:
            refreshed = await db.get(Document, doc_id)
            if refreshed is None:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
            return InternalIngestResponse(
                document_id=refreshed.id,
                mode="sync",
                status=refreshed.status,
                chunk_count=refreshed.chunk_count,
                error_message=refreshed.error_message,
            )

    # 消费端入口幂等：对带 event_key 的 Outbox 重试投递做 Redis NX 去重，避免重复入队 Celery
    if data.event_key:
        dedup_key = f"outbox:ingest:{data.event_key}"
        try:
            acquired = await get_redis().set(dedup_key, "1", nx=True, ex=3600)
            if not acquired:
                logger.info(
                    "[req={}] internal async ingest duplicate event_key={} doc_id={}, skip enqueue",
                    req_id,
                    data.event_key,
                    doc_id,
                )
                return InternalIngestResponse(
                    document_id=doc_id,
                    mode="async",
                    status="already_queued",
                    chunk_count=0,
                )
        except Exception as exc:  # noqa: BLE001 Redis 不可用时降级放行，由 Worker DB 状态机兜底幂等
            logger.warning("[req={}] outbox redis dedup skipped: {}", req_id, exc)

    task = process_document_task.delay(doc_id, request_id=req_id, event_key=data.event_key)
    response.status_code = status.HTTP_202_ACCEPTED
    logger.info(
        "[req={}] internal async ingest queued doc_id={} event_key={} task_id={}",
        req_id,
        doc_id,
        data.event_key or "-",
        task.id,
    )
    return InternalIngestResponse(
        document_id=doc_id,
        mode="async",
        status="queued",
        task_id=str(task.id),
        chunk_count=0,
    )


@router.post(
    "/rag/contextualize",
    response_model=InternalContextualizeResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def internal_contextualize(
    data: InternalContextualizeRequest,
    request: Request,
) -> InternalContextualizeResponse:
    """多轮追问判定与指代补全：供 Java 业务层生成独立检索句与隔离缓存键。"""
    req_id = _request_id(request)
    context_dependent = bool(data.history) and query_rewrite_service.is_context_dependent_followup(
        data.question
    )
    if not context_dependent:
        return InternalContextualizeResponse(context_dependent=False, standalone_query=None)

    history_dicts = [turn.model_dump() for turn in data.history]
    standalone = await query_rewrite_service.contextualize_followup_query(data.question, history_dicts)
    logger.debug(
        "[req={}] internal contextualize dependent=True rewritten={}",
        req_id,
        standalone is not None,
    )
    return InternalContextualizeResponse(context_dependent=True, standalone_query=standalone)


@router.post(
    "/rag/search",
    response_model=InternalRagSearchResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def internal_rag_search(
    data: InternalRagSearchRequest,
    request: Request,
) -> InternalRagSearchResponse:
    """纯检索（混合检索 + 非 LLM 精排，默认不调用 LLM、不写业务表，且外网模型调用期间不占用 DB 连接）。

    供 Java Agent 层 search_knowledge_base 工具使用：模型能力（embedding / 检索 / 精排）留在 Python，
    "是否检索、检索什么、如何综合答案" 的决策由 Java 侧 Agent 循环负责。
    """
    req_id = _request_id(request)
    query = data.query.strip()
    if not query:
        raise HTTPException(status_code=422, detail="query 不能为空")

    # 短会话 1：先校验知识库归属，越权直接 404，避免浪费 embedding 请求
    async with AsyncSessionLocal() as db:
        await _require_owned_kb(db, data.kb_id, data.user_id)

    # 外部 embedding 请求在无 DB 会话状态下执行
    query_vec = await embedding_service.embed_query(query)
    resolved_top_k = settings.top_k if data.top_k is None else data.top_k

    # 短会话 2：仅在混合检索 + 父子块回溯阶段短暂持有 DB 连接
    async with AsyncSessionLocal() as db:
        candidates, rerank_query, _, rewrite_applied, rewritten_query = (
            await rag_service.retrieve_candidates_for_rerank(
                db,
                data.kb_id,
                query,
                resolved_top_k,
                query_vec=query_vec,
                allow_rewrite=data.allow_rewrite,
            )
        )

    # 外部精排在 DB 会话关闭后执行，且纯检索禁用 Python 侧 LLM 精排（保留 cross_encoder / rrf）
    if candidates:
        reranked = await rerank_service.rerank(
            rerank_query,
            candidates,
            resolved_top_k,
            allow_llm=False,
        )
        final_chunks = [item.chunk for item in reranked]
    else:
        final_chunks = []

    chunks = [
        InternalSearchChunk(
            index=i,
            chunk_id=item.chunk.id,
            document_id=item.chunk.document_id,
            filename=(item.chunk.meta or {}).get("filename", ""),
            content=item.context_content[: data.max_chars_per_chunk],
            score=round(item.score, 4),
        )
        for i, item in enumerate(final_chunks, start=1)
    ]
    logger.info(
        "[req={}] internal rag search kb_id={} hits={} rewrite={}",
        req_id,
        data.kb_id,
        len(chunks),
        rewrite_applied,
    )
    return InternalRagSearchResponse(
        chunks=chunks,
        sources=rag_service.format_sources(final_chunks),
        rewrite_applied=rewrite_applied,
        rewritten_query=rewritten_query,
    )


@router.post(
    "/rag/ask",
    response_model=InternalRagAskResponse,
    dependencies=[Depends(verify_internal_token)],
)
async def internal_rag_ask(
    data: InternalRagAskRequest,
    request: Request,
) -> InternalRagAskResponse:
    """非流式纯计算 RAG 问答：短会话检索 → 释放 DB 连接 → LLM 生成。"""
    req_id = _request_id(request)
    t_total_start = time.perf_counter()
    retrieval_query = (data.retrieval_query or data.question).strip()
    history_dicts = [turn.model_dump() for turn in data.history]

    async with AsyncSessionLocal() as db:
        await _require_owned_kb(db, data.kb_id, data.user_id)
        search_result = await rag_service.search_knowledge_base_with_meta(
            db,
            data.kb_id,
            retrieval_query,
            top_k=data.top_k,
        )

    if not search_result.chunks:
        total_ms = int((time.perf_counter() - t_total_start) * 1000)
        logger.info("[req={}] internal rag ask kb_id={} refused (no hits)", req_id, data.kb_id)
        return InternalRagAskResponse(
            answer=REFUSAL_TEXT,
            sources=[],
            refused=True,
            rewrite_applied=search_result.rewrite_applied,
            rewritten_query=search_result.rewritten_query,
            rerank_fallback=getattr(search_result, "rerank_fallback", False),
            timings_ms=InternalStageTimingsMs(
                retrieval_ms=getattr(search_result, "retrieval_ms", None),
                rerank_ms=getattr(search_result, "rerank_ms", None),
                total_ms=total_ms,
            ),
        )

    sources = rag_service.format_sources(search_result.chunks)
    messages = rag_service.build_messages(data.question, search_result.chunks, history_dicts)
    llm_res = await llm_service.chat_with_meta(messages, tier=data.model_tier)
    total_ms = int((time.perf_counter() - t_total_start) * 1000)
    logger.info(
        "[req={}] internal rag ask kb_id={} hits={} model={} fallback={} rewrite={}",
        req_id,
        data.kb_id,
        len(sources),
        llm_res.model,
        llm_res.fallback_used,
        search_result.rewrite_applied,
    )
    usage_obj = (
        InternalTokenUsage(**llm_res.usage.to_dict()) if llm_res.usage is not None else None
    )
    return InternalRagAskResponse(
        answer=llm_res.content,
        sources=sources,
        refused=False,
        rewrite_applied=search_result.rewrite_applied,
        rewritten_query=search_result.rewritten_query,
        model=llm_res.model,
        model_target=llm_res.target,
        fallback_used=llm_res.fallback_used,
        rerank_fallback=getattr(search_result, "rerank_fallback", False),
        usage=usage_obj,
        timings_ms=InternalStageTimingsMs(
            retrieval_ms=getattr(search_result, "retrieval_ms", None),
            rerank_ms=getattr(search_result, "rerank_ms", None),
            ttft_ms=llm_res.ttft_ms,
            llm_ms=llm_res.total_ms,
            total_ms=total_ms,
        ),
    )


@router.post(
    "/rag/ask-stream",
    dependencies=[Depends(verify_internal_token)],
)
async def internal_rag_ask_stream(
    data: InternalRagAskRequest,
    request: Request,
) -> StreamingResponse:
    """流式纯计算 RAG 问答（SSE）：短会话检索释放 DB 连接后，流式推送 sources -> delta* -> done。"""
    req_id = _request_id(request)
    t_total_start = time.perf_counter()
    retrieval_query = (data.retrieval_query or data.question).strip()
    history_dicts = [turn.model_dump() for turn in data.history]

    # 进入 SSE 流前先做短会话知识库归属校验，越权直接返回 404
    async with AsyncSessionLocal() as db:
        await _require_owned_kb(db, data.kb_id, data.user_id)

    async def event_gen():
        async with AsyncSessionLocal() as db:
            search_result = await rag_service.search_knowledge_base_with_meta(
                db,
                data.kb_id,
                retrieval_query,
                top_k=data.top_k,
            )

        if not search_result.chunks:
            total_ms = int((time.perf_counter() - t_total_start) * 1000)
            yield f"data: {json.dumps({'type': 'sources', 'sources': []}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'delta', 'text': REFUSAL_TEXT}, ensure_ascii=False)}\n\n"
            done_payload = {
                "type": "done",
                "refused": True,
                "rewrite_applied": search_result.rewrite_applied,
                "rewritten_query": search_result.rewritten_query,
                "rerank_fallback": getattr(search_result, "rerank_fallback", False),
                "timings_ms": {
                    "retrieval_ms": getattr(search_result, "retrieval_ms", None),
                    "rerank_ms": getattr(search_result, "rerank_ms", None),
                    "total_ms": total_ms,
                },
            }
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
            return

        sources = rag_service.format_sources(search_result.chunks)
        messages = rag_service.build_messages(data.question, search_result.chunks, history_dicts)
        if await request.is_disconnected():
            logger.info("[req={}] internal rag stream client disconnected before generation", req_id)
            return
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"

        stream_meta = llm_service.StreamMeta()
        try:
            async for piece in llm_service.chat_stream_with_meta(
                messages, tier=data.model_tier, meta=stream_meta
            ):
                if await request.is_disconnected():
                    logger.info("[req={}] internal rag stream client disconnected", req_id)
                    return
                yield f"data: {json.dumps({'type': 'delta', 'text': piece}, ensure_ascii=False)}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.error("[req={}] internal rag stream error: {}", req_id, exc)
            yield f"data: {json.dumps({'type': 'error', 'detail': '生成回答时出错'}, ensure_ascii=False)}\n\n"
            return

        total_ms = int((time.perf_counter() - t_total_start) * 1000)
        done_payload = {
            "type": "done",
            "refused": False,
            "rewrite_applied": search_result.rewrite_applied,
            "rewritten_query": search_result.rewritten_query,
            "model": stream_meta.model or None,
            "model_target": stream_meta.target or None,
            "fallback_used": stream_meta.fallback_used,
            "rerank_fallback": getattr(search_result, "rerank_fallback", False),
            "usage": stream_meta.usage.to_dict() if stream_meta.usage is not None else None,
            "timings_ms": {
                "retrieval_ms": getattr(search_result, "retrieval_ms", None),
                "rerank_ms": getattr(search_result, "rerank_ms", None),
                "ttft_ms": stream_meta.ttft_ms,
                "llm_ms": stream_meta.total_ms,
                "total_ms": total_ms,
            },
        }
        yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
