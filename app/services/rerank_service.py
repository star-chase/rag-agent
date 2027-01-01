"""重排（Rerank）服务：对候选片段做最终相关性排序。

三种模式（settings.rerank_mode）：
- rrf：RRF 融合分数直接作为重排依据（轻量、零成本、默认）；
- llm：一次请求让 LLM 给全部候选打 0-10 分，按分数降序取 top_k；
- cross_encoder：调用兼容 Cohere / Jina / SiliconFlow / 本地 TEI 的标准 /v1/rerank
  交叉编码器接口（如 BAAI/bge-reranker-v2-m3），低延迟高精度。
以上外部精排在未配置、超时或解析失败时均 fail-soft 退回 RRF 顺序。
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING
from urllib.parse import urlparse

import httpx
from loguru import logger

from app.config import settings
from app.core.observability import AI_RERANK_FALLBACK, AI_STAGE_DURATION

if TYPE_CHECKING:
    from app.services.rag_service import RetrievedChunk


# 一次给全部片段打分。失败时返回 None，调用方退回 RRF 顺序。
BatchScorer = Callable[[str, list[str]], Awaitable[list[float] | None]]


@dataclass
class RerankedItem:
    chunk: RetrievedChunk
    rerank_score: float
    fallback_applied: bool = False


def parse_score_list(text: str, expected: int) -> list[float] | None:
    """只接受长度刚好的 JSON 数组。句子里的「0-10」不会被当成 0 分。"""
    match = re.search(r"\[[\s\S]*\]", text)
    if match is None:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, list) or len(data) != expected:
        return None
    scores: list[float] = []
    for item in data:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        scores.append(max(0.0, min(10.0, float(item))))
    return scores


async def _llm_score_batch(query: str, contents: list[str]) -> list[float] | None:
    """一次请求给所有候选打分。"""
    from app.services import llm_service

    numbered = "\n\n".join(f"[{i}] {text[:800]}" for i, text in enumerate(contents, start=1))
    prompt = (
        "你是检索相关性评估器。请判断每个知识片段与问题的相关程度。\n"
        f"只输出一个 JSON 数组，长度必须是 {len(contents)}，"
        "每个元素是 0 到 10 的数字，顺序与片段编号一致。不要输出其他文字。\n\n"
        f"问题：{query}\n\n片段：\n{numbered}"
    )
    try:
        text = await llm_service.chat([{"role": "user", "content": prompt}], temperature=0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("llm rerank failed, keep RRF order: {}", exc)
        return None
    scores = parse_score_list(text, len(contents))
    if scores is None:
        logger.warning("llm rerank returned unparsable scores, keep RRF order: {}", text[:200])
    return scores


def parse_cross_encoder_response(payload: object, expected: int) -> list[float] | None:
    """解析标准 /v1/rerank 响应（results: [{index, relevance_score}, ...]），还原为原候选顺序分值。"""
    if not isinstance(payload, dict):
        return None
    results = payload.get("results")
    if not isinstance(results, list) or not results:
        return None
    scores: list[float | None] = [None] * expected
    for item in results:
        if not isinstance(item, dict):
            continue
        idx = item.get("index")
        score = item.get("relevance_score", item.get("score"))
        if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < expected):
            continue
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            continue
        scores[idx] = float(score)
    if any(s is None for s in scores):
        return None
    return [float(s) for s in scores if s is not None]


def _new_rerank_client(api_url: str) -> httpx.AsyncClient:
    """创建精排 HTTP 客户端：本地地址直连绕过代理；远端地址容忍畸形 NO_PROXY（如 [::1]）。"""
    host = (urlparse(api_url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return httpx.AsyncClient(timeout=settings.rerank_timeout_seconds, trust_env=False)
    try:
        return httpx.AsyncClient(timeout=settings.rerank_timeout_seconds, trust_env=True)
    except httpx.InvalidURL:
        proxy = (
            os.environ.get("HTTPS_PROXY")
            or os.environ.get("https_proxy")
            or os.environ.get("HTTP_PROXY")
            or os.environ.get("http_proxy")
            or None
        )
        return httpx.AsyncClient(timeout=settings.rerank_timeout_seconds, trust_env=False, proxy=proxy)


async def _cross_encoder_score_batch(query: str, contents: list[str]) -> list[float] | None:
    """调用兼容 /v1/rerank 协议的交叉编码器服务（如 BGE-Reranker / Jina / SiliconFlow）。"""
    api_url = settings.rerank_api_url.strip()
    if not api_url:
        logger.warning("cross_encoder rerank_api_url not configured, keep RRF order")
        return None
    headers = {"Content-Type": "application/json"}
    if settings.rerank_api_key.strip():
        headers["Authorization"] = f"Bearer {settings.rerank_api_key.strip()}"
    body = {
        "model": settings.rerank_model,
        "query": query,
        "documents": [c[:1500] for c in contents],
        "top_n": len(contents),
    }
    try:
        async with _new_rerank_client(api_url) as client:
            resp = await client.post(api_url, headers=headers, json=body)
            resp.raise_for_status()
            payload = resp.json()
    except Exception as exc:  # noqa: BLE001
        logger.warning("cross_encoder rerank request failed, keep RRF order: {}", exc)
        return None
    scores = parse_cross_encoder_response(payload, len(contents))
    if scores is None:
        logger.warning("cross_encoder rerank returned invalid payload, keep RRF order")
    return scores


async def rerank(
    query: str,
    candidates: list[RetrievedChunk],
    top_k: int | None = None,
    scorer: BatchScorer | None = None,
    *,
    allow_llm: bool = True,
) -> list[RerankedItem]:
    """对候选片段重排，返回 top_k 个带重排分数的结果。

    输入 candidates 应已按某种策略（如 RRF 融合）初筛，数量通常为 top_k*2，
    这里做精排，把最相关的片段顶到最前。allow_llm=False 时禁用 llm 精排（仍允许 cross_encoder / rrf）。
    """
    if top_k is None:
        top_k = settings.rerank_top_k
    if not candidates or top_k <= 0:
        return []

    mode = settings.rerank_mode
    if mode == "llm" and not allow_llm:
        return [RerankedItem(chunk=item, rerank_score=item.score) for item in candidates[:top_k]]
    if mode in ("llm", "cross_encoder"):
        provider = settings.rerank_provider if mode == "cross_encoder" else "llm"
        if mode == "cross_encoder":
            if settings.rerank_provider == "local":
                from app.services import local_reranker

                default_scorer = local_reranker.local_cross_encoder_score_batch
            else:
                default_scorer = _cross_encoder_score_batch
        else:
            default_scorer = _llm_score_batch
        active_scorer = scorer or default_scorer
        fallback_reason: str | None = None
        import time

        t0 = time.perf_counter()
        try:
            scores = await active_scorer(
                query,
                [getattr(item, "context_content", item.chunk.content) for item in candidates],
            )
            if scores is None:
                fallback_reason = "empty_or_failed"
        except Exception as exc:  # noqa: BLE001
            logger.warning("{} rerank scorer failed, keep RRF order: {}", mode, exc)
            scores = None
            fallback_reason = "exception"
        finally:
            AI_STAGE_DURATION.labels(stage="rerank").observe(time.perf_counter() - t0)
        if scores is None or len(scores) != len(candidates):
            if scores is not None:
                logger.warning("{} rerank score count mismatch, keep RRF order", mode)
                fallback_reason = "count_mismatch"
            AI_RERANK_FALLBACK.labels(
                mode=mode, provider=provider, reason=fallback_reason or "unknown"
            ).inc()
            return [
                RerankedItem(chunk=item, rerank_score=item.score, fallback_applied=True)
                for item in candidates[:top_k]
            ]
        scored = [
            RerankedItem(chunk=item, rerank_score=score, fallback_applied=False)
            for item, score in zip(candidates, scores, strict=True)
        ]
        scored.sort(key=lambda x: x.rerank_score, reverse=True)
        return scored[:top_k]

    # rrf 模式：直接用融合分数（已按分数降序）
    return [RerankedItem(chunk=item, rerank_score=item.score) for item in candidates[:top_k]]
