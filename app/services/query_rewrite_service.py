"""条件受限查询改写服务（Query Rewrite）。

设计原则：
- 不对每条正常查询都改写（零常规延迟开销），只在首轮检索无结果或低质且关键词落空时触发；
- 最多改写 1 次，且严格受限：只纠正错别字/形近音近字与明显口语错拼，禁止发散扩写或回答问题；
- 改写输出经 JSON 解析 + 长度护栏 + 等价判定；解析失败、异常或与原问等价均返回 None（fail-soft）。
"""
from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable

from loguru import logger

from app.config import settings

QueryRewriter = Callable[[str], Awaitable[str | None]]

_NORMALIZE_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]\-]+")

_REWRITE_SYSTEM_PROMPT = (
    "你是企业知识库检索的查询纠错器。你只负责在不改变原意的前提下，纠正用户问题中的"
    "明显错别字、同音/形近错字或常见口语错拼。\n"
    "严格要求：\n"
    "1. 禁止回答问题，禁止补充原问题未提及的新主题或发散扩写；\n"
    "2. 如果原问题没有错别字、或者无法确定是否写错，必须原样返回原问题；\n"
    '3. 只输出一个合法 JSON 对象，格式为 {"rewritten": "..."}，不要输出任何解释或 Markdown。'
)


def _normalize_for_compare(text: str) -> str:
    return _NORMALIZE_RE.sub("", text).lower()


def parse_and_validate_rewrite(
    original: str,
    raw_output: str,
    max_chars: int | None = None,
) -> str | None:
    """从模型输出中提取改写后的查询并施加严格护栏；无效或与原问等价时返回 None。"""
    if not original or not raw_output:
        return None
    limit = settings.query_rewrite_max_chars if max_chars is None else max_chars

    match = re.search(r"\{[\s\S]*?\}", raw_output)
    if match is None:
        return None
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    candidate = payload.get("rewritten")
    if not isinstance(candidate, str):
        return None
    candidate = candidate.strip()
    if not candidate or "\n" in candidate or "\r" in candidate:
        return None

    max_allowed = min(limit, max(len(original.strip()) * 2, len(original.strip()) + 20))
    if len(candidate) > max_allowed:
        return None

    if _normalize_for_compare(candidate) == _normalize_for_compare(original):
        return None
    return candidate


async def _llm_rewrite(query: str) -> str | None:
    from app.services import llm_service

    messages = [
        {"role": "system", "content": _REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": f"原问题：{query}"},
    ]
    raw = await llm_service.chat(messages, temperature=0)
    return parse_and_validate_rewrite(query, raw)


async def rewrite_query(query: str, rewriter: QueryRewriter | None = None) -> str | None:
    """执行一次受限改写。关闭开关、fake 模式无注入改写器或调用异常时均返回 None。"""
    cleaned = query.strip()
    if not cleaned or not settings.query_rewrite_enabled:
        return None
    if rewriter is None and settings.llm_mode == "fake":
        return None

    fn = rewriter or _llm_rewrite
    try:
        result = await fn(cleaned)
    except Exception as exc:  # noqa: BLE001
        logger.warning("query rewrite failed, fallback to original query: {}", exc)
        return None

    if result is None or not isinstance(result, str):
        return None
    candidate = result.strip()
    if not candidate or "\n" in candidate or "\r" in candidate:
        return None
    max_allowed = min(
        settings.query_rewrite_max_chars,
        max(len(cleaned) * 2, len(cleaned) + 20),
    )
    if len(candidate) > max_allowed:
        return None
    if _normalize_for_compare(candidate) == _normalize_for_compare(cleaned):
        return None
    return candidate
