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
Contextualizer = Callable[[str, list[dict]], Awaitable[str | None]]

_NORMALIZE_RE = re.compile(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()【】\[\]\-]+")

# 检测依赖上文的多轮追问（指代词、承接连词、末尾"呢"、缺主语的短追问）
_FOLLOWUP_PRONOUN_RE = re.compile(
    r"(它们|他们|她们|这个|这些|这种|这项|这里|那个|那些|那种|那项|那里|前者|后者|两者|以上|上述|上面|前面|刚才|刚刚|同样|顺便|接着|继续|它|他|她|该|此)"
)
_FOLLOWUP_PREFIX_RE = re.compile(
    r"^(那|那么|那如果|可是|但是|不过|如果|要是|另外|还有|而且|并且|再问|追问|同理|顺便)"
)
_FOLLOWUP_SUFFIX_RE = re.compile(r"呢[？?]?$")
_FOLLOWUP_BARE_ELLIPSIS_RE = re.compile(
    r"^(具体|一般|通常|大概|大概是|具体是)?(怎么申请|怎么算|怎么办|怎么处理|怎么报销|怎么走|多久|多久到账|多少天|多少钱|是多少|标准是多少|流程是什么|有什么要求|需要什么|需要什么证明|可以吗|行不行|能吗|有吗|包括什么|包含什么|条件是什么)[？?]?$"
)
_FOLLOWUP_EN_RE = re.compile(
    r"(?:\b(?:it|its|they|them|their|this|that|these|those|he|she|former|latter|above|previous)\b|^(?:and|but|what about|how about|also|then)\b)",
    re.IGNORECASE,
)

_CONTEXTUALIZE_SYSTEM_PROMPT = (
    "你是企业知识库检索的多轮追问补全器。请结合最近对话历史，把用户最新的追问改写为"
    "一条脱离上下文也能独立检索的完整问题。\n"
    "严格要求：\n"
    "1. 只补全代词指代和省略的主语/主题，禁止回答问题，禁止编造历史中不存在的信息；\n"
    "2. 如果最新问题本身已经完整独立，请原样返回最新问题；\n"
    '3. 只输出一个合法 JSON 对象，格式为 {"standalone": "..."}，不要输出任何解释或 Markdown。'
)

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
    raw = await llm_service.chat(messages, temperature=0, tier="fast")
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


def is_context_dependent_followup(question: str) -> bool:
    """判断问题是否依赖前文上下文（指代词、承接追问、缺主语短问句）。"""
    cleaned = question.strip()
    if not cleaned:
        return False
    return bool(
        _FOLLOWUP_PRONOUN_RE.search(cleaned)
        or _FOLLOWUP_PREFIX_RE.search(cleaned)
        or _FOLLOWUP_SUFFIX_RE.search(cleaned)
        or _FOLLOWUP_BARE_ELLIPSIS_RE.match(cleaned)
        or _FOLLOWUP_EN_RE.search(cleaned)
    )


def parse_and_validate_contextualized(
    original: str,
    raw_output: str,
    max_chars: int | None = None,
) -> str | None:
    """解析并校验多轮指代补全输出；非法或与原问等价时返回 None。"""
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
    candidate = payload.get("standalone")
    if not isinstance(candidate, str):
        return None
    candidate = candidate.strip()
    if not candidate or "\n" in candidate or "\r" in candidate:
        return None
    if len(candidate) > limit:
        return None
    if _normalize_for_compare(candidate) == _normalize_for_compare(original):
        return None
    return candidate


async def _llm_contextualize(question: str, history: list[dict]) -> str | None:
    from app.services import llm_service

    recent = history[-4:]
    turns = "\n".join(
        f"{'用户' if m.get('role') == 'user' else '助手'}：{str(m.get('content', ''))[:300]}"
        for m in recent
    )
    messages = [
        {"role": "system", "content": _CONTEXTUALIZE_SYSTEM_PROMPT},
        {"role": "user", "content": f"最近对话：\n{turns}\n\n最新问题：{question}"},
    ]
    raw = await llm_service.chat(messages, temperature=0, tier="fast")
    return parse_and_validate_contextualized(question, raw)


async def contextualize_followup_query(
    question: str,
    history: list[dict] | None,
    contextualizer: Contextualizer | None = None,
) -> str | None:
    """结合多轮历史将依赖上文的追问改写为独立检索句；非追问、关闭或异常时返回 None。"""
    cleaned = question.strip()
    if not cleaned or not history or not is_context_dependent_followup(cleaned):
        return None
    if contextualizer is None and settings.llm_mode == "fake":
        return None

    fn = contextualizer or _llm_contextualize
    try:
        result = await fn(cleaned, history)
    except Exception as exc:  # noqa: BLE001
        logger.warning("contextualize followup failed, keep original query: {}", exc)
        return None

    if result is None or not isinstance(result, str):
        return None
    candidate = result.strip()
    if not candidate or "\n" in candidate or "\r" in candidate:
        return None
    if len(candidate) > settings.query_rewrite_max_chars:
        return None
    if _normalize_for_compare(candidate) == _normalize_for_compare(cleaned):
        return None
    return candidate
