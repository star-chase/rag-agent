"""对话业务逻辑：检索 -> 生成 -> 持久化，支持流式与非流式。"""
import hashlib
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from uuid import uuid4

from fastapi import HTTPException, status
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.redis import get_redis
from app.db.models import Conversation, KnowledgeBase, Message, User
from app.db.session import AsyncSessionLocal
from app.services import llm_service, query_rewrite_service, rag_service
from app.services.query_rewrite_service import Contextualizer
from app.services.rag_service import REFUSAL_TEXT, RetrievedChunk

_WINDOW_SECONDS = 60

# 检查和写入放在同一段 Lua 里。先数再加会在并发下都通过。
_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]
redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
local count = redis.call('ZCARD', key)
if count >= limit then
  return 0
end
redis.call('ZADD', key, now, member)
redis.call('PEXPIRE', key, math.floor(window * 1000))
return 1
"""


def _cache_key(kb_id: int, question: str) -> str:
    digest = hashlib.md5(question.strip().lower().encode("utf-8")).hexdigest()
    return f"qa:{kb_id}:{digest}"


def _history_fingerprint(history: list[dict]) -> str:
    """对最近 4 条多轮对话生成指纹，隔离不同上文下的同名追问缓存。"""
    tail = [
        {
            "role": str(m.get("role") or ""),
            "content": str(m.get("content") or "").strip(),
        }
        for m in history[-4:]
    ]
    # 显式紧凑分隔符，与 Java Jackson 默认无空格序列化对齐，保证跨服务缓存键一致
    raw = json.dumps(tail, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]


def _contextualized_cache_key(kb_id: int, standalone_query: str) -> str:
    digest = hashlib.md5(standalone_query.strip().lower().encode("utf-8")).hexdigest()
    return f"qa:{kb_id}:ctx:{digest}"


def _history_cache_key(kb_id: int, question: str, history: list[dict]) -> str:
    fp = _history_fingerprint(history)
    digest = hashlib.md5(question.strip().lower().encode("utf-8")).hexdigest()
    return f"qa:{kb_id}:hist:{fp}:{digest}"


async def resolve_query_and_cache_key(
    kb_id: int,
    question: str,
    history: list[dict],
    contextualizer: Contextualizer | None = None,
) -> tuple[str, str]:
    """根据对话历史确定检索用 query 与上下文隔离的缓存键。

    - 无历史，或虽有历史但问题本身自包含（不依赖上文）：沿用单轮热点缓存键 `qa:{kb_id}:{md5}`；
    - 依赖上文的多轮追问：优先做指代消解生成独立检索句并落入 `qa:{kb_id}:ctx:{md5}`；
      若未启用/改写失败，退化为带历史指纹的 `qa:{kb_id}:hist:{fp}:{md5}`，彻底杜绝跨会话串答。
    所有键均以 `qa:{kb_id}:` 为前缀，文档变更时仍可被 `invalidate_kb_cache` 统一清理。
    """
    if not history or not query_rewrite_service.is_context_dependent_followup(question):
        return question, _cache_key(kb_id, question)

    standalone = await query_rewrite_service.contextualize_followup_query(
        question, history, contextualizer=contextualizer
    )
    if standalone:
        return standalone, _contextualized_cache_key(kb_id, standalone)

    return question, _history_cache_key(kb_id, question, history)


async def lookup_cache_or_resolve(
    kb_id: int,
    question: str,
    history: list[dict],
    contextualizer: Contextualizer | None = None,
) -> tuple[dict | None, str, list[str]]:
    """先查本地可推导缓存键，未命中再按需调用 contextualize，避免缓存命中时多走一次 LLM。"""
    if not history or not query_rewrite_service.is_context_dependent_followup(question):
        key = _cache_key(kb_id, question)
        return await _get_cached_answer(key), question, [key]

    hist_key = _history_cache_key(kb_id, question, history)
    hist_cached = await _get_cached_answer(hist_key)
    if hist_cached:
        return hist_cached, question, [hist_key]

    standalone = await query_rewrite_service.contextualize_followup_query(
        question, history, contextualizer=contextualizer
    )
    if standalone:
        ctx_key = _contextualized_cache_key(kb_id, standalone)
        ctx_cached = await _get_cached_answer(ctx_key)
        if ctx_cached:
            await _set_cached_answer(hist_key, ctx_cached["answer"], ctx_cached.get("sources", []))
            return ctx_cached, standalone, [ctx_key, hist_key]
        return None, standalone, [ctx_key, hist_key]

    return None, question, [hist_key]


async def invalidate_kb_cache(kb_id: int) -> None:
    """文档入库或删除后清掉该库的问答缓存。失败只记日志，不让摄入失败。"""
    pattern = f"qa:{kb_id}:*"
    try:
        client = get_redis()
        batch: list[str] = []
        async for key in client.scan_iter(match=pattern, count=100):
            batch.append(key)
            if len(batch) >= 100:
                await client.delete(*batch)
                batch.clear()
        if batch:
            await client.delete(*batch)
    except Exception as exc:  # noqa: BLE001
        logger.warning("invalidate qa cache failed for kb {}: {}", kb_id, exc)


async def _get_cached_answer(key: str) -> dict | None:
    """读热点问答缓存；Redis 不可用时返回 None（降级）。"""
    try:
        raw = await get_redis().get(key)
        return json.loads(raw) if raw else None
    except Exception:  # noqa: BLE001
        return None


async def _set_cached_answer(key: str, answer: str, sources: list[dict], ttl: int = 3600) -> None:
    try:
        await get_redis().set(key, json.dumps({"answer": answer, "sources": sources}), ex=ttl)
    except Exception:  # noqa: BLE001
        pass


async def _set_cached_answer_keys(keys: list[str], answer: str, sources: list[dict], ttl: int = 3600) -> None:
    for key in keys:
        if key:
            await _set_cached_answer(key, answer, sources, ttl=ttl)


async def _save_message(
    db: AsyncSession,
    conversation_id: int,
    role: str,
    content: str,
    sources: list | None = None,
) -> Message:
    msg = Message(conversation_id=conversation_id, role=role, content=content, sources=sources)
    db.add(msg)
    await db.flush()
    return msg


async def _require_owned_kb(db: AsyncSession, user: User, kb_id: int | None) -> int:
    """知识库必须属于当前用户。不存在和别人的库都返回 404，避免泄露存在性。"""
    if kb_id is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
    owned = await db.scalar(
        select(KnowledgeBase.id).where(KnowledgeBase.id == kb_id, KnowledgeBase.owner_id == user.id)
    )
    if owned is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
    return int(owned)


# ---------- 会话管理 ----------

async def create_conversation(db: AsyncSession, user: User, kb_id: int, title: str = "新对话") -> Conversation:
    await _require_owned_kb(db, user, kb_id)
    conv = Conversation(user_id=user.id, knowledge_base_id=kb_id, title=title)
    db.add(conv)
    await db.flush()
    return conv


async def list_conversations(db: AsyncSession, user_id: int) -> list[Conversation]:
    return list(
        await db.scalars(
            select(Conversation).where(Conversation.user_id == user_id).order_by(Conversation.id.desc()).limit(50)
        )
    )


async def get_conversation(db: AsyncSession, conv_id: int, user_id: int) -> Conversation:
    conv = await db.scalar(select(Conversation).where(Conversation.id == conv_id, Conversation.user_id == user_id))
    if conv is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="会话不存在")
    return conv


async def list_messages(db: AsyncSession, conv: Conversation) -> list[Message]:
    return list(await db.scalars(select(Message).where(Message.conversation_id == conv.id).order_by(Message.id)))


async def get_history(db: AsyncSession, conv: Conversation, limit: int = 10) -> list[dict]:
    """仅查最近 N 条对话历史（SQL ORDER BY id DESC LIMIT N），避免全表加载历史消息与大 JSONB sources。"""
    rows = (
        await db.execute(
            select(Message.role, Message.content)
            .where(Message.conversation_id == conv.id)
            .order_by(Message.id.desc())
            .limit(limit)
        )
    ).all()
    return [{"role": role, "content": content} for role, content in reversed(rows)]


# ---------- 问答 ----------

async def _retrieve(db: AsyncSession, kb_id: int, question: str) -> list[RetrievedChunk]:
    return await rag_service.search_knowledge_base(db, kb_id, question)


async def ask(
    db: AsyncSession,
    user: User,
    conv: Conversation,
    question: str,
    *,
    contextualizer: Contextualizer | None = None,
) -> dict:
    """非流式问答（带多轮指代消解与上下文隔离缓存）。检索为空时直接拒答，不调用模型。"""
    kb_id = await _require_owned_kb(db, user, conv.knowledge_base_id)
    history = await get_history(db, conv)
    cached, retrieval_query, cache_keys = await lookup_cache_or_resolve(
        kb_id, question, history, contextualizer=contextualizer
    )
    if cached:
        await _save_message(db, conv.id, "user", question)
        await _save_message(db, conv.id, "assistant", cached["answer"], cached.get("sources"))
        return {"answer": cached["answer"], "sources": cached.get("sources", []), "cached": True}

    chunks = await _retrieve(db, kb_id, retrieval_query)
    if not chunks:
        await _save_message(db, conv.id, "user", question)
        await _save_message(db, conv.id, "assistant", REFUSAL_TEXT, [])
        await _set_cached_answer_keys(cache_keys, REFUSAL_TEXT, [])
        return {"answer": REFUSAL_TEXT, "sources": [], "cached": False}

    messages = rag_service.build_messages(question, chunks, history)
    answer = await llm_service.chat(messages)
    sources = rag_service.format_sources(chunks)

    await _save_message(db, conv.id, "user", question)
    await _save_message(db, conv.id, "assistant", answer, sources)
    await _set_cached_answer_keys(cache_keys, answer, sources)
    return {"answer": answer, "sources": sources, "cached": False}


async def prepare_stream_context(
    user_id: int,
    conv_id: int,
    session_factory=None,
) -> tuple[int, int]:
    """流式问答前置校验（短事务）：校验会话与知识库归属并立即释放连接，返回 (conv_id, kb_id)。"""
    factory = session_factory or AsyncSessionLocal
    async with factory() as db:
        conv = await get_conversation(db, conv_id, user_id)
        if conv.knowledge_base_id is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
        owned = await db.scalar(
            select(KnowledgeBase.id).where(
                KnowledgeBase.id == conv.knowledge_base_id,
                KnowledgeBase.owner_id == user_id,
            )
        )
        if owned is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
        return conv.id, int(owned)


async def ask_stream_isolated(
    user_id: int,
    conv_id: int,
    kb_id: int,
    question: str,
    *,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    session_factory=None,
    contextualizer: Contextualizer | None = None,
) -> AsyncIterator[str]:
    """两段短事务流式问答：LLM 流式生成期间完全不持有数据库连接与未提交事务。

    段 1（短事务）：读历史 → 多轮指代/缓存判定 → 检索 → 落库 user 消息并立即 commit 释放连接；
    流式阶段（零 DB 占用）：按 chunk 推送 LLM delta，检测客户端断开；
    段 2（短事务）：流式完成后开新短会话落库 assistant 消息并 commit，再写热点缓存。
    """
    factory = session_factory or AsyncSessionLocal

    # ---- 段 1：短事务完成历史读取、检索与 user 消息落库 ----
    messages_for_llm: list[dict] | None = None
    sources: list[dict] = []
    cache_keys: list[str] = []

    async with factory() as db:
        conv = await get_conversation(db, conv_id, user_id)
        history = await get_history(db, conv)
        cached, retrieval_query, cache_keys = await lookup_cache_or_resolve(
            kb_id, question, history, contextualizer=contextualizer
        )
        if cached:
            await _save_message(db, conv.id, "user", question)
            msg = await _save_message(
                db, conv.id, "assistant", cached["answer"], cached.get("sources")
            )
            await db.commit()
            yield json.dumps({"type": "sources", "sources": cached.get("sources", [])})
            yield json.dumps({"type": "delta", "text": cached["answer"]})
            yield json.dumps({"type": "done", "message_id": msg.id, "cached": True})
            return

        chunks = await _retrieve(db, kb_id, retrieval_query)
        if not chunks:
            await _save_message(db, conv.id, "user", question)
            msg = await _save_message(db, conv.id, "assistant", REFUSAL_TEXT, [])
            await db.commit()
            await _set_cached_answer_keys(cache_keys, REFUSAL_TEXT, [])
            yield json.dumps({"type": "sources", "sources": []})
            yield json.dumps({"type": "delta", "text": REFUSAL_TEXT})
            yield json.dumps({"type": "done", "message_id": msg.id, "cached": False})
            return

        sources = rag_service.format_sources(chunks)
        messages_for_llm = rag_service.build_messages(question, chunks, history)
        await _save_message(db, conv.id, "user", question)
        await db.commit()

    # ---- 零 DB 占用的流式生成阶段 ----
    yield json.dumps({"type": "sources", "sources": sources})

    full_answer: list[str] = []
    disconnected = False
    try:
        async for piece in llm_service.chat_stream(messages_for_llm or []):
            if is_disconnected is not None and await is_disconnected():
                disconnected = True
                break
            full_answer.append(piece)
            yield json.dumps({"type": "delta", "text": piece})
    except Exception as exc:  # noqa: BLE001
        logger.error("stream error: {}", exc)
        yield json.dumps({"type": "error", "detail": "生成回答时出错"})
        return

    if disconnected:
        return

    # ---- 段 2：新开短事务落库 assistant 消息并提交 ----
    answer = "".join(full_answer)
    async with factory() as db:
        msg = await _save_message(db, conv_id, "assistant", answer, sources)
        await db.commit()
        msg_id = msg.id

    await _set_cached_answer_keys(cache_keys, answer, sources)
    yield json.dumps({"type": "done", "message_id": msg_id, "cached": False})


async def ask_stream(
    db: AsyncSession,
    user: User,
    conv: Conversation,
    question: str,
    *,
    contextualizer: Contextualizer | None = None,
) -> AsyncIterator[str]:
    """兼容旧签名的流式问答入口；HTTP 路由请优先使用 ask_stream_isolated 避免长占连接。"""
    kb_id = await _require_owned_kb(db, user, conv.knowledge_base_id)
    history = await get_history(db, conv)
    cached, retrieval_query, cache_keys = await lookup_cache_or_resolve(
        kb_id, question, history, contextualizer=contextualizer
    )

    if cached:
        await _save_message(db, conv.id, "user", question)
        msg = await _save_message(db, conv.id, "assistant", cached["answer"], cached.get("sources"))
        yield json.dumps({"type": "sources", "sources": cached.get("sources", [])})
        yield json.dumps({"type": "delta", "text": cached["answer"]})
        yield json.dumps({"type": "done", "message_id": msg.id, "cached": True})
        return

    chunks = await _retrieve(db, kb_id, retrieval_query)
    if not chunks:
        await _save_message(db, conv.id, "user", question)
        msg = await _save_message(db, conv.id, "assistant", REFUSAL_TEXT, [])
        await _set_cached_answer_keys(cache_keys, REFUSAL_TEXT, [])
        yield json.dumps({"type": "sources", "sources": []})
        yield json.dumps({"type": "delta", "text": REFUSAL_TEXT})
        yield json.dumps({"type": "done", "message_id": msg.id, "cached": False})
        return

    sources = rag_service.format_sources(chunks)
    messages = rag_service.build_messages(question, chunks, history)

    await _save_message(db, conv.id, "user", question)
    yield json.dumps({"type": "sources", "sources": sources})

    full_answer: list[str] = []
    try:
        async for piece in llm_service.chat_stream(messages):
            full_answer.append(piece)
            yield json.dumps({"type": "delta", "text": piece})
    except Exception as exc:  # noqa: BLE001
        logger.error("stream error: {}", exc)
        yield json.dumps({"type": "error", "detail": "生成回答时出错"})
        return

    answer = "".join(full_answer)
    msg = await _save_message(db, conv.id, "assistant", answer, sources)
    await _set_cached_answer_keys(cache_keys, answer, sources)
    yield json.dumps({"type": "done", "message_id": msg.id, "cached": False})


# ---------- 限流 ----------

async def check_rate_limit(user_id: int, limit: int | None = None) -> None:
    """滑动窗口限流：Redis 有序集合只保留最近 60 秒。Redis 不可用时打日志并放行。"""
    if limit is None:
        limit = 30
    now = time.time()
    key = f"ratelimit:{user_id}"
    member = f"{now}:{uuid4().hex}"
    try:
        allowed = await get_redis().eval(
            _SLIDING_WINDOW_LUA,
            1,
            key,
            str(now),
            str(_WINDOW_SECONDS),
            str(limit),
            member,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("rate limit redis unavailable, allow request: {}", exc)
        return
    if int(allowed) == 0:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"请求过于频繁，每分钟最多 {limit} 次",
        )
