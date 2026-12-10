#!/usr/bin/env python3
"""RAG Agent 检索质量评测（evals）。

跑在真实的 PostgreSQL + pgvector 上，复用 app 的分块器、查询改写、向量化、单条 CTE 混合检索与 RRF/精排，
对着 `evals/golden/` 里固定的语料与查询集算指标：

- 检索质量：Recall@1 / @3 / @5、MRR@5、nDCG@5（文档级）
- 通道消融：关键词通道 vs 混合检索（向量 + 关键词 + RRF + 精排）
- 分块消融：legacy vs recursive vs parent_child 三套完整知识库分别跑全量标准题，
  同时汇报结构指标（跨章节拼接率、句中断裂率、长文档纯净章节命中率）与端到端检索/答案质量指标
- 条件改写消融：关闭改写（独立实测延迟）vs 开启条件受限改写，分别记录
  `rewrite_llm_called`（调用改写 LLM 次数）与 `rewrite_applied`（采纳改写并二次检索次数）
- 拒答可靠性：不可回答问题的零命中率与拒答率
- 延迟：每次检索的 p50 / p95

用法：
    python -m evals.run_evals                          # 跑全部，打印摘要
    python -m evals.run_evals --report evals/report.md
    python -m evals.run_evals --check                  # 低于阈值时退出码 1（CI 用）
    python -m evals.run_evals --simulate-rewriter      # 离线模式下用 clean_question 模拟改写器
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import statistics
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _dotenv_assigns(path: Path) -> set[str]:
    """`.env` 里赋值过的键。只看键名，不把值读进进程环境。"""
    if not path.is_file():
        return set()
    keys: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key = line.split("=", 1)[0].strip()
        if key.startswith("export "):
            key = key.removeprefix("export ").strip()
        if key:
            keys.add(key)
    return keys


# 环境必须在 import app 之前设置（和 tests/conftest.py 同一套约束）
os.environ["DEBUG"] = "false"  # 评测报告要干净：关掉 SQL echo
os.environ.setdefault("TESTING", "1")
# 进程环境和 .env 都没写模式时才用 fake。写进 .env 的 real 不会被这里盖掉。
_dotenv_keys = _dotenv_assigns(ROOT / ".env")
for _mode_key in ("EMBEDDING_MODE", "LLM_MODE"):
    if _mode_key not in os.environ and _mode_key not in _dotenv_keys:
        os.environ[_mode_key] = "fake"
os.environ.setdefault("CELERY_TASK_ALWAYS_EAGER", "true")
os.environ.setdefault("STORAGE_BACKEND", "local")
os.environ.setdefault("REDIS_URL", "redis://127.0.0.1:6379/0")
os.environ.setdefault("JWT_SECRET", "evals-secret-0123456789abcdef0123456789abcdef")
os.environ.setdefault(
    "DATABASE_URL",
    "postgresql+asyncpg://{user}:{password}@{host}:{port}/rag_agent_test".format(
        user=os.environ.get("TEST_DB_USER", "rag"),
        password=os.environ.get("TEST_DB_PASSWORD", "rag"),
        host=os.environ.get("TEST_DB_HOST", "127.0.0.1"),
        port=os.environ.get("TEST_DB_PORT", "5432"),
    ),
)

from sqlalchemy import delete, text  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.base import Base  # noqa: E402
from app.db.models.chunk import Chunk, ParentChunk  # noqa: E402
from app.db.models.document import DOC_STATUS_READY, Document  # noqa: E402
from app.db.models.knowledge_base import KnowledgeBase  # noqa: E402
from app.db.models.user import User  # noqa: E402
from app.db.session import AsyncSessionLocal, engine  # noqa: E402
from app.services import embedding_service, llm_service, rag_service  # noqa: E402
from app.services.ingest_service import (  # noqa: E402
    chunk_document,
    chunk_document_parent_child,
    chunk_text_legacy,
    persist_document_chunks,
)
from app.services.query_rewrite_service import QueryRewriter  # noqa: E402
from app.services.rag_service import (  # noqa: E402
    RetrievedChunk,
    _cosine_similarities,
    _keyword_search,
    _min_similarity,
    _vector_search,
)

GOLDEN = Path(__file__).with_name("golden")
CORPUS = GOLDEN / "corpus"
QUERIES = GOLDEN / "queries.jsonl"

DEFAULT_THRESHOLDS = {
    "recall@5": 0.9,
    "recall@1": 0.7,
    "mrr@5": 0.75,
    "unanswerable_keyword_zero_hit": 0.9,
}

_SECTION_HEADING_RE = re.compile(r"^#{2,6}\s+.+", re.MULTILINE)
_CLEAN_END_RE = re.compile(r"(?:[。！？；.!?][”’）】》\"'\)\]]*|```|~~~)$")
_WHITESPACE_RE = re.compile(r"\s+")


def load_corpus() -> list[tuple[str, str]]:
    return sorted(
        (path.name, path.read_text(encoding="utf-8"))
        for path in CORPUS.glob("*.md")
    )


def load_queries() -> list[dict]:
    items = []
    for line in QUERIES.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def recall_at(ranked: list[str], relevant: set[str], k: int) -> float:
    return 1.0 if relevant & set(ranked[:k]) else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for rank, doc in enumerate(ranked, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc in enumerate(ranked[:k], start=1)
        if doc in relevant
    )
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def fact_coverage(text_body: str, expected_facts: list[str]) -> float:
    """计算文本对预期事实要点的覆盖率（忽略空白差异与大小写）。"""
    if not expected_facts:
        return 1.0
    if not text_body:
        return 0.0
    normalized = _WHITESPACE_RE.sub("", text_body).lower()
    hits = sum(
        1 for fact in expected_facts
        if _WHITESPACE_RE.sub("", fact).lower() in normalized
    )
    return hits / len(expected_facts)


def dedup(ids: list[int]) -> list[int]:
    seen: list[int] = []
    for item in ids:
        if item not in seen:
            seen.append(item)
    return seen


@dataclass
class QueryResult:
    query_id: str
    category: str
    question: str
    effective_query: str
    answerable: bool
    relevant: list[str]
    expected_section: str | None
    ranked_docs: list[str]
    keyword_docs: list[str]
    vector_docs: list[str]
    no_rewrite_docs: list[str]
    hybrid_latency_ms: float
    no_rewrite_latency_ms: float
    keyword_latency_ms: float
    vector_latency_ms: float
    rewrite_llm_called: bool = False
    rewrite_applied: bool = False
    rewrite_triggered: bool = False
    rewritten_query: str | None = None
    top1_section_hit: bool | None = None
    cited: bool | None = None
    refused: bool | None = None
    context_fact_recall: float | None = None
    answer_fact_recall: float | None = None


@dataclass
class Metrics:
    name: str
    recall_1: float
    recall_3: float
    recall_5: float
    mrr_5: float
    ndcg_5: float
    p50_ms: float
    p95_ms: float
    detail: dict = field(default_factory=dict)


@dataclass
class ChunkingStats:
    name: str
    strategy: str
    total_chunks: int
    long_doc_chunks: int
    max_chunk_len: int
    cross_section_rate: float
    mid_sentence_cut_rate: float
    long_doc_top1_section_hit: float = 0.0
    recall_1: float = 0.0
    recall_3: float = 0.0
    recall_5: float = 0.0
    mrr_5: float = 0.0
    ndcg_5: float = 0.0
    context_fact_recall: float = 0.0
    answer_fact_recall: float | None = None
    citation_rate: float = 0.0
    refusal_rate: float = 0.0


def analyze_chunking_quality(
    corpus: list[tuple[str, str]],
    chunker_name: str,
    strategy: str,
    chunk_size: int,
    overlap: int,
    *,
    parent_size: int | None = None,
    parent_overlap: int | None = None,
    child_size: int | None = None,
    child_overlap: int | None = None,
) -> ChunkingStats:
    """量化分块结构质量：跨章节拼接率、句中断裂率、最大长度（支持 legacy / recursive / parent_child）。"""
    total_chunks = 0
    long_doc_chunks = 0
    max_len = 0
    multi_section_chunks = 0
    non_final_chunks = 0
    mid_sentence_cuts = 0

    for filename, content in corpus:
        if strategy == "parent_child":
            bundles = chunk_document_parent_child(
                content,
                parent_size=parent_size,
                parent_overlap=parent_overlap,
                child_size=child_size,
                child_overlap=child_overlap,
            )
            chunks = [child.content for b in bundles for child in b.children]
        elif strategy == "recursive":
            chunks = [p.content for p in chunk_document(content, chunk_size=chunk_size, overlap=overlap)]
        else:
            chunks = chunk_text_legacy(content, chunk_size=chunk_size, overlap=overlap)

        total_chunks += len(chunks)
        if filename == "engineering-handbook.md":
            long_doc_chunks = len(chunks)

        for idx, chunk in enumerate(chunks):
            max_len = max(max_len, len(chunk))
            if len(_SECTION_HEADING_RE.findall(chunk)) > 1:
                multi_section_chunks += 1
            if idx + 1 < len(chunks):
                non_final_chunks += 1
                stripped = chunk.rstrip()
                if stripped and not _CLEAN_END_RE.search(stripped):
                    mid_sentence_cuts += 1

    return ChunkingStats(
        name=chunker_name,
        strategy=strategy,
        total_chunks=total_chunks,
        long_doc_chunks=long_doc_chunks,
        max_chunk_len=max_len,
        cross_section_rate=(multi_section_chunks / total_chunks) if total_chunks else 0.0,
        mid_sentence_cut_rate=(mid_sentence_cuts / non_final_chunks) if non_final_chunks else 0.0,
    )


async def ensure_test_db() -> None:
    """测试库不存在时创建（和 tests/conftest.py 同一套逻辑）。"""
    import asyncpg

    url = os.environ["DATABASE_URL"]
    parts = url.split("://", 1)[1]
    credentials, host_part = parts.split("@", 1)
    user, password = credentials.split(":", 1)
    host, port_and_db = host_part.split(":", 1)
    port, _database = port_and_db.split("/", 1)

    conn = await asyncpg.connect(
        user=user, password=password or None, host=host, port=int(port), database="postgres"
    )
    exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname = 'rag_agent_test'")
    if not exists:
        await conn.execute('CREATE DATABASE "rag_agent_test"')
    await conn.close()


def _install_eval_embed_cache() -> tuple[object, object, list[float]]:
    """可选评测向量缓存：仅缓存真实 Embedding API 返回的确定性向量，避免同一文本在多轮消融中重复触发代理抖动。"""
    cache_path_raw = os.environ.get("EVAL_CORPUS_EMBED_CACHE", "").strip()
    orig_embed_texts = embedding_service.embed_texts
    orig_embed_query = embedding_service.embed_query
    live_query_latencies: list[float] = []
    if not cache_path_raw:
        return orig_embed_texts, orig_embed_query, live_query_latencies

    import hashlib

    cache_path = Path(cache_path_raw)
    disk_cache: dict[str, list[float]] = {}
    if cache_path.is_file():
        try:
            disk_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            disk_cache = {}

    def _key(text_val: str) -> str:
        s = get_settings()
        return hashlib.sha256(f"{s.embedding_model}:{s.embedding_dim}:{text_val}".encode()).hexdigest()

    def _save() -> None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(disk_cache), encoding="utf-8")

    async def _cached_embed_texts(texts: list[str]) -> list[list[float]]:
        keys = [_key(t) for t in texts]
        missing_idx = [i for i, k in enumerate(keys) if k not in disk_cache]
        if missing_idx:
            missing_vecs = await orig_embed_texts([texts[i] for i in missing_idx])
            for idx, vec in zip(missing_idx, missing_vecs, strict=True):
                disk_cache[keys[idx]] = vec
            _save()
        return [disk_cache[k] for k in keys]

    async def _cached_embed_query(text_val: str) -> list[float]:
        k = _key(text_val)
        if k not in disk_cache:
            t0 = time.perf_counter()
            vec = await orig_embed_query(text_val)
            live_query_latencies.append((time.perf_counter() - t0) * 1000)
            disk_cache[k] = vec
            _save()
        return disk_cache[k]

    embedding_service.embed_texts = _cached_embed_texts
    embedding_service.embed_query = _cached_embed_query
    return orig_embed_texts, orig_embed_query, live_query_latencies


async def seed_corpus(
    corpus: list[tuple[str, str]],
    *,
    strategy: str = "recursive",
) -> tuple[int, dict[str, int], User]:
    """把 golden 语料写进一个临时知识库，走真实的分块器与向量化服务。"""
    async with AsyncSessionLocal() as db:
        user = User(
            email=f"evals-{uuid.uuid4().hex[:8]}@example.com",
            hashed_password="evals",  # noqa: S106 —— 评测用户，不参与登录
            name="evals",
        )
        db.add(user)
        await db.flush()
        kb = KnowledgeBase(
            name=f"evals-{strategy}",
            description="检索评测语料",
            owner_id=user.id,
        )
        db.add(kb)
        await db.flush()

        filename_to_doc: dict[str, int] = {}
        for filename, content in corpus:
            doc = Document(
                knowledge_base_id=kb.id,
                filename=filename,
                storage_key=f"evals/{filename}",
                file_type="md",
                file_size=len(content.encode("utf-8")),
                status=DOC_STATUS_READY,
                chunk_count=0,
            )
            db.add(doc)
            await db.flush()

            await persist_document_chunks(db, doc, content, strategy=strategy)
            filename_to_doc[filename] = doc.id
        await db.commit()
        return kb.id, filename_to_doc, user


async def cleanup(kb_id: int, user: User) -> None:
    async with AsyncSessionLocal() as db:
        await db.execute(delete(Chunk).where(Chunk.knowledge_base_id == kb_id))
        await db.execute(delete(ParentChunk).where(ParentChunk.knowledge_base_id == kb_id))
        await db.execute(delete(Document).where(Document.knowledge_base_id == kb_id))
        await db.execute(delete(KnowledgeBase).where(KnowledgeBase.id == kb_id))
        await db.execute(delete(User).where(User.id == user.id))
        await db.commit()


def _section_matched(hit: RetrievedChunk | None, expected_section: str | None) -> bool | None:
    if not expected_section:
        return None
    if hit is None:
        return False
    meta_section = str((hit.chunk.meta or {}).get("section", ""))
    return expected_section in meta_section or expected_section in hit.context_content


def _build_simulated_rewriter(queries: list[dict]) -> QueryRewriter:
    """构造离线受控改写器：同时映射错别字原问与错别字 terms 到对应的 clean_question。"""
    mapping: dict[str, str] = {}
    for q in queries:
        clean = q.get("clean_question")
        if clean and clean != q["question"]:
            mapping[q["question"]] = clean
            terms_str = " ".join(q.get("terms") or []).strip()
            if terms_str:
                mapping[terms_str] = clean

    async def _stub(query: str) -> str | None:
        return mapping.get(query)

    return _stub


async def _evaluate_answer_quality(
    effective: str,
    hits: list[RetrievedChunk],
    query: dict,
    real_llm: bool,
) -> tuple[bool | None, bool | None, float | None, float | None]:
    """评估单题的引用、拒答、上下文事实覆盖与（真实 LLM 下的）答案事实覆盖。"""
    expected_facts = query.get("expected_facts") or []
    cited: bool | None = None
    refused: bool | None = None
    ctx_fact: float | None = None
    ans_fact: float | None = None

    if query["answerable"]:
        ctx_text = "\n".join(item.context_content for item in hits)
        ctx_fact = fact_coverage(ctx_text, expected_facts) if expected_facts else None
        if hits:
            messages = rag_service.build_messages(effective, hits, None)
            answer = await llm_service.chat(messages)
            cited = "[1]" in answer
            if real_llm and expected_facts:
                ans_fact = fact_coverage(answer, expected_facts)
        else:
            cited = False
            if real_llm and expected_facts:
                ans_fact = 0.0
    else:
        if not hits:
            refused = True
        else:
            messages = rag_service.build_messages(effective, hits, None)
            answer = await llm_service.chat(messages)
            refused = "没有相关信息" in answer

    return cited, refused, ctx_fact, ans_fact


async def run_query(
    db,
    kb_id: int,
    doc_id_to_filename: dict[int, str],
    query: dict,
    top_k: int,
    real_mode: bool,
    real_llm: bool,
    rewriter: QueryRewriter | None = None,
    simulated_rewriter: bool = False,
) -> QueryResult:
    category = query.get("category", "baseline")
    if real_mode:
        effective = query["question"]
    elif category == "typo":
        # 离线模拟改写模式下使用错别字 terms，避免通用词（如"公司"/"流程"）误命中关键词通道；
        # 常规离线模式沿用原问以稳定复现管道行为。
        effective = " ".join(query["terms"]) if simulated_rewriter else query["question"]
    else:
        effective = " ".join(query["terms"])

    started = time.perf_counter()
    hybrid_res = await rag_service.search_knowledge_base_with_meta(
        db, kb_id, effective, top_k=top_k, rewriter=rewriter, allow_rewrite=True
    )
    hybrid_latency = (time.perf_counter() - started) * 1000
    hybrid_hits = hybrid_res.chunks

    # 始终真正关闭改写单独跑一遍，避免把开启组的延迟（含未采纳改写 LLM 耗时）照抄进关闭组。
    started = time.perf_counter()
    no_rewrite_res = await rag_service.search_knowledge_base_with_meta(
        db, kb_id, effective, top_k=top_k, allow_rewrite=False
    )
    no_rewrite_latency = (time.perf_counter() - started) * 1000
    no_rewrite_hits = no_rewrite_res.chunks

    started = time.perf_counter()
    keyword_hits = await _keyword_search(db, kb_id, effective, top_k * 2)
    keyword_latency = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    query_vec = await embedding_service.embed_query(effective)
    vector_hits = await _vector_search(db, kb_id, query_vec, top_k * 2)
    min_sim = _min_similarity()
    if vector_hits and min_sim > 0:
        sims = await _cosine_similarities(db, [c.id for c in vector_hits], query_vec)
        vector_hits = [c for c in vector_hits if sims.get(c.id, 0.0) >= min_sim]
    vector_latency = (time.perf_counter() - started) * 1000

    ranked_docs = [
        doc_id_to_filename[doc_id]
        for doc_id in dedup([hit.chunk.document_id for hit in hybrid_hits])
    ]
    no_rewrite_docs = [
        doc_id_to_filename[doc_id]
        for doc_id in dedup([hit.chunk.document_id for hit in no_rewrite_hits])
    ]
    keyword_docs = [
        doc_id_to_filename[doc_id] for doc_id in dedup([hit.document_id for hit in keyword_hits])
    ]
    vector_docs = [
        doc_id_to_filename[doc_id] for doc_id in dedup([hit.document_id for hit in vector_hits])
    ]

    expected_section = query.get("expected_section")
    top1_section_hit = _section_matched(hybrid_hits[0] if hybrid_hits else None, expected_section)

    cited, refused, ctx_fact, ans_fact = await _evaluate_answer_quality(
        effective, hybrid_hits, query, real_llm=real_llm
    )

    return QueryResult(
        query_id=query["id"],
        category=category,
        question=query["question"],
        effective_query=effective,
        answerable=query["answerable"],
        relevant=query["relevant"],
        expected_section=expected_section,
        ranked_docs=ranked_docs,
        keyword_docs=keyword_docs,
        vector_docs=vector_docs,
        no_rewrite_docs=no_rewrite_docs,
        hybrid_latency_ms=hybrid_latency,
        no_rewrite_latency_ms=no_rewrite_latency,
        keyword_latency_ms=keyword_latency,
        vector_latency_ms=vector_latency,
        rewrite_llm_called=hybrid_res.rewrite_llm_called,
        rewrite_applied=hybrid_res.rewrite_applied,
        rewrite_triggered=hybrid_res.rewrite_applied,
        rewritten_query=hybrid_res.rewritten_query,
        top1_section_hit=top1_section_hit,
        cited=cited,
        refused=refused,
        context_fact_recall=ctx_fact,
        answer_fact_recall=ans_fact,
    )


async def evaluate_chunking_strategy(
    db,
    kb_id: int,
    doc_id_to_filename: dict[int, str],
    stats: ChunkingStats,
    queries: list[dict],
    top_k: int,
    real_mode: bool,
    real_llm: bool,
    settings,
) -> ChunkingStats:
    """在完整 13 篇语料知识库上对指定分块策略跑全量标准题，统一测 Recall@k、MRR@5、章节纯净命中与答案质量。"""
    standard_queries = [q for q in queries if q.get("category", "baseline") != "typo"]
    old_strategy = settings.chunk_strategy
    settings.chunk_strategy = stats.strategy

    r1_list: list[float] = []
    r3_list: list[float] = []
    r5_list: list[float] = []
    mrr_list: list[float] = []
    ndcg_list: list[float] = []
    ctx_fact_list: list[float] = []
    ans_fact_list: list[float] = []
    cited_list: list[float] = []
    refused_list: list[float] = []
    long_doc_hits = 0
    long_doc_total = 0

    try:
        for q in standard_queries:
            effective = q["question"] if real_mode else " ".join(q["terms"])
            res = await rag_service.search_knowledge_base_with_meta(
                db, kb_id, effective, top_k=top_k, allow_rewrite=False
            )
            hits = res.chunks
            ranked_docs = [
                doc_id_to_filename[doc_id]
                for doc_id in dedup([h.chunk.document_id for h in hits])
            ]

            if q["answerable"]:
                rel = set(q["relevant"])
                r1_list.append(recall_at(ranked_docs, rel, 1))
                r3_list.append(recall_at(ranked_docs, rel, 3))
                r5_list.append(recall_at(ranked_docs, rel, 5))
                mrr_list.append(reciprocal_rank(ranked_docs[:5], rel))
                ndcg_list.append(ndcg_at(ranked_docs, rel, 5))

            if q.get("category") == "long_doc" and q.get("expected_section"):
                long_doc_total += 1
                top1 = hits[0] if hits else None
                if _section_matched(top1, q["expected_section"]) and top1 is not None:
                    if len(_SECTION_HEADING_RE.findall(top1.context_content)) <= 1:
                        long_doc_hits += 1

            cited, refused, ctx_fact, ans_fact = await _evaluate_answer_quality(
                effective, hits, q, real_llm=real_llm
            )
            if cited is not None:
                cited_list.append(1.0 if cited else 0.0)
            if refused is not None:
                refused_list.append(1.0 if refused else 0.0)
            if ctx_fact is not None:
                ctx_fact_list.append(ctx_fact)
            if ans_fact is not None:
                ans_fact_list.append(ans_fact)
    finally:
        settings.chunk_strategy = old_strategy

    stats.recall_1 = statistics.mean(r1_list) if r1_list else 0.0
    stats.recall_3 = statistics.mean(r3_list) if r3_list else 0.0
    stats.recall_5 = statistics.mean(r5_list) if r5_list else 0.0
    stats.mrr_5 = statistics.mean(mrr_list) if mrr_list else 0.0
    stats.ndcg_5 = statistics.mean(ndcg_list) if ndcg_list else 0.0
    stats.long_doc_top1_section_hit = (long_doc_hits / long_doc_total) if long_doc_total else 0.0
    stats.context_fact_recall = statistics.mean(ctx_fact_list) if ctx_fact_list else 0.0
    stats.answer_fact_recall = statistics.mean(ans_fact_list) if ans_fact_list else None
    stats.citation_rate = statistics.mean(cited_list) if cited_list else 0.0
    stats.refusal_rate = statistics.mean(refused_list) if refused_list else 0.0
    return stats


async def evaluate_rerank_ablation(
    db,
    kb_id: int,
    doc_id_to_filename: dict[int, str],
    queries: list[dict],
    top_k: int,
    real_mode: bool,
    settings,
    *,
    strategy: str = "recursive",
    real_llm: bool = True,
) -> list[Metrics]:
    """对比 rrf / llm / cross_encoder 精排在全部标准可回答题上的排序质量、长文档章节命中与延迟开销。"""
    answerable_std = [q for q in queries if q.get("category", "baseline") != "typo" and q["answerable"]]
    old_mode = settings.rerank_mode
    old_strategy = settings.chunk_strategy
    modes: list[tuple[str, str]] = [("rrf", "RRF 融合直出（rrf）")]
    if real_llm:
        modes.append(("llm", "LLM 批量打分精排（llm）"))
    if settings.rerank_api_url.strip():
        modes.append(("cross_encoder", f"Cross-Encoder 精排（{settings.rerank_model}）"))

    rows: list[Metrics] = []
    try:
        settings.chunk_strategy = strategy
        for mode_name, label in modes:
            settings.rerank_mode = mode_name
            docs_list: list[list[str]] = []
            rel_sets: list[set[str]] = []
            latencies: list[float] = []
            long_doc_hits = 0
            long_doc_total = 0
            for q in answerable_std:
                effective = q["question"] if real_mode else " ".join(q["terms"])
                started = time.perf_counter()
                res = await rag_service.search_knowledge_base_with_meta(
                    db, kb_id, effective, top_k=top_k, allow_rewrite=False
                )
                latencies.append((time.perf_counter() - started) * 1000)
                ranked_docs = [
                    doc_id_to_filename[doc_id]
                    for doc_id in dedup([h.chunk.document_id for h in res.chunks])
                ]
                docs_list.append(ranked_docs)
                rel_sets.append(set(q["relevant"]))
                if q.get("category") == "long_doc" and q.get("expected_section"):
                    long_doc_total += 1
                    top1 = res.chunks[0] if res.chunks else None
                    if _section_matched(top1, q["expected_section"]):
                        long_doc_hits += 1
            ordered = sorted(latencies)
            rows.append(
                Metrics(
                    name=label,
                    recall_1=statistics.mean([recall_at(d, r, 1) for d, r in zip(docs_list, rel_sets, strict=True)]),
                    recall_3=statistics.mean([recall_at(d, r, 3) for d, r in zip(docs_list, rel_sets, strict=True)]),
                    recall_5=statistics.mean([recall_at(d, r, 5) for d, r in zip(docs_list, rel_sets, strict=True)]),
                    mrr_5=statistics.mean([reciprocal_rank(d[:5], r) for d, r in zip(docs_list, rel_sets, strict=True)]),
                    ndcg_5=statistics.mean([ndcg_at(d, r, 5) for d, r in zip(docs_list, rel_sets, strict=True)]),
                    p50_ms=statistics.median(ordered) if ordered else 0.0,
                    p95_ms=ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0.0,
                    detail={
                        "mode": mode_name,
                        "strategy": strategy,
                        "long_doc_section_hit": (long_doc_hits / long_doc_total) if long_doc_total else 0.0,
                    },
                )
            )
    finally:
        settings.rerank_mode = old_mode
        settings.chunk_strategy = old_strategy
    return rows


def summarize(name: str, results: list[QueryResult], top_k: int, channel: str) -> Metrics:
    answerable = [item for item in results if item.answerable]
    if channel == "hybrid":
        docs = [item.ranked_docs for item in answerable]
        latencies = [item.hybrid_latency_ms for item in answerable]
    elif channel == "no_rewrite":
        docs = [item.no_rewrite_docs for item in answerable]
        latencies = [item.no_rewrite_latency_ms for item in answerable]
    elif channel == "vector":
        docs = [item.vector_docs for item in answerable]
        latencies = [item.vector_latency_ms for item in answerable]
    else:
        docs = [item.keyword_docs for item in answerable]
        latencies = [item.keyword_latency_ms for item in answerable]

    relevant_sets = [set(item.relevant) for item in answerable]
    if not answerable:
        return Metrics(name=name, recall_1=0.0, recall_3=0.0, recall_5=0.0, mrr_5=0.0, ndcg_5=0.0, p50_ms=0.0, p95_ms=0.0)
    return Metrics(
        name=name,
        recall_1=statistics.mean([recall_at(d, r, 1) for d, r in zip(docs, relevant_sets, strict=True)]),
        recall_3=statistics.mean([recall_at(d, r, 3) for d, r in zip(docs, relevant_sets, strict=True)]),
        recall_5=statistics.mean([recall_at(d, r, 5) for d, r in zip(docs, relevant_sets, strict=True)]),
        mrr_5=statistics.mean([reciprocal_rank(d[:5], r) for d, r in zip(docs, relevant_sets, strict=True)]),
        ndcg_5=statistics.mean([ndcg_at(d, r, 5) for d, r in zip(docs, relevant_sets, strict=True)]),
        p50_ms=statistics.median(latencies) if latencies else 0.0,
        p95_ms=sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)] if latencies else 0.0,
    )


def _all_latencies(items: list[QueryResult], attr: str) -> tuple[float, float]:
    vals = [getattr(item, attr) for item in items]
    if not vals:
        return 0.0, 0.0
    ordered = sorted(vals)
    return statistics.median(ordered), ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _zero_hit_rate(items: list[QueryResult], attr: str) -> float:
    unanswerable = [item for item in items if not item.answerable]
    if not unanswerable:
        return 0.0
    return sum(1 for item in unanswerable if not getattr(item, attr)) / len(unanswerable)


def render_markdown(
    results: list[QueryResult],
    chunking_ablation: list[ChunkingStats],
    top_k: int,
    real_mode: bool,
    settings,
    corpus_size: int,
    simulated_rewriter: bool,
    rerank_ablation: list[Metrics] | None = None,
) -> str:
    standard = [item for item in results if item.category != "typo"]
    typo_items = [item for item in results if item.category == "typo"]

    hybrid_std = summarize("混合检索（单条 CTE：向量 + 关键词 + RRF + 精排）", standard, top_k, "hybrid")
    keyword_std = summarize("仅关键词通道（pg_jieba + GIN）", standard, top_k, "keyword")
    vector_std = summarize("仅向量通道（pgvector + iterative_scan）", standard, top_k, "vector")
    no_rw_std = summarize("标准问题（关闭改写）", standard, top_k, "no_rewrite")
    rw_std = summarize("标准问题（开启条件改写）", standard, top_k, "hybrid")
    no_rw_typo = summarize("错别字子集（关闭改写）", typo_items, top_k, "no_rewrite")
    rw_typo = summarize("错别字子集（开启条件改写）", typo_items, top_k, "hybrid")

    # 改写消融的延迟应覆盖全部问题（含不可回答题，因为不可回答题首轮空召回也会调用改写 LLM）
    std_off_p50, std_off_p95 = _all_latencies(standard, "no_rewrite_latency_ms")
    std_on_p50, std_on_p95 = _all_latencies(standard, "hybrid_latency_ms")
    typo_off_p50, typo_off_p95 = _all_latencies(typo_items, "no_rewrite_latency_ms")
    typo_on_p50, typo_on_p95 = _all_latencies(typo_items, "hybrid_latency_ms")

    answerable_std = [item for item in standard if item.answerable]
    unanswerable_std = [item for item in standard if not item.answerable]
    keyword_zero = _zero_hit_rate(standard, "keyword_docs")
    vector_zero = _zero_hit_rate(standard, "vector_docs")
    hybrid_zero = _zero_hit_rate(standard, "ranked_docs")
    typo_zero_off = _zero_hit_rate(typo_items, "no_rewrite_docs")
    typo_zero_on = _zero_hit_rate(typo_items, "ranked_docs")
    citation_rate = (
        sum(1 for item in answerable_std if item.cited) / len(answerable_std)
        if answerable_std
        else 0.0
    )

    std_rw_called = sum(1 for item in standard if item.rewrite_llm_called)
    std_rw_applied = sum(1 for item in standard if item.rewrite_applied)
    typo_rw_called = sum(1 for item in typo_items if item.rewrite_llm_called)
    typo_rw_applied = sum(1 for item in typo_items if item.rewrite_applied)

    mode = "真实模型" if real_mode else "离线（fake embedding / fake llm）"
    if settings.llm_mode != "fake":
        rw_note = "真实 LLM 改写"
    elif simulated_rewriter:
        rw_note = "离线模拟改写（--simulate-rewriter：关键词零命中时首轮置空以触发改写链路）"
    else:
        rw_note = "离线未启用真实 LLM"

    lines = [
        "# RAG Agent 检索质量评测报告",
        "",
        f"- 运行时间：{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- 模式：{mode}（embedding_mode={settings.embedding_mode}, llm_mode={settings.llm_mode}, "
        f"rerank_mode={settings.rerank_mode}, query_rewrite={rw_note}）",
        f"- 语料：{corpus_size} 篇文档 / 查询：{len(results)} 条"
        f"（标准 {len(standard)} 条 [可回答 {len(answerable_std)} / 不可回答 {len(unanswerable_std)}]，"
        f"错别字子集 {len(typo_items)} 条）",
        f"- 检索参数：top_k={top_k}，chunk_size={settings.chunk_size}，chunk_overlap={settings.chunk_overlap}，"
        f"parent/child={settings.parent_chunk_size}/{settings.child_chunk_size}，iterative_scan={settings.pgvector_iterative_scan}",
        "",
        f"## 检索质量（文档级，{len(answerable_std)} 条标准可回答问题）",
        "",
        "| 通道 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in (vector_std, keyword_std, hybrid_std):
        lines.append(
            f"| {item.name} | {item.recall_1:.3f} | {item.recall_3:.3f} | {item.recall_5:.3f} | "
            f"{item.mrr_5:.3f} | {item.ndcg_5:.3f} | {item.p50_ms:.1f} | {item.p95_ms:.1f} |"
        )

    lines += [
        "",
        "## 分块策略全量对比（legacy vs recursive vs parent_child）",
        "",
        f"三套独立知识库均摄入全部 {corpus_size} 篇文档，在关闭改写（`allow_rewrite=False`）条件下跑全部 {len(standard)} 条标准题（{len(answerable_std)} 条可回答 + {len(unanswerable_std)} 条不可回答）。",
        "",
        "### 1. 检索质量与端到端答案质量（全量标准题）",
        "",
        "| 策略 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | 上下文事实覆盖率 | 答案事实覆盖率 | 引用覆盖率 | 不可回答拒答率 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stat in chunking_ablation:
        ans_col = f"{stat.answer_fact_recall:.3f}" if stat.answer_fact_recall is not None else "—（fake LLM）"
        lines.append(
            f"| {stat.name} | {stat.recall_1:.3f} | {stat.recall_3:.3f} | {stat.recall_5:.3f} | "
            f"{stat.mrr_5:.3f} | {stat.ndcg_5:.3f} | {stat.context_fact_recall:.3f} | "
            f"{ans_col} | {stat.citation_rate:.3f} | {stat.refusal_rate:.3f} |"
        )

    lines += [
        "",
        "### 2. 分块结构指标（注：跨章节拼接率与纯净章节命中率在设计上天然偏向结构化分块）",
        "",
        "| 策略 | 总索引块数 | 长文档块数 | 最大索引块长 | 跨章节拼接率 | 句中断裂率 | 长文档 Top-1 纯净章节命中率 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stat in chunking_ablation:
        lines.append(
            f"| {stat.name} | {stat.total_chunks} | {stat.long_doc_chunks} | {stat.max_chunk_len} | "
            f"{stat.cross_section_rate:.3f} | {stat.mid_sentence_cut_rate:.3f} | "
            f"{stat.long_doc_top1_section_hit:.3f} |"
        )

    if rerank_ablation:
        lines += [
            "",
            f"## 精排消融（{len(answerable_std)} 条标准可回答问题）",
            "",
            "| 精排模式 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | 长文档 Top-1 章节命中 | p50 (ms) | p95 (ms) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for rm in rerank_ablation:
            sec_hit = rm.detail.get("long_doc_section_hit", 0.0)
            lines.append(
                f"| {rm.name} | {rm.recall_1:.3f} | {rm.recall_3:.3f} | {rm.recall_5:.3f} | "
                f"{rm.mrr_5:.3f} | {rm.ndcg_5:.3f} | {sec_hit:.3f} | {rm.p50_ms:.1f} | {rm.p95_ms:.1f} |"
            )

    lines += [
        "",
        "## 条件受限改写消融（rewrite=off 独立实测 vs rewrite=on）",
        "",
        "> 口径说明：`调用改写 LLM`（`rewrite_llm_called`）统计实际向改写器/LLM 发起调用的次数（含不可回答题无错字返回原问）；"
        "`采纳改写`（`rewrite_applied`）统计改写输出通过护栏且非等价、真正触发二次检索的次数。延迟列统计该分组**全部题目**（含不可回答题）的独立实测耗时。",
        "",
        "| 分组与开关 | Recall@1 | Recall@5 | MRR@5 | 不可回答零命中率 | 调用改写 LLM | 采纳改写 | p50 (ms) | p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| {no_rw_std.name} | {no_rw_std.recall_1:.3f} | {no_rw_std.recall_5:.3f} | {no_rw_std.mrr_5:.3f} | "
        f"{_zero_hit_rate(standard, 'no_rewrite_docs'):.3f} | 0 | 0 | {std_off_p50:.1f} | {std_off_p95:.1f} |",
        f"| {rw_std.name} | {rw_std.recall_1:.3f} | {rw_std.recall_5:.3f} | {rw_std.mrr_5:.3f} | "
        f"{hybrid_zero:.3f} | {std_rw_called} | {std_rw_applied} | {std_on_p50:.1f} | {std_on_p95:.1f} |",
        f"| {no_rw_typo.name} | {no_rw_typo.recall_1:.3f} | {no_rw_typo.recall_5:.3f} | {no_rw_typo.mrr_5:.3f} | "
        f"{typo_zero_off:.3f} | 0 | 0 | {typo_off_p50:.1f} | {typo_off_p95:.1f} |",
        f"| {rw_typo.name} | {rw_typo.recall_1:.3f} | {rw_typo.recall_5:.3f} | {rw_typo.mrr_5:.3f} | "
        f"{typo_zero_on:.3f} | {typo_rw_called} | {typo_rw_applied} | {typo_on_p50:.1f} | {typo_on_p95:.1f} |",
        "",
        "## 拒答可靠性与引用（标准问题）",
        "",
        "| 指标 | 数值 | 说明 |",
        "| --- | --- | --- |",
        f"| 向量通道零命中率（不可回答） | {vector_zero:.3f} | 真实向量下受 RETRIEVAL_MIN_SIMILARITY 阈值过滤 |",
        f"| 关键词通道零命中率（不可回答） | {keyword_zero:.3f} | 没有召回就没有可引用的内容，是拒答的前置条件 |",
        f"| 混合通道零命中率（不可回答） | {hybrid_zero:.3f} | 真实向量下，余弦相似度低于 RETRIEVAL_MIN_SIMILARITY 的候选不会返回 |",
        f"| 引用格式覆盖率（可回答） | {citation_rate:.3f} | 回答里是否带 [1] 引用标注 |",
        "",
        "## 逐条明细",
        "",
        "| ID | 分类 | 查询 | 改写状态 | 期望文档 | 混合 Top-1 | 命中@5 | 关闭改写(ms) | 开启改写(ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in results:
        expected = "、".join(item.relevant) if item.relevant else "（不可回答）"
        top1 = item.ranked_docs[0] if item.ranked_docs else "—"
        hit = "—" if not item.answerable else ("✅" if set(item.relevant) & set(item.ranked_docs[:5]) else "❌")
        if item.rewrite_applied and item.rewritten_query:
            rw_status = f"已采纳：{item.rewritten_query}"
        elif item.rewrite_llm_called:
            rw_status = "已调用未采纳"
        else:
            rw_status = "—"
        lines.append(
            f"| {item.query_id} | {item.category} | {item.question} | {rw_status} | {expected} | "
            f"{top1} | {hit} | {item.no_rewrite_latency_ms:.1f} | {item.hybrid_latency_ms:.1f} |"
        )

    lines += [
        "",
        "## 结论",
        "",
        f"- 标准问题：混合检索 Recall@5 = {hybrid_std.recall_5:.3f}，MRR@5 = {hybrid_std.mrr_5:.3f}；"
        f"关键词通道 Recall@5 = {keyword_std.recall_5:.3f}。",
    ]
    if len(chunking_ablation) >= 3:
        leg, rec, pc = chunking_ablation[0], chunking_ablation[1], chunking_ablation[2]
        ans_summary = ""
        if leg.answer_fact_recall is not None and rec.answer_fact_recall is not None and pc.answer_fact_recall is not None:
            ans_summary = (
                f"，答案事实覆盖率 legacy {leg.answer_fact_recall:.3f} / recursive {rec.answer_fact_recall:.3f} / "
                f"parent_child {pc.answer_fact_recall:.3f}"
            )
        lines.append(
            f"- 分块全量对比（{len(answerable_std)} 题）："
            f"Recall@1 legacy {leg.recall_1:.3f} / recursive {rec.recall_1:.3f} / parent_child {pc.recall_1:.3f}；"
            f"MRR@5 {leg.mrr_5:.3f} / {rec.mrr_5:.3f} / {pc.mrr_5:.3f}；"
            f"上下文事实覆盖率 {leg.context_fact_recall:.3f} / {rec.context_fact_recall:.3f} / {pc.context_fact_recall:.3f}"
            f"{ans_summary}。"
        )
        lines.append(
            f"- 分块结构指标（结构上新方案天然占优）：跨章节拼接率 {leg.cross_section_rate:.3f} → "
            f"{rec.cross_section_rate:.3f} / {pc.cross_section_rate:.3f}，句中断裂率 "
            f"{leg.mid_sentence_cut_rate:.3f} → {rec.mid_sentence_cut_rate:.3f} / {pc.mid_sentence_cut_rate:.3f}，"
            f"长文档 Top-1 纯净章节命中率 {leg.long_doc_top1_section_hit:.3f} → "
            f"{rec.long_doc_top1_section_hit:.3f} / {pc.long_doc_top1_section_hit:.3f}。"
        )
    if typo_items:
        lines.append(
            f"- 条件改写消融：标准问题调用改写 LLM {std_rw_called}/{len(standard)} 次（采纳 {std_rw_applied} 次，多为不可回答题首轮空召回触发）；"
            f"错别字子集调用 {typo_rw_called}/{len(typo_items)} 次（采纳 {typo_rw_applied} 次），"
            f"Recall@1 {no_rw_typo.recall_1:.3f} → {rw_typo.recall_1:.3f}，"
            f"Recall@5 {no_rw_typo.recall_5:.3f} → {rw_typo.recall_5:.3f}，"
            f"不可回答零命中率 {typo_zero_off:.3f} → {typo_zero_on:.3f}。"
        )
    if not real_mode:
        lines.append(
            "- 离线模式用的是确定性伪向量（无语义），指标只反映管道行为；"
            "真实语义质量请配 EMBEDDING_API_KEY / LLM_API_KEY 后以 `EMBEDDING_MODE=real LLM_MODE=real` 复跑本评测。"
        )
    lines.append("")
    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    if args.rerank_mode:
        settings.rerank_mode = args.rerank_mode
    real_mode = settings.embedding_mode != "fake"
    real_llm = settings.llm_mode != "fake"
    corpus = load_corpus()
    queries = load_queries()

    await ensure_test_db()
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_jieba"))
        await conn.run_sync(Base.metadata.create_all)
        from app.db.init_db import ensure_chunk_hierarchy_columns, ensure_embedding_column

        await ensure_chunk_hierarchy_columns(conn)
        await ensure_embedding_column(conn)

    legacy_stats = analyze_chunking_quality(
        corpus, "旧版段落硬切（legacy）", "legacy", settings.chunk_size, settings.chunk_overlap
    )
    recursive_stats = analyze_chunking_quality(
        corpus, "结构化递归分块（recursive）", "recursive", settings.chunk_size, settings.chunk_overlap
    )
    parent_child_stats = analyze_chunking_quality(
        corpus,
        "父子块检索（parent_child）",
        "parent_child",
        settings.chunk_size,
        settings.chunk_overlap,
        parent_size=settings.parent_chunk_size,
        parent_overlap=settings.parent_chunk_overlap,
        child_size=settings.child_chunk_size,
        child_overlap=settings.child_chunk_overlap,
    )

    kb_id: int | None = None
    user: User | None = None
    legacy_kb_id: int | None = None
    legacy_user: User | None = None
    pc_kb_id: int | None = None
    pc_user: User | None = None

    rewriter = _build_simulated_rewriter(queries) if args.simulate_rewriter else None
    orig_retrieve_once = rag_service._retrieve_once

    if args.simulate_rewriter and not real_mode:
        # 离线模式下假向量没有语义，不会因错别字被余弦阈值过滤；
        # 当关键词通道零命中时视作首轮未命中返回空，真实走通改写触发 -> 二次检索 -> 合并链路。
        async def _sim_retrieve_once(db, target_kb_id: int, q: str, top_k: int):
            fused, kw_count = await orig_retrieve_once(db, target_kb_id, q, top_k)
            if kw_count == 0:
                return [], 0
            return fused, kw_count

        rag_service._retrieve_once = _sim_retrieve_once

    rerank_ablation: list[Metrics] = []
    orig_embed_texts, orig_embed_query, live_embed_lats = _install_eval_embed_cache()
    try:
        # 三套策略均完整摄入全部语料，用于全量题目检索与答案质量对比
        print("[evals] Seeding 3 KBs (recursive / legacy / parent_child)...", file=sys.stderr, flush=True)
        kb_id, rec_map, user = await seed_corpus(corpus, strategy="recursive")
        rec_id_to_name = {doc_id: name for name, doc_id in rec_map.items()}

        legacy_kb_id, leg_map, legacy_user = await seed_corpus(corpus, strategy="legacy")
        leg_id_to_name = {doc_id: name for name, doc_id in leg_map.items()}

        pc_kb_id, pc_map, pc_user = await seed_corpus(corpus, strategy="parent_child")
        pc_id_to_name = {doc_id: name for name, doc_id in pc_map.items()}
        print("[evals] All 3 KBs seeded.", file=sys.stderr, flush=True)

        async with AsyncSessionLocal() as db:
            if real_mode and os.environ.get("EVAL_CORPUS_EMBED_CACHE", "").strip():
                print("[evals] Pre-warming unique real query embeddings for fair apples-to-apples ablation...", file=sys.stderr, flush=True)
                for q in queries:
                    await embedding_service.embed_query(q["question"])

            if real_llm or settings.rerank_api_url.strip():
                print("[evals] Running 3-way rerank ablation (rrf / llm / cross_encoder on GPU)...", file=sys.stderr, flush=True)
                rerank_ablation = await evaluate_rerank_ablation(
                    db, kb_id, rec_id_to_name, queries, args.top_k, real_mode, settings, real_llm=real_llm
                )
                for rm in rerank_ablation:
                    print(
                        f"  [rerank] {rm.name}: R@1={rm.recall_1:.3f} MRR@5={rm.mrr_5:.3f} "
                        f"sec={rm.detail.get('long_doc_section_hit', 0):.3f} p50={rm.p50_ms:.1f}ms",
                        file=sys.stderr,
                        flush=True,
                    )

            print("[evals] Running 34 queries (3 channels + rewrite off/on)...", file=sys.stderr, flush=True)
            results = []
            for idx, query in enumerate(queries, start=1):
                res_q = await run_query(
                    db,
                    kb_id,
                    rec_id_to_name,
                    query,
                    args.top_k,
                    real_mode,
                    real_llm,
                    rewriter=rewriter,
                    simulated_rewriter=args.simulate_rewriter,
                )
                results.append(res_q)
                if idx % 10 == 0 or idx == len(queries):
                    print(f"  [queries] {idx}/{len(queries)} completed", file=sys.stderr, flush=True)

            print("[evals] Running 3-strategy full chunking comparison (legacy / recursive / parent_child)...", file=sys.stderr, flush=True)
            await evaluate_chunking_strategy(
                db, legacy_kb_id, leg_id_to_name, legacy_stats, queries, args.top_k, real_mode, real_llm, settings
            )
            print(f"  [chunking] legacy done (ans_fact={legacy_stats.answer_fact_recall})", file=sys.stderr, flush=True)
            await evaluate_chunking_strategy(
                db, kb_id, rec_id_to_name, recursive_stats, queries, args.top_k, real_mode, real_llm, settings
            )
            print(f"  [chunking] recursive done (ans_fact={recursive_stats.answer_fact_recall})", file=sys.stderr, flush=True)
            await evaluate_chunking_strategy(
                db, pc_kb_id, pc_id_to_name, parent_child_stats, queries, args.top_k, real_mode, real_llm, settings
            )
            print(f"  [chunking] parent_child done (ans_fact={parent_child_stats.answer_fact_recall})", file=sys.stderr, flush=True)
            if live_embed_lats:
                ordered_e = sorted(live_embed_lats)
                ep50 = statistics.median(ordered_e)
                ep95 = ordered_e[max(0, math.ceil(0.95 * len(ordered_e)) - 1)]
                print(
                    f"[evals] Live Doubao embed_query latency ({len(ordered_e)} unique queries): "
                    f"p50={ep50:.1f}ms, p95={ep95:.1f}ms",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        embedding_service.embed_texts = orig_embed_texts
        embedding_service.embed_query = orig_embed_query
        rag_service._retrieve_once = orig_retrieve_once
        if not args.keep:
            if kb_id is not None and user is not None:
                await cleanup(kb_id, user)
            if legacy_kb_id is not None and legacy_user is not None:
                await cleanup(legacy_kb_id, legacy_user)
            if pc_kb_id is not None and pc_user is not None:
                await cleanup(pc_kb_id, pc_user)
        await engine.dispose()

    report = render_markdown(
        results,
        [legacy_stats, recursive_stats, parent_child_stats],
        args.top_k,
        real_mode,
        settings,
        len(corpus),
        args.simulate_rewriter,
        rerank_ablation=rerank_ablation or None,
    )
    print(report)
    if args.report:
        target = Path(args.report)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(report, encoding="utf-8")
        print(f"报告已写入：{target}")
    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps([item.__dict__ for item in results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if args.check:
        standard = [item for item in results if item.category != "typo"]
        hybrid = summarize("hybrid", standard, args.top_k, "hybrid")
        keyword = summarize("keyword", standard, args.top_k, "keyword")
        keyword_zero = _zero_hit_rate(standard, "keyword_docs")

        if real_mode:
            measured = {
                "recall@5": hybrid.recall_5,
                "recall@1": hybrid.recall_1,
                "mrr@5": hybrid.mrr_5,
                "unanswerable_keyword_zero_hit": keyword_zero,
            }
            thresholds = DEFAULT_THRESHOLDS
        else:
            measured = {
                "recall@5": keyword.recall_5,
                "recall@1": keyword.recall_1,
                "mrr@5": keyword.mrr_5,
                "unanswerable_keyword_zero_hit": keyword_zero,
            }
            thresholds = {**DEFAULT_THRESHOLDS, "recall@1": 0.85, "mrr@5": 0.9, "recall@5": 0.95}
        failed = [
            f"{key}={measured[key]:.3f} < {thresholds[key]:.3f}"
            for key in thresholds
            if measured[key] < thresholds[key]
        ]
        if failed:
            print("阈值未达标：" + "；".join(failed))
            return 1
        print("阈值检查通过：" + "；".join(f"{k}={v:.3f}" for k, v in measured.items()))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG Agent 检索质量评测")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--report", help="把 markdown 报告写到指定路径")
    parser.add_argument("--json", help="把逐条结果写成 JSON")
    parser.add_argument("--check", action="store_true", help="低于阈值时返回退出码 1（CI 用）")
    parser.add_argument("--keep", action="store_true", help="保留评测写入的临时知识库")
    parser.add_argument(
        "--rerank-mode",
        choices=["rrf", "llm", "cross_encoder"],
        default=None,
        help="覆盖 RERANK_MODE（如在真实评测中对比 rrf / llm / cross_encoder）",
    )
    parser.add_argument(
        "--simulate-rewriter",
        action="store_true",
        help="离线模式下当关键词零命中时视首轮为空并用 clean_question 模拟改写器，验证改写触发与二次检索链路",
    )
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
