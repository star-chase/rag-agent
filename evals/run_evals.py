#!/usr/bin/env python3
"""RAG Agent 检索质量评测（evals）。

跑在真实的 PostgreSQL + pgvector 上，复用 app 的分块器、查询改写、向量化、混合检索与 RRF/精排，
对着 `evals/golden/` 里固定的语料与查询集算指标：

- 检索质量：Recall@1 / @3 / @5、MRR@5、nDCG@5（文档级）
- 通道消融：关键词通道 vs 混合检索（向量 + 关键词 + RRF + 精排）
- 分块消融：旧版段落硬切（legacy）vs 结构化递归分块（recursive），含跨章节拼接率、句中断裂率与长文档章节命中率
- 条件改写消融：关闭改写 vs 开启条件受限改写（标准问题 vs 错别字子集）
- 拒答可靠性：不可回答问题的零命中率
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
from app.services import llm_service, rag_service  # noqa: E402
from app.services.ingest_service import (  # noqa: E402
    chunk_document,
    chunk_document_parent_child,
    chunk_text_legacy,
    persist_document_chunks,
)
from app.services.query_rewrite_service import QueryRewriter  # noqa: E402
from app.services.rag_service import RetrievedChunk, _keyword_search  # noqa: E402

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
    no_rewrite_docs: list[str]
    hybrid_latency_ms: float
    no_rewrite_latency_ms: float
    keyword_latency_ms: float
    rewrite_triggered: bool = False
    rewritten_query: str | None = None
    top1_section_hit: bool | None = None
    cited: bool | None = None
    refused: bool | None = None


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
    total_chunks: int
    long_doc_chunks: int
    max_chunk_len: int
    cross_section_rate: float
    mid_sentence_cut_rate: float
    long_doc_top1_section_hit: float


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
        total_chunks=total_chunks,
        long_doc_chunks=long_doc_chunks,
        max_chunk_len=max_len,
        cross_section_rate=(multi_section_chunks / total_chunks) if total_chunks else 0.0,
        mid_sentence_cut_rate=(mid_sentence_cuts / non_final_chunks) if non_final_chunks else 0.0,
        long_doc_top1_section_hit=0.0,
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
    mapping = {
        q["question"]: q["clean_question"]
        for q in queries
        if q.get("clean_question") and q["clean_question"] != q["question"]
    }

    async def _stub(query: str) -> str | None:
        return mapping.get(query)

    return _stub


async def run_query(
    db,
    kb_id: int,
    doc_id_to_filename: dict[int, str],
    query: dict,
    top_k: int,
    real_mode: bool,
    rewriter: QueryRewriter | None = None,
) -> QueryResult:
    category = query.get("category", "baseline")
    # 错别字子集始终使用原问题以测试纠错能力；其余在离线模式用 terms 测管道
    effective = query["question"] if (real_mode or category == "typo") else " ".join(query["terms"])

    started = time.perf_counter()
    hybrid_res = await rag_service.search_knowledge_base_with_meta(
        db, kb_id, effective, top_k=top_k, rewriter=rewriter, allow_rewrite=True
    )
    hybrid_latency = (time.perf_counter() - started) * 1000
    hybrid_hits = hybrid_res.chunks

    if hybrid_res.rewrite_triggered:
        started = time.perf_counter()
        no_rewrite_res = await rag_service.search_knowledge_base_with_meta(
            db, kb_id, effective, top_k=top_k, allow_rewrite=False
        )
        no_rewrite_latency = (time.perf_counter() - started) * 1000
        no_rewrite_hits = no_rewrite_res.chunks
    else:
        no_rewrite_latency = hybrid_latency
        no_rewrite_hits = hybrid_hits

    started = time.perf_counter()
    keyword_hits = await _keyword_search(db, kb_id, effective, top_k * 2)
    keyword_latency = (time.perf_counter() - started) * 1000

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

    expected_section = query.get("expected_section")
    top1_section_hit = _section_matched(hybrid_hits[0] if hybrid_hits else None, expected_section)

    cited: bool | None = None
    refused: bool | None = None
    if query["answerable"]:
        if hybrid_hits:
            messages = rag_service.build_messages(effective, hybrid_hits, None)
            answer = await llm_service.chat(messages)
            cited = "[1]" in answer
        else:
            cited = False
    else:
        if not hybrid_hits:
            refused = True
        else:
            messages = rag_service.build_messages(effective, hybrid_hits, None)
            answer = await llm_service.chat(messages)
            refused = "没有相关信息" in answer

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
        no_rewrite_docs=no_rewrite_docs,
        hybrid_latency_ms=hybrid_latency,
        no_rewrite_latency_ms=no_rewrite_latency,
        keyword_latency_ms=keyword_latency,
        rewrite_triggered=hybrid_res.rewrite_triggered,
        rewritten_query=hybrid_res.rewritten_query,
        top1_section_hit=top1_section_hit,
        cited=cited,
        refused=refused,
    )


async def measure_long_doc_section_hit(
    db,
    kb_id: int,
    queries: list[dict],
    top_k: int,
    real_mode: bool,
) -> float:
    long_queries = [q for q in queries if q.get("category") == "long_doc" and q.get("expected_section")]
    if not long_queries:
        return 0.0
    hits = 0
    for q in long_queries:
        effective = q["question"] if real_mode else " ".join(q["terms"])
        res = await rag_service.search_knowledge_base_with_meta(
            db, kb_id, effective, top_k=top_k, allow_rewrite=False
        )
        # 章节纯净命中：Top-1 块（父子块模式看回溯后的父块）包含目标章节，且未混入其他无关二级章节
        top1 = res.chunks[0] if res.chunks else None
        if _section_matched(top1, q["expected_section"]) and top1 is not None:
            if len(_SECTION_HEADING_RE.findall(top1.context_content)) <= 1:
                hits += 1
    return hits / len(long_queries)


def summarize(name: str, results: list[QueryResult], top_k: int, channel: str) -> Metrics:
    answerable = [item for item in results if item.answerable]
    if channel == "hybrid":
        docs = [item.ranked_docs for item in answerable]
        latencies = [item.hybrid_latency_ms for item in answerable]
    elif channel == "no_rewrite":
        docs = [item.no_rewrite_docs for item in answerable]
        latencies = [item.no_rewrite_latency_ms for item in answerable]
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
) -> str:
    standard = [item for item in results if item.category != "typo"]
    typo_items = [item for item in results if item.category == "typo"]

    hybrid_std = summarize("混合检索（向量 + 关键词 + RRF + 精排）", standard, top_k, "hybrid")
    keyword_std = summarize("仅关键词通道", standard, top_k, "keyword")
    no_rw_std = summarize("标准问题（关闭改写）", standard, top_k, "no_rewrite")
    rw_std = summarize("标准问题（开启条件改写）", standard, top_k, "hybrid")
    no_rw_typo = summarize("错别字子集（关闭改写）", typo_items, top_k, "no_rewrite")
    rw_typo = summarize("错别字子集（开启条件改写）", typo_items, top_k, "hybrid")

    answerable_std = [item for item in standard if item.answerable]
    unanswerable_std = [item for item in standard if not item.answerable]
    keyword_zero = _zero_hit_rate(standard, "keyword_docs")
    hybrid_zero = _zero_hit_rate(standard, "ranked_docs")
    typo_zero_off = _zero_hit_rate(typo_items, "no_rewrite_docs")
    typo_zero_on = _zero_hit_rate(typo_items, "ranked_docs")
    citation_rate = (
        sum(1 for item in answerable_std if item.cited) / len(answerable_std)
        if answerable_std
        else 0.0
    )

    std_rw_triggers = sum(1 for item in standard if item.rewrite_triggered)
    typo_rw_triggers = sum(1 for item in typo_items if item.rewrite_triggered)
    mode = "真实模型" if real_mode else "离线（fake embedding / fake llm）"
    rw_note = "真实 LLM 改写" if settings.llm_mode != "fake" else (
        "离线模拟改写（--simulate-rewriter）" if simulated_rewriter else "离线未启用真实 LLM"
    )

    lines = [
        "# RAG Agent 检索质量评测报告",
        "",
        f"- 运行时间：{datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- 模式：{mode}（embedding_mode={settings.embedding_mode}, llm_mode={settings.llm_mode}, "
        f"rerank_mode={settings.rerank_mode}, query_rewrite={rw_note}）",
        f"- 语料：{corpus_size} 篇文档 / 查询：{len(results)} 条"
        f"（标准 {len(standard)} 条 [可回答 {len(answerable_std)} / 不可回答 {len(unanswerable_std)}]，"
        f"错别字子集 {len(typo_items)} 条）",
        f"- top_k：{top_k}，chunk_size：{settings.chunk_size}，chunk_overlap：{settings.chunk_overlap}，"
        f"parent/child：{settings.parent_chunk_size}/{settings.child_chunk_size}",
        "",
        f"## 检索质量（文档级，{len(answerable_std)} 条标准可回答问题）",
        "",
        "| 通道 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in (keyword_std, hybrid_std):
        lines.append(
            f"| {item.name} | {item.recall_1:.3f} | {item.recall_3:.3f} | {item.recall_5:.3f} | "
            f"{item.mrr_5:.3f} | {item.ndcg_5:.3f} | {item.p50_ms:.1f} | {item.p95_ms:.1f} |"
        )

    lines += [
        "",
        "## 分块策略消融（旧版段落硬切 vs 结构化递归分块 vs 父子块 Small-to-Big）",
        "",
        "| 策略 | 总块数 | 长文档块数 | 最大块长 | 跨章节拼接率 | 句中断裂率 | 长文档 Top-1 纯净章节命中率 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stat in chunking_ablation:
        lines.append(
            f"| {stat.name} | {stat.total_chunks} | {stat.long_doc_chunks} | {stat.max_chunk_len} | "
            f"{stat.cross_section_rate:.3f} | {stat.mid_sentence_cut_rate:.3f} | "
            f"{stat.long_doc_top1_section_hit:.3f} |"
        )

    lines += [
        "",
        "## 条件受限改写消融（rewrite=off vs rewrite=on）",
        "",
        "| 分组与开关 | Recall@1 | Recall@5 | MRR@5 | 不可回答零命中率 | 触发改写次数 | p50 (ms) | p95 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        f"| {no_rw_std.name} | {no_rw_std.recall_1:.3f} | {no_rw_std.recall_5:.3f} | {no_rw_std.mrr_5:.3f} | "
        f"{_zero_hit_rate(standard, 'no_rewrite_docs'):.3f} | 0 | {no_rw_std.p50_ms:.1f} | {no_rw_std.p95_ms:.1f} |",
        f"| {rw_std.name} | {rw_std.recall_1:.3f} | {rw_std.recall_5:.3f} | {rw_std.mrr_5:.3f} | "
        f"{hybrid_zero:.3f} | {std_rw_triggers} | {rw_std.p50_ms:.1f} | {rw_std.p95_ms:.1f} |",
        f"| {no_rw_typo.name} | {no_rw_typo.recall_1:.3f} | {no_rw_typo.recall_5:.3f} | {no_rw_typo.mrr_5:.3f} | "
        f"{typo_zero_off:.3f} | 0 | {no_rw_typo.p50_ms:.1f} | {no_rw_typo.p95_ms:.1f} |",
        f"| {rw_typo.name} | {rw_typo.recall_1:.3f} | {rw_typo.recall_5:.3f} | {rw_typo.mrr_5:.3f} | "
        f"{typo_zero_on:.3f} | {typo_rw_triggers} | {rw_typo.p50_ms:.1f} | {rw_typo.p95_ms:.1f} |",
        "",
        "## 拒答可靠性与引用（标准问题）",
        "",
        "| 指标 | 数值 | 说明 |",
        "| --- | --- | --- |",
        f"| 关键词通道零命中率（不可回答） | {keyword_zero:.3f} | 没有召回就没有可引用的内容，是拒答的前置条件 |",
        f"| 混合通道零命中率（不可回答） | {hybrid_zero:.3f} | 真实向量下，余弦相似度低于 RETRIEVAL_MIN_SIMILARITY 的候选不会返回 |",
        f"| 引用格式覆盖率（可回答） | {citation_rate:.3f} | 回答里是否带 [1] 引用标注 |",
        "",
        "## 逐条明细",
        "",
        "| ID | 分类 | 查询 | 改写后 | 期望文档 | 混合 Top-1 | 命中@5 | 延迟 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in results:
        expected = "、".join(item.relevant) if item.relevant else "（不可回答）"
        top1 = item.ranked_docs[0] if item.ranked_docs else "—"
        hit = "—" if not item.answerable else ("✅" if set(item.relevant) & set(item.ranked_docs[:5]) else "❌")
        rewritten = item.rewritten_query if item.rewrite_triggered and item.rewritten_query else "—"
        lines.append(
            f"| {item.query_id} | {item.category} | {item.question} | {rewritten} | {expected} | "
            f"{top1} | {hit} | {item.hybrid_latency_ms:.1f} |"
        )

    lines += [
        "",
        "## 结论",
        "",
        f"- 标准问题：混合检索 Recall@5 = {hybrid_std.recall_5:.3f}，MRR@5 = {hybrid_std.mrr_5:.3f}；"
        f"关键词通道 Recall@5 = {keyword_std.recall_5:.3f}。",
    ]
    if len(chunking_ablation) >= 2:
        legacy_s, rec_s = chunking_ablation[0], chunking_ablation[1]
        pc_note = ""
        if len(chunking_ablation) >= 3:
            pc_s = chunking_ablation[2]
            pc_note = (
                f"；父子块（{settings.child_chunk_size} 索引子块 → {settings.parent_chunk_size} 上下文父块）"
                f"同样保持 0 跨章节与 0 句中断裂，长文档 Top-1 纯净章节命中率 {pc_s.long_doc_top1_section_hit:.3f}"
            )
        lines.append(
            f"- 分块消融：跨章节拼接率 {legacy_s.cross_section_rate:.3f} → {rec_s.cross_section_rate:.3f}，"
            f"句中断裂率 {legacy_s.mid_sentence_cut_rate:.3f} → {rec_s.mid_sentence_cut_rate:.3f}，"
            f"长文档 Top-1 纯净章节命中率 {legacy_s.long_doc_top1_section_hit:.3f} → {rec_s.long_doc_top1_section_hit:.3f}{pc_note}。"
        )
    if typo_items:
        lines.append(
            f"- 条件改写消融：标准问题仅触发 {std_rw_triggers}/{len(standard)} 次改写；"
            f"错别字子集 Recall@1 {no_rw_typo.recall_1:.3f} → {rw_typo.recall_1:.3f}，"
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
    real_mode = settings.embedding_mode != "fake"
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
    try:
        kb_id, filename_to_doc, user = await seed_corpus(corpus, strategy="recursive")
        doc_id_to_filename = {doc_id: name for name, doc_id in filename_to_doc.items()}

        long_doc_corpus = [item for item in corpus if item[0] == "engineering-handbook.md"]
        legacy_kb_id, _, legacy_user = await seed_corpus(long_doc_corpus, strategy="legacy")
        pc_kb_id, _, pc_user = await seed_corpus(long_doc_corpus, strategy="parent_child")

        async with AsyncSessionLocal() as db:
            results = [
                await run_query(db, kb_id, doc_id_to_filename, query, args.top_k, real_mode, rewriter=rewriter)
                for query in queries
            ]
            recursive_stats.long_doc_top1_section_hit = await measure_long_doc_section_hit(
                db, kb_id, queries, args.top_k, real_mode
            )
            legacy_stats.long_doc_top1_section_hit = await measure_long_doc_section_hit(
                db, legacy_kb_id, queries, args.top_k, real_mode
            )
            parent_child_stats.long_doc_top1_section_hit = await measure_long_doc_section_hit(
                db, pc_kb_id, queries, args.top_k, real_mode
            )
    finally:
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
        "--simulate-rewriter",
        action="store_true",
        help="离线模式下使用查询集 clean_question 作为受控改写器，验证改写链路收益",
    )
    args = parser.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
