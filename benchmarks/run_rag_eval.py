#!/usr/bin/env python3
"""
Step 1: Real public Chinese dataset large-scale RAG retrieval evaluation
Dataset: C-MTEB/DuRetrieval + C-MTEB/DuRetrieval-qrels (Baidu DuReader)
Strictly executes rag-agent's real PostgreSQL schema (pgvector HNSW + pg_jieba GIN)
and real app.services.rag_service / app.services.rerank_service code paths.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from huggingface_hub import hf_hub_download
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench")
os.environ.setdefault("ENV", "test")
os.environ.setdefault("EMBEDDING_MODE", "api")
os.environ.setdefault("RERANK_MODE", "cross_encoder")
os.environ["DEBUG"] = "false"

from app.config import settings  # noqa: E402
from app.db.session import AsyncSessionLocal  # noqa: E402
from app.services import rag_service, rerank_service  # noqa: E402
from bench_hw import (  # noqa: E402
    GpuMonitor,
    get_hardware_info,
    get_session_providers,
    parse_providers_env,
    prepare_ort_for_providers,
)

SEED = 42
NUM_QUERIES = 200
NUM_CHUNKS = 5000
CAND_LIMIT = int(os.environ.get("EVAL_CAND_LIMIT", "15"))
TOP_K = 10
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
RERANK_MODEL = os.environ.get("RERANK_LOCAL_MODEL", "BAAI/bge-reranker-v2-m3-int8")
BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
OUT_PATH = Path(os.environ.get("RAG_EVAL_OUT", str(ROOT / "benchmarks" / "results" / "rag_eval_public.json")))


def pad_to_1024(vec: np.ndarray) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0:
        arr = arr / norm
    if arr.shape[0] < 1024:
        padded = np.zeros(1024, dtype=np.float32)
        padded[: arr.shape[0]] = arr
        return padded.tolist()
    return arr[:1024].tolist()


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def compute_metrics(ranked_pids: list[list[str]], qrels_list: list[set[str]]) -> dict:
    n = len(ranked_pids)
    hit1 = hit5 = hit10 = 0.0
    rec1 = rec5 = rec10 = 0.0
    mrr10 = ndcg10 = 0.0

    for preds, rels in zip(ranked_pids, qrels_list):
        if not rels:
            continue
        p1, p5, p10 = preds[:1], preds[:5], preds[:10]
        if any(p in rels for p in p1):
            hit1 += 1.0
        if any(p in rels for p in p5):
            hit5 += 1.0
        if any(p in rels for p in p10):
            hit10 += 1.0

        rec1 += len(set(p1) & rels) / len(rels)
        rec5 += len(set(p5) & rels) / len(rels)
        rec10 += len(set(p10) & rels) / len(rels)

        # MRR@10
        rr = 0.0
        for rank, p in enumerate(p10, start=1):
            if p in rels:
                rr = 1.0 / rank
                break
        mrr10 += rr

        # nDCG@10 (binary relevance)
        dcg = 0.0
        for rank, p in enumerate(p10, start=1):
            if p in rels:
                dcg += 1.0 / math.log2(rank + 1)
        ideal_hits = min(len(rels), 10)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        ndcg10 += (dcg / idcg) if idcg > 0 else 0.0

    return {
        "hit_at_1": round(hit1 / n, 4),
        "hit_at_5": round(hit5 / n, 4),
        "hit_at_10": round(hit10 / n, 4),
        "recall_at_1": round(rec1 / n, 4),
        "recall_at_5": round(rec5 / n, 4),
        "recall_at_10": round(rec10 / n, 4),
        "mrr_at_10": round(mrr10 / n, 4),
        "ndcg_at_10": round(ndcg10 / n, 4),
    }


def get_cpu_info() -> dict:
    return get_hardware_info(ROOT)


async def load_dataset_and_index() -> tuple[int, list[dict], dict[int, str], dict[str, list[float]]]:
    t0 = time.perf_counter()
    c_path = hf_hub_download("C-MTEB/DuRetrieval", "data/corpus-00000-of-00001-19b9e924cb33e4d5.parquet", repo_type="dataset")
    q_path = hf_hub_download("C-MTEB/DuRetrieval", "data/queries-00000-of-00001-7c7edb40be6b560c.parquet", repo_type="dataset")
    r_path = hf_hub_download("C-MTEB/DuRetrieval-qrels", "data/dev-00000-of-00001-d3c385852a7c0c9d.parquet", repo_type="dataset")

    corpus_rows = pq.read_table(c_path).to_pylist()
    query_rows = pq.read_table(q_path).to_pylist()
    qrel_rows = pq.read_table(r_path).to_pylist()

    corpus_map = {r["id"]: r["text"] for r in corpus_rows if r.get("text")}
    qrels_by_q: dict[str, set[str]] = defaultdict(set)
    for r in qrel_rows:
        if r.get("score", 0) > 0 and r["pid"] in corpus_map:
            qrels_by_q[r["qid"]].add(r["pid"])

    valid_queries = [q for q in query_rows if q["id"] in qrels_by_q and q.get("text")]
    rng = random.Random(SEED)
    sampled_queries = rng.sample(valid_queries, NUM_QUERIES)

    pos_pids: set[str] = set()
    for q in sampled_queries:
        pos_pids.update(qrels_by_q[q["id"]])

    all_pids = [pid for pid in corpus_map.keys() if pid not in pos_pids]
    need_neg = max(0, NUM_CHUNKS - len(pos_pids))
    neg_pids = rng.sample(all_pids, need_neg)
    selected_pids = list(pos_pids) + neg_pids
    rng.shuffle(selected_pids)

    print(f"[Dataset] queries={len(sampled_queries)}, positives={len(pos_pids)}, distractors={len(neg_pids)}, total_chunks={len(selected_pids)}")

    # Encode passages & queries with BAAI/bge-small-zh-v1.5
    embed_providers = parse_providers_env("EMBED_PROVIDERS")
    prepare_ort_for_providers(embed_providers)
    emb_kwargs = {"model_name": EMBED_MODEL, "threads": 8}
    if embed_providers is not None:
        emb_kwargs["providers"] = embed_providers
    emb = TextEmbedding(**emb_kwargs)
    embed_active = get_session_providers(emb)
    t_enc = time.perf_counter()
    passage_texts = [corpus_map[pid][:512] for pid in selected_pids]
    passage_vecs = [pad_to_1024(v) for v in emb.embed(passage_texts, batch_size=64)]
    enc_s = time.perf_counter() - t_enc
    print(f"[Encode] {len(passage_vecs)} passages encoded in {enc_s:.1f}s ({len(passage_vecs)/enc_s:.1f} p/s) providers={embed_active}")

    query_texts = [BGE_ZH_QUERY_PREFIX + q["text"] for q in sampled_queries]
    q_vecs_list = [pad_to_1024(v) for v in emb.embed(query_texts, batch_size=32)]
    qvec_map = {q["id"]: v for q, v in zip(sampled_queries, q_vecs_list)}

    # Insert into real rag_agent_bench tables
    t_db = time.perf_counter()
    chunk_id_to_pid: dict[int, str] = {}
    async with AsyncSessionLocal() as db:
        # Clean previous eval KB if any
        await db.execute(text("DELETE FROM users WHERE email = 'bench-eval@example.com'"))
        await db.commit()

        user_id = await db.scalar(
            text("INSERT INTO users (email, hashed_password, name, is_active) VALUES ('bench-eval@example.com', 'bench', 'Bench Eval', true) RETURNING id")
        )
        kb_id = await db.scalar(
            text("INSERT INTO knowledge_bases (owner_id, name, description) VALUES (:uid, 'duretrieval-5k', 'C-MTEB/DuRetrieval 5000 chunks') RETURNING id"),
            {"uid": user_id},
        )
        doc_id = await db.scalar(
            text("INSERT INTO documents (knowledge_base_id, filename, storage_key, file_type, file_size, status, chunk_count) VALUES (:kbid, 'duretrieval_5k.jsonl', 'bench/duretrieval_5k.jsonl', 'json', 0, 'ready', :cnt) RETURNING id"),
            {"kbid": kb_id, "cnt": len(selected_pids)},
        )
        await db.commit()

        # Batch insert chunks via asyncpg copy / executemany
        batch_size = 250
        for start in range(0, len(selected_pids), batch_size):
            end = min(start + batch_size, len(selected_pids))
            params = []
            for seq in range(start, end):
                pid = selected_pids[seq]
                vec_str = "[" + ",".join(f"{x:.6f}" for x in passage_vecs[seq]) + "]"
                params.append({
                    "doc_id": doc_id,
                    "kb_id": kb_id,
                    "seq": seq,
                    "content": corpus_map[pid],
                    "embedding": vec_str,
                    "meta": json.dumps({"pid": pid}),
                })
            await db.execute(
                text("""
                    INSERT INTO chunks (document_id, knowledge_base_id, seq, content, embedding, meta)
                    VALUES (:doc_id, :kb_id, :seq, :content, CAST(:embedding AS vector(1024)), CAST(:meta AS jsonb))
                """),
                params,
            )
            # Note: executemany with RETURNING isn't supported cleanly in all drivers; fetch after commit
        await db.commit()

        rows = (await db.execute(
            text("SELECT id, meta->>'pid' FROM chunks WHERE knowledge_base_id = :kbid"),
            {"kbid": kb_id},
        )).all()
        for cid, pid in rows:
            chunk_id_to_pid[int(cid)] = str(pid)

        await db.execute(text("ANALYZE chunks"))
        await db.commit()

    print(f"[DB] Inserted {len(chunk_id_to_pid)} chunks + HNSW/GIN indexed + ANALYZE in {time.perf_counter()-t_db:.1f}s (total prep {time.perf_counter()-t0:.1f}s)")
    eval_queries = [{"qid": q["id"], "text": q["text"], "rels": sorted(qrels_by_q[q["id"]])} for q in sampled_queries]
    return int(kb_id), eval_queries, chunk_id_to_pid, qvec_map


async def run_eval() -> None:
    kb_id, eval_queries, chunk_id_to_pid, qvec_map = await load_dataset_and_index()
    qrels_list = [set(q["rels"]) for q in eval_queries]

    # Warm up PG buffers with 3 queries
    async with AsyncSessionLocal() as db:
        for q in eval_queries[:3]:
            await rag_service._hybrid_search_cte(db, kb_id, qvec_map[q["qid"]], q["text"], CAND_LIMIT)

    # 1. Pure Vector (pgvector HNSW)
    vec_preds: list[list[str]] = []
    vec_lat: list[float] = []
    async with AsyncSessionLocal() as db:
        await rag_service._enable_hnsw_iterative_scan(db)
        for q in eval_queries:
            t0 = time.perf_counter()
            chunks = await rag_service._vector_search(db, kb_id, qvec_map[q["qid"]], TOP_K)
            vec_lat.append((time.perf_counter() - t0) * 1000.0)
            vec_preds.append([chunk_id_to_pid[c.id] for c in chunks])
    vec_metrics = compute_metrics(vec_preds, qrels_list)
    print(f"[Vector]     {vec_metrics} p50={percentile(vec_lat,50)}ms p95={percentile(vec_lat,95)}ms")

    # 2. Pure Keyword (pg_jieba GIN)
    kw_preds: list[list[str]] = []
    kw_lat: list[float] = []
    async with AsyncSessionLocal() as db:
        for q in eval_queries:
            t0 = time.perf_counter()
            chunks = await rag_service._keyword_search(db, kb_id, q["text"], TOP_K)
            kw_lat.append((time.perf_counter() - t0) * 1000.0)
            kw_preds.append([chunk_id_to_pid[c.id] for c in chunks])
    kw_metrics = compute_metrics(kw_preds, qrels_list)
    print(f"[Keyword]    {kw_metrics} p50={percentile(kw_lat,50)}ms p95={percentile(kw_lat,95)}ms")

    # 3. Hybrid + RRF (single CTE via rag_service._hybrid_search_cte)
    hyb_preds: list[list[str]] = []
    hyb_lat: list[float] = []
    hyb_candidates_all: list[list] = []
    async with AsyncSessionLocal() as db:
        for q in eval_queries:
            t0 = time.perf_counter()
            cands, _kw_hits = await rag_service._hybrid_search_cte(db, kb_id, qvec_map[q["qid"]], q["text"], CAND_LIMIT, rrf_k=60)
            hyb_lat.append((time.perf_counter() - t0) * 1000.0)
            hyb_candidates_all.append(cands)
            hyb_preds.append([chunk_id_to_pid[item.chunk.id] for item in cands[:TOP_K]])
    hyb_metrics = compute_metrics(hyb_preds, qrels_list)
    print(f"[Hybrid+RRF] {hyb_metrics} p50={percentile(hyb_lat,50)}ms p95={percentile(hyb_lat,95)}ms")

    # 4. Hybrid + RRF + Cross-Encoder Rerank
    settings.rerank_mode = "cross_encoder"
    rerank_providers = parse_providers_env("RERANK_PROVIDERS", os.environ.get("RERANK_LOCAL_PROVIDERS"))
    prepare_ort_for_providers(rerank_providers)
    try:
        from app.services import local_reranker
        local_reranker.register_custom_models(TextCrossEncoder)
    except Exception:
        pass
    ce_kwargs = {"model_name": RERANK_MODEL, "threads": 8}
    if rerank_providers is not None:
        ce_kwargs["providers"] = rerank_providers
    ce = TextCrossEncoder(**ce_kwargs)
    rerank_active = get_session_providers(ce)
    print(f"[CE Init] model={RERANK_MODEL} requested={rerank_providers or 'auto'} active={rerank_active}")

    async def local_ce_scorer(query: str, contents: list[str]) -> list[float]:
        truncated = [c[:384] for c in contents]
        return [float(s) for s in ce.rerank(query, truncated)]

    # Warmup 3 queries (untimed)
    for q, cands in zip(eval_queries[:3], hyb_candidates_all[:3]):
        await rerank_service.rerank(q["text"], cands, top_k=TOP_K, scorer=local_ce_scorer)

    ce_preds: list[list[str]] = []
    ce_only_lat: list[float] = []
    ce_total_lat: list[float] = []
    t_ce_start = time.perf_counter()
    with GpuMonitor() as gpu_mon:
        for idx, (q, cands, h_ms) in enumerate(zip(eval_queries, hyb_candidates_all, hyb_lat), start=1):
            t0 = time.perf_counter()
            reranked = await rerank_service.rerank(q["text"], cands, top_k=TOP_K, scorer=local_ce_scorer)
            ce_ms = (time.perf_counter() - t0) * 1000.0
            ce_only_lat.append(ce_ms)
            ce_total_lat.append(h_ms + ce_ms)
            ce_preds.append([chunk_id_to_pid[item.chunk.chunk.id] for item in reranked])
            if idx % 50 == 0:
                print(f"[CE Rerank] {idx}/{len(eval_queries)} done ({time.perf_counter()-t_ce_start:.1f}s)")
    ce_gpu_stats = gpu_mon.summary()

    ce_metrics = compute_metrics(ce_preds, qrels_list)
    print(f"[Hybrid+CE]  {ce_metrics} ce_p50={percentile(ce_only_lat,50)}ms total_p50={percentile(ce_total_lat,50)}ms providers={rerank_active}")

    result = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": {
            "name": "C-MTEB/DuRetrieval",
            "qrels": "C-MTEB/DuRetrieval-qrels (dev)",
            "source": "https://huggingface.co/datasets/C-MTEB/DuRetrieval",
            "seed": SEED,
            "num_chunks": len(chunk_id_to_pid),
            "num_queries": len(eval_queries),
            "cand_limit": CAND_LIMIT,
            "top_k": TOP_K,
            "rrf_k": 60,
        },
        "models": {
            "embedding": EMBED_MODEL,
            "embedding_native_dim": 512,
            "schema_vector_dim": 1024,
            "embedding_padding_note": "L2-normalized 512-dim vectors zero-padded to 1024-dim to match chunks.embedding vector(1024) schema with exact cosine similarity equivalence",
            "embedding_requested_providers": parse_providers_env("EMBED_PROVIDERS") or [],
            "reranker": RERANK_MODEL,
            "reranker_truncation_chars": 384,
            "reranker_requested_providers": rerank_providers or [],
            "reranker_active_providers": rerank_active,
        },
        "hardware": get_cpu_info(),
        "database": {
            "postgres": "PostgreSQL 16.16",
            "pgvector": "1.0.0 (HNSW cosine + iterative_scan=relaxed_order)",
            "pg_jieba": "1.1.1 (GIN to_tsvector('jiebacfg', content))",
        },
        "modes": {
            "vector_only": {
                "metrics": vec_metrics,
                "latency_ms": {"p50": percentile(vec_lat, 50), "p95": percentile(vec_lat, 95), "mean": round(sum(vec_lat)/len(vec_lat), 2)},
            },
            "keyword_only": {
                "metrics": kw_metrics,
                "latency_ms": {"p50": percentile(kw_lat, 50), "p95": percentile(kw_lat, 95), "mean": round(sum(kw_lat)/len(kw_lat), 2)},
            },
            "hybrid_rrf_cte": {
                "metrics": hyb_metrics,
                "latency_ms": {"p50": percentile(hyb_lat, 50), "p95": percentile(hyb_lat, 95), "mean": round(sum(hyb_lat)/len(hyb_lat), 2)},
            },
            "hybrid_rrf_cross_encoder": {
                "metrics": ce_metrics,
                "latency_ms": {
                    "total_p50": percentile(ce_total_lat, 50),
                    "total_p95": percentile(ce_total_lat, 95),
                    "total_mean": round(sum(ce_total_lat)/len(ce_total_lat), 2),
                    "ce_only_p50": percentile(ce_only_lat, 50),
                    "ce_only_p95": percentile(ce_only_lat, 95),
                    "ce_only_mean": round(sum(ce_only_lat)/len(ce_only_lat), 2),
                    "active_providers": rerank_active,
                    "gpu_stats": ce_gpu_stats,
                },
            },
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(run_eval())
