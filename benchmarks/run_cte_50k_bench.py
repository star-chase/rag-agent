#!/usr/bin/env python3
"""
Step 2 (Experiment B): 50,000-Chunk Scale Single-CTE Hybrid Retrieval Concurrency Benchmark
Tests rag-agent's real app.services.rag_service._hybrid_search_cte (pgvector HNSW + pg_jieba GIN + RRF)
under 1 / 10 / 20 / 50 concurrent clients on 50,000 real Chinese passages (C-MTEB/DuRetrieval),
plus head-to-head comparison vs 2-query split + app-level RRF and pure vector HNSW.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path

import asyncpg
import numpy as np
import pyarrow.parquet as pq
from fastembed import TextEmbedding
from huggingface_hub import hf_hub_download
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ["DATABASE_URL"] = "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench"
os.environ["ENV"] = "test"
os.environ["DEBUG"] = "false"

from app.services import rag_service  # noqa: E402

TARGET_CHUNKS = 50000
CAND_LIMIT = 10
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
OUT_PATH = ROOT / "benchmarks" / "results" / "bench_cte_50k.json"


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def pad_to_1024(vec: np.ndarray) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    if n > 0:
        arr = arr / n
    out = np.zeros(1024, dtype=np.float32)
    out[: arr.shape[0]] = arr
    return out.tolist()


async def build_50k_kb() -> tuple[int, list[tuple[str, list[float]]]]:
    t0 = time.perf_counter()
    c_path = hf_hub_download("C-MTEB/DuRetrieval", "data/corpus-00000-of-00001-19b9e924cb33e4d5.parquet", repo_type="dataset")
    q_path = hf_hub_download("C-MTEB/DuRetrieval", "data/queries-00000-of-00001-7c7edb40be6b560c.parquet", repo_type="dataset")

    corpus_rows = pq.read_table(c_path).slice(0, TARGET_CHUNKS).to_pylist()
    query_rows = pq.read_table(q_path).slice(0, 50).to_pylist()

    emb = TextEmbedding(model_name=EMBED_MODEL, threads=8)
    q_texts = [BGE_ZH_QUERY_PREFIX + q["text"] for q in query_rows]
    q_vecs = [pad_to_1024(v) for v in emb.embed(q_texts, batch_size=32)]
    queries = [(q["text"], v) for q, v in zip(query_rows, q_vecs)]

    conn = await asyncpg.connect("postgresql://rag:rag@127.0.0.1:5432/rag_agent_bench")
    try:
        # Check if 50k KB already exists with 50,000 chunks
        existing_kb = await conn.fetchval("SELECT id FROM knowledge_bases WHERE name = 'bench-50k'")
        if existing_kb is not None:
            cnt = await conn.fetchval("SELECT count(*) FROM chunks WHERE knowledge_base_id = $1", existing_kb)
            if cnt == TARGET_CHUNKS:
                print(f"[50k KB] Reusing existing kb_id={existing_kb} with {cnt} chunks; ensuring indexes exist...")
                await conn.execute("SET maintenance_work_mem = '256MB';")
                await conn.execute("SET max_parallel_maintenance_workers = 0;")
                t_i = time.perf_counter()
                await conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);")
                print(f"[50k KB] HNSW index ready ({time.perf_counter()-t_i:.1f}s)")
                t_g = time.perf_counter()
                has_tsv = await conn.fetchval("SELECT count(*) FROM information_schema.columns WHERE table_name='chunks' AND column_name='content_tsv'")
                if has_tsv:
                    await conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv ON chunks USING gin (content_tsv);")
                else:
                    await conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_content_jieba ON chunks USING gin (to_tsvector('jiebacfg', content));")
                print(f"[50k KB] GIN pg_jieba index ready ({time.perf_counter()-t_g:.1f}s)")
                await conn.execute("ANALYZE chunks;")
                return int(existing_kb), queries
            await conn.execute("DELETE FROM knowledge_bases WHERE id = $1", existing_kb)

        # Fetch the 5,000 real encoded vectors from duretrieval-5k KB as base distribution
        base_rows = await conn.fetch(
            "SELECT embedding::text FROM chunks WHERE knowledge_base_id = (SELECT id FROM knowledge_bases WHERE name='duretrieval-5k' LIMIT 1) LIMIT 5000"
        )
        assert len(base_rows) >= 1000, f"Expected real base embeddings from Step 1, got {len(base_rows)}"
        base_vecs = np.array([json.loads(r["embedding"])[:512] for r in base_rows], dtype=np.float32)

        user_id = await conn.fetchval("SELECT id FROM users WHERE email = 'bench-eval@example.com'")
        kb_id = await conn.fetchval(
            "INSERT INTO knowledge_bases (owner_id, name, description) VALUES ($1, 'bench-50k', '50,000 chunks DuRetrieval bench') RETURNING id",
            user_id,
        )
        doc_id = await conn.fetchval(
            "INSERT INTO documents (knowledge_base_id, filename, storage_key, file_type, file_size, status, chunk_count) "
            "VALUES ($1, 'duretrieval_50k.jsonl', 'bench/duretrieval_50k.jsonl', 'json', 0, 'ready', $2) RETURNING id",
            kb_id,
            TARGET_CHUNKS,
        )

        # Drop HNSW & GIN indexes during bulk COPY, then rebuild cleanly in parallel
        print("[50k KB] Dropping HNSW & GIN indexes for fast bulk load...")
        await conn.execute("DROP INDEX IF EXISTS idx_chunks_embedding_hnsw;")
        await conn.execute("DROP INDEX IF EXISTS idx_chunks_content_jieba;")
        await conn.execute("DROP INDEX IF EXISTS idx_chunks_content_tsv;")

        rng = np.random.default_rng(2026)
        t_copy = time.perf_counter()
        batch_size = 5000
        for start in range(0, TARGET_CHUNKS, batch_size):
            end = min(start + batch_size, TARGET_CHUNKS)
            n_b = end - start
            idx = np.arange(start, end) % len(base_vecs)
            noise = rng.normal(0.0, 0.05, size=(n_b, 512)).astype(np.float32)
            vecs512 = base_vecs[idx] + noise
            norms = np.linalg.norm(vecs512, axis=1, keepdims=True)
            vecs512 = vecs512 / np.maximum(norms, 1e-8)

            records = []
            for j in range(n_b):
                seq = start + j
                txt = (corpus_rows[seq].get("text") or "中文知识库测试文本")[:800]
                v_str = "[" + ",".join(f"{x:.4f}" for x in vecs512[j].tolist()) + "," + ",".join(["0"] * 512) + "]"
                records.append((doc_id, kb_id, seq, txt, v_str, "{}"))

            async with conn.transaction():
                await conn.executemany(
                    "INSERT INTO chunks (document_id, knowledge_base_id, seq, content, embedding, meta) "
                    "VALUES ($1, $2, $3, $4, $5::vector(1024), $6::jsonb)",
                    records,
                )
            print(f"[50k KB] Copied {end}/{TARGET_CHUNKS} rows ({time.perf_counter()-t_copy:.1f}s)")

        print("[50k KB] Rebuilding HNSW & pg_jieba GIN indexes...")
        t_idx = time.perf_counter()
        await conn.execute("SET maintenance_work_mem = '256MB';")
        await conn.execute("SET max_parallel_maintenance_workers = 0;")
        await conn.execute("CREATE INDEX idx_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);")
        t_hnsw = time.perf_counter() - t_idx
        print(f"[50k KB] HNSW index built in {t_hnsw:.1f}s")

        t_gin0 = time.perf_counter()
        has_tsv = await conn.fetchval("SELECT count(*) FROM information_schema.columns WHERE table_name='chunks' AND column_name='content_tsv'")
        if has_tsv:
            await conn.execute("CREATE INDEX idx_chunks_content_tsv ON chunks USING gin (content_tsv);")
        else:
            await conn.execute("CREATE INDEX idx_chunks_content_jieba ON chunks USING gin (to_tsvector('jiebacfg', content));")
        t_gin = time.perf_counter() - t_gin0
        print(f"[50k KB] GIN pg_jieba index built in {t_gin:.1f}s")

        await conn.execute("ANALYZE chunks;")
        total_rows = await conn.fetchval("SELECT count(*) FROM chunks;")
        kb_rows = await conn.fetchval("SELECT count(*) FROM chunks WHERE knowledge_base_id = $1;", kb_id)
        print(f"[50k KB] Ready! kb_50k={kb_rows}, total_table_rows={total_rows}, prep_time={time.perf_counter()-t0:.1f}s")
        return int(kb_id), queries
    finally:
        await conn.close()


async def run_load_level(
    session_factory: async_sessionmaker,
    kb_id: int,
    queries: list[tuple[str, list[float]]],
    concurrency: int,
    total_requests: int,
    mode: str,
) -> dict:
    sem = asyncio.Semaphore(concurrency)
    lats: list[float] = []
    errors = 0

    async def one(i: int) -> None:
        nonlocal errors
        q_text, q_vec = queries[i % len(queries)]
        async with sem:
            t0 = time.perf_counter()
            try:
                async with session_factory() as db:
                    if mode == "hybrid_cte":
                        await rag_service._hybrid_search_cte(db, kb_id, q_vec, q_text, CAND_LIMIT, rrf_k=60)
                    elif mode == "split_two_queries":
                        await rag_service._enable_hnsw_iterative_scan(db)
                        v_chunks = await rag_service._vector_search(db, kb_id, q_vec, CAND_LIMIT)
                        k_chunks = await rag_service._keyword_search(db, kb_id, q_text, CAND_LIMIT)
                        rag_service._rrf_fuse(v_chunks, k_chunks, top_k=CAND_LIMIT, k=60)
                    elif mode == "keyword_only":
                        await rag_service._keyword_search(db, kb_id, q_text, CAND_LIMIT)
                    elif mode == "vector_only":
                        await rag_service._enable_hnsw_iterative_scan(db)
                        await rag_service._vector_search(db, kb_id, q_vec, CAND_LIMIT)
                    else:
                        raise ValueError(mode)
                lats.append((time.perf_counter() - t0) * 1000.0)
            except Exception as exc:
                errors += 1
                if errors <= 3:
                    print(f"[ERR mode={mode} c={concurrency}] {type(exc).__name__}: {exc}")

    t_start = time.perf_counter()
    await asyncio.gather(*[one(i) for i in range(total_requests)])
    wall_s = time.perf_counter() - t_start
    qps = round(len(lats) / wall_s, 2) if wall_s > 0 else 0.0
    res = {
        "mode": mode,
        "concurrency": concurrency,
        "total_requests": total_requests,
        "succeeded": len(lats),
        "errors": errors,
        "error_rate": round(errors / total_requests, 4),
        "wall_time_s": round(wall_s, 3),
        "qps": qps,
        "latency_ms": {
            "p50": percentile(lats, 50),
            "p95": percentile(lats, 95),
            "p99": percentile(lats, 99),
            "mean": round(sum(lats) / len(lats), 2) if lats else 0.0,
        },
    }
    print(f"[{mode:17s} c={concurrency:2d}] QPS={qps:6.2f} | p50={res['latency_ms']['p50']:7.2f}ms p95={res['latency_ms']['p95']:7.2f}ms p99={res['latency_ms']['p99']:7.2f}ms | err={errors}")
    return res


async def main() -> None:
    kb_id, queries = await build_50k_kb()

    engine = create_async_engine(
        "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench",
        pool_size=60,
        max_overflow=10,
        echo=False,
    )
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    try:
        # Warmup
        await run_load_level(session_factory, kb_id, queries, concurrency=5, total_requests=10, mode="hybrid_cte")

        print("\n=== 50,000-Chunk Single-CTE Hybrid Retrieval Concurrency Scaling ===")
        scaling = []
        for c, n_req in [(1, 20), (10, 80), (20, 100), (50, 150)]:
            scaling.append(await run_load_level(session_factory, kb_id, queries, concurrency=c, total_requests=n_req, mode="hybrid_cte"))

        print("\n=== 50,000-Chunk Head-to-Head: Single CTE vs 2-Query Split vs Pure Vector ===")
        comparisons = []
        for mode in ["hybrid_cte", "split_two_queries", "vector_only"]:
            comparisons.append(await run_load_level(session_factory, kb_id, queries, concurrency=1, total_requests=20, mode=mode))
            comparisons.append(await run_load_level(session_factory, kb_id, queries, concurrency=20, total_requests=80, mode=mode))

        # Grab PG table/index sizes
        conn = await asyncpg.connect("postgresql://rag:rag@127.0.0.1:5432/rag_agent_bench")
        try:
            sizes = await conn.fetch("""
                SELECT indexrelname, pg_size_pretty(pg_relation_size(indexrelid)) AS size
                FROM pg_stat_user_indexes
                WHERE relname = 'chunks'
                ORDER BY indexrelname;
            """)
            table_size = await conn.fetchval("SELECT pg_size_pretty(pg_relation_size('chunks'));")
            total_table_rows = await conn.fetchval("SELECT count(*) FROM chunks;")
        finally:
            await conn.close()

        result = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "scale": {
                "bench_kb_chunks": TARGET_CHUNKS,
                "total_chunks_table_rows": int(total_table_rows),
                "cand_limit": CAND_LIMIT,
                "rrf_k": 60,
                "table_size": table_size,
                "index_sizes": {r["indexrelname"]: r["size"] for r in sizes},
                "data_note": "50,000 real Chinese passages from C-MTEB/DuRetrieval; 1024-dim L2-normalized vectors derived from real bge-small-zh-v1.5 distribution (zero-padded 512->1024) with small Gaussian perturbation for distinct vectors.",
            },
            "hybrid_cte_concurrency_scaling": scaling,
            "mode_comparisons": comparisons,
        }
        OUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[Saved] {OUT_PATH}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
