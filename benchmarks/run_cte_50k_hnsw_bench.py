#!/usr/bin/env python3
"""50k chunk retrieval concurrency benchmark after enabling HNSW in the hybrid CTE.

Same settings as run_cte_50k_tsv_bench.py:
  warmup hybrid c=5 n=10; scaling (1,20) (10,80) (20,100) (50,150); queries = DuRetrieval queries[:50].
Writes benchmarks/results/bench_cte_50k_hnsw.json.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
os.environ["DATABASE_URL"] = "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench"
os.environ["ENV"] = "test"
os.environ["DEBUG"] = "false"

import run_cte_50k_bench as b  # noqa: E402
from app.services import rag_service  # noqa: E402
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine  # noqa: E402

LEVELS = [(1, 20), (10, 80), (20, 100), (50, 150)]


def explain(sql_text: str, kb_id: int, q_text: str, q_vec: list[float] | None) -> list[str]:
    inlined = (
        sql_text.replace(":kb_id", str(kb_id))
        .replace(":query", "'" + q_text.replace("'", "''") + "'")
        .replace(":cand_limit", "10")
        .replace(":limit", "10")
        .replace(":term_limit", "16")
        .replace(":rrf_k", "60")
    )
    if q_vec is not None:
        inlined = inlined.replace(":qvec", "'" + rag_service._vector_literal(q_vec) + "'")
    script = "SET hnsw.iterative_scan = relaxed_order;\nEXPLAIN (ANALYZE, BUFFERS)\n" + inlined + ";\n"
    r = subprocess.run(
        ["psql", "-h", "127.0.0.1", "-U", "rag", "-d", "rag_agent_bench", "-At"],
        input=script, env={**os.environ, "PGPASSWORD": "rag"}, capture_output=True, text=True, check=True,
    )
    return [ln for ln in r.stdout.splitlines() if ln.strip() and ln.strip() != "SET"]


async def main(phase: str = "hnsw") -> None:
    kb_id, queries = await b.build_50k_kb()
    engine = create_async_engine(
        "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench", pool_size=60, max_overflow=10, echo=False
    )
    sf = async_sessionmaker(engine, expire_on_commit=False)
    out: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "phase": phase, "kb_id": kb_id,
                 "num_queries_in_set": len(queries), "cand_limit": b.CAND_LIMIT}
    try:
        await b.run_load_level(sf, kb_id, queries, concurrency=5, total_requests=10, mode="hybrid_cte")
        hyb, kw = [], []
        print("=== hybrid_cte ===")
        for c, n in LEVELS:
            hyb.append(await b.run_load_level(sf, kb_id, queries, concurrency=c, total_requests=n, mode="hybrid_cte"))
        print("=== keyword_only ===")
        for c, n in LEVELS:
            kw.append(await b.run_load_level(sf, kb_id, queries, concurrency=c, total_requests=n, mode="keyword_only"))
        out["hybrid_cte_concurrency_scaling"] = hyb
        out["keyword_only_concurrency_scaling"] = kw
        print("=== vector_only ===")
        vec = []
        for c, n in LEVELS:
            vec.append(await b.run_load_level(sf, kb_id, queries, concurrency=c, total_requests=n, mode="vector_only"))
        out["vector_only_concurrency_scaling"] = vec
    finally:
        await engine.dispose()

    q_text, q_vec = queries[0]
    out["explain_analyze_sample_query"] = q_text
    out["explain_hybrid_cte"] = explain(rag_service._build_hybrid_cte_sql(rag_service._vector_cast_type()).text, kb_id, q_text, q_vec)
    out["explain_keyword_only"] = explain(rag_service._KEYWORD_SQL.text, kb_id, q_text, None)
    out["explain_vector_only"] = explain(
        "SELECT c.id FROM chunks AS c WHERE c.knowledge_base_id = :kb_id AND c.embedding IS NOT NULL "
        "ORDER BY c.embedding <=> CAST(:qvec AS vector) ASC LIMIT :limit",
        kb_id, q_text, q_vec,
    )

    sizes = subprocess.run(
        ["psql", "-h", "127.0.0.1", "-U", "rag", "-d", "rag_agent_bench", "-Atc",
         "SELECT indexrelname || '=' || pg_size_pretty(pg_relation_size(indexrelid)) FROM pg_stat_user_indexes WHERE relname='chunks' ORDER BY 1;"
         " SELECT 'table=' || pg_size_pretty(pg_total_relation_size('chunks'));"],
        env={**os.environ, "PGPASSWORD": "rag"}, capture_output=True, text=True, check=True,
    ).stdout.split()
    out["relation_sizes"] = sizes

    name = "bench_cte_50k_hnsw.json"
    p = ROOT / "benchmarks" / "results" / name
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Saved]", p)
    print("=== EXPLAIN hybrid ===")
    print("\n".join(out["explain_hybrid_cte"]))
    print("=== EXPLAIN keyword ===")
    print("\n".join(out["explain_keyword_only"]))


if __name__ == "__main__":
    asyncio.run(main())
