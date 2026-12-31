#!/usr/bin/env python3
"""Supplemental 50k check: per-query plans and HNSW overlap with exact cosine search."""
import asyncio, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import run_cte_50k_bench as b
from app.services import rag_service
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


async def main():
    kb, queries = await b.build_50k_kb()
    engine = create_async_engine("postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench", pool_size=5)
    sf = async_sessionmaker(engine, expire_on_commit=False)
    rows = []
    try:
        async with sf() as db:
            await rag_service._enable_hnsw_iterative_scan(db)
            for i, (q, v) in enumerate(queries):
                params = {"kb_id": kb, "qvec": rag_service._vector_literal(v), "query": q,
                          "cand_limit": 10, "term_limit": 16, "rrf_k": 60}
                sql = rag_service._build_hybrid_cte_sql(rag_service._vector_cast_type()).text
                plan = [str(r[0]) for r in (await db.execute(text("EXPLAIN (ANALYZE, BUFFERS) " + sql), params)).all()]
                ex = float(next(l for l in plan if l.startswith("Execution Time")).split()[2])
                scans = []
                for l in plan:
                    if "Scan on chunks" in l:
                        m = re.search(r"actual time=([\d.]+)\.\.([\d.]+) rows=(\d+)", l)
                        scans.append({"node": l.strip().replace("->", "").split("(")[0].strip(),
                                      "end_ms": float(m.group(2)) if m else None,
                                      "rows": int(m.group(3)) if m else None})
                ann = (await db.execute(text("""
                    SELECT c.id FROM chunks c
                    WHERE c.knowledge_base_id = :kb_id AND c.embedding IS NOT NULL
                    ORDER BY c.embedding <=> CAST(:qvec AS vector) ASC LIMIT :cand_limit
                """), {"kb_id": kb, "qvec": params["qvec"], "cand_limit": 10})).all()
                ann_ids = [int(r[0]) for r in ann]
                rows.append({"i": i, "query": q, "execution_ms": ex,
                             "uses_hnsw": any("idx_chunks_embedding_hnsw" in l for l in plan),
                             "scans": scans, "ann_ids": ann_ids})

            # Exact baseline: disable index scans inside a nested transaction.
            await db.execute(text("SET LOCAL enable_indexscan = off"))
            await db.execute(text("SET LOCAL enable_bitmapscan = off"))
            exact_plan = None
            for i, (q, v) in enumerate(queries):
                params = {"kb_id": kb, "qvec": rag_service._vector_literal(v)}
                exact_sql = """
                    SELECT c.id, c.knowledge_base_id FROM chunks c
                    WHERE c.knowledge_base_id = :kb_id AND c.embedding IS NOT NULL
                    ORDER BY c.embedding <=> CAST(:qvec AS vector) ASC, c.id ASC LIMIT 10
                """
                if i == 0:
                    exact_plan = [re.sub(r"'\[.*?\]'::vector", "'[vec]'::vector", str(r[0]))
                                  for r in (await db.execute(text("EXPLAIN " + exact_sql), params)).all()]
                exact = [int(r[0]) for r in (await db.execute(text(exact_sql), params)).all()]
                rows[i]["exact_ids"] = exact
                rows[i]["overlap"] = len(set(rows[i]["ann_ids"]) & set(exact))
            await db.rollback()
    finally:
        await engine.dispose()

    times = [r["execution_ms"] for r in rows]
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kb_id": kb, "num_queries": len(rows), "cand_limit": 10,
        "hnsw_plan_count": sum(r["uses_hnsw"] for r in rows),
        "execution_ms": {"p50": b.percentile(times, 50), "p95": b.percentile(times, 95),
                         "max": max(times), "mean": round(sum(times) / len(times), 2)},
        "ann_overlap_with_exact_at_10": round(sum(r["overlap"] for r in rows) / (10 * len(rows)), 4),
        "fully_matching_queries": sum(r["overlap"] == 10 for r in rows),
        "min_returned": min(len(r["ann_ids"]) for r in rows),
        "exact_plan": exact_plan,
        "queries": rows,
    }
    p = ROOT / "benchmarks/results/hnsw_50k_accuracy.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "queries"}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    asyncio.run(main())
