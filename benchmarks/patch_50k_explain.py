#!/usr/bin/env python3
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import run_cte_50k_bench as b
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from app.services import rag_service


async def run() -> None:
    kb_id, queries = await b.build_50k_kb()
    engine = create_async_engine(
        "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench",
        pool_size=60,
        max_overflow=10,
        echo=False,
    )
    sf = async_sessionmaker(engine, expire_on_commit=False)
    try:
        s1 = await b.run_load_level(sf, kb_id, queries, concurrency=1, total_requests=20, mode="split_two_queries")
        s20 = await b.run_load_level(sf, kb_id, queries, concurrency=20, total_requests=80, mode="split_two_queries")
        v50 = await b.run_load_level(sf, kb_id, queries, concurrency=50, total_requests=150, mode="vector_only")
    finally:
        await engine.dispose()

    q_text, q_vec = queries[0]
    sql_str = rag_service._build_hybrid_cte_sql(rag_service._vector_cast_type()).text
    qvec_lit = rag_service._vector_literal(q_vec)
    inlined = (
        sql_str
        .replace(":kb_id", str(kb_id))
        .replace(":qvec", "'" + qvec_lit + "'")
        .replace(":query", "'" + q_text.replace("'", "''") + "'")
        .replace(":cand_limit", "10")
        .replace(":rrf_k", "60")
    )
    explain_sql = "SET hnsw.iterative_scan = relaxed_order;\nEXPLAIN (ANALYZE, BUFFERS)\n" + inlined + ";\n"
    r = subprocess.run(
        ["psql", "-h", "127.0.0.1", "-U", "rag", "-d", "rag_agent_bench", "-At"],
        input=explain_sql,
        env={**os.environ, "PGPASSWORD": "rag"},
        capture_output=True,
        text=True,
        check=True,
    )
    plan = [ln for ln in r.stdout.splitlines() if ln.strip() and ln.strip() != "SET"]

    p = ROOT / "benchmarks" / "results" / "bench_cte_50k.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    data["mode_comparisons"] = [
        x for x in data["mode_comparisons"]
        if not (x["mode"] == "split_two_queries" or (x["mode"] == "vector_only" and x["concurrency"] == 50))
    ] + [s1, s20, v50]
    data["explain_analyze_sample_query"] = q_text
    data["explain_analyze_plan"] = plan
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== EXPLAIN ANALYZE ===")
    for ln in plan[:35]:
        print(ln)


if __name__ == "__main__":
    asyncio.run(run())
