#!/usr/bin/env python3
"""Lightweight tie check and planning-time investigation after content_tsv optimization."""
import asyncio, json, os, random, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path("/workspace/work/rag-agent-bench")
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench"
os.environ["ENV"] = "test"
os.environ["DEBUG"] = "false"

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from sqlalchemy import text
from app.db.session import AsyncSessionLocal
from app.services import rag_service

TERMS = """SELECT string_agg(quote_literal(lexeme), ' | ' ORDER BY ord) AS tsq
FROM (SELECT lexeme, row_number() OVER () AS ord
FROM unnest(to_tsvector('jiebacfg', :q)) AS t(lexeme, positions) LIMIT 16) terms"""

def kw_sql(expr):
    return text(f"""
    SELECT c.id, c.meta->>'pid' AS pid, ts_rank({expr}, to_tsquery('simple', q.tsq)) AS r
    FROM chunks c CROSS JOIN ({TERMS}) q
    WHERE c.knowledge_base_id = :kb AND {expr} @@ to_tsquery('simple', q.tsq)
    ORDER BY r DESC, c.id DESC LIMIT 20""")

def psql(script):
    t = time.perf_counter()
    r = subprocess.run(["psql", "-h", "127.0.0.1", "-U", "rag", "-d", "rag_agent_bench", "-At", "-v", "ON_ERROR_STOP=1"],
                       input=script, env={**os.environ, "PGPASSWORD": "rag"}, capture_output=True, text=True)
    if r.returncode:
        return {"error": r.stderr[:1000]}
    lines = r.stdout.splitlines()
    return [ln for ln in lines if ln.startswith("Planning Time") or ln.startswith("Execution Time") or ln.startswith("ERROR")]

async def main():
    q_path = hf_hub_download("C-MTEB/DuRetrieval", "data/queries-00000-of-00001-7c7edb40be6b560c.parquet", repo_type="dataset")
    r_path = hf_hub_download("C-MTEB/DuRetrieval-qrels", "data/dev-00000-of-00001-d3c385852a7c0c9d.parquet", repo_type="dataset")
    qs = pq.read_table(q_path).to_pylist()
    qrels = defaultdict(set)
    for r in pq.read_table(r_path).to_pylist():
        if r["score"] > 0:
            qrels[r["qid"]].add(r["pid"])
    valid = [q for q in qs if q["id"] in qrels and q.get("text")]
    sampled = random.Random(42).sample(valid, 200)

    out = {}
    async with AsyncSessionLocal() as db:
        await db.execute(text("SET statement_timeout = '15s'"))
        eq = (await db.execute(text(
            "SELECT count(*) total, count(*) FILTER (WHERE content_tsv = to_tsvector('jiebacfg', content)) equal FROM chunks WHERE false"
        ))).one()
        kb = await db.scalar(text("select id from knowledge_bases where name='duretrieval-5k'"))
        top1_ties = top5_ties = top10_boundary = any_ties = 0
        top_tie_min = top_tie_max = 0
        hit1_certain = hit1_best = hit1_worst = 0
        examples = []
        new_rows = []
        for q in sampled:
            rows = (await db.execute(kw_sql("c.content_tsv"), {"q": q["text"], "kb": kb})).all()
            new_rows.append(rows)
            rel = qrels[q["id"]]
            if not rows:
                continue
            top = rows[0].r
            first = [x for x in rows if x.r == top]
            if len(first) > 1:
                top1_ties += 1
            top10 = rows[:10]
            scores = [x.r for x in top10]
            if len(set(scores)) < len(scores):
                any_ties += 1
            if len(rows) > 10 and rows[9].r == rows[10].r:
                top10_boundary += 1
            if len(rows) > 5 and rows[4].r == rows[5].r:
                top5_ties += 1
            flags = [x.pid in rel for x in first]
            hit1_best += int(any(flags))
            hit1_worst += int(all(flags))
            if len(first) > 1 and len(set(flags)) > 1 and len(examples) < 8:
                examples.append({"query": q["text"], "score": float(top),
                                 "tied_pids_relevant": [{"pid": x.pid, "relevant": x.pid in rel} for x in first]})

        old_compared = old_diff = 0
        old_timeouts = 0
        await db.rollback()
        for i, q in enumerate(sampled[:20]):
            try:
                await db.execute(text("SET LOCAL statement_timeout = '15s'"))
                rows = (await db.execute(kw_sql("to_tsvector('jiebacfg', c.content)"), {"q": q["text"], "kb": kb})).all()
                await db.commit()
                old_compared += 1
                a = [(x.pid, float(x.r)) for x in rows[:10]]
                b = [(x.pid, float(x.r)) for x in new_rows[i][:10]]
                if a != b:
                    old_diff += 1
            except Exception as e:
                await db.rollback()
                old_timeouts += 1
                print("old query failed", i, type(e).__name__)

        out["tie_check"] = {
            "kb_id": kb,
            "new_queries": len(sampled),
            "queries_with_tie_at_rank_1": top1_ties,
            "queries_with_any_tie_in_top10": any_ties,
            "queries_with_tie_across_top5_boundary": top5_ties,
            "queries_with_tie_across_top10_boundary": top10_boundary,
            "hit_at_1_if_rank1_tie_best": hit1_best / len(sampled),
            "hit_at_1_if_rank1_tie_worst": hit1_worst / len(sampled),
            "rank1_mixed_relevance_tie_examples": examples,
            "old_expression_queries_compared": old_compared,
            "old_expression_top10_differences": old_diff,
            "old_expression_timeouts_or_errors": old_timeouts,
        }
        print(json.dumps(out["tie_check"], ensure_ascii=False, indent=1), flush=True)

    # Planning-time investigation
    before = json.loads((ROOT / "benchmarks/results/bench_cte_50k_tsv.json").read_text())
    q = "'国家法定节假日共多少天'"
    kw = rag_service._KEYWORD_SQL.text
    kw = kw.replace(":kb_id", "6").replace(":query", q).replace(":limit", "10").replace(":term_limit", "16")
    planning = {}
    planning["simple_select_fresh_session"] = psql("SELECT 1;" ) 
    planning["select_1"] = psql("EXPLAIN (ANALYZE) SELECT 1;")
    planning["simple_chunks_select"] = psql("EXPLAIN (ANALYZE) SELECT id FROM chunks WHERE knowledge_base_id=6 LIMIT 10;")
    planning["query_terms_only"] = psql(f"EXPLAIN (ANALYZE) SELECT to_tsvector('jiebacfg', {q});")
    planning["keyword_repeated_same_session"] = psql("\n".join(["EXPLAIN (ANALYZE, BUFFERS) " + kw + ";"] * 3))
    planning["keyword_prepared_generic"] = psql(
        "SET plan_cache_mode=force_generic_plan;\n"
        "PREPARE kwp(int) AS " + rag_service._KEYWORD_SQL.text.replace(":kb_id", "$1").replace(":query", q).replace(":limit", "10").replace(":term_limit", "16") + ";\n"
        "EXPLAIN (ANALYZE, BUFFERS) EXECUTE kwp(6);\nEXPLAIN (ANALYZE, BUFFERS) EXECUTE kwp(6);\n"
    )
    # Simpler rewrite: precompute tsquery
    planning["keyword_without_lateral"] = psql(
        "EXPLAIN (ANALYZE, BUFFERS) SELECT c.id FROM chunks c WHERE c.knowledge_base_id=6 "
        f"AND c.content_tsv @@ to_tsquery('simple', '国家 | 法定 | 节假日') "
        "ORDER BY ts_rank(c.content_tsv, to_tsquery('simple', '国家 | 法定 | 节假日')) DESC, c.id DESC LIMIT 10;"
    )
    out["planning"] = planning
    print(json.dumps(planning, ensure_ascii=False, indent=1), flush=True)

    # Application-side repeated timing for keyword: first vs later calls
    async with AsyncSessionLocal() as db:
        timings = []
        for i in range(5):
            t = time.perf_counter()
            await db.execute(rag_service._KEYWORD_SQL, {"query": "国家法定节假日共多少天", "kb_id": 6, "limit": 10, "term_limit": 16})
            timings.append(round((time.perf_counter() - t) * 1000, 2))
        out["app_keyword_same_session_ms"] = timings
        print("app timings", timings)

    (ROOT / "benchmarks/results/tsv_tie_and_planning_check.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

asyncio.run(main())
