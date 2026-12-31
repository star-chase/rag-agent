#!/usr/bin/env python3
"""Compare old and new hybrid SQL on the same existing DuRetrieval 5k data (read-only)."""
import asyncio, json, random, subprocess, sys, time, types
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import run_rag_eval_hnsw as e
from sqlalchemy import text

BASE = "b49dea5"


def old_builder():
    src = subprocess.check_output(["git", "show", f"{BASE}:app/services/rag_service.py"], cwd=ROOT, text=True)
    mod = types.ModuleType("rag_service_before_hnsw")
    mod.__file__ = str(ROOT / "app/services/rag_service.py")
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod._build_hybrid_cte_sql


async def main():
    old = old_builder()
    new = e.rag_service._build_hybrid_cte_sql
    q_path = e.hf_hub_download("C-MTEB/DuRetrieval", "data/queries-00000-of-00001-7c7edb40be6b560c.parquet", repo_type="dataset")
    r_path = e.hf_hub_download("C-MTEB/DuRetrieval-qrels", "data/dev-00000-of-00001-d3c385852a7c0c9d.parquet", repo_type="dataset")
    c_path = e.hf_hub_download("C-MTEB/DuRetrieval", "data/corpus-00000-of-00001-19b9e924cb33e4d5.parquet", repo_type="dataset")
    corpus = {r["id"] for r in e.pq.read_table(c_path).to_pylist() if r.get("text")}
    qrels = defaultdict(set)
    for r in e.pq.read_table(r_path).to_pylist():
        if r.get("score", 0) > 0 and r["pid"] in corpus:
            qrels[r["qid"]].add(r["pid"])
    valid = [q for q in e.pq.read_table(q_path).to_pylist() if q["id"] in qrels and q.get("text")]
    queries = random.Random(e.SEED).sample(valid, e.NUM_QUERIES)
    emb = e.TextEmbedding(model_name=e.EMBED_MODEL, threads=8)
    vecs = [e.pad_to_1024(v) for v in emb.embed([e.BGE_ZH_QUERY_PREFIX + q["text"] for q in queries], batch_size=32)]

    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "baseline_commit": BASE,
           "num_queries": len(queries), "cand_limit": e.CAND_LIMIT, "top_k": e.TOP_K}
    preds = {"old": [], "new": []}
    leaks = 0
    async with e.AsyncSessionLocal() as db:
        kb = await db.scalar(text("SELECT id FROM knowledge_bases WHERE name='duretrieval-5k'"))
        out["kb_id"] = kb
        for q, v in zip(queries, vecs):
            for name, builder in [("old", old), ("new", new)]:
                e.rag_service._build_hybrid_cte_sql = builder
                cands, _ = await e.rag_service._hybrid_search_cte(db, kb, v, q["text"], e.CAND_LIMIT, rrf_k=60)
                leaks += sum(c.chunk.knowledge_base_id != kb for c in cands)
                preds[name].append([str(c.chunk.meta["pid"]) for c in cands[:e.TOP_K]])
        await db.rollback()

        # Generic-plan check on the 50k KB (informational only).
        big = await db.scalar(text("SELECT id FROM knowledge_bases WHERE name='bench-50k'"))
    e.rag_service._build_hybrid_cte_sql = new

    rel = [qrels[q["id"]] for q in queries]
    out["metrics"] = {name: e.compute_metrics(p, rel) for name, p in preds.items()}
    out["queries_with_different_order"] = sum(a != b for a, b in zip(preds["old"], preds["new"]))
    out["queries_with_different_set"] = sum(set(a) != set(b) for a, b in zip(preds["old"], preds["new"]))
    out["leaked_results"] = leaks

    interim = ROOT / "benchmarks/results/hnsw_eval_same_data.json"
    interim.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    import run_hnsw_diagnosis as d
    v = d.rag_service._vector_literal(vecs[0])
    sql = new(e.rag_service._vector_cast_type()).text
    import re
    names = []
    def repl(m):
        n = m.group(1)
        if n not in names:
            names.append(n)
        return "$" + str(names.index(n) + 1)
    prepared = re.sub(r"(?<!:):([a-z_]+)\b", repl, sql)
    qt = queries[0]["text"].replace("'", "''")
    vals = {"kb_id": d.psql("SELECT id FROM knowledge_bases WHERE name='bench-50k';").strip(), "qvec": "'" + v + "'", "query": "'" + qt + "'",
            "cand_limit": "10", "term_limit": "16", "rrf_k": "60"}
    script = ("SET hnsw.iterative_scan=relaxed_order;\nSET plan_cache_mode=force_generic_plan;\n"
              "PREPARE hp AS " + prepared + ";\nEXPLAIN (ANALYZE, BUFFERS) EXECUTE hp(" +
              ",".join(vals[n] for n in names) + ");\n")
    plan = d.compact([l for l in d.psql(script).splitlines() if l.strip()])
    out["forced_generic_plan_50k"] = {**d.summary(plan), "plan": plan}

    p = ROOT / "benchmarks/results/hnsw_eval_same_data.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: val for k, val in out.items() if k not in ("forced_generic_plan_50k",)}, ensure_ascii=False, indent=2))
    print(json.dumps({k: val for k, val in out["forced_generic_plan_50k"].items() if k != "plan"}, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    asyncio.run(main())
