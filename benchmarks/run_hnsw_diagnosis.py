#!/usr/bin/env python3
"""Diagnose why the hybrid CTE vector branch does not use the HNSW index."""
import json, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DATABASE_URL"] = "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench"
os.environ["ENV"] = "test"
os.environ["DEBUG"] = "false"

from fastembed import TextEmbedding
from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
from app.services import rag_service

def psql(script):
    r = subprocess.run(["psql", "-h", "127.0.0.1", "-U", "rag", "-d", "rag_agent_bench", "-At", "-v", "ON_ERROR_STOP=1"],
                       input=script, env={**os.environ, "PGPASSWORD": "rag"}, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout

def compact(plan):
    out = []
    for ln in plan:
        ln = re.sub(r"'\[.*?\]'::vector", "'[...向量...]'::vector", ln)
        out.append(ln)
    return out

def explain(sql, settings="SET hnsw.iterative_scan = relaxed_order;\n"):
    # Run twice in one session; keep the second (warm) plan.
    s = settings + "SELECT to_tsvector('jiebacfg','预热');\n\\echo ===\n"
    s += "EXPLAIN (ANALYZE, BUFFERS) " + sql + ";\n\\echo ===\nEXPLAIN (ANALYZE, BUFFERS) " + sql + ";\n"
    parts = psql(s).split("===\n")
    plan = [ln for ln in parts[-1].splitlines() if ln.strip()]
    return compact(plan)

def bind(sql, kb, q, vec, cand=10):
    qt = "'" + q.replace("'", "''") + "'"
    return (sql.replace(":kb_id", str(kb)).replace(":qvec", "'" + rag_service._vector_literal(vec) + "'")
            .replace(":query", qt).replace(":cand_limit", str(cand)).replace(":term_limit", "16").replace(":rrf_k", "60"))

def load():
    p = hf_hub_download("C-MTEB/DuRetrieval", "data/queries-00000-of-00001-7c7edb40be6b560c.parquet", repo_type="dataset")
    qs = pq.read_table(p).slice(0, 5).to_pylist()
    emb = TextEmbedding(model_name="BAAI/bge-small-zh-v1.5", threads=8)
    out = []
    for row, v in zip(qs, emb.embed(["为这个句子生成表示以用于检索相关文章：" + x["text"] for x in qs], batch_size=32)):
        a = np.asarray(v, dtype=np.float32); a = a / np.linalg.norm(a)
        z = np.zeros(1024, dtype=np.float32); z[:a.shape[0]] = a
        out.append((row["text"], z.tolist()))
    return out

def summary(plan):
    scans = [ln.strip() for ln in plan if "Scan" in ln or "Sort  " in ln or "WindowAgg" in ln]
    ex = next((ln for ln in plan if ln.startswith("Execution Time")), "")
    return {"uses_hnsw": any("idx_chunks_embedding_hnsw" in ln for ln in plan),
            "execution_ms": float(ex.split()[2]) if ex else None,
            "scan_nodes": scans}

def main():
    queries = load()
    q, vec = queries[0]
    qv = "'" + rag_service._vector_literal(vec) + "'::vector"
    kb = int(psql("SELECT id FROM knowledge_bases WHERE name='bench-50k';").strip())
    small = int(psql("SELECT id FROM knowledge_bases WHERE name='duretrieval-5k';").strip())
    tiny = int(psql("SELECT knowledge_base_id FROM chunks GROUP BY 1 HAVING count(*)=3 ORDER BY 1 LIMIT 1;").strip())
    d = f"c.embedding <=> {qv}"
    w = f"c.knowledge_base_id = {kb} AND c.embedding IS NOT NULL"

    variants = {
      "pure_vector": f"SELECT c.id FROM chunks c WHERE {w} ORDER BY {d} ASC LIMIT 10",
      "cte_vector_original": f"SELECT c.id, ROW_NUMBER() OVER (ORDER BY {d} ASC, c.id ASC), 1.0-({d}) FROM chunks c WHERE {w} ORDER BY {d} ASC, c.id ASC LIMIT 10",
      "secondary_order_only": f"SELECT c.id FROM chunks c WHERE {w} ORDER BY {d} ASC, c.id ASC LIMIT 10",
      "window_only": f"SELECT c.id, ROW_NUMBER() OVER (ORDER BY {d} ASC, c.id ASC) FROM chunks c WHERE {w} ORDER BY {d} ASC LIMIT 10",
      "nested_limit_then_window": f"SELECT n.id, n.dist, ROW_NUMBER() OVER (ORDER BY n.dist ASC, n.id ASC) FROM (SELECT c.id, {d} AS dist FROM chunks c WHERE {w} ORDER BY {d} ASC LIMIT 10) n ORDER BY n.dist ASC, n.id ASC",
      "hybrid_current": bind(rag_service._build_hybrid_cte_sql("vector").text, kb, q, vec),
    }
    out = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kb_id": kb, "query": q,
           "settings": psql("SELECT name || '=' || setting FROM pg_settings WHERE name IN ('hnsw.ef_search','hnsw.iterative_scan','hnsw.max_scan_tuples','random_page_cost','shared_buffers','work_mem'); SELECT indexdef FROM pg_indexes WHERE indexname='idx_chunks_embedding_hnsw';").splitlines(),
           "variants": {}}
    # Load pgvector library before showing its GUCs
    out["settings"] = psql("SELECT '[1]'::vector;\nSELECT name || '=' || setting FROM pg_settings WHERE name IN ('hnsw.ef_search','hnsw.iterative_scan','hnsw.max_scan_tuples','random_page_cost','shared_buffers','work_mem');\nSELECT indexdef FROM pg_indexes WHERE indexname='idx_chunks_embedding_hnsw';").splitlines()
    for name, sql in variants.items():
        plan = explain(sql)
        out["variants"][name] = {**summary(plan), "plan": plan}
        print("==", name, json.dumps(summary(plan), ensure_ascii=False), flush=True)

    # Smaller tenants: check isolation and candidate counts with iterative scan on/off
    out["filtered_kbs"] = {}
    for label, k in [("5k", small), ("3rows", tiny)]:
        out["filtered_kbs"][label] = {}
        for mode in ["off", "relaxed_order"]:
            counts = []
            leaks = 0
            for _, v in queries:
                vs = "'" + rag_service._vector_literal(v) + "'::vector"
                sql = f"SELECT c.id, c.knowledge_base_id FROM chunks c WHERE c.knowledge_base_id={k} AND c.embedding IS NOT NULL ORDER BY c.embedding <=> {vs} ASC LIMIT 10"
                rows = [ln for ln in psql(f"SET hnsw.iterative_scan={mode};\n{sql};").splitlines() if "|" in ln]
                counts.append(len(rows))
                leaks += sum(1 for ln in rows if int(ln.split("|")[1]) != k)
            sql = f"SELECT c.id FROM chunks c WHERE c.knowledge_base_id={k} AND c.embedding IS NOT NULL ORDER BY c.embedding <=> {qv} ASC LIMIT 10"
            out["filtered_kbs"][label][mode] = {"kb_id": k, "returned_counts": counts, "leaked_rows": leaks, **summary(explain(sql, f"SET hnsw.iterative_scan={mode};\n"))}
        print("== filtered", label, json.dumps(out["filtered_kbs"][label], ensure_ascii=False), flush=True)
    (ROOT / "benchmarks/results/hnsw_diagnosis.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
