#!/usr/bin/env python3
"""Section 7: CPU cross-encoder rerank latency/quality trade-off on DuRetrieval 5k x 200 queries.

Reuses the existing duretrieval-5k KB (read-only; does NOT delete/rebuild eval data).
Query vectors are recomputed with the same model/prefix as run_rag_eval.py.
Hybrid candidates are retrieved once per candidate limit via rag_service._hybrid_search_cte,
then every rerank config scores the same cached candidates.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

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

from app.db.session import AsyncSessionLocal  # noqa: E402
from app.services import rag_service, rerank_service  # noqa: E402
from run_rag_eval import (  # noqa: E402
    BGE_ZH_QUERY_PREFIX, EMBED_MODEL, NUM_CHUNKS, NUM_QUERIES, SEED, TOP_K,
    compute_metrics, get_cpu_info, pad_to_1024, percentile,
)

OUT_PATH = ROOT / "benchmarks" / "results" / "rerank_tradeoff_cpu.json"
BASE_MODEL = "BAAI/bge-reranker-v2-m3-int8"
CAND_LIMITS = [15, 10, 8, 5]


def load_queries():
    c_path = hf_hub_download("C-MTEB/DuRetrieval", "data/corpus-00000-of-00001-19b9e924cb33e4d5.parquet", repo_type="dataset")
    q_path = hf_hub_download("C-MTEB/DuRetrieval", "data/queries-00000-of-00001-7c7edb40be6b560c.parquet", repo_type="dataset")
    r_path = hf_hub_download("C-MTEB/DuRetrieval-qrels", "data/dev-00000-of-00001-d3c385852a7c0c9d.parquet", repo_type="dataset")
    corpus_map = {r["id"]: r["text"] for r in pq.read_table(c_path).to_pylist() if r.get("text")}
    qrels_by_q: dict[str, set[str]] = defaultdict(set)
    for r in pq.read_table(r_path).to_pylist():
        if r.get("score", 0) > 0 and r["pid"] in corpus_map:
            qrels_by_q[r["qid"]].add(r["pid"])
    valid_queries = [q for q in pq.read_table(q_path).to_pylist() if q["id"] in qrels_by_q and q.get("text")]
    rng = random.Random(SEED)
    sampled = rng.sample(valid_queries, NUM_QUERIES)
    pos = set()
    for q in sampled:
        pos.update(qrels_by_q[q["id"]])
    neg = rng.sample([p for p in corpus_map if p not in pos], max(0, NUM_CHUNKS - len(pos)))
    selected = list(pos) + neg
    queries = [{"qid": q["id"], "text": q["text"], "rels": sorted(qrels_by_q[q["id"]])} for q in sampled]
    return queries, set(selected)


async def load_kb():
    async with AsyncSessionLocal() as db:
        kb_id = await db.scalar(text("SELECT id FROM knowledge_bases WHERE name = 'duretrieval-5k' ORDER BY id LIMIT 1"))
        rows = (await db.execute(text("SELECT id, meta->>'pid' FROM chunks WHERE knowledge_base_id = :k"), {"k": kb_id})).all()
    return int(kb_id), {int(c): str(p) for c, p in rows}


class Scorer:
    def __init__(self, model: str, threads: int, max_tokens: int | None, char_trunc: int | None, batch_size: int):
        self.ce = TextCrossEncoder(model_name=model, threads=threads)
        self.max_tokens = max_tokens
        self.char_trunc = char_trunc
        self.batch_size = batch_size
        self.set_tokens(max_tokens)

    def set_tokens(self, max_tokens: int | None):
        tok = self.ce.model.tokenizer
        if max_tokens is None:
            tok.enable_truncation(8192)
        else:
            tok.enable_truncation(max_tokens)
        self.truncation = dict(tok.truncation or {})

    def __call__(self, query: str, contents: list[str]) -> list[float]:
        docs = [c[: self.char_trunc] for c in contents] if self.char_trunc else list(contents)
        return [float(s) for s in self.ce.rerank(query, docs, batch_size=self.batch_size)]


async def main():
    only = sys.argv[1:]  # optional config names
    db_name = urlparse(os.environ["DATABASE_URL"].replace("+asyncpg", "")).path.lstrip("/")
    queries, selected = load_queries()
    kb_id, cid2pid = await load_kb()
    pid_match = set(cid2pid.values()) == selected
    print(f"[KB] db={db_name} kb_id={kb_id} chunks={len(cid2pid)} pid_set_matches_seed42_selection={pid_match}")

    emb = TextEmbedding(model_name=EMBED_MODEL, threads=8)
    qvecs = {q["qid"]: pad_to_1024(v) for q, v in zip(queries, emb.embed([BGE_ZH_QUERY_PREFIX + q["text"] for q in queries], batch_size=32))}
    qrels_list = [set(q["rels"]) for q in queries]

    cands_by_limit: dict[int, list[list]] = {}
    hyb_lat_by_limit: dict[int, list[float]] = {}
    hybrid_metrics = {}
    async with AsyncSessionLocal() as db:
        for q in queries[:3]:
            await rag_service._hybrid_search_cte(db, kb_id, qvecs[q["qid"]], q["text"], 15)
        for lim in CAND_LIMITS:
            cl, hl = [], []
            # repeat 3 times for latency stability, keep candidates from last run
            for rep in range(3):
                cl, hl = [], []
                for q in queries:
                    t0 = time.perf_counter()
                    cands, _ = await rag_service._hybrid_search_cte(db, kb_id, qvecs[q["qid"]], q["text"], lim, rrf_k=60)
                    hl.append((time.perf_counter() - t0) * 1000.0)
                    cl.append(cands)
            cands_by_limit[lim] = cl
            hyb_lat_by_limit[lim] = hl
            hybrid_metrics[lim] = compute_metrics([[cid2pid[i.chunk.id] for i in c[:TOP_K]] for c in cl], qrels_list)
            print(f"[Hybrid lim={lim}] {hybrid_metrics[lim]} p50={percentile(hl,50)} p95={percentile(hl,95)} n_cands={[len(c) for c in cl][:5]}")

    # candidate recall: fraction of relevant pids present in the candidate set
    cand_recall = {}
    for lim in CAND_LIMITS:
        vals = []
        for c, rels in zip(cands_by_limit[lim], qrels_list):
            pids = {cid2pid[i.chunk.id] for i in c}
            vals.append(len(pids & rels) / len(rels))
        cand_recall[lim] = round(float(np.mean(vals)), 4)
    print("[Candidate recall]", cand_recall)

    configs = [
        # name, model, cand_limit, threads, max_tokens, char_trunc, batch_size, note
        ("baseline_c15_t8_char384", BASE_MODEL, 15, 8, None, 384, 64, "重测基线：与 run_rag_eval.py 相同（候选 15、线程 8、送入前截断 384 字符）"),
        ("c10_t8_char384", BASE_MODEL, 10, 8, None, 384, 64, "候选数 10"),
        ("c8_t8_char384", BASE_MODEL, 8, 8, None, 384, 64, "候选数 8"),
        ("c5_t8_char384", BASE_MODEL, 5, 8, None, 384, 64, "候选数 5"),
        ("c15_t8_tok512_char384", BASE_MODEL, 15, 8, 512, 384, 64, "token 截断 512（在 384 字符截断之上）"),
        ("c15_t8_tok256_char384", BASE_MODEL, 15, 8, 256, 384, 64, "token 截断 256（在 384 字符截断之上）"),
        ("c15_t8_tok128_char384", BASE_MODEL, 15, 8, 128, 384, 64, "token 截断 128（在 384 字符截断之上）"),
        ("c15_t8_tok512_nochar", BASE_MODEL, 15, 8, 512, None, 64, "不按字符截断，token 截断 512"),
        ("c15_t8_notrunc", BASE_MODEL, 15, 8, None, None, 64, "不截断（tokenizer 默认 8192）"),
        ("c15_t8_char256", BASE_MODEL, 15, 8, None, 256, 64, "送入前按字符截断 256（基线为 384 字符）"),
        ("c10_t8_tok128_char384", BASE_MODEL, 10, 8, 128, 384, 64, "组合：候选 10 + token 截断 128"),
        ("c15_t8_char384_bs1", BASE_MODEL, 15, 8, None, 384, 1, "逐条打分 batch_size=1（对照：默认 batch 64 已一次送入全部候选）"),
        ("c15_t4_char384", BASE_MODEL, 15, 4, None, 384, 64, "onnxruntime 线程 4"),
        ("c15_t2_char384", BASE_MODEL, 15, 2, None, 384, 64, "onnxruntime 线程 2"),
        ("c15_t1_char384", BASE_MODEL, 15, 1, None, 384, 64, "onnxruntime 线程 1"),
        ("bge_reranker_base_c15_t8_char384", "BAAI/bge-reranker-base", 15, 8, None, 384, 64, "更小 reranker：bge-reranker-base"),
        ("jina_v2_multilingual_c15_t8_char384", "jinaai/jina-reranker-v2-base-multilingual", 15, 8, None, 384, 64, "更小 reranker：jina-reranker-v2-base-multilingual"),
        ("minilm_l6_c15_t8_char384", "Xenova/ms-marco-MiniLM-L-6-v2", 15, 8, None, 384, 64, "更小 reranker：ms-marco-MiniLM-L-6-v2（英文模型）"),
    ]
    if only:
        configs = [c for c in configs if c[0] in only]

    results = []
    model_cache: dict[tuple, Scorer] = {}
    model_errors: dict[str, str] = {}
    for name, model, lim, threads, max_tok, char_trunc, bs, note in configs:
        key = (model, threads)
        if model in model_errors:
            results.append({"name": name, "model": model, "skipped": model_errors[model]})
            continue
        try:
            if key not in model_cache:
                # 只保留当前模型实例，避免多个 session 累积导致内存耗尽（第一次全量跑在此处被 OOM 杀掉）
                if model_cache:
                    import gc
                    model_cache.clear()
                    gc.collect()
                t_load = time.perf_counter()
                model_cache[key] = Scorer(model, threads, max_tok, char_trunc, bs)
                load_s = round(time.perf_counter() - t_load, 2)
            else:
                load_s = None
            sc = model_cache[key]
        except Exception as exc:  # noqa: BLE001
            model_errors[model] = f"{type(exc).__name__}: {exc}"[:300]
            print(f"[Skip] {name}: {model_errors[model]}")
            results.append({"name": name, "model": model, "skipped": model_errors[model]})
            continue
        sc.set_tokens(max_tok)
        sc.char_trunc = char_trunc
        sc.batch_size = bs

        async def scorer(query, contents, _sc=sc):
            return _sc(query, contents)

        cands_all = cands_by_limit[lim]
        # warmup 3 queries (not timed)
        for q, c in zip(queries[:3], cands_all[:3]):
            await rerank_service.rerank(q["text"], c, top_k=TOP_K, scorer=scorer)

        preds, ce_lat = [], []
        t_start = time.perf_counter()
        for q, c in zip(queries, cands_all):
            t0 = time.perf_counter()
            rr = await rerank_service.rerank(q["text"], c, top_k=TOP_K, scorer=scorer)
            ce_lat.append((time.perf_counter() - t0) * 1000.0)
            preds.append([cid2pid[item.chunk.chunk.id] for item in rr])
        wall = time.perf_counter() - t_start
        total_lat = [h + c for h, c in zip(hyb_lat_by_limit[lim], ce_lat)]
        m = compute_metrics(preds, qrels_list)
        row = {
            "name": name,
            "note": note,
            "model": model,
            "cand_limit": lim,
            "onnx_threads": threads,
            "max_tokens": max_tok,
            "tokenizer_truncation": sc.truncation,
            "char_trunc": char_trunc,
            "batch_size": bs,
            "model_load_s": load_s,
            "metrics": m,
            "latency_ms": {
                "ce_only_p50": percentile(ce_lat, 50),
                "ce_only_p95": percentile(ce_lat, 95),
                "ce_only_mean": round(sum(ce_lat) / len(ce_lat), 2),
                "hybrid_p50": percentile(hyb_lat_by_limit[lim], 50),
                "hybrid_p95": percentile(hyb_lat_by_limit[lim], 95),
                "total_p50": percentile(total_lat, 50),
                "total_p95": percentile(total_lat, 95),
            },
            "ce_wall_s": round(wall, 2),
            "ce_only_ms_per_query": [round(x, 2) for x in ce_lat],
        }
        results.append(row)
        (ROOT / "benchmarks" / "results" / f"rerank_tradeoff_ckpt_{name}.json").write_text(
            json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{name}] ndcg={m['ndcg_at_10']} mrr={m['mrr_at_10']} hit1={m['hit_at_1']} r10={m['recall_at_10']} "
              f"ce_p50={row['latency_ms']['ce_only_p50']} ce_p95={row['latency_ms']['ce_only_p95']} "
              f"total_p50={row['latency_ms']['total_p50']} total_p95={row['latency_ms']['total_p95']} wall={wall:.1f}s", flush=True)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "database": {"name": db_name, "kb_id": kb_id, "chunks": len(cid2pid), "pid_set_matches_seed42_selection": pid_match,
                     "note": "只读复用已有 duretrieval-5k，未删除重建"},
        "dataset": {"name": "C-MTEB/DuRetrieval", "qrels": "C-MTEB/DuRetrieval-qrels (dev)", "seed": SEED,
                    "num_queries": len(queries), "top_k": TOP_K},
        "hardware": get_cpu_info(),
        "load_average_at_end": list(os.getloadavg()),
        "hybrid_metrics_by_cand_limit": {str(k): v for k, v in hybrid_metrics.items()},
        "hybrid_latency_by_cand_limit": {str(k): {"p50": percentile(v, 50), "p95": percentile(v, 95)} for k, v in hyb_lat_by_limit.items()},
        "candidate_recall_by_cand_limit": {str(k): v for k, v in cand_recall.items()},
        "configs": results,
    }
    path = OUT_PATH if not only else OUT_PATH.with_name("rerank_tradeoff_cpu_partial_" + "_".join(only)[:60] + ".json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {path}")


if __name__ == "__main__":
    asyncio.run(main())
