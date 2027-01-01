#!/usr/bin/env python3
"""Independent disjoint holdout evaluation for GPU FP16 rerank & candidate pool scaling.

Samples NUM_QUERIES (default 200) queries from C-MTEB/DuRetrieval (dev) using a fresh
holdout seed (default 2027) while STRICTLY EXCLUDING all queries sampled by the
development/tuning seed (default 42), builds a dedicated 5,000-chunk KB in
rag_agent_alembic_chk, and evaluates Vector / Keyword / Hybrid RRF + FP16 Cross-Encoder
configs (cand 15/20/25/30, tok 128/256/512, char384 vs nochar).
"""
from __future__ import annotations

import argparse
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

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_alembic_chk")
os.environ.setdefault("ENV", "test")
os.environ.setdefault("EMBEDDING_MODE", "api")
os.environ.setdefault("RERANK_MODE", "cross_encoder")
os.environ["DEBUG"] = "false"

from app.db.session import AsyncSessionLocal  # noqa: E402
from app.services import local_reranker, rag_service, rerank_service  # noqa: E402
from bench_hw import (  # noqa: E402
    GpuMonitor,
    get_hardware_info,
    get_session_providers,
    parse_providers_env,
    prepare_ort_for_providers,
)
from run_rag_eval import (  # noqa: E402
    BGE_ZH_QUERY_PREFIX,
    EMBED_MODEL,
    compute_metrics,
    pad_to_1024,
    percentile,
)

FP16_MODEL = "BAAI/bge-reranker-v2-m3-fp16"
TOP_K = 10
NUM_QUERIES = 200
NUM_CHUNKS = 5000


def build_holdout_split(holdout_seed: int, exclude_seed: int) -> tuple[list[dict], list[str], dict[str, str], dict]:
    c_path = hf_hub_download("C-MTEB/DuRetrieval", "data/corpus-00000-of-00001-19b9e924cb33e4d5.parquet", repo_type="dataset")
    q_path = hf_hub_download("C-MTEB/DuRetrieval", "data/queries-00000-of-00001-7c7edb40be6b560c.parquet", repo_type="dataset")
    r_path = hf_hub_download("C-MTEB/DuRetrieval-qrels", "data/dev-00000-of-00001-d3c385852a7c0c9d.parquet", repo_type="dataset")

    corpus_map = {r["id"]: r["text"] for r in pq.read_table(c_path).to_pylist() if r.get("text")}
    qrels_by_q: dict[str, set[str]] = defaultdict(set)
    for r in pq.read_table(r_path).to_pylist():
        if r.get("score", 0) > 0 and r["pid"] in corpus_map:
            qrels_by_q[r["qid"]].add(r["pid"])

    valid_queries = [q for q in pq.read_table(q_path).to_pylist() if q["id"] in qrels_by_q and q.get("text")]

    # Reconstruct excluded dev split (seed=42) to enforce strict query disjointness
    excluded_queries = random.Random(exclude_seed).sample(valid_queries, NUM_QUERIES)
    excluded_qids = {q["id"] for q in excluded_queries}
    excluded_pos_pids = set()
    for q in excluded_queries:
        excluded_pos_pids.update(qrels_by_q[q["id"]])

    pool = [q for q in valid_queries if q["id"] not in excluded_qids]
    rng = random.Random(holdout_seed)
    sampled_queries = rng.sample(pool, NUM_QUERIES)
    holdout_qids = {q["id"] for q in sampled_queries}
    assert len(holdout_qids & excluded_qids) == 0, "Holdout query overlap detected!"

    pos_pids: set[str] = set()
    for q in sampled_queries:
        pos_pids.update(qrels_by_q[q["id"]])

    all_neg_pids = [pid for pid in corpus_map if pid not in pos_pids]
    need_neg = max(0, NUM_CHUNKS - len(pos_pids))
    neg_pids = rng.sample(all_neg_pids, need_neg)
    selected_pids = list(pos_pids) + neg_pids
    rng.shuffle(selected_pids)

    queries = [{"qid": q["id"], "text": q["text"], "rels": sorted(qrels_by_q[q["id"]])} for q in sampled_queries]
    meta = {
        "holdout_seed": holdout_seed,
        "excluded_dev_seed": exclude_seed,
        "total_valid_queries_in_dev": len(valid_queries),
        "disjoint_query_pool_size": len(pool),
        "num_queries": len(queries),
        "query_overlap_with_dev": len(holdout_qids & excluded_qids),
        "num_positives": len(pos_pids),
        "num_distractors": len(neg_pids),
        "num_chunks": len(selected_pids),
        "positive_passage_overlap_with_dev": len(pos_pids & excluded_pos_pids),
    }
    return queries, selected_pids, corpus_map, meta


async def index_holdout_kb(
    kb_name: str,
    selected_pids: list[str],
    corpus_map: dict[str, str],
    queries: list[dict],
    embed_providers: list[str] | None,
) -> tuple[int, dict[int, str], dict[str, list[float]], list[str], float]:
    prepare_ort_for_providers(embed_providers)
    emb_kwargs: dict = {"model_name": EMBED_MODEL, "threads": 8}
    if embed_providers is not None:
        emb_kwargs["providers"] = embed_providers
    emb = TextEmbedding(**emb_kwargs)
    embed_active = get_session_providers(emb)

    t_enc = time.perf_counter()
    passage_texts = [corpus_map[pid][:512] for pid in selected_pids]
    passage_vecs = [pad_to_1024(v) for v in emb.embed(passage_texts, batch_size=64)]
    enc_s = round(time.perf_counter() - t_enc, 2)
    print(f"[Encode] {len(passage_vecs)} passages in {enc_s:.2f}s ({len(passage_vecs)/enc_s:.1f} p/s) providers={embed_active}", flush=True)

    q_texts = [BGE_ZH_QUERY_PREFIX + q["text"] for q in queries]
    qvecs = {q["qid"]: pad_to_1024(v) for q, v in zip(queries, emb.embed(q_texts, batch_size=32))}
    del emb

    t_db = time.perf_counter()
    chunk_id_to_pid: dict[int, str] = {}
    async with AsyncSessionLocal() as db:
        user_id = await db.scalar(text("SELECT id FROM users WHERE email = 'bench-holdout@example.com'"))
        if user_id is None:
            user_id = await db.scalar(
                text("INSERT INTO users (email, hashed_password, name, is_active) VALUES ('bench-holdout@example.com', 'bench', 'Bench Holdout', true) RETURNING id")
            )
        await db.execute(text("DELETE FROM knowledge_bases WHERE owner_id = :uid AND name = :name"), {"uid": user_id, "name": kb_name})
        await db.commit()

        kb_id = await db.scalar(
            text("INSERT INTO knowledge_bases (owner_id, name, description) VALUES (:uid, :name, 'Disjoint holdout DuRetrieval 5k') RETURNING id"),
            {"uid": user_id, "name": kb_name},
        )
        doc_id = await db.scalar(
            text("INSERT INTO documents (knowledge_base_id, filename, storage_key, file_type, file_size, status, chunk_count) VALUES (:kbid, 'holdout_5k.jsonl', 'bench/holdout_5k.jsonl', 'json', 0, 'ready', :cnt) RETURNING id"),
            {"kbid": kb_id, "cnt": len(selected_pids)},
        )
        await db.commit()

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
        await db.commit()

        rows = (await db.execute(text("SELECT id, meta->>'pid' FROM chunks WHERE knowledge_base_id = :kbid"), {"kbid": kb_id})).all()
        for cid, pid in rows:
            chunk_id_to_pid[int(cid)] = str(pid)

        await db.execute(text("ANALYZE chunks"))
        await db.commit()

    print(f"[DB] kb={kb_name} (id={kb_id}) indexed {len(chunk_id_to_pid)} chunks in {time.perf_counter()-t_db:.1f}s", flush=True)
    return int(kb_id), chunk_id_to_pid, qvecs, embed_active, enc_s


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--exclude-seed", type=int, default=42)
    parser.add_argument("--model", type=str, default=FP16_MODEL)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    embed_providers = parse_providers_env("EMBED_PROVIDERS", "CUDAExecutionProvider,CPUExecutionProvider")
    rerank_providers = parse_providers_env("RERANK_PROVIDERS", os.environ.get("RERANK_LOCAL_PROVIDERS", "CUDAExecutionProvider,CPUExecutionProvider"))
    db_name = urlparse(os.environ["DATABASE_URL"].replace("+asyncpg", "")).path.lstrip("/")
    kb_name = f"duretrieval-5k-holdout-seed{args.seed}"

    queries, selected_pids, corpus_map, split_meta = build_holdout_split(args.seed, args.exclude_seed)
    print(f"[Holdout Split] {split_meta}", flush=True)
    kb_id, cid2pid, qvecs, embed_active, enc_s = await index_holdout_kb(kb_name, selected_pids, corpus_map, queries, embed_providers)
    qrels_list = [set(q["rels"]) for q in queries]

    # Single-stage baselines: Vector & Keyword
    vec_preds, vec_lat = [], []
    kw_preds, kw_lat = [], []
    async with AsyncSessionLocal() as db:
        await rag_service._enable_hnsw_iterative_scan(db)
        for q in queries[:3]:
            await rag_service._hybrid_search_cte(db, kb_id, qvecs[q["qid"]], q["text"], 30)
        for q in queries:
            t0 = time.perf_counter()
            chunks = await rag_service._vector_search(db, kb_id, qvecs[q["qid"]], TOP_K)
            vec_lat.append((time.perf_counter() - t0) * 1000.0)
            vec_preds.append([cid2pid[c.id] for c in chunks])
        for q in queries:
            t0 = time.perf_counter()
            chunks = await rag_service._keyword_search(db, kb_id, q["text"], TOP_K)
            kw_lat.append((time.perf_counter() - t0) * 1000.0)
            kw_preds.append([cid2pid[c.id] for c in chunks])

    vec_metrics = compute_metrics(vec_preds, qrels_list)
    kw_metrics = compute_metrics(kw_preds, qrels_list)
    print(f"[Vector]  {vec_metrics} p50={percentile(vec_lat, 50)}ms p95={percentile(vec_lat, 95)}ms", flush=True)
    print(f"[Keyword] {kw_metrics} p50={percentile(kw_lat, 50)}ms p95={percentile(kw_lat, 95)}ms", flush=True)

    # Hybrid candidates for cand_limit 30, 25, 20, 15
    cand_limits = [30, 25, 20, 15]
    cands_by_limit: dict[int, list[list]] = {}
    hyb_lat_by_limit: dict[int, list[float]] = {}
    hybrid_metrics = {}
    cand_recall = {}
    async with AsyncSessionLocal() as db:
        for lim in cand_limits:
            cl, hl = [], []
            for _rep in range(3):
                cl, hl = [], []
                for q in queries:
                    t0 = time.perf_counter()
                    cands, _ = await rag_service._hybrid_search_cte(db, kb_id, qvecs[q["qid"]], q["text"], lim, rrf_k=60)
                    hl.append((time.perf_counter() - t0) * 1000.0)
                    cl.append(cands)
            cands_by_limit[lim] = cl
            hyb_lat_by_limit[lim] = hl
            hybrid_metrics[lim] = compute_metrics([[cid2pid[i.chunk.id] for i in c[:TOP_K]] for c in cl], qrels_list)
            cand_recall[lim] = round(
                float(np.mean([len({cid2pid[i.chunk.id] for i in c} & rels) / len(rels) for c, rels in zip(cl, qrels_list)])),
                4,
            )
            print(f"[Hybrid lim={lim}] {hybrid_metrics[lim]} cand_recall={cand_recall[lim]} p50={percentile(hl, 50)}ms", flush=True)

    # Load FP16 reranker once
    local_reranker.register_custom_models(TextCrossEncoder)
    prepare_ort_for_providers(rerank_providers)
    ce_kwargs: dict = {"model_name": args.model, "threads": 8}
    if rerank_providers is not None:
        ce_kwargs["providers"] = rerank_providers
    t_load = time.perf_counter()
    ce = TextCrossEncoder(**ce_kwargs)
    load_s = round(time.perf_counter() - t_load, 2)
    active_providers = get_session_providers(ce)
    print(f"[CE Loaded] model={args.model} load_s={load_s} active_providers={active_providers}", flush=True)

    configs = [
        ("bge_m3_fp16_c15_tok128_char384", 15, 128, 384, "FP16 极速档：候选 15、tok128、384 字符"),
        ("bge_m3_fp16_c15_tok512_char384", 15, 512, 384, "FP16 基线同口径：候选 15、tok512、384 字符"),
        ("bge_m3_fp16_c15_tok512_nochar", 15, 512, None, "FP16：候选 15、tok512、不截断字符"),
        ("bge_m3_fp16_c20_tok512_nochar", 20, 512, None, "FP16：候选 20、tok512、不截断字符"),
        ("bge_m3_fp16_c25_tok256_nochar", 25, 256, None, "FP16 甜点：候选 25、tok256、不截断字符"),
        ("bge_m3_fp16_c25_tok512_nochar", 25, 512, None, "FP16 高精度：候选 25、tok512、不截断字符"),
        ("bge_m3_fp16_c30_tok512_nochar", 30, 512, None, "FP16：候选 30、tok512、不截断字符"),
    ]

    results = []
    for name, lim, max_tok, char_trunc, note in configs:
        ce.model.tokenizer.enable_truncation(max_tok)
        trunc_state = dict(ce.model.tokenizer.truncation or {})

        async def scorer(query: str, contents: list[str], _ct=char_trunc) -> list[float]:
            docs = [c[:_ct] for c in contents] if _ct else list(contents)
            return [float(s) for s in ce.rerank(query, docs, batch_size=64)]

        cands_all = cands_by_limit[lim]
        t_warm = time.perf_counter()
        for q, c in zip(queries[:3], cands_all[:3]):
            await rerank_service.rerank(q["text"], c, top_k=TOP_K, scorer=scorer)
        warmup_s = round(time.perf_counter() - t_warm, 3)

        preds, ce_lat = [], []
        with GpuMonitor() as gpu_mon:
            t_start = time.perf_counter()
            for q, c in zip(queries, cands_all):
                t0 = time.perf_counter()
                rr = await rerank_service.rerank(q["text"], c, top_k=TOP_K, scorer=scorer)
                ce_lat.append((time.perf_counter() - t0) * 1000.0)
                preds.append([cid2pid[item.chunk.chunk.id] for item in rr])
            wall = time.perf_counter() - t_start
        gpu_stats = gpu_mon.summary()

        total_lat = [h + c for h, c in zip(hyb_lat_by_limit[lim], ce_lat)]
        m = compute_metrics(preds, qrels_list)
        row = {
            "name": name,
            "note": note,
            "model": args.model,
            "requested_providers": rerank_providers or [],
            "active_providers": active_providers,
            "cand_limit": lim,
            "max_tokens": max_tok,
            "tokenizer_truncation": trunc_state,
            "char_trunc": char_trunc,
            "warmup_3q_s": warmup_s,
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
            "gpu_stats": gpu_stats,
        }
        results.append(row)
        print(
            f"[{name}] hit1={m['hit_at_1']} r10={m['recall_at_10']} mrr={m['mrr_at_10']} "
            f"ndcg={m['ndcg_at_10']} ce_p50={row['latency_ms']['ce_only_p50']} "
            f"ce_p95={row['latency_ms']['ce_only_p95']} total_p50={row['latency_ms']['total_p50']} wall={wall:.1f}s",
            flush=True,
        )

    out_path = Path(
        args.out
        or str(ROOT / "benchmarks" / "results" / f"rerank_holdout_seed{args.seed}_gpu_fp16.json")
    )
    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "database": {"name": db_name, "kb_name": kb_name, "kb_id": kb_id},
        "dataset": {
            "name": "C-MTEB/DuRetrieval",
            "qrels": "C-MTEB/DuRetrieval-qrels (dev)",
            "top_k": TOP_K,
            **split_meta,
        },
        "hardware": get_hardware_info(ROOT),
        "embedding": {
            "model": EMBED_MODEL,
            "active_providers": embed_active,
            "encode_5k_s": enc_s,
        },
        "reranker_load_s": load_s,
        "baselines": {
            "vector_only": {"metrics": vec_metrics, "latency_ms": {"p50": percentile(vec_lat, 50), "p95": percentile(vec_lat, 95)}},
            "keyword_only": {"metrics": kw_metrics, "latency_ms": {"p50": percentile(kw_lat, 50), "p95": percentile(kw_lat, 95)}},
            "hybrid_rrf_by_cand_limit": {
                str(k): {
                    "metrics": hybrid_metrics[k],
                    "candidate_recall": cand_recall[k],
                    "latency_ms": {"p50": percentile(hyb_lat_by_limit[k], 50), "p95": percentile(hyb_lat_by_limit[k], 95)},
                }
                for k in cand_limits
            },
        },
        "configs": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
