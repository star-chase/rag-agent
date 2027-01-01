#!/usr/bin/env python3
"""Section 9: local reranker through the service path.

Quality: rag_service._hybrid_search_cte (cand 15) -> rerank_service.rerank (provider=local).
Concurrency: HTTP POST /internal/v1/rag/search on a uvicorn process running app.main
(provider=local), candidate count = top_k*2 = 20 (top_k capped at 10 by the API schema).
Usage: run_rerank_local_service.py quality|concurrency
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench")
os.environ.setdefault("ENV", "test")
os.environ["DEBUG"] = "false"
os.environ.setdefault("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache")

RESULTS = ROOT / "benchmarks" / "results"
OUT = RESULTS / "rerank_local_service.json"
TOKEN = "bench-internal-token-0123456789abcdef"
PORT = 8010
MAXTOK = [512, 128]


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100
    lo, hi = math.floor(idx), math.ceil(idx)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def merge_out(section, data):
    cur = json.loads(OUT.read_text()) if OUT.exists() else {}
    cur[section] = data
    cur["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    OUT.write_text(json.dumps(cur, ensure_ascii=False, indent=2))


async def quality():
    os.environ["EMBEDDING_MODE"] = "api"
    from fastembed import TextEmbedding
    from app.config import settings
    from app.db.session import AsyncSessionLocal
    from app.services import rag_service, rerank_service, local_reranker
    from run_rag_eval import BGE_ZH_QUERY_PREFIX, EMBED_MODEL, compute_metrics, pad_to_1024
    from run_rerank_tradeoff_cpu import load_queries, load_kb

    queries, selected = load_queries()
    kb_id, cid2pid = await load_kb()
    assert set(cid2pid.values()) == selected
    emb = TextEmbedding(model_name=EMBED_MODEL, threads=8)
    qvecs = {q["qid"]: pad_to_1024(v) for q, v in zip(queries, emb.embed([BGE_ZH_QUERY_PREFIX + q["text"] for q in queries], batch_size=32))}
    del emb
    qrels = [set(q["rels"]) for q in queries]

    cands_all, hyb_lat = [], []
    async with AsyncSessionLocal() as db:
        for q in queries[:3]:
            await rag_service._hybrid_search_cte(db, kb_id, qvecs[q["qid"]], q["text"], 15)
        for q in queries:
            t0 = time.perf_counter()
            c, _ = await rag_service._hybrid_search_cte(db, kb_id, qvecs[q["qid"]], q["text"], 15, rrf_k=60)
            hyb_lat.append((time.perf_counter() - t0) * 1000)
            cands_all.append(c)
    hybrid_metrics = compute_metrics([[cid2pid[i.chunk.id] for i in c[:10]] for c in cands_all], qrels)

    settings.rerank_mode = "cross_encoder"
    settings.rerank_provider = "local"
    out = {"database": "rag_agent_bench", "kb_id": kb_id, "chunks": len(cid2pid), "cand_limit": 15, "top_k": 10,
           "path": "rag_service._hybrid_search_cte -> rerank_service.rerank (rerank_mode=cross_encoder, rerank_provider=local)",
           "local_max_chars": settings.rerank_local_max_chars, "threads": settings.rerank_threads,
           "hybrid_only_metrics": hybrid_metrics,
           "hybrid_latency_ms": {"p50": percentile(hyb_lat, 50), "p95": percentile(hyb_lat, 95)},
           "configs": []}
    for mt in MAXTOK:
        settings.rerank_max_tokens = mt
        for q, c in zip(queries[:3], cands_all[:3]):
            await rerank_service.rerank(q["text"], c, top_k=10)
        tok_state = dict(local_reranker._model.model.tokenizer.truncation or {})
        preds, lat = [], []
        for q, c in zip(queries, cands_all):
            t0 = time.perf_counter()
            rr = await rerank_service.rerank(q["text"], c, top_k=10)
            lat.append((time.perf_counter() - t0) * 1000)
            # fail-soft detection: if rerank fell back, scores equal RRF scores
            preds.append([cid2pid[item.chunk.chunk.id] for item in rr])
        total = [h + l for h, l in zip(hyb_lat, lat)]
        m = compute_metrics(preds, qrels)
        row = {"rerank_max_tokens": mt, "tokenizer_truncation": tok_state, "metrics": m,
               "latency_ms": {"rerank_only_p50": percentile(lat, 50), "rerank_only_p95": percentile(lat, 95),
                              "total_p50": percentile(total, 50), "total_p95": percentile(total, 95)},
               "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)}
        out["configs"].append(row)
        merge_out("quality", out)
        print("[quality]", json.dumps(row, ensure_ascii=False), flush=True)


def rss_mb(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except Exception:
        return 0.0
    return 0.0


def start_server(mt):
    env = {**os.environ, "ENV": "dev", "DATABASE_URL": "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench",
           "REDIS_URL": "redis://127.0.0.1:6379/0", "EMBEDDING_MODE": "fake", "RERANK_MODE": "cross_encoder",
           "RERANK_PROVIDER": "local", "RERANK_MAX_TOKENS": str(mt), "RERANK_THREADS": "8",
           "RERANK_LOCAL_MAX_CONCURRENCY": "1", "QUERY_REWRITE_ENABLED": "false",
           "INTERNAL_API_TOKEN": TOKEN, "JWT_SECRET": "bench-jwt-secret-0123456789abcdef0123456789",
           "LLM_MODE": "fake", "FASTEMBED_CACHE_PATH": "/tmp/fastembed_cache"}
    log = open(RESULTS / "logs" / f"local_rerank_server_tok{mt}.log", "w")
    return subprocess.Popen(["/workspace/repos-venv/rag/bin/uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT),
                             "--log-level", "info"], cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)


async def concurrency():
    from run_rerank_tradeoff_cpu import load_queries
    queries, _ = load_queries()
    qtexts = [q["text"] for q in queries]
    out = json.loads(OUT.read_text()).get("concurrency", {}) if OUT.exists() else {}
    out.update({"endpoint": f"POST http://127.0.0.1:{PORT}/internal/v1/rag/search", "kb_id": 1, "user_id": 1, "top_k": 10,
                "candidate_count": "top_k*2 = 20", "embedding_mode": "fake (keyword + fake-vector hybrid; rerank still scores real chunk text)",
                "max_concurrency_semaphore": 1, "threads": 8, "requests_per_level": 64})
    out.setdefault("runs", [])
    for mt in MAXTOK:
        proc = start_server(mt)
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                deadline = time.time() + 120
                while time.time() < deadline:
                    try:
                        r = await client.get(f"http://127.0.0.1:{PORT}/health")
                        if r.status_code < 500:
                            break
                    except Exception:
                        pass
                    await asyncio.sleep(0.5)
                hdr = {"X-Internal-Token": TOKEN}
                body = lambda i: {"kb_id": 1, "user_id": 1, "query": qtexts[i % len(qtexts)], "top_k": 10}
                # warmup
                for i in range(3):
                    await client.post(f"http://127.0.0.1:{PORT}/internal/v1/rag/search", json=body(i), headers=hdr)
                rss_after_warmup = rss_mb(proc.pid)
                for conc in [1, 4, 8, 16]:
                    n = 64
                    lat, errors = [], 0
                    peak = [rss_mb(proc.pid)]
                    stop = threading.Event()

                    def sampler():
                        while not stop.is_set():
                            peak[0] = max(peak[0], rss_mb(proc.pid))
                            time.sleep(0.05)
                    th = threading.Thread(target=sampler, daemon=True)
                    th.start()
                    idx = iter(range(n))
                    lock = asyncio.Lock()

                    async def worker():
                        nonlocal errors
                        while True:
                            async with lock:
                                i = next(idx, None)
                            if i is None:
                                return
                            t0 = time.perf_counter()
                            try:
                                r = await client.post(f"http://127.0.0.1:{PORT}/internal/v1/rag/search", json=body(i), headers=hdr)
                                if r.status_code != 200 or not r.json().get("chunks"):
                                    errors += 1
                            except Exception:
                                errors += 1
                            lat.append((time.perf_counter() - t0) * 1000)
                    t_start = time.perf_counter()
                    await asyncio.gather(*[worker() for _ in range(conc)])
                    wall = time.perf_counter() - t_start
                    stop.set()
                    th.join()
                    row = {"rerank_max_tokens": mt, "concurrency": conc, "requests": n, "errors": errors,
                           "wall_s": round(wall, 2), "qps": round(n / wall, 2),
                           "latency_ms": {"p50": percentile(lat, 50), "p95": percentile(lat, 95), "p99": percentile(lat, 99)},
                           "rss_after_warmup_mb": round(rss_after_warmup, 1), "rss_peak_mb": round(peak[0], 1)}
                    out["runs"].append(row)
                    merge_out("concurrency", out)
                    print("[conc]", json.dumps(row), flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(10)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    asyncio.run(quality() if sys.argv[1] == "quality" else concurrency())
