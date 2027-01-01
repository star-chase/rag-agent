#!/usr/bin/env python3
"""Section 9 & GPU Service Path: local reranker through the real service path.

Quality: rag_service._hybrid_search_cte -> rerank_service.rerank (provider=local).
Concurrency: HTTP POST /internal/v1/rag/search on a uvicorn process running app.main
(provider=local), candidate count = top_k*2 = 20 (top_k capped at 10 by the API schema).
Supports explicit RERANK_LOCAL_MODEL, RERANK_LOCAL_PROVIDERS, RERANK_LOCAL_MAX_CONCURRENCY,
RERANK_LOCAL_MAX_CHARS, RERANK_CAND_LIMIT, RERANK_MAX_TOKENS_LIST, RERANK_LOCAL_OUT.
Usage: run_rerank_local_service.py quality|concurrency
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
from sqlalchemy import text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench")
os.environ.setdefault("ENV", "test")
os.environ["DEBUG"] = "false"
os.environ.setdefault("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache")

from bench_hw import (  # noqa: E402
    GpuMonitor,
    get_hardware_info,
    get_session_providers,
    parse_providers_env,
    prepare_ort_for_providers,
)

RESULTS = ROOT / "benchmarks" / "results"
OUT = Path(os.environ.get("RERANK_LOCAL_OUT", str(RESULTS / "rerank_local_service.json")))
TOKEN = "bench-internal-token-0123456789abcdef"
PORT = int(os.environ.get("RERANK_SERVICE_PORT", "8010"))
UVICORN_BIN = str(Path(sys.executable).parent / "uvicorn")
MAXTOK = [int(x.strip()) for x in os.environ.get("RERANK_MAX_TOKENS_LIST", "512,128").split(",") if x.strip()]
CAND_LIMIT = int(os.environ.get("RERANK_CAND_LIMIT", "15"))
LOCAL_MODEL = os.environ.get("RERANK_LOCAL_MODEL", "BAAI/bge-reranker-v2-m3-int8")
LOCAL_PROVIDERS = os.environ.get("RERANK_LOCAL_PROVIDERS", "")
LOCAL_MAX_CHARS = int(os.environ.get("RERANK_LOCAL_MAX_CHARS", "384"))
LOCAL_THREADS = int(os.environ.get("RERANK_THREADS", "8"))
LOCAL_MAX_CONCURRENCY = int(os.environ.get("RERANK_LOCAL_MAX_CONCURRENCY", "1"))
CONC_LEVELS = [int(x.strip()) for x in os.environ.get("RERANK_CONC_LEVELS", "1,4,8,16").split(",") if x.strip()]
REQ_PER_LEVEL = int(os.environ.get("RERANK_REQ_PER_LEVEL", "64"))
LOG_TAG = os.environ.get("RERANK_LOG_TAG", "")


def percentile(vals, p):
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p / 100
    lo, hi = math.floor(idx), math.ceil(idx)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


def merge_out(section, data):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(OUT.read_text()) if OUT.exists() else {}
    cur["hardware"] = get_hardware_info(ROOT)
    cur[section] = data
    cur["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    OUT.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")


async def _find_eval_kb() -> tuple[int, int]:
    from app.db.session import AsyncSessionLocal

    async with AsyncSessionLocal() as db:
        row = (
            await db.execute(
                text("SELECT id, owner_id FROM knowledge_bases WHERE name = 'duretrieval-5k' ORDER BY id LIMIT 1")
            )
        ).first()
    if row is None:
        raise RuntimeError("duretrieval-5k knowledge base not found in rag_agent_bench")
    return int(row[0]), int(row[1])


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

    embed_providers = parse_providers_env("EMBED_PROVIDERS")
    prepare_ort_for_providers(embed_providers)
    emb_kwargs: dict = {"model_name": EMBED_MODEL, "threads": 8}
    if embed_providers is not None:
        emb_kwargs["providers"] = embed_providers
    emb = TextEmbedding(**emb_kwargs)
    embed_active = get_session_providers(emb)
    qvecs = {q["qid"]: pad_to_1024(v) for q, v in zip(queries, emb.embed([BGE_ZH_QUERY_PREFIX + q["text"] for q in queries], batch_size=32))}
    del emb
    qrels = [set(q["rels"]) for q in queries]

    cands_all, hyb_lat = [], []
    async with AsyncSessionLocal() as db:
        for q in queries[:3]:
            await rag_service._hybrid_search_cte(db, kb_id, qvecs[q["qid"]], q["text"], CAND_LIMIT)
        for q in queries:
            t0 = time.perf_counter()
            c, _ = await rag_service._hybrid_search_cte(db, kb_id, qvecs[q["qid"]], q["text"], CAND_LIMIT, rrf_k=60)
            hyb_lat.append((time.perf_counter() - t0) * 1000)
            cands_all.append(c)
    hybrid_metrics = compute_metrics([[cid2pid[i.chunk.id] for i in c[:10]] for c in cands_all], qrels)

    settings.rerank_mode = "cross_encoder"
    settings.rerank_provider = "local"
    settings.rerank_local_model = LOCAL_MODEL
    settings.rerank_local_providers = LOCAL_PROVIDERS
    settings.rerank_local_max_chars = LOCAL_MAX_CHARS
    settings.rerank_threads = LOCAL_THREADS
    settings.rerank_local_max_concurrency = LOCAL_MAX_CONCURRENCY

    out = {
        "database": "rag_agent_bench",
        "kb_id": kb_id,
        "chunks": len(cid2pid),
        "cand_limit": CAND_LIMIT,
        "top_k": 10,
        "path": "rag_service._hybrid_search_cte -> rerank_service.rerank (rerank_mode=cross_encoder, rerank_provider=local)",
        "model": LOCAL_MODEL,
        "requested_providers": list(local_reranker.parse_providers(LOCAL_PROVIDERS) or []),
        "embed_active_providers": embed_active,
        "local_max_chars": settings.rerank_local_max_chars,
        "threads": settings.rerank_threads,
        "max_concurrency": settings.rerank_local_max_concurrency,
        "hybrid_only_metrics": hybrid_metrics,
        "hybrid_latency_ms": {"p50": percentile(hyb_lat, 50), "p95": percentile(hyb_lat, 95)},
        "configs": [],
    }
    for mt in MAXTOK:
        settings.rerank_max_tokens = mt
        t_warm = time.perf_counter()
        for q, c in zip(queries[:3], cands_all[:3]):
            await rerank_service.rerank(q["text"], c, top_k=10)
        warmup_s = round(time.perf_counter() - t_warm, 3)
        tok_state = dict(local_reranker._model.model.tokenizer.truncation or {})
        active_providers = local_reranker.get_active_providers()
        preds, lat = [], []
        fail_soft_count = 0
        with GpuMonitor() as gpu_mon:
            for q, c in zip(queries, cands_all):
                t0 = time.perf_counter()
                rr = await rerank_service.rerank(q["text"], c, top_k=10)
                lat.append((time.perf_counter() - t0) * 1000)
                if rr and all(abs(item.rerank_score - item.chunk.score) < 1e-12 for item in rr):
                    fail_soft_count += 1
                preds.append([cid2pid[item.chunk.chunk.id] for item in rr])
        gpu_stats = gpu_mon.summary()
        total = [h + l for h, l in zip(hyb_lat, lat)]
        m = compute_metrics(preds, qrels)
        row = {
            "rerank_max_tokens": mt,
            "model": LOCAL_MODEL,
            "active_providers": active_providers,
            "tokenizer_truncation": tok_state,
            "warmup_3q_s": warmup_s,
            "fail_soft_count": fail_soft_count,
            "metrics": m,
            "latency_ms": {
                "rerank_only_p50": percentile(lat, 50),
                "rerank_only_p95": percentile(lat, 95),
                "total_p50": percentile(total, 50),
                "total_p95": percentile(total, 95),
            },
            "gpu_stats": gpu_stats,
            "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        }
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


def parse_server_log_info(log_path: Path) -> dict:
    info = {"active_providers": [], "fail_soft_lines": 0}
    if not log_path.exists():
        return info
    txt = log_path.read_text(encoding="utf-8", errors="ignore")
    matches = re.findall(r"active_providers=(\[[^\]]*\])", txt)
    if matches:
        raw = matches[-1].replace("'", '"')
        try:
            info["active_providers"] = json.loads(raw)
        except Exception:
            info["active_providers"] = [matches[-1]]
    info["fail_soft_lines"] = sum(
        1 for ln in txt.splitlines() if ("rerank scorer failed" in ln or "fail-soft" in ln.lower())
    )
    return info


def start_server(mt):
    tag = f"_{LOG_TAG}" if LOG_TAG else ""
    log_path = RESULTS / "logs" / f"local_rerank_server{tag}_tok{mt}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "ENV": "dev",
        "DATABASE_URL": os.environ.get("DATABASE_URL", "postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent_bench"),
        "REDIS_URL": "redis://127.0.0.1:6379/0",
        "EMBEDDING_MODE": "fake",
        "RERANK_MODE": "cross_encoder",
        "RERANK_PROVIDER": "local",
        "RERANK_LOCAL_MODEL": LOCAL_MODEL,
        "RERANK_LOCAL_PROVIDERS": LOCAL_PROVIDERS,
        "RERANK_MAX_TOKENS": str(mt),
        "RERANK_LOCAL_MAX_CHARS": str(LOCAL_MAX_CHARS),
        "RERANK_THREADS": str(LOCAL_THREADS),
        "RERANK_LOCAL_MAX_CONCURRENCY": str(LOCAL_MAX_CONCURRENCY),
        "QUERY_REWRITE_ENABLED": "false",
        "INTERNAL_API_TOKEN": TOKEN,
        "JWT_SECRET": "bench-jwt-secret-0123456789abcdef0123456789",
        "LLM_MODE": "fake",
        "FASTEMBED_CACHE_PATH": os.environ.get("FASTEMBED_CACHE_PATH", "/tmp/fastembed_cache"),
    }
    log = open(log_path, "w")
    proc = subprocess.Popen(
        [UVICORN_BIN, "app.main:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "info"],
        cwd=str(ROOT),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    return proc, log_path


async def concurrency():
    from run_rerank_tradeoff_cpu import load_queries

    queries, _ = load_queries()
    qtexts = [q["text"] for q in queries]
    kb_id, user_id = await _find_eval_kb()
    out = json.loads(OUT.read_text()).get("concurrency", {}) if OUT.exists() else {}
    out.update({
        "endpoint": f"POST http://127.0.0.1:{PORT}/internal/v1/rag/search",
        "kb_id": kb_id,
        "user_id": user_id,
        "top_k": 10,
        "candidate_count": "top_k*2 = 20",
        "embedding_mode": "fake (keyword + fake-vector hybrid; rerank still scores real chunk text)",
        "model": LOCAL_MODEL,
        "requested_providers": [p.strip() for p in LOCAL_PROVIDERS.split(",") if p.strip()],
        "local_max_chars": LOCAL_MAX_CHARS,
        "max_concurrency_semaphore": LOCAL_MAX_CONCURRENCY,
        "threads": LOCAL_THREADS,
        "requests_per_level": REQ_PER_LEVEL,
    })
    out.setdefault("runs", [])
    for mt in MAXTOK:
        proc, log_path = start_server(mt)
        try:
            async with httpx.AsyncClient(timeout=120) as client:
                deadline = time.time() + 180
                ready = False
                while time.time() < deadline:
                    try:
                        r = await client.get(f"http://127.0.0.1:{PORT}/api/v1/health")
                        if r.status_code < 500:
                            ready = True
                            break
                    except Exception:
                        pass
                    await asyncio.sleep(0.5)
                if not ready:
                    raise RuntimeError(f"uvicorn on port {PORT} did not become ready; check {log_path}")
                hdr = {"X-Internal-Token": TOKEN}
                body = lambda i: {"kb_id": kb_id, "user_id": user_id, "query": qtexts[i % len(qtexts)], "top_k": 10}
                for i in range(3):
                    await client.post(f"http://127.0.0.1:{PORT}/internal/v1/rag/search", json=body(i), headers=hdr)
                rss_after_warmup = rss_mb(proc.pid)
                for conc in CONC_LEVELS:
                    n = REQ_PER_LEVEL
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

                    with GpuMonitor() as gpu_mon:
                        t_start = time.perf_counter()
                        await asyncio.gather(*[worker() for _ in range(conc)])
                        wall = time.perf_counter() - t_start
                    stop.set()
                    th.join()
                    log_info = parse_server_log_info(log_path)
                    row = {
                        "model": LOCAL_MODEL,
                        "active_providers": log_info["active_providers"],
                        "fail_soft_lines": log_info["fail_soft_lines"],
                        "rerank_max_tokens": mt,
                        "max_concurrency_semaphore": LOCAL_MAX_CONCURRENCY,
                        "concurrency": conc,
                        "requests": n,
                        "errors": errors,
                        "wall_s": round(wall, 2),
                        "qps": round(n / wall, 2),
                        "latency_ms": {
                            "p50": percentile(lat, 50),
                            "p95": percentile(lat, 95),
                            "p99": percentile(lat, 99),
                        },
                        "rss_after_warmup_mb": round(rss_after_warmup, 1),
                        "rss_peak_mb": round(peak[0], 1),
                        "gpu_stats": gpu_mon.summary(),
                    }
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
