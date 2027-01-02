#!/usr/bin/env python3
"""Supplemental Benchmark A: Redis QA Cache Hit-Rate Ablation under High Concurrency (c=50).

Compares 0% (pure miss worst-case), 50% (balanced traffic), and 80% (Zipf hot-FAQ traffic)
cache hit rates at concurrency=50 (150 requests per profile) on the REAL full stack:
Java Spring Boot (Hikari=20) + Python FastAPI + PG16 (HNSW + pg_jieba GIN) + Redis 7
+ RTX 4060 FP16 local reranker + Deterministic Mock LLM (20ms TTFT).

Outputs:
- benchmarks/results/eval-20270102/eval_5_cache_ablation.json
"""
from __future__ import annotations

import asyncio
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks._eval_stack import (  # noqa: E402
    PYTHON_GPU_BIN,
    RESULTS_DIR,
    ManagedProcess,
    ask_stream_sse,
    auth_headers,
    base_runtime_env,
    new_local_client,
    parse_prometheus_metric,
    percentile,
    register_and_login,
    reset_postgres_and_redis,
    start_java_api,
    start_python_ai,
    upload_and_wait_ready,
    wait_http_ready,
)

GOLDEN_CORPUS = ROOT / "evals" / "golden" / "corpus"
HOT_QUESTIONS = [
    "公司年假有多少天，可以结转吗？",
    "病假需要什么证明？",
    "出差住宿标准和餐补是多少？",
    "报销流程走完多久打款？",
    "新人入职要完成哪些培训？",
    "密码长度要求是什么，生产库怎么访问？",
    "加班后调休怎么算？",
    "远程办公的核心会议时间是什么时候？",
    "绩效考核和奖金系数怎么挂钩？",
    "IT 工单多久响应？",
]


async def start_mock_llm(port: int = 18198) -> ManagedProcess:
    ldir = RESULTS_DIR / "logs"
    ldir.mkdir(parents=True, exist_ok=True)
    log_path = ldir / f"mock-llm-cache-{port}.log"
    fh = log_path.open("wb")
    env = base_runtime_env({
        "MOCK_LLM_NUM_CHUNKS": "4",
        "MOCK_LLM_CHUNK_INTERVAL_S": "0.01",
        "MOCK_LLM_NAME": "mock-cache-bench",
    })
    proc = subprocess.Popen(
        [
            PYTHON_GPU_BIN,
            "-m",
            "uvicorn",
            "benchmarks.mock_llm_server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=fh,
        stderr=subprocess.STDOUT,
    )
    mp = ManagedProcess(name="mock-llm-cache", proc=proc, log_path=log_path, port=port, _log_fh=fh)
    await wait_http_ready(f"http://127.0.0.1:{port}/_stats", timeout_s=20.0, proc=mp)
    return mp


async def sample_hikari_while(java_base: str, stop_event: asyncio.Event) -> dict[str, Any]:
    max_active = 0.0
    max_pending = 0.0
    samples = 0
    async with new_local_client(timeout_s=5.0) as c:
        while not stop_event.is_set():
            try:
                r = await c.get(f"{java_base}/actuator/prometheus")
                if r.status_code == 200:
                    for _, v in parse_prometheus_metric(r.text, "hikaricp_connections_active"):
                        max_active = max(max_active, v)
                    for _, v in parse_prometheus_metric(r.text, "hikaricp_connections_pending"):
                        max_pending = max(max_pending, v)
                    samples += 1
            except Exception:
                pass
            await asyncio.sleep(0.12)
    return {"hikari_active_peak": int(max_active), "hikari_pending_peak": int(max_pending), "samples": samples}


async def run_profile(
    profile_name: str,
    target_hit_ratio: float,
    cache_ttl: int,
    *,
    concurrency: int = 50,
    total_requests: int = 150,
    py_port: int = 18005,
    java_port: int = 18095,
) -> dict[str, Any]:
    reset_postgres_and_redis("rag_agent")
    java_proc = None
    try:
        java_proc = await start_java_api(
            port=java_port,
            python_port=py_port,
            name=f"eval5-java-{profile_name}",
            env_overrides={
                "RATE_LIMIT_PER_MINUTE": "10000",
                "QA_CACHE_TTL_SECONDS": str(cache_ttl),
                "DAILY_TOKEN_LIMIT": "0",
                "OUTBOX_POLL_INTERVAL_MS": "500",
            },
        )
        base = f"http://127.0.0.1:{java_port}"
        async with new_local_client(timeout_s=90.0) as client:
            token, _ = await register_and_login(client, base, f"cache_{profile_name}@company.test", name="CacheBench")
            kb_id = (
                await client.post(
                    f"{base}/api/v1/knowledge-bases",
                    headers=auth_headers(token),
                    json={"name": f"Cache KB {profile_name}"},
                )
            ).json()["id"]
            for df in sorted(GOLDEN_CORPUS.glob("*.md")):
                st = await upload_and_wait_ready(client, base, token, kb_id, df.name, df.read_bytes())
                assert st["status"] == "ready"

            conv_ids = [
                (
                    await client.post(
                        f"{base}/api/v1/conversations",
                        headers=auth_headers(token),
                        json={"knowledge_base_id": kb_id, "title": f"c-{i}"},
                    )
                ).json()["id"]
                for i in range(10)
            ]

            # Pre-warm all 10 hot questions into Redis QA cache when cache is enabled
            if cache_ttl > 0 and target_hit_ratio > 0:
                for idx, hq in enumerate(HOT_QUESTIONS):
                    res = await ask_stream_sse(client, base, token, conv_ids[idx % len(conv_ids)], hq)
                    assert res["status_code"] == 200 and res.get("answer")
                await asyncio.sleep(0.3)
            else:
                # Warm up JVM & GPU pool with 2 throwaway queries
                for i in range(2):
                    await ask_stream_sse(client, base, token, conv_ids[0], f"{HOT_QUESTIONS[i]}（预热{i}）")

            num_hot = int(round(total_requests * target_hit_ratio))
            num_miss = total_requests - num_hot
            workload: list[tuple[bool, str]] = []
            for i in range(num_hot):
                workload.append((True, HOT_QUESTIONS[i % len(HOT_QUESTIONS)]))
            for i in range(num_miss):
                workload.append((False, f"{HOT_QUESTIONS[i % len(HOT_QUESTIONS)]}（独立查询#{profile_name}-{i}）"))
            rng = random.Random(2027)
            rng.shuffle(workload)

            print(f"[eval-5] Profile={profile_name} (target_hit={int(target_hit_ratio*100)}%, c={concurrency}, n={total_requests})...", flush=True)
            sem = asyncio.Semaphore(concurrency)
            stop_ev = asyncio.Event()
            sampler = asyncio.create_task(sample_hikari_while(base, stop_ev))

            async def one_call(idx: int, is_hot: bool, q: str) -> dict[str, Any]:
                async with sem:
                    cid = conv_ids[idx % len(conv_ids)]
                    r = await ask_stream_sse(client, base, token, cid, q)
                    r["expected_hot"] = is_hot
                    r["actual_cached"] = bool((r.get("done") or {}).get("cached"))
                    return r

            t0 = time.perf_counter()
            rows = list(await asyncio.gather(*(one_call(i, h, q) for i, (h, q) in enumerate(workload))))
            wall_s = time.perf_counter() - t0
            stop_ev.set()
            hikari = await sampler

            ok = [r for r in rows if r["status_code"] == 200 and not r.get("error") and r.get("answer")]
            hits = [r for r in ok if r["actual_cached"]]
            misses = [r for r in ok if not r["actual_cached"]]

            out = {
                "profile": profile_name,
                "target_hit_ratio": target_hit_ratio,
                "observed_hit_ratio": round(len(hits) / max(1, len(ok)), 4),
                "cache_ttl_seconds": cache_ttl,
                "concurrency": concurrency,
                "total_requests": total_requests,
                "succeeded": len(ok),
                "cache_hits": len(hits),
                "cache_misses": len(misses),
                "wall_seconds": round(wall_s, 3),
                "qps": round(len(ok) / wall_s, 2) if wall_s > 0 else 0.0,
                "ttft_p50_ms": percentile([r["ttft_ms"] for r in ok], 50),
                "ttft_p95_ms": percentile([r["ttft_ms"] for r in ok], 95),
                "ttft_p99_ms": percentile([r["ttft_ms"] for r in ok], 99),
                "total_p50_ms": percentile([r["total_ms"] for r in ok], 50),
                "total_p95_ms": percentile([r["total_ms"] for r in ok], 95),
                "hit_ttft_p50_ms": percentile([r["ttft_ms"] for r in hits], 50) if hits else None,
                "miss_ttft_p50_ms": percentile([r["ttft_ms"] for r in misses], 50) if misses else None,
                **hikari,
            }
            print(
                f"  [eval-5] {profile_name}: hit={out['observed_hit_ratio']*100:.1f}% "
                f"QPS={out['qps']} TTFT p50={out['ttft_p50_ms']}ms p95={out['ttft_p95_ms']}ms "
                f"hit_p50={out['hit_ttft_p50_ms']}ms miss_p50={out['miss_ttft_p50_ms']}ms",
                flush=True,
            )
            return out
    finally:
        if java_proc:
            java_proc.stop()


async def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mock_proc = None
    py_proc = None
    try:
        mock_proc = await start_mock_llm(18198)
        py_proc = await start_python_ai(
            port=18005,
            name="eval5-py",
            env_overrides={
                "EMBEDDING_MODE": "fake",
                "LLM_MODE": "api",
                "LLM_BASE_URL": "http://127.0.0.1:18198/v1",
                "LLM_API_KEY": "mock-key",
                "LLM_MODEL": "mock-cache-bench",
                "LLM_FALLBACK_BASE_URL": "",
                "LLM_FAST_BASE_URL": "",
                "RERANK_MODE": "cross_encoder",
                "RERANK_PROVIDER": "local",
                "RERANK_LOCAL_MODEL": "BAAI/bge-reranker-v2-m3-fp16",
                "RERANK_LOCAL_PROVIDERS": "CUDAExecutionProvider,CPUExecutionProvider",
                "RERANK_MAX_TOKENS": "512",
                "RERANK_LOCAL_MAX_CONCURRENCY": "2",
                "QUERY_REWRITE_ENABLED": "false",
                "CELERY_TASK_ALWAYS_EAGER": "true",
            },
        )
        p0 = await run_profile("miss_0pct", 0.0, cache_ttl=0)
        p50 = await run_profile("mixed_50pct", 0.5, cache_ttl=3600)
        p80 = await run_profile("hot_80pct", 0.8, cache_ttl=3600)

        base_qps = p0["qps"] or 1.0
        report = {
            "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "concurrency": 50,
            "requests_per_profile": 150,
            "profiles": [p0, p50, p80],
            "speedup_vs_0pct": {
                "50pct_qps_multiplier": round(p50["qps"] / base_qps, 2),
                "80pct_qps_multiplier": round(p80["qps"] / base_qps, 2),
                "50pct_ttft_p50_reduction_pct": round((1 - p50["ttft_p50_ms"] / max(1.0, p0["ttft_p50_ms"])) * 100, 1),
                "80pct_ttft_p50_reduction_pct": round((1 - p80["ttft_p50_ms"] / max(1.0, p0["ttft_p50_ms"])) * 100, 1),
            },
        }
        out_path = RESULTS_DIR / "eval_5_cache_ablation.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[eval-5] DONE -> {out_path}", flush=True)
    finally:
        if py_proc:
            py_proc.stop()
        if mock_proc:
            mock_proc.stop()


if __name__ == "__main__":
    asyncio.run(main())
