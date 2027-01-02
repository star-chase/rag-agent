#!/usr/bin/env python3
"""Dimension 2: Tiered High-Concurrency Performance Benchmark.

Tier A (Backend Full-Stack Stress, isolating backend from external LLM RPM limits):
- Real Java Spring Boot (18081) + Real Python FastAPI (18001) + Real PG16 (HNSW + pg_jieba GIN)
  + Real Redis 7 + Real RTX 4060 GPU FP16 local reranker + Deterministic local Mock LLM (20ms TTFT)
- Note: Tier A uses EMBEDDING_MODE=fake so 100-concurrency stress measures backend DB/GPU/Java/Python
  capacity instead of external Embedding RPM limits (explicitly recorded in JSON metadata).
- Concurrency ladder: c=10, c=30, c=50, c=100 on /api/v1/conversations/{id}/ask-stream (100% cache-bypassed)
- Samples live HikariCP active/pending connections from /actuator/prometheus every 150ms.
- High-concurrency write race: 5 rounds x 50 concurrent confirm + REST retry (250 race requests).

Tier B (Live Volcengine Ark Agent Plan Concurrency Probe):
- Real Java (18082) + Real Python (18002) + Real doubao-embedding-vision-251215 + Real kimi-k3.1-pro
  + Real doubao-seed-2.1-lite fallback + Real RTX 4060 GPU FP16 reranker.
- Concurrency ladder: c=1, c=3, c=5, c=8 real SSE requests through Java /ask-stream.

Outputs:
- benchmarks/results/eval-20270102/eval_2_concurrency.json
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
import uuid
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
    psql_query,
    register_and_login,
    reset_postgres_and_redis,
    start_java_api,
    start_python_ai,
    upload_and_wait_ready,
    wait_http_ready,
)

GOLDEN_CORPUS = ROOT / "evals" / "golden" / "corpus"
BASE_QUESTIONS = [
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
    "学习补贴和认证考试怎么报销？",
    "每月几号发薪，工资条怎么发？",
    "线上灰度发布分几个阶段，错误率超过多少会中止放量？",
    "P0 级故障要求几分钟内响应，复盘报告要在多久内完成？",
]


async def start_mock_llm(port: int = 18199) -> ManagedProcess:
    ldir = RESULTS_DIR / "logs"
    ldir.mkdir(parents=True, exist_ok=True)
    log_path = ldir / f"mock-llm-{port}.log"
    fh = log_path.open("wb")
    env = base_runtime_env({
        "MOCK_LLM_NUM_CHUNKS": "4",
        "MOCK_LLM_CHUNK_INTERVAL_S": "0.01",
        "MOCK_LLM_NAME": "mock-primary",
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
    mp = ManagedProcess(name="mock-llm", proc=proc, log_path=log_path, port=port, _log_fh=fh)
    await wait_http_ready(f"http://127.0.0.1:{port}/_stats", timeout_s=20.0, proc=mp)
    return mp


async def sample_hikari_while(java_base: str, stop_event: asyncio.Event) -> dict[str, Any]:
    max_active = 0.0
    max_pending = 0.0
    max_idle = 0.0
    samples = 0
    async with new_local_client(timeout_s=5.0) as c:
        while not stop_event.is_set():
            try:
                r = await c.get(f"{java_base}/actuator/prometheus")
                if r.status_code == 200:
                    txt = r.text
                    for _, v in parse_prometheus_metric(txt, "hikaricp_connections_active"):
                        max_active = max(max_active, v)
                    for _, v in parse_prometheus_metric(txt, "hikaricp_connections_pending"):
                        max_pending = max(max_pending, v)
                    for _, v in parse_prometheus_metric(txt, "hikaricp_connections_idle"):
                        max_idle = max(max_idle, v)
                    samples += 1
            except Exception:
                pass
            await asyncio.sleep(0.15)
    return {
        "samples": samples,
        "hikari_active_peak": int(max_active),
        "hikari_pending_peak": int(max_pending),
        "hikari_idle_peak": int(max_idle),
    }


async def run_tier_a() -> dict[str, Any]:
    reset_postgres_and_redis("rag_agent")
    mock_proc = None
    py_proc = None
    java_proc = None
    try:
        mock_proc = await start_mock_llm(18199)
        py_proc = await start_python_ai(
            port=18001,
            name="eval2a-py",
            env_overrides={
                "EMBEDDING_MODE": "fake",
                "LLM_MODE": "api",
                "LLM_BASE_URL": "http://127.0.0.1:18199/v1",
                "LLM_API_KEY": "mock-key",
                "LLM_MODEL": "mock-primary",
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
        java_proc = await start_java_api(
            port=18081,
            python_port=18001,
            name="eval2a-java",
            env_overrides={
                "RATE_LIMIT_PER_MINUTE": "10000",
                "QA_CACHE_TTL_SECONDS": "0",
                "DAILY_TOKEN_LIMIT": "0",
                "AGENT_LLM_BASE_URL": "http://127.0.0.1:18199/v1",
                "AGENT_LLM_API_KEY": "mock-key",
                "AGENT_LLM_MODEL": "mock-primary",
                "OUTBOX_POLL_INTERVAL_MS": "500",
            },
        )

        base = "http://127.0.0.1:18081"
        async with new_local_client(timeout_s=90.0) as client:
            token, user_id = await register_and_login(client, base, "perf2a@company.test", name="Perf2A")
            kb_id = (
                await client.post(
                    f"{base}/api/v1/knowledge-bases",
                    headers=auth_headers(token),
                    json={"name": "Perf KB"},
                )
            ).json()["id"]

            for df in sorted(GOLDEN_CORPUS.glob("*.md")):
                st = await upload_and_wait_ready(client, base, token, kb_id, df.name, df.read_bytes())
                assert st["status"] == "ready"

            # Pre-create 10 conversations so concurrent asks spread naturally across conversations
            conv_ids = []
            for i in range(10):
                cid = (
                    await client.post(
                        f"{base}/api/v1/conversations",
                        headers=auth_headers(token),
                        json={"knowledge_base_id": kb_id, "title": f"perf-conv-{i}"},
                    )
                ).json()["id"]
                conv_ids.append(cid)

            # Warmup 3 requests
            for i in range(3):
                await ask_stream_sse(client, base, token, conv_ids[0], f"{BASE_QUESTIONS[i]} (warmup-{i})")

            ladder_specs = [
                (10, 30),
                (30, 60),
                (50, 100),
                (100, 150),
            ]
            sse_ladder: list[dict[str, Any]] = []
            for conc, total_reqs in ladder_specs:
                print(f"[eval-2A] SSE stress c={conc} total={total_reqs}...", flush=True)
                sem = asyncio.Semaphore(conc)
                stop_ev = asyncio.Event()
                sampler = asyncio.create_task(sample_hikari_while(base, stop_ev))

                async def one_req(idx: int, _sem: asyncio.Semaphore = sem, _conc: int = conc) -> dict[str, Any]:
                    async with _sem:
                        q = f"{BASE_QUESTIONS[idx % len(BASE_QUESTIONS)]}（核对项#{_conc}-{idx}）"
                        cid = conv_ids[idx % len(conv_ids)]
                        return await ask_stream_sse(client, base, token, cid, q)

                t0 = time.perf_counter()
                results = list(await asyncio.gather(*(one_req(i) for i in range(total_reqs))))
                wall_s = time.perf_counter() - t0
                stop_ev.set()
                hikari = await sampler

                ok_rows = [r for r in results if r["status_code"] == 200 and not r.get("error") and r.get("answer")]
                ttfts = [r["ttft_ms"] for r in ok_rows]
                tots = [r["total_ms"] for r in ok_rows]
                status_counts: dict[str, int] = {}
                for r in results:
                    k = str(r["status_code"])
                    status_counts[k] = status_counts.get(k, 0) + 1

                entry = {
                    "concurrency": conc,
                    "total_requests": total_reqs,
                    "succeeded": len(ok_rows),
                    "failed": total_reqs - len(ok_rows),
                    "success_rate": round(len(ok_rows) / total_reqs, 4),
                    "status_counts": status_counts,
                    "wall_seconds": round(wall_s, 3),
                    "qps": round(len(ok_rows) / wall_s, 2) if wall_s > 0 else 0.0,
                    "ttft_p50_ms": percentile(ttfts, 50),
                    "ttft_p95_ms": percentile(ttfts, 95),
                    "ttft_p99_ms": percentile(ttfts, 99),
                    "total_p50_ms": percentile(tots, 50),
                    "total_p95_ms": percentile(tots, 95),
                    "total_p99_ms": percentile(tots, 99),
                    **hikari,
                }
                sse_ladder.append(entry)
                print(
                    f"  [eval-2A] c={conc}: ok={entry['succeeded']}/{total_reqs} QPS={entry['qps']} "
                    f"TTFT p50={entry['ttft_p50_ms']}ms p95={entry['ttft_p95_ms']}ms "
                    f"HikariPeak active={entry['hikari_active_peak']} pending={entry['hikari_pending_peak']}",
                    flush=True,
                )

            # High-concurrency Confirm + REST Retry Race Stress (5 rounds x 50 concurrent = 250 requests)
            print("[eval-2A] Running Confirm + REST Retry concurrency race (5 rounds x 50 concurrent)...", flush=True)
            race_rounds = []
            total_500 = 0
            total_race_reqs = 0
            for rnd in range(1, 6):
                doc = await upload_and_wait_ready(
                    client, base, token, kb_id, f"race-{rnd}.md", f"# Race {rnd}\nConcurrency race doc {rnd}".encode()
                )
                doc_id = doc["id"]
                act_token = uuid.uuid4().hex
                psql_query(f"UPDATE documents SET status='failed', error_message='race-init' WHERE id={doc_id};")
                psql_query(
                    "INSERT INTO agent_pending_actions "
                    "(action_token, user_id, conversation_id, tool_name, resource_type, resource_id, status, expires_at) "
                    f"VALUES ('{act_token}', {user_id}, {conv_ids[0]}, 'retry_failed_document', 'document', {doc_id}, "
                    "'pending', NOW() + INTERVAL '10 minutes');"
                )
                outbox_before = int(psql_query(f"SELECT count(*) FROM outbox_events WHERE aggregate_id = {doc_id};") or "0")

                async def fire_confirm(_tok: str = act_token) -> tuple[str, int, dict[str, Any]]:
                    r = await client.post(f"{base}/api/v1/agent/actions/{_tok}/confirm", headers=auth_headers(token))
                    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text}
                    return ("confirm", r.status_code, body)

                async def fire_retry(_did: int = doc_id) -> tuple[str, int, dict[str, Any]]:
                    r = await client.post(f"{base}/api/v1/documents/{_did}/retry", headers=auth_headers(token))
                    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {"raw": r.text}
                    return ("retry", r.status_code, body)

                tasks = [fire_confirm() for _ in range(25)] + [fire_retry() for _ in range(25)]
                race_res = list(await asyncio.gather(*tasks))
                total_race_reqs += len(race_res)
                c500 = sum(1 for _, sc, _ in race_res if sc >= 500)
                total_500 += c500
                confirm_winners = sum(
                    1 for kind, sc, body in race_res
                    if kind == "confirm" and sc == 200 and body.get("status") == "executed" and not body.get("replayed")
                )
                retry_winners = sum(1 for kind, sc, _ in race_res if kind == "retry" and sc in (200, 202))
                outbox_after = int(psql_query(f"SELECT count(*) FROM outbox_events WHERE aggregate_id = {doc_id};") or "0")
                outbox_delta = outbox_after - outbox_before
                race_rounds.append({
                    "round": rnd,
                    "doc_id": doc_id,
                    "http_500": c500,
                    "confirm_first_winners": confirm_winners,
                    "retry_winners": retry_winners,
                    "total_state_winners": confirm_winners + retry_winners,
                    "outbox_events_created": outbox_delta,
                })

            return {
                "methodology": (
                    "Real Java Spring Boot (Hikari pool=20) + Real Python FastAPI + Real PG16 (HNSW + pg_jieba GIN) "
                    "+ Real Redis 7 + Real RTX 4060 GPU FP16 local reranker + Deterministic local Mock LLM (20ms TTFT, 4 chunks). "
                    "EMBEDDING_MODE=fake used in Tier A to isolate backend concurrency from upstream Embedding RPM limits; "
                    "QA_CACHE_TTL_SECONDS=0 and unique questions ensure 0% cache hit."
                ),
                "sse_concurrency_ladder": sse_ladder,
                "confirm_retry_race": {
                    "rounds": len(race_rounds),
                    "concurrency_per_round": 50,
                    "total_requests": total_race_reqs,
                    "total_http_500": total_500,
                    "all_strictly_single_winner": all(r["total_state_winners"] == 1 for r in race_rounds),
                    "all_strictly_single_outbox_event": all(r["outbox_events_created"] == 1 for r in race_rounds),
                    "per_round": race_rounds,
                },
            }
    finally:
        if java_proc:
            java_proc.stop()
        if py_proc:
            py_proc.stop()
        if mock_proc:
            mock_proc.stop()


async def run_tier_b() -> dict[str, Any]:
    reset_postgres_and_redis("rag_agent")
    py_proc = None
    java_proc = None
    try:
        py_proc = await start_python_ai(
            port=18002,
            name="eval2b-py",
            env_overrides={
                "EMBEDDING_MODE": "real",
                "LLM_MODE": "api",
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
        java_proc = await start_java_api(
            port=18082,
            python_port=18002,
            name="eval2b-java",
            env_overrides={
                "RATE_LIMIT_PER_MINUTE": "300",
                "QA_CACHE_TTL_SECONDS": "0",
                "DAILY_TOKEN_LIMIT": "0",
                "OUTBOX_POLL_INTERVAL_MS": "500",
            },
        )

        base = "http://127.0.0.1:18082"
        async with new_local_client(timeout_s=150.0) as client:
            token, _ = await register_and_login(client, base, "perf2b@company.test", name="Perf2B")
            kb_id = (
                await client.post(
                    f"{base}/api/v1/knowledge-bases",
                    headers=auth_headers(token),
                    json={"name": "Live Ark Probe KB"},
                )
            ).json()["id"]

            # Ingest 4 core docs with real Ark Plan Embedding
            for fname in ("leave-policy.md", "expense-policy.md", "engineering-handbook.md", "salary.md"):
                st = await upload_and_wait_ready(client, base, token, kb_id, fname, (GOLDEN_CORPUS / fname).read_bytes())
                assert st["status"] == "ready"

            conv_ids = [
                (
                    await client.post(
                        f"{base}/api/v1/conversations",
                        headers=auth_headers(token),
                        json={"knowledge_base_id": kb_id, "title": f"live-c-{i}"},
                    )
                ).json()["id"]
                for i in range(8)
            ]

            live_qs = [
                "公司年假有多少天，可以结转吗？请简短回答。",
                "出差一线城市住宿标准和餐补是多少？请简短回答。",
                "P0 级故障要求几分钟内响应，复盘报告多久完成？请简短回答。",
                "每月几号发薪，社保基数几月调整？请简短回答。",
            ]

            live_ladder = []
            for conc, total_reqs in [(1, 3), (3, 6), (5, 10), (8, 8)]:
                print(f"[eval-2B] Live Ark SSE probe c={conc} total={total_reqs}...", flush=True)
                sem = asyncio.Semaphore(conc)

                async def one_live(idx: int, _sem: asyncio.Semaphore = sem, _conc: int = conc) -> dict[str, Any]:
                    async with _sem:
                        req_id = f"live2b-c{_conc}-{idx}-{int(time.time()*1000)%100000}"
                        q = f"{live_qs[idx % len(live_qs)]}（编号{_conc}-{idx}）"
                        sse = await ask_stream_sse(client, base, token, conv_ids[idx % len(conv_ids)], q, request_id=req_id)
                        await asyncio.sleep(0.15)
                        tr_r = await client.get(f"{base}/api/v1/traces/{req_id}", headers=auth_headers(token))
                        tr = tr_r.json() if tr_r.status_code == 200 else {}
                        return {**sse, "trace": tr}

                t0 = time.perf_counter()
                rows = list(await asyncio.gather(*(one_live(i) for i in range(total_reqs))))
                wall_s = time.perf_counter() - t0
                ok = [r for r in rows if r["status_code"] == 200 and not r.get("error") and r.get("answer")]
                ttfts = [r["ttft_ms"] for r in ok]
                tots = [r["total_ms"] for r in ok]
                comp_toks = [r["trace"].get("completion_tokens") or 0 for r in ok]
                tot_toks = [r["trace"].get("total_tokens") or 0 for r in ok]
                fb_cnt = sum(1 for r in ok if r["trace"].get("fallback_used"))
                entry = {
                    "concurrency": conc,
                    "total_requests": total_reqs,
                    "succeeded": len(ok),
                    "failed": total_reqs - len(ok),
                    "success_rate": round(len(ok) / total_reqs, 4),
                    "fallback_triggered": fb_cnt,
                    "wall_seconds": round(wall_s, 2),
                    "qps": round(len(ok) / wall_s, 3) if wall_s > 0 else 0.0,
                    "ttft_p50_ms": percentile(ttfts, 50),
                    "ttft_p95_ms": percentile(ttfts, 95),
                    "total_p50_ms": percentile(tots, 50),
                    "total_p95_ms": percentile(tots, 95),
                    "total_tokens_sum": sum(tot_toks),
                    "effective_output_tok_per_s": round(sum(comp_toks) / wall_s, 1) if wall_s > 0 else 0.0,
                }
                live_ladder.append(entry)
                print(
                    f"  [eval-2B] c={conc}: ok={entry['succeeded']}/{total_reqs} QPS={entry['qps']} "
                    f"TTFT p50={entry['ttft_p50_ms']}ms total p50={entry['total_p50_ms']}ms "
                    f"out_tok/s={entry['effective_output_tok_per_s']} fallbacks={fb_cnt}",
                    flush=True,
                )

            return {
                "methodology": (
                    "100% Real End-to-End Live Volcengine Ark Agent Plan probe: Java SSE -> Python FastAPI -> "
                    "doubao-embedding-vision-251215 + PG16 hybrid CTE + RTX 4060 FP16 rerank + kimi-k3.1-pro "
                    "(Fallback=doubao-seed-2.1-lite)."
                ),
                "live_sse_ladder": live_ladder,
            }
    finally:
        if java_proc:
            java_proc.stop()
        if py_proc:
            py_proc.stop()


async def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tier_a = await run_tier_a()
    tier_b = await run_tier_b()
    report = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "tier_a_backend_high_concurrency": tier_a,
        "tier_b_live_ark_concurrency": tier_b,
    }
    out_path = RESULTS_DIR / "eval_2_concurrency.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval-2] DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
