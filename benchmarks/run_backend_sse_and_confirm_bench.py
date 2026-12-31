#!/usr/bin/env python3
"""
Step 2 (Experiments A & C):
- Experiment A: Two-phase short-transaction SSE streaming connection-pool benchmark
  (HikariCP maximum-pool-size=10, connection-timeout=5000ms, 50 concurrent 2.5s SSE streams)
- Experiment C: High-concurrency two-phase action confirmation idempotency & REST retry race benchmark
  (10 rounds x 50 pure /confirm + 10 rounds x [40 /confirm + 10 REST /retry] = 1,000 concurrent requests)
Runs against unmodified real rag-agent Java Spring Boot (8080) + Python FastAPI (8000) + PG16 + Redis.
"""
from __future__ import annotations

import asyncio
import collections
import json
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = "/workspace/repos-venv/rag/bin/python"
VENV_UVICORN = "/workspace/repos-venv/rag/bin/uvicorn"
JAVA_JAR = str(ROOT / "java-service" / "target" / "rag-business.jar")
INTERNAL_TOKEN = "bench-internal-token-0123456789abcdef"
JWT_SECRET = "bench-jwt-secret-0123456789abcdef0123456789"
DB_NAME = "rag_agent_bench"
JAVA_BASE = "http://127.0.0.1:8080/api/v1"
PY_BASE = "http://127.0.0.1:8000"
MOCK_LLM_PORT = 18081


def psql(sql: str) -> str:
    r = subprocess.run(
        ["psql", "-q", "-h", "127.0.0.1", "-U", "rag", "-d", DB_NAME, "-Atc", sql],
        env={**os.environ, "PGPASSWORD": "rag"},
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    return lines[0] if lines else ""


def rcli(db: int, *args: str) -> str:
    r = subprocess.run(["redis-cli", "-n", str(db), *args], capture_output=True, text=True, check=True)
    return r.stdout.strip()


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * (p / 100.0)
    lo, hi = int(math.floor(idx)), int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 2)


async def wait_http(url: str, timeout_s: float = 45.0) -> None:
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient(timeout=3.0) as c:
        while time.perf_counter() < deadline:
            try:
                r = await c.get(url)
                if r.status_code < 500:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.4)
    raise RuntimeError(f"Service at {url} did not become ready in {timeout_s}s")


def start_services() -> list[subprocess.Popen]:
    procs: list[subprocess.Popen] = []
    log_dir = ROOT / "benchmarks" / "results" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # 1. Mock OpenAI SSE server (port 18081)
    p_llm = subprocess.Popen(
        [VENV_UVICORN, "mock_llm_server:app", "--host", "127.0.0.1", "--port", str(MOCK_LLM_PORT), "--log-level", "warning"],
        cwd=str(ROOT / "benchmarks"),
        stdout=open(log_dir / "mock_llm.log", "w"),
        stderr=subprocess.STDOUT,
    )
    procs.append(p_llm)

    # 2. Real Python FastAPI service (port 8000)
    py_env = {
        **os.environ,
        "ENV": "dev",
        "DEBUG": "false",
        "DATABASE_URL": f"postgresql+asyncpg://rag:rag@127.0.0.1:5432/{DB_NAME}",
        "REDIS_URL": "redis://127.0.0.1:6379/0",
        "CELERY_BROKER_URL": "redis://127.0.0.1:6379/1",
        "CELERY_RESULT_BACKEND": "redis://127.0.0.1:6379/2",
        "CELERY_TASK_ALWAYS_EAGER": "false",
        "LLM_MODE": "api",
        "LLM_BASE_URL": f"http://127.0.0.1:{MOCK_LLM_PORT}/v1",
        "LLM_API_KEY": "bench-mock-key",
        "LLM_MODEL": "mock-bench-llm",
        "EMBEDDING_MODE": "fake",
        "RERANK_MODE": "rrf",
        "QUERY_REWRITE_ENABLED": "false",
        "INTERNAL_API_TOKEN": INTERNAL_TOKEN,
        "JWT_SECRET": JWT_SECRET,
        "RATE_LIMIT_PER_MINUTE": "10000",
    }
    p_py = subprocess.Popen(
        [VENV_UVICORN, "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "warning"],
        cwd=str(ROOT),
        env=py_env,
        stdout=open(log_dir / "python_ai.log", "w"),
        stderr=subprocess.STDOUT,
    )
    procs.append(p_py)

    # 3. Real Java Spring Boot service (port 8080) with HikariCP max=10, timeout=5000ms
    java_env = {
        **os.environ,
        "JAVA_SERVER_PORT": "8080",
        "SPRING_DATASOURCE_URL": f"jdbc:postgresql://127.0.0.1:5432/{DB_NAME}",
        "SPRING_DATASOURCE_USERNAME": "rag",
        "SPRING_DATASOURCE_PASSWORD": "rag",
        "REDIS_URL": "redis://127.0.0.1:6379/0",
        "ENV": "dev",
        "JWT_SECRET": JWT_SECRET,
        "INTERNAL_API_TOKEN": INTERNAL_TOKEN,
        "RAG_AI_BASE_URL": PY_BASE,
        "RATE_LIMIT_PER_MINUTE": "10000",
        "STORAGE_BACKEND": "local",
        "STORAGE_LOCAL_ROOT": str(ROOT / "uploads"),
    }
    p_java = subprocess.Popen(
        [
            "java", "-Xms256m", "-Xmx512m", "-jar", JAVA_JAR,
            "--spring.datasource.hikari.maximum-pool-size=10",
            "--spring.datasource.hikari.minimum-idle=2",
            "--spring.datasource.hikari.connection-timeout=5000",
        ],
        cwd=str(ROOT),
        env=java_env,
        stdout=open(log_dir / "java_biz.log", "w"),
        stderr=subprocess.STDOUT,
    )
    procs.append(p_java)
    return procs


def stop_services(procs: list[subprocess.Popen]) -> None:
    for p in reversed(procs):
        if p.poll() is None:
            p.terminate()
    deadline = time.perf_counter() + 8.0
    for p in reversed(procs):
        while p.poll() is None and time.perf_counter() < deadline:
            time.sleep(0.2)
        if p.poll() is None:
            p.kill()


async def run_experiment_a(client: httpx.AsyncClient, headers: dict[str, str], kb_id: int) -> dict:
    print("\n=== Experiment A: 50-Concurrent SSE Streaming with HikariCP max-pool-size=10 ===")
    concurrency = 50

    # Create 50 distinct conversations so each stream is independent (no QA cache hit)
    conv_ids = []
    for i in range(concurrency):
        r = await client.post(
            f"{JAVA_BASE}/conversations",
            json={"title": f"sse-bench-{i}", "knowledge_base_id": kb_id},
            headers=headers,
        )
        assert r.status_code == 201, f"create conv failed: {r.status_code} {r.text}"
        conv_ids.append(r.json()["id"])

    # Warmup 1 SSE stream so HikariCP / WebClient / JVM JIT are warmed up
    async with client.stream(
        "POST",
        f"{JAVA_BASE}/conversations/{conv_ids[0]}/ask-stream",
        json={"question": "热身问题：什么是两段短事务 SSE？"},
        headers=headers,
    ) as resp:
        async for _ in resp.aiter_lines():
            pass

    # Background pg_stat_activity sampler every 30ms for JDBC connections
    samples: list[dict] = []
    stop_sampling = asyncio.Event()

    async def sample_pg_pool():
        sql = (
            "SELECT "
            "count(*) AS total, "
            "count(*) FILTER (WHERE state = 'active') AS active, "
            "count(*) FILTER (WHERE state = 'idle in transaction') AS idle_in_tx, "
            "count(*) FILTER (WHERE wait_event_type = 'Lock') AS lock_waiting "
            f"FROM pg_stat_activity WHERE datname = '{DB_NAME}' "
            "AND application_name LIKE '%PostgreSQL JDBC%';"
        )
        while not stop_sampling.is_set():
            out = await asyncio.to_thread(psql, sql)
            parts = out.split("|")
            if len(parts) == 4:
                total, active, idle_in_tx, lock_w = map(int, parts)
                samples.append({
                    "t_ms": round((time.perf_counter() - t_bench_start) * 1000, 1),
                    "total_jdbc": total,
                    "active": active,
                    "idle_in_tx": idle_in_tx,
                    "busy": active + idle_in_tx,
                    "lock_waiting": lock_w,
                })
            await asyncio.sleep(0.03)

    async def one_sse(idx: int) -> dict:
        t0 = time.perf_counter()
        ttft_ms = None
        delta_count = 0
        got_done = False
        status_code = 0
        err = None
        try:
            async with client.stream(
                "POST",
                f"{JAVA_BASE}/conversations/{conv_ids[idx]}/ask-stream",
                json={"question": f"并发流式压测问题 #{idx}：请说明数据库连接池如何不被长流占满？"},
                headers=headers,
            ) as resp:
                status_code = resp.status_code
                if status_code != 200:
                    err = (await resp.aread()).decode("utf-8", "ignore")[:200]
                else:
                    async for line in resp.aiter_lines():
                        if line.startswith("data:"):
                            raw = line[5:].strip()
                            if not raw or raw == "[DONE]":
                                continue
                            try:
                                evt = json.loads(raw)
                            except Exception:
                                continue
                            etype = evt.get("type")
                            if etype == "delta":
                                delta_count += 1
                                if ttft_ms is None:
                                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                            elif etype == "done":
                                got_done = True
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "idx": idx,
            "status_code": status_code,
            "ok": status_code == 200 and got_done and delta_count >= 20,
            "delta_count": delta_count,
            "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
            "total_ms": round(total_ms, 2),
            "error": err,
        }

    t_bench_start = time.perf_counter()
    sampler_task = asyncio.create_task(sample_pg_pool())
    results = await asyncio.gather(*[one_sse(i) for i in range(concurrency)])
    wall_ms = (time.perf_counter() - t_bench_start) * 1000.0
    stop_sampling.set()
    await sampler_task

    ok_results = [r for r in results if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok_results if r["ttft_ms"] is not None]
    totals = [r["total_ms"] for r in ok_results]

    peak_total = max((s["total_jdbc"] for s in samples), default=0)
    peak_active = max((s["active"] for s in samples), default=0)
    peak_idle_in_tx = max((s["idle_in_tx"] for s in samples), default=0)
    peak_busy = max((s["busy"] for s in samples), default=0)
    avg_busy = round(sum(s["busy"] for s in samples) / len(samples), 3) if samples else 0.0
    zero_busy_ratio = round(sum(1 for s in samples if s["busy"] == 0) / len(samples), 4) if samples else 0.0

    # Check Java log for any HikariPool timeout or SQLTransientConnectionException
    java_log = (ROOT / "benchmarks" / "results" / "logs" / "java_biz.log").read_text(encoding="utf-8", errors="ignore")
    hikari_timeouts = java_log.count("SQLTransientConnectionException") + java_log.count("Connection is not available")

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "hikari_maximum_pool_size": 10,
            "hikari_connection_timeout_ms": 5000,
            "concurrency": concurrency,
            "mock_llm_stream_duration_ms": 2500,
            "mock_llm_delta_chunks": 25,
            "sampler_interval_ms": 30,
        },
        "requests": {
            "total": concurrency,
            "succeeded": len(ok_results),
            "failed": concurrency - len(ok_results),
            "success_rate": round(len(ok_results) / concurrency, 4),
            "wall_time_ms": round(wall_ms, 2),
            "ttft_ms": {"p50": percentile(ttfts, 50), "p95": percentile(ttfts, 95), "max": round(max(ttfts), 2) if ttfts else 0},
            "total_duration_ms": {"p50": percentile(totals, 50), "p95": percentile(totals, 95), "max": round(max(totals), 2) if totals else 0},
        },
        "hikari_pg_stat_activity": {
            "samples_collected": len(samples),
            "peak_total_jdbc_conns": peak_total,
            "peak_active_conns": peak_active,
            "peak_idle_in_tx_conns": peak_idle_in_tx,
            "peak_busy_conns": peak_busy,
            "avg_busy_conns": avg_busy,
            "zero_busy_sample_ratio": zero_busy_ratio,
            "hikari_connection_timeouts": hikari_timeouts,
        },
        "baseline_contrast_note": (
            "In a traditional single-transaction SSE design holding 1 DB connection for the entire 2.5s stream, "
            "50 concurrent streams on a 10-connection pool require 5 sequential waves (~12.5s total); "
            "requests in waves 3-5 wait >= 5.0s and hit HikariCP connection-timeout=5000ms."
        ),
        "sample_failures": [r for r in results if not r["ok"]][:5],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    out_path = ROOT / "benchmarks" / "results" / "bench_sse_pool.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


async def run_experiment_c(client: httpx.AsyncClient, headers: dict[str, str], user_id: int, kb_id: int) -> dict:
    print("\n=== Experiment C: High-Concurrency Two-Phase Confirmation Idempotency & REST Race ===")
    rounds_pure = 10
    rounds_mixed = 10

    def prep_failed_doc_and_action(tag: str) -> tuple[int, str, int]:
        doc_id = int(psql(
            f"INSERT INTO documents (knowledge_base_id, filename, storage_key, file_type, file_size, status, error_message, chunk_count) "
            f"VALUES ({kb_id}, '{tag}.txt', 'bench/{tag}.txt', 'txt', 128, 'failed', 'simulated error', 0) RETURNING id;"
        ))
        run_id = int(psql(
            f"INSERT INTO agent_runs (user_id, status, question, model, steps, llm_calls) "
            f"VALUES ({user_id}, 'succeeded', 'retry {tag}', 'bench', 1, 1) RETURNING id;"
        ))
        token = uuid.uuid4().hex
        action_id = int(psql(
            f"INSERT INTO agent_pending_actions (action_token, user_id, agent_run_id, tool_name, resource_type, resource_id, status, expires_at) "
            f"VALUES ('{token}', {user_id}, {run_id}, 'retry_failed_document', 'document', {doc_id}, 'pending', NOW() + interval '10 minutes') RETURNING id;"
        ))
        return doc_id, token, action_id

    async def hit_confirm(token: str) -> dict:
        t0 = time.perf_counter()
        r = await client.post(f"{JAVA_BASE}/agent/actions/{token}/confirm", headers=headers)
        dt = (time.perf_counter() - t0) * 1000.0
        body = {}
        try:
            body = r.json()
        except Exception:
            pass
        return {"kind": "confirm", "status": r.status_code, "replayed": body.get("replayed"), "latency_ms": dt}

    async def hit_rest_retry(doc_id: int) -> dict:
        t0 = time.perf_counter()
        r = await client.post(f"{JAVA_BASE}/documents/{doc_id}/retry", headers=headers)
        dt = (time.perf_counter() - t0) * 1000.0
        return {"kind": "rest_retry", "status": r.status_code, "replayed": None, "latency_ms": dt}

    # Suite 1: 10 rounds x 50 concurrent POST /confirm
    pure_rounds = []
    pure_lats = []
    pure_statuses: collections.Counter = collections.Counter()
    for i in range(rounds_pure):
        rcli(1, "DEL", "celery")
        doc_id, token, action_id = prep_failed_doc_and_action(f"pure-{i}")
        res = await asyncio.gather(*[hit_confirm(token) for _ in range(50)])
        celery_enqueued = int(rcli(1, "LLEN", "celery") or "0")
        audit_cnt = int(psql(f"SELECT count(*) FROM audit_logs WHERE resource_type='document' AND resource_id={doc_id};"))
        first_exec = sum(1 for x in res if x["status"] == 200 and x["replayed"] is False)
        replayed_cnt = sum(1 for x in res if x["status"] == 200 and x["replayed"] is True)
        for x in res:
            pure_statuses[str(x["status"])] += 1
            pure_lats.append(x["latency_ms"])
        pure_rounds.append({
            "round": i + 1,
            "doc_id": doc_id,
            "replayed_false": first_exec,
            "replayed_true": replayed_cnt,
            "celery_enqueued": celery_enqueued,
            "audit_logs": audit_cnt,
            "ok": first_exec == 1 and replayed_cnt == 49 and celery_enqueued == 1 and audit_cnt == 1,
        })

    # Suite 2: 10 rounds x (40 concurrent POST /confirm + 10 concurrent POST /documents/{id}/retry)
    mixed_rounds = []
    mixed_lats = []
    mixed_confirm_statuses: collections.Counter = collections.Counter()
    mixed_rest_statuses: collections.Counter = collections.Counter()
    for i in range(rounds_mixed):
        rcli(1, "DEL", "celery")
        doc_id, token, action_id = prep_failed_doc_and_action(f"mixed-{i}")
        tasks = [hit_confirm(token) for _ in range(40)] + [hit_rest_retry(doc_id) for _ in range(10)]
        res = await asyncio.gather(*tasks)
        celery_enqueued = int(rcli(1, "LLEN", "celery") or "0")
        audit_cnt = int(psql(f"SELECT count(*) FROM audit_logs WHERE resource_type='document' AND resource_id={doc_id};"))

        c_first = sum(1 for x in res if x["kind"] == "confirm" and x["status"] == 200 and x["replayed"] is False)
        c_replay = sum(1 for x in res if x["kind"] == "confirm" and x["status"] == 200 and x["replayed"] is True)
        r_win = sum(1 for x in res if x["kind"] == "rest_retry" and x["status"] in (200, 202))
        for x in res:
            mixed_lats.append(x["latency_ms"])
            if x["kind"] == "confirm":
                mixed_confirm_statuses[str(x["status"])] += 1
            else:
                mixed_rest_statuses[str(x["status"])] += 1

        # Strictly 1 total winner across confirm + REST retry; audit_logs == 1 iff confirm won
        winner = "confirm" if c_first == 1 else ("rest_retry" if r_win == 1 else "invalid")
        ok = (
            (c_first + r_win == 1)
            and celery_enqueued == 1
            and (audit_cnt == 1 if c_first == 1 else audit_cnt == 0)
            and all(x["status"] < 500 for x in res)
        )
        mixed_rounds.append({
            "round": i + 1,
            "doc_id": doc_id,
            "winner": winner,
            "confirm_replayed_false": c_first,
            "confirm_replayed_true": c_replay,
            "rest_retry_wins": r_win,
            "celery_enqueued": celery_enqueued,
            "audit_logs": audit_cnt,
            "ok": ok,
        })

    java_log = (ROOT / "benchmarks" / "results" / "logs" / "java_biz.log").read_text(encoding="utf-8", errors="ignore")
    deadlocks = java_log.lower().count("deadlock detected")
    err_500 = pure_statuses.get("500", 0) + mixed_confirm_statuses.get("500", 0) + mixed_rest_statuses.get("500", 0)

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pure_confirm_50x10": {
            "rounds": rounds_pure,
            "concurrency_per_round": 50,
            "total_requests": rounds_pure * 50,
            "rounds_passed": sum(1 for r in pure_rounds if r["ok"]),
            "status_counts": dict(pure_statuses),
            "total_replayed_false": sum(r["replayed_false"] for r in pure_rounds),
            "total_replayed_true": sum(r["replayed_true"] for r in pure_rounds),
            "total_celery_enqueued": sum(r["celery_enqueued"] for r in pure_rounds),
            "total_audit_logs": sum(r["audit_logs"] for r in pure_rounds),
            "latency_ms": {"p50": percentile(pure_lats, 50), "p95": percentile(pure_lats, 95), "p99": percentile(pure_lats, 99)},
            "per_round": pure_rounds,
        },
        "mixed_race_40confirm_10rest_x10": {
            "rounds": rounds_mixed,
            "concurrency_per_round": 50,
            "total_requests": rounds_mixed * 50,
            "rounds_passed": sum(1 for r in mixed_rounds if r["ok"]),
            "confirm_status_counts": dict(mixed_confirm_statuses),
            "rest_retry_status_counts": dict(mixed_rest_statuses),
            "confirm_won_rounds": sum(1 for r in mixed_rounds if r["winner"] == "confirm"),
            "rest_won_rounds": sum(1 for r in mixed_rounds if r["winner"] == "rest_retry"),
            "total_celery_enqueued": sum(r["celery_enqueued"] for r in mixed_rounds),
            "total_audit_logs": sum(r["audit_logs"] for r in mixed_rounds),
            "latency_ms": {"p50": percentile(mixed_lats, 50), "p95": percentile(mixed_lats, 95), "p99": percentile(mixed_lats, 99)},
            "per_round": mixed_rounds,
        },
        "overall": {
            "total_requests": (rounds_pure + rounds_mixed) * 50,
            "http_500_count": err_500,
            "pg_deadlock_count": deadlocks,
            "all_rounds_strictly_idempotent": all(r["ok"] for r in pure_rounds) and all(r["ok"] for r in mixed_rounds),
        },
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "per_round"}, ensure_ascii=False, indent=2)[:2500])
    out_path = ROOT / "benchmarks" / "results" / "bench_confirm_idempotency.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


async def main() -> None:
    procs = start_services()
    try:
        await wait_http(f"http://127.0.0.1:{MOCK_LLM_PORT}/docs", 20.0)
        await wait_http(f"{PY_BASE}/health", 30.0)
        await wait_http("http://127.0.0.1:8080/health", 60.0)
        print("[Services] Mock LLM (18081), Python FastAPI (8000), Java Spring Boot (8080) are UP!")

        limits = httpx.Limits(max_connections=120, max_keepalive_connections=120)
        async with httpx.AsyncClient(timeout=60.0, limits=limits) as client:
            sfx = uuid.uuid4().hex[:8]
            email = f"bench-{sfx}@example.com"
            r = await client.post(f"{JAVA_BASE}/auth/register", json={"email": email, "password": "BenchPass!123", "name": "Bench"})
            assert r.status_code == 201, f"register failed: {r.status_code} {r.text}"
            r = await client.post(f"{JAVA_BASE}/auth/login", json={"email": email, "password": "BenchPass!123"})
            assert r.status_code == 200
            token = r.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}
            user_id = int(psql(f"SELECT id FROM users WHERE email='{email}';"))

            r = await client.post(f"{JAVA_BASE}/knowledge-bases", json={"name": f"bench-kb-{sfx}", "description": "bench"}, headers=headers)
            assert r.status_code == 201
            kb_id = r.json()["id"]

            # Seed 3 real chunks into this KB so Python RAG retrieval hits non-empty context and streams LLM
            doc_id = int(psql(
                f"INSERT INTO documents (knowledge_base_id, filename, storage_key, file_type, file_size, status, chunk_count) "
                f"VALUES ({kb_id}, 'sse_seed.txt', 'bench/sse_seed.txt', 'txt', 100, 'ready', 3) RETURNING id;"
            ))
            zero_vec = "[" + ",".join(["0.03125"] + ["0"] * 1023) + "]"
            for seq in range(3):
                psql(
                    f"INSERT INTO chunks (document_id, knowledge_base_id, seq, content, embedding, meta) "
                    f"VALUES ({doc_id}, {kb_id}, {seq}, '两段短事务 SSE 在大模型流式输出期间不持有数据库连接池连接，避免 HikariCP 耗尽。', "
                    f"CAST('{zero_vec}' AS vector(1024)), '{{}}'::jsonb);"
                )

            await run_experiment_a(client, headers, kb_id)
            await run_experiment_c(client, headers, user_id, kb_id)
    finally:
        stop_services(procs)
        print("[Services] Stopped Mock LLM, Python FastAPI, and Java Spring Boot cleanly.")


if __name__ == "__main__":
    asyncio.run(main())
