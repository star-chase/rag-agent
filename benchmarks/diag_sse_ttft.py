#!/usr/bin/env python3
"""SSE TTFT diagnosis: same stack as run_backend_sse_and_confirm_bench.py, plus
- direct calls to Python /internal/v1/rag/ask-stream and to the mock LLM (bypass Java)
- 1 / 10 / 50 concurrency
- per-process CPU sampling, PG connection counts for the Python (asyncpg) side
- optional py-spy dump of the Python process during the 50-concurrency run
Usage: diag_sse_ttft.py <label> [--workers N] [--pyspy] [--mock-workers N]
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import run_backend_sse_and_confirm_bench as base  # noqa: E402

LABEL = sys.argv[1]
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 1
MOCK_WORKERS = int(sys.argv[sys.argv.index("--mock-workers") + 1]) if "--mock-workers" in sys.argv else 1
PYSPY = "--pyspy" in sys.argv
CONCS = [int(x) for x in sys.argv[sys.argv.index("--concs") + 1].split(",")] if "--concs" in sys.argv else [1, 10, 50]
LOG_DIR = ROOT / "benchmarks" / "results" / "logs"
OUT = ROOT / "benchmarks" / "results" / f"diag_sse_ttft_{LABEL}.json"
PYSPY_BIN = str(Path(sys.executable).parent / "py-spy")


def start_services():
    procs = []
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    p_llm = subprocess.Popen(
        [base.VENV_UVICORN, "mock_llm_server:app", "--host", "127.0.0.1", "--port", str(base.MOCK_LLM_PORT),
         "--log-level", "warning", "--workers", str(MOCK_WORKERS)],
        cwd=str(ROOT / "benchmarks"), stdout=open(LOG_DIR / f"mock_llm_{LABEL}.log", "w"), stderr=subprocess.STDOUT)
    procs.append(p_llm)
    py_env = {
        **os.environ, "ENV": "dev", "DEBUG": "false",
        "DATABASE_URL": f"postgresql+asyncpg://rag:rag@127.0.0.1:5432/{base.DB_NAME}",
        "REDIS_URL": "redis://127.0.0.1:6379/0", "CELERY_BROKER_URL": "redis://127.0.0.1:6379/1",
        "CELERY_RESULT_BACKEND": "redis://127.0.0.1:6379/2", "CELERY_TASK_ALWAYS_EAGER": "false",
        "LLM_MODE": "api", "LLM_BASE_URL": f"http://127.0.0.1:{base.MOCK_LLM_PORT}/v1", "LLM_API_KEY": "bench-mock-key",
        "LLM_MODEL": "mock-bench-llm", "EMBEDDING_MODE": "fake", "RERANK_MODE": "rrf", "QUERY_REWRITE_ENABLED": "false",
        "INTERNAL_API_TOKEN": base.INTERNAL_TOKEN, "JWT_SECRET": base.JWT_SECRET, "RATE_LIMIT_PER_MINUTE": "10000",
    }
    if "--old-pool" in sys.argv:
        py_env.update({"DB_POOL_SIZE": "10", "DB_MAX_OVERFLOW": "20", "DB_WARM_JIEBA_ON_STARTUP": "false"})
    p_py = subprocess.Popen(
        [base.VENV_UVICORN, "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "warning",
         "--workers", str(WORKERS)],
        cwd=str(ROOT), env=py_env, stdout=open(LOG_DIR / f"python_ai_{LABEL}.log", "w"), stderr=subprocess.STDOUT)
    procs.append(p_py)
    java_env = {
        **os.environ, "JAVA_SERVER_PORT": "8080",
        "SPRING_DATASOURCE_URL": f"jdbc:postgresql://127.0.0.1:5432/{base.DB_NAME}",
        "SPRING_DATASOURCE_USERNAME": "rag", "SPRING_DATASOURCE_PASSWORD": "rag",
        "REDIS_URL": "redis://127.0.0.1:6379/0", "ENV": "dev", "JWT_SECRET": base.JWT_SECRET,
        "INTERNAL_API_TOKEN": base.INTERNAL_TOKEN, "RAG_AI_BASE_URL": base.PY_BASE, "RATE_LIMIT_PER_MINUTE": "10000",
        "STORAGE_BACKEND": "local", "STORAGE_LOCAL_ROOT": str(ROOT / "uploads"),
    }
    p_java = subprocess.Popen(
        ["java", "-Xms256m", "-Xmx512m", "-jar", base.JAVA_JAR,
         "--spring.datasource.hikari.maximum-pool-size=10", "--spring.datasource.hikari.minimum-idle=2",
         "--spring.datasource.hikari.connection-timeout=5000"],
        cwd=str(ROOT), env=java_env, stdout=open(LOG_DIR / f"java_biz_{LABEL}.log", "w"), stderr=subprocess.STDOUT)
    procs.append(p_java)
    return procs, {"mock": p_llm.pid, "python": p_py.pid, "java": p_java.pid}


def proc_tree_pids(root_pid: int) -> list[int]:
    pids = [root_pid]
    try:
        out = subprocess.run(["ps", "-o", "pid=", "--ppid", str(root_pid)], capture_output=True, text=True).stdout
        pids += [int(x) for x in out.split()]
    except Exception:
        pass
    return pids


def cpu_ticks(pid: int) -> int:
    total = 0
    for p in proc_tree_pids(pid):
        try:
            parts = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
            total += int(parts[11]) + int(parts[12])
        except Exception:
            pass
    return total


CLK = os.sysconf("SC_CLK_TCK")


async def run_case(client, name, make_request, concurrency, pids, pyspy=False):
    samples = []
    stop = asyncio.Event()

    async def sampler():
        sql = ("SELECT count(*) FILTER (WHERE application_name LIKE '%PostgreSQL JDBC%'), "
               "count(*) FILTER (WHERE application_name NOT LIKE '%PostgreSQL JDBC%' AND usename='rag'), "
               "count(*) FILTER (WHERE application_name NOT LIKE '%PostgreSQL JDBC%' AND usename='rag' AND state='active') "
               f"FROM pg_stat_activity WHERE datname='{base.DB_NAME}' AND pid <> pg_backend_pid();")
        while not stop.is_set():
            out = await asyncio.to_thread(base.psql, sql)
            parts = out.split("|")
            if len(parts) == 3:
                samples.append(tuple(int(x) for x in parts))
            await asyncio.sleep(0.05)

    async def one(i):
        t0 = time.perf_counter()
        ttft = None
        deltas = 0
        done = False
        status = 0
        err = None
        try:
            async with make_request(i) as resp:
                status = resp.status_code
                if status != 200:
                    err = (await resp.aread()).decode("utf-8", "ignore")[:200]
                else:
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        try:
                            evt = json.loads(raw)
                        except Exception:
                            continue
                        if name.startswith("mock"):
                            if evt.get("choices", [{}])[0].get("delta", {}).get("content"):
                                deltas += 1
                                if ttft is None:
                                    ttft = (time.perf_counter() - t0) * 1000
                            if evt.get("choices", [{}])[0].get("finish_reason") == "stop":
                                done = True
                        else:
                            if evt.get("type") == "delta":
                                deltas += 1
                                if ttft is None:
                                    ttft = (time.perf_counter() - t0) * 1000
                            elif evt.get("type") == "done":
                                done = True
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        return {"ok": status == 200 and done and deltas >= 20, "status": status, "deltas": deltas,
                "ttft_ms": ttft, "total_ms": (time.perf_counter() - t0) * 1000, "err": err}

    c0 = {k: cpu_ticks(v) for k, v in pids.items()}
    t_start = time.perf_counter()
    st = asyncio.create_task(sampler())
    spy_out = None
    if pyspy and os.path.exists(PYSPY_BIN):
        spy_path = LOG_DIR / f"pyspy_{LABEL}_{name}.txt"
        spy = await asyncio.create_subprocess_exec(PYSPY_BIN, "dump", "--pid", str(pids["python"]),
                                                   stdout=open(spy_path, "w"), stderr=subprocess.STDOUT)
    results = await asyncio.gather(*[one(i) for i in range(concurrency)])
    wall = (time.perf_counter() - t_start) * 1000
    c1 = {k: cpu_ticks(v) for k, v in pids.items()}
    stop.set()
    await st
    ok = [r for r in results if r["ok"]]
    tt = [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]
    tot = [r["total_ms"] for r in ok]
    pct = base.percentile
    summary = {
        "case": name, "concurrency": concurrency, "succeeded": len(ok), "failed": concurrency - len(ok),
        "wall_time_ms": round(wall, 2),
        "ttft_ms": {"p50": pct(tt, 50), "p95": pct(tt, 95), "p99": pct(tt, 99), "min": round(min(tt), 2) if tt else None, "max": round(max(tt), 2) if tt else None},
        "ttft_ms_all_sorted": sorted(round(x, 1) for x in tt),
        "total_ms": {"p50": pct(tot, 50), "p95": pct(tot, 95), "p99": pct(tot, 99)},
        "cpu_seconds": {k: round((c1[k] - c0[k]) / CLK, 2) for k in c0},
        "cpu_percent_of_one_core": {k: round((c1[k] - c0[k]) / CLK / (wall / 1000) * 100, 1) for k in c0},
        "pg_conns": {
            "peak_java_jdbc": max((s[0] for s in samples), default=0),
            "peak_python_asyncpg": max((s[1] for s in samples), default=0),
            "peak_python_asyncpg_active": max((s[2] for s in samples), default=0),
        },
        "errors": [r["err"] for r in results if not r["ok"]][:5],
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "ttft_ms_all_sorted"}, ensure_ascii=False), flush=True)
    return summary


async def main():
    procs, pids = start_services()
    out = {"label": LABEL, "python_uvicorn_workers": WORKERS, "mock_uvicorn_workers": MOCK_WORKERS,
           "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "cases": []}
    try:
        await base.wait_http(f"http://127.0.0.1:{base.MOCK_LLM_PORT}/docs", 20)
        await base.wait_http(f"{base.PY_BASE}/health", 30)
        await base.wait_http("http://127.0.0.1:8080/health", 60)
        # worker count evidence
        ps = subprocess.run(["ps", "-o", "pid=,ppid=,args=", "--ppid", str(pids["python"])], capture_output=True, text=True).stdout
        out["python_child_processes"] = ps.strip().splitlines()
        limits = httpx.Limits(max_connections=200, max_keepalive_connections=200)
        async with httpx.AsyncClient(timeout=120.0, limits=limits) as client:
            sfx = uuid.uuid4().hex[:8]
            email = f"bench-{sfx}@example.com"
            r = await client.post(f"{base.JAVA_BASE}/auth/register", json={"email": email, "password": "BenchPass!123", "name": "Bench"})
            assert r.status_code == 201, r.text
            r = await client.post(f"{base.JAVA_BASE}/auth/login", json={"email": email, "password": "BenchPass!123"})
            headers = {"Authorization": f"Bearer {r.json()['access_token']}"}
            r = await client.post(f"{base.JAVA_BASE}/knowledge-bases", json={"name": f"bench-kb-{sfx}", "description": "bench"}, headers=headers)
            kb_id = r.json()["id"]
            user_id = int(base.psql(f"SELECT id FROM users WHERE email='{email}';"))
            doc_id = int(base.psql(
                f"INSERT INTO documents (knowledge_base_id, filename, storage_key, file_type, file_size, status, chunk_count) "
                f"VALUES ({kb_id}, 'sse_seed.txt', 'bench/sse_seed.txt', 'txt', 100, 'ready', 3) RETURNING id;"))
            zero_vec = "[" + ",".join(["0.03125"] + ["0"] * 1023) + "]"
            for seq in range(3):
                base.psql(
                    f"INSERT INTO chunks (document_id, knowledge_base_id, seq, content, embedding, meta) "
                    f"VALUES ({doc_id}, {kb_id}, {seq}, '两段短事务 SSE 在大模型流式输出期间不持有数据库连接池连接，避免 HikariCP 耗尽。', "
                    f"CAST('{zero_vec}' AS vector(1024)), '{{}}'::jsonb);")
            out["kb_id"] = kb_id
            max_c = max(CONCS)
            conv_ids = []
            for i in range(max_c):
                r = await client.post(f"{base.JAVA_BASE}/conversations", json={"title": f"sse-bench-{i}", "knowledge_base_id": kb_id}, headers=headers)
                assert r.status_code == 201, r.text
                conv_ids.append(r.json()["id"])

            def java_req(i):
                return client.stream("POST", f"{base.JAVA_BASE}/conversations/{conv_ids[i]}/ask-stream",
                                     json={"question": f"{uuid.uuid4().hex} 并发流式压测问题 #{i}：请说明数据库连接池如何不被长流占满？"}, headers=headers)

            def py_req(i):
                return client.stream("POST", f"{base.PY_BASE}/internal/v1/rag/ask-stream",
                                     json={"kb_id": kb_id, "user_id": user_id,
                                           "question": f"并发流式压测问题 #{i}：请说明数据库连接池如何不被长流占满？", "history": []},
                                     headers={"X-Internal-Token": base.INTERNAL_TOKEN})

            def mock_req(i):
                return client.stream("POST", f"http://127.0.0.1:{base.MOCK_LLM_PORT}/v1/chat/completions",
                                     json={"model": "mock-bench-llm", "messages": [{"role": "user", "content": f"q{i}"}], "stream": True})

            # warmup
            await run_case(client, "java_e2e_warmup", java_req, 1, pids)
            await run_case(client, "python_direct_warmup", py_req, 1, pids)
            for c in CONCS:
                out["cases"].append(await run_case(client, "mock_direct", mock_req, c, pids))
            for c in CONCS:
                out["cases"].append(await run_case(client, "python_direct", py_req, c, pids))
            for c in CONCS:
                out["cases"].append(await run_case(client, "java_e2e", java_req, c, pids, pyspy=(PYSPY and c == 50)))
    finally:
        base.stop_services(procs)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Saved]", OUT)


if __name__ == "__main__":
    asyncio.run(main())
