#!/usr/bin/env python3
"""P0-1 故障注入压测：对比「单节点无容错基线」与「熔断 + 退避重试 + 主备自动 Failover」。

拉起两个本地 Mock OpenAI 兼容上游（primary:18081 / fallback:18082），注入三类故障场景：
1. full_503_outage: 主节点 100% 503 宕机窗 + 恢复自愈验证；
2. storm_429_50pct: 主节点 50% 随机 429（带 Retry-After）限流风暴；
3. slow_hang_timeout: 主节点长尾延迟超时导致失败率飙升并触发熔断。

结果写入 benchmarks/results/bench_fault_injection.json。
"""
from __future__ import annotations

import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.services import llm_service  # noqa: E402

PRIMARY_PORT = 18081
FALLBACK_PORT = 18082
PRIMARY_URL = f"http://127.0.0.1:{PRIMARY_PORT}"
FALLBACK_URL = f"http://127.0.0.1:{FALLBACK_PORT}"


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return round(ordered[idx], 2)


async def _wait_ready(url: str, timeout_s: float = 15.0) -> None:
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
        while time.perf_counter() < deadline:
            try:
                resp = await client.get(f"{url}/_stats")
                if resp.status_code == 200:
                    return
            except Exception:  # noqa: BLE001
                pass
            await asyncio.sleep(0.15)
    raise RuntimeError(f"mock server {url} not ready within {timeout_s}s")


async def _set_fault(url: str, payload: dict) -> None:
    async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
        resp = await client.post(f"{url}/_fault", json=payload)
        resp.raise_for_status()


async def _get_stats(url: str) -> dict:
    async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
        resp = await client.get(f"{url}/_stats")
        resp.raise_for_status()
        return resp.json()


async def _run_batch(label: str, *, n: int, concurrency: int, resilient: bool) -> dict:
    llm_service.reset_circuit_breakers()
    settings.llm_mode = "api"
    settings.llm_base_url = f"{PRIMARY_URL}/v1"
    settings.llm_api_key = "sk-bench-primary"
    settings.llm_model = "primary-bench-model"
    if resilient:
        settings.llm_fallback_base_url = f"{FALLBACK_URL}/v1"
        settings.llm_fallback_api_key = "sk-bench-fallback"
        settings.llm_fallback_model = "fallback-bench-model"
        settings.llm_max_retries = 1
        settings.llm_base_backoff_seconds = 0.03
        settings.llm_max_backoff_seconds = 0.1
        settings.llm_max_retry_after_seconds = 0.1
        settings.llm_cb_window_size = 6
        settings.llm_cb_min_calls = 4
        settings.llm_cb_failure_threshold = 0.5
        settings.llm_cb_open_seconds = 1.5
        settings.llm_cb_half_open_calls = 2
    else:
        settings.llm_fallback_base_url = ""
        settings.llm_fallback_api_key = ""
        settings.llm_fallback_model = ""
        settings.llm_max_retries = 0
        settings.llm_cb_min_calls = 999999

    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    ok = 0
    failed = 0
    failovers = 0
    messages = [{"role": "user", "content": "请总结企业年假政策"}]

    async def one() -> None:
        nonlocal ok, failed, failovers
        async with sem:
            t0 = time.perf_counter()
            try:
                res = await llm_service.chat_with_meta(messages, tier="primary")
                ok += 1
                if res.fallback_used:
                    failovers += 1
            except Exception:  # noqa: BLE001
                failed += 1
            finally:
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    t_start = time.perf_counter()
    await asyncio.gather(*(one() for _ in range(n)))
    wall_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "label": label,
        "requests": n,
        "concurrency": concurrency,
        "succeeded": ok,
        "failed": failed,
        "availability_pct": round(ok * 100.0 / max(1, n), 2),
        "failover_count": failovers,
        "p50_ms": _pct(latencies_ms, 0.50),
        "p95_ms": _pct(latencies_ms, 0.95),
        "p99_ms": _pct(latencies_ms, 0.99),
        "mean_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "wall_ms": wall_ms,
        "circuit_states": llm_service.get_circuit_states(),
        "primary_upstream_stats": (await _get_stats(PRIMARY_URL))["stats"],
        "fallback_upstream_stats": (await _get_stats(FALLBACK_URL))["stats"],
    }


async def main() -> None:
    env_p = {
        **os.environ,
        "MOCK_LLM_NAME": "primary",
        "MOCK_LLM_NUM_CHUNKS": "4",
        "MOCK_LLM_CHUNK_INTERVAL_S": "0.01",
    }
    env_f = {
        **os.environ,
        "MOCK_LLM_NAME": "fallback",
        "MOCK_LLM_NUM_CHUNKS": "4",
        "MOCK_LLM_CHUNK_INTERVAL_S": "0.01",
    }
    p_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "benchmarks.mock_llm_server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PRIMARY_PORT),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        env=env_p,
    )
    f_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "benchmarks.mock_llm_server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(FALLBACK_PORT),
            "--log-level",
            "warning",
        ],
        cwd=str(ROOT),
        env=env_f,
    )
    try:
        await asyncio.gather(_wait_ready(PRIMARY_URL), _wait_ready(FALLBACK_URL))
        scenarios: dict[str, dict] = {}

        # Scenario 1: Primary 100% 503 outage
        await _set_fault(FALLBACK_URL, {"mode": "healthy", "delay_s": 0.01, "reset_stats": True})
        await _set_fault(PRIMARY_URL, {"mode": "error_503", "delay_s": 0.01, "reset_stats": True})
        base_503 = await _run_batch("baseline_no_failover", n=40, concurrency=8, resilient=False)
        await _set_fault(PRIMARY_URL, {"mode": "error_503", "delay_s": 0.01, "reset_stats": True})
        await _set_fault(FALLBACK_URL, {"mode": "healthy", "delay_s": 0.01, "reset_stats": True})
        res_503 = await _run_batch("resilient_cb_failover", n=40, concurrency=8, resilient=True)

        # 验证主节点恢复后的半开探测自愈（不清空 breaker）
        await _set_fault(PRIMARY_URL, {"mode": "healthy", "delay_s": 0.01, "reset_stats": True})
        await asyncio.sleep(1.6)
        recovered_hits = 0
        for _ in range(4):
            r = await llm_service.chat_with_meta([{"role": "user", "content": "probe"}], tier="primary")
            if r.target == "primary":
                recovered_hits += 1
        res_503["recovery_probe"] = {
            "recovered_primary_hits": recovered_hits,
            "post_recovery_circuit_states": llm_service.get_circuit_states(),
        }
        scenarios["full_503_outage"] = {"baseline": base_503, "resilient": res_503}

        # Scenario 2: Primary 50% intermittent 429 storm with Retry-After=0.04s
        await _set_fault(
            PRIMARY_URL,
            {"mode": "intermittent", "error_rate": 0.5, "error_status": 429, "retry_after_s": 0.04, "reset_stats": True},
        )
        await _set_fault(FALLBACK_URL, {"mode": "healthy", "delay_s": 0.01, "reset_stats": True})
        base_429 = await _run_batch("baseline_no_retry", n=40, concurrency=8, resilient=False)
        await _set_fault(
            PRIMARY_URL,
            {"mode": "intermittent", "error_rate": 0.5, "error_status": 429, "retry_after_s": 0.04, "reset_stats": True},
        )
        await _set_fault(FALLBACK_URL, {"mode": "healthy", "delay_s": 0.01, "reset_stats": True})
        res_429 = await _run_batch("resilient_retry_failover", n=40, concurrency=8, resilient=True)
        scenarios["storm_429_50pct"] = {"baseline": base_429, "resilient": res_429}

        # Scenario 3: Primary slow latency timeout (0.4s client timeout vs 1.0s upstream hang)
        old_timeout = llm_service._TIMEOUT
        llm_service._TIMEOUT = httpx.Timeout(connect=1.0, read=0.25, write=1.0, pool=1.0)
        try:
            await _set_fault(PRIMARY_URL, {"mode": "healthy", "delay_s": 0.5, "reset_stats": True})
            await _set_fault(FALLBACK_URL, {"mode": "healthy", "delay_s": 0.01, "reset_stats": True})
            base_to = await _run_batch("baseline_hang_timeout", n=20, concurrency=4, resilient=False)
            await _set_fault(PRIMARY_URL, {"mode": "healthy", "delay_s": 0.5, "reset_stats": True})
            await _set_fault(FALLBACK_URL, {"mode": "healthy", "delay_s": 0.01, "reset_stats": True})
            res_to = await _run_batch("resilient_hang_cb_failover", n=20, concurrency=4, resilient=True)
            scenarios["slow_hang_timeout"] = {"baseline": base_to, "resilient": res_to}
        finally:
            llm_service._TIMEOUT = old_timeout

        out_path = ROOT / "benchmarks" / "results" / "bench_fault_injection.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "scenarios": scenarios}
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    finally:
        for proc in (p_proc, f_proc):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    asyncio.run(main())
