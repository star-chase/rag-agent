#!/usr/bin/env python3
"""Dimensions 3 & 4: Correctness, Reliability (Chaos) & Multi-Instance Horizontal Scalability.

Tests all 3 pillars against REAL PostgreSQL 16, REAL Redis 7, REAL Java Spring Boot JARs,
REAL Python FastAPI, and REAL Volcengine Ark Agent Plan models:

Part 1 - Correctness Invariants:
  1A. Unified Token Budget Ledger Reconciliation (Redis hot counter vs /budget/me vs PG16 SQL)
  1B. Dual-Layer Ingest Idempotency (5x Redis event_key dedup + 3x DB atomic claim without Redis)
  1C. Full Trace + Feedback + evals/export_badcases.py JSONL PII-redacted export loop

Part 2 - Reliability & Chaos Engineering:
  2A. Live Circuit Breaker + Real Failover to doubao-seed-2.1-lite + Half-Open Auto-Recovery to kimi-k3.1-pro
  2B. Outbox Downstream Outage Recovery (backoff retry -> auto recover when Python returns)
  2C. Outbox Stale-Lock Crash Recovery (reclaiming expired 'processing' lock)
  2D. Outbox DLQ Terminal Compensation (exhausted retries -> status='dead' + documents.status='failed')

Part 3 - Horizontal Scalability (3 Live Java Instances Sharing PG16 + Redis 7):
  3A. 1-Instance vs 3-Instance Outbox SKIP LOCKED Competition (60 / 120 events: 0 duplicates, speedup)
  3B. Cross-Node Distributed Rate-Limiting (Redis ZSET+Lua across 3 Java nodes)
  3C. Cross-Node Shared Token Budget Synchronization across 3 Java nodes
  3D. Prometheus Metrics Completeness (/actuator/prometheus & Python /metrics)

Outputs:
- benchmarks/results/eval-20270102/eval_3_reliability_scale.json
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import redis
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks._eval_stack import (  # noqa: E402
    PYTHON_GPU_BIN,
    RESULTS_DIR,
    ask_stream_sse,
    auth_headers,
    base_runtime_env,
    load_dotenv,
    new_local_client,
    parse_prometheus_metric,
    psql_query,
    register_and_login,
    reset_postgres_and_redis,
    start_java_api,
    start_python_ai,
    upload_and_wait_ready,
)

GOLDEN_CORPUS = ROOT / "evals" / "golden" / "corpus"


class EmbeddedHttpServer:
    """Runs a lightweight FastAPI server in a background daemon thread for proxies/sinks."""

    def __init__(self, app: FastAPI, port: int) -> None:
        self.port = port
        self._config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        self._server = uvicorn.Server(self._config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    async def start(self) -> None:
        self._thread.start()
        deadline = time.perf_counter() + 10.0
        while not self._server.started and time.perf_counter() < deadline:
            await asyncio.sleep(0.05)

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)


def build_fault_proxy(real_upstream_base: str) -> tuple[FastAPI, dict[str, Any]]:
    """Reverse proxy to real Volcengine Ark with toggleable 503 fault injection."""
    state: dict[str, Any] = {"fail_mode": False, "total_hits": 0, "fault_hits": 0, "forwarded_ok": 0}
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def proxy_chat(request: Request):
        state["total_hits"] += 1
        if state["fail_mode"]:
            state["fault_hits"] += 1
            return JSONResponse({"error": {"type": "injected_outage", "message": "simulated primary 503"}}, status_code=503)

        body = await request.body()
        headers = {
            "Authorization": request.headers.get("authorization", ""),
            "Content-Type": "application/json",
        }
        parsed = json.loads(body.decode("utf-8"))
        is_stream = bool(parsed.get("stream", False))
        target = f"{real_upstream_base.rstrip('/')}/chat/completions"

        if not is_stream:
            async with httpx.AsyncClient(timeout=90.0, trust_env=False) as c:
                r = await c.post(target, content=body, headers=headers)
                if r.status_code == 200:
                    state["forwarded_ok"] += 1
                return JSONResponse(content=r.json(), status_code=r.status_code)

        async def gen():
            for attempt in range(3):
                try:
                    async with httpx.AsyncClient(timeout=90.0, trust_env=False) as c:
                        async with c.stream("POST", target, content=body, headers=headers) as r:
                            if r.status_code == 200:
                                state["forwarded_ok"] += 1
                            async for chunk in r.aiter_bytes():
                                yield chunk
                            return
                except httpx.ConnectError:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.5)

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/internal/v1/rag/contextualize")
    async def contextualize(request: Request):
        body = await request.json()
        return {"standalone_question": body.get("question", ""), "is_follow_up": False}

    @app.post("/internal/v1/rag/ask")
    async def rag_ask(request: Request):
        return {
            "answer": "根据制度，年假为10天[1]。",
            "sources": [{"chunk_id": 1, "document_id": 1, "filename": "leave-policy.md", "snippet": "年假10天"}],
            "refused": False,
            "model": "mock-scale-llm",
            "model_target": "primary",
            "fallback_used": False,
            "rerank_fallback": False,
            "usage": {"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100},
            "timings_ms": {"retrieval_ms": 5, "rerank_ms": 2, "total_ms": 15},
        }

    return app, state


def build_ingest_sink(delay_s: float = 0.03) -> tuple[FastAPI, dict[str, Any]]:
    """Fast ingest sink recording every delivered Outbox event_key for multi-instance SKIP LOCKED proof."""
    state: dict[str, Any] = {"deliveries": [], "lock": threading.Lock()}
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/internal/v1/ingest/documents/{doc_id}")
    async def ingest(doc_id: int, request: Request):
        body = await request.json()
        await asyncio.sleep(delay_s)
        ev_key = body.get("event_key")
        with state["lock"]:
            state["deliveries"].append({
                "event_key": ev_key,
                "document_id": doc_id,
                "ts": time.perf_counter(),
                "request_id": request.headers.get("x-request-id"),
            })
        return {"document_id": doc_id, "mode": "async", "status": "queued", "task_id": "sink-ok", "chunk_count": 0}

    @app.post("/internal/v1/rag/contextualize")
    async def contextualize(request: Request):
        body = await request.json()
        return {"standalone_question": body.get("question", ""), "is_follow_up": False}

    @app.post("/internal/v1/rag/ask")
    async def rag_ask(request: Request):
        return {
            "answer": "根据制度，年假为10天[1]。",
            "sources": [{"chunk_id": 1, "document_id": 1, "filename": "leave-policy.md", "snippet": "年假10天"}],
            "refused": False,
            "model": "mock-scale-llm",
            "model_target": "primary",
            "fallback_used": False,
            "rerank_fallback": False,
            "usage": {"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100},
            "timings_ms": {"retrieval_ms": 5, "rerank_ms": 2, "total_ms": 15},
        }

    return app, state


async def run_part1_correctness_and_part2_live_chaos() -> tuple[dict[str, Any], dict[str, Any]]:
    reset_postgres_and_redis("rag_agent")
    dotenv = load_dotenv()
    internal_token = dotenv["INTERNAL_API_TOKEN"]

    proxy_app, proxy_state = build_fault_proxy("https://ark.cn-beijing.volces.com/api/plan/v3")
    proxy_srv = EmbeddedHttpServer(proxy_app, 18290)
    await proxy_srv.start()

    py_proc = None
    java_proc = None
    try:
        py_proc = await start_python_ai(
            port=18003,
            name="eval3-py",
            env_overrides={
                "EMBEDDING_MODE": "real",
                "LLM_MODE": "api",
                "LLM_BASE_URL": "http://127.0.0.1:18290/v1",
                "LLM_MODEL": "kimi-k3.1-pro",
                "LLM_TEMPERATURE": "1.0",
                "LLM_FALLBACK_BASE_URL": "https://ark.cn-beijing.volces.com/api/plan/v3",
                "LLM_FALLBACK_MODEL": "doubao-seed-2.1-lite",
                "LLM_MAX_RETRIES": "0",
                "LLM_CB_WINDOW_SIZE": "6",
                "LLM_CB_MIN_CALLS": "3",
                "LLM_CB_FAILURE_THRESHOLD": "0.5",
                "LLM_CB_OPEN_SECONDS": "30.0",
                "RERANK_MODE": "cross_encoder",
                "RERANK_PROVIDER": "local",
                "RERANK_LOCAL_MODEL": "BAAI/bge-reranker-v2-m3-fp16",
                "RERANK_LOCAL_PROVIDERS": "CUDAExecutionProvider,CPUExecutionProvider",
                "QUERY_REWRITE_ENABLED": "false",
                "CELERY_TASK_ALWAYS_EAGER": "true",
            },
        )
        java_proc = await start_java_api(
            port=18083,
            python_port=18003,
            name="eval3-java",
            env_overrides={
                "RATE_LIMIT_PER_MINUTE": "300",
                "QA_CACHE_TTL_SECONDS": "0",
                "DAILY_TOKEN_LIMIT": "100000",
                "OUTBOX_POLL_INTERVAL_MS": "500",
                "OUTBOX_BASE_BACKOFF_SECONDS": "2",
                "OUTBOX_STALE_LOCK_SECONDS": "2",
                "OUTBOX_MAX_ATTEMPTS": "5",
                "AGENT_LLM_BASE_URL": "http://127.0.0.1:18290/v1",
                "AGENT_LLM_MODEL": "kimi-k3.1-pro",
                "AGENT_LLM_TEMPERATURE": "1.0",
                "AGENT_LLM_MAX_RETRIES": "0",
                "AGENT_LLM_CB_MIN_CALLS": "3",
                "AGENT_LLM_CB_WAIT_OPEN_SECONDS": "30",
            },
        )

        base = "http://127.0.0.1:18083"
        py_base = "http://127.0.0.1:18003"
        async with new_local_client(timeout_s=150.0) as client:
            token, user_id = await register_and_login(client, base, "rel3@company.test", name="Rel3User")
            kb_id = (
                await client.post(
                    f"{base}/api/v1/knowledge-bases",
                    headers=auth_headers(token),
                    json={"name": "Reliability KB"},
                )
            ).json()["id"]

            doc_st = await upload_and_wait_ready(
                client, base, token, kb_id, "leave-policy.md", (GOLDEN_CORPUS / "leave-policy.md").read_bytes()
            )
            doc_id = doc_st["id"]
            assert doc_st["status"] == "ready"
            initial_chunks = int(psql_query(f"SELECT count(*) FROM chunks WHERE document_id = {doc_id};"))

            # ===== 1B: Dual-Layer Ingest Idempotency =====
            print("[eval-3] 1B: Testing dual-layer ingest idempotency (Redis dedup + DB atomic claim)...", flush=True)
            dup_key = f"idem-test-{uuid.uuid4().hex[:12]}"
            redis_dedup_results = []
            for i in range(5):
                r = await client.post(
                    f"{py_base}/internal/v1/ingest/documents/{doc_id}",
                    headers={"X-Internal-Token": internal_token, "X-Request-Id": f"idem-r-{i}"},
                    json={"user_id": user_id, "sync": False, "event_key": dup_key},
                )
                redis_dedup_results.append({"attempt": i + 1, "status": r.status_code, "body": r.json()})
            chunks_after_redis_replay = int(psql_query(f"SELECT count(*) FROM chunks WHERE document_id = {doc_id};"))

            # Bypass Redis dedup by using sync=True + brand-new event_keys while doc is already 'ready' -> DB atomic claim blocks re-ingest
            db_claim_results = []
            for i in range(3):
                r = await client.post(
                    f"{py_base}/internal/v1/ingest/documents/{doc_id}",
                    headers={"X-Internal-Token": internal_token, "X-Request-Id": f"idem-db-{i}"},
                    json={"user_id": user_id, "sync": True, "event_key": f"fresh-key-{uuid.uuid4().hex[:10]}"},
                )
                db_claim_results.append({"attempt": i + 1, "status": r.status_code, "body": r.json()})
            chunks_after_db_replay = int(psql_query(f"SELECT count(*) FROM chunks WHERE document_id = {doc_id};"))

            idempotency_res = {
                "initial_chunks": initial_chunks,
                "chunks_after_5x_redis_replay": chunks_after_redis_replay,
                "chunks_after_3x_db_atomic_claim_replay": chunks_after_db_replay,
                "redis_dedup_flagged_4_of_5": sum(1 for x in redis_dedup_results if x["body"].get("status") == "already_queued") == 4,
                "redis_replay_statuses": [x["body"].get("status") for x in redis_dedup_results],
                "chunks_strictly_invariant": initial_chunks == chunks_after_redis_replay == chunks_after_db_replay,
            }

            # ===== 2A: Live Circuit Breaker + Real Failover to doubao-seed-2.1-lite + Half-Open Auto Recovery =====
            print("[eval-3] 2A: Live chaos failover (kimi-k3.1-pro -> 503 outage -> doubao-seed-2.1-lite -> auto-recover)...", flush=True)
            conv_id = (
                await client.post(
                    f"{base}/api/v1/conversations",
                    headers=auth_headers(token),
                    json={"knowledge_base_id": kb_id, "title": "chaos-conv"},
                )
            ).json()["id"]

            # Phase 1: Healthy Primary (kimi-k3.1-pro)
            req_h = f"chaos-healthy-{uuid.uuid4().hex[:8]}"
            r_h = await ask_stream_sse(client, base, token, conv_id, "公司年假有几天？请简短回答。", request_id=req_h)
            await asyncio.sleep(0.2)
            tr_h = (await client.get(f"{base}/api/v1/traces/{req_h}", headers=auth_headers(token))).json()

            # Phase 2: Flip proxy to 503 outage -> fire 5 sequential requests (first 3 trip CB, 4 & 5 short-circuit!)
            proxy_state["fail_mode"] = True
            hits_before_outage = proxy_state["total_hits"]
            outage_traces = []
            outage_qs = [
                "公司年假有多少天，可以结转吗？",
                "员工满一年后每年有多少天年假？",
                "未休完的年假最晚结转到几月几日？",
                "年假天数上限是多少天？",
                "公司年假政策中工龄增加后年假怎么涨？",
            ]
            for idx, oq in enumerate(outage_qs):
                rid = f"chaos-outage-{idx}-{uuid.uuid4().hex[:6]}"
                r_o = await ask_stream_sse(client, base, token, conv_id, oq, request_id=rid)
                await asyncio.sleep(0.15)
                tr_o = (await client.get(f"{base}/api/v1/traces/{rid}", headers=auth_headers(token))).json()
                outage_traces.append({
                    "idx": idx,
                    "http_status": r_o["status_code"],
                    "has_answer": bool(r_o.get("answer")),
                    "model": tr_o.get("model"),
                    "target": tr_o.get("model_target"),
                    "fallback_used": tr_o.get("fallback_used"),
                    "total_ms": r_o.get("total_ms"),
                })
            proxy_hits_during_outage = proxy_state["total_hits"] - hits_before_outage

            # Phase 3: Restore Primary -> wait open window (31s > 30s) -> verify half-open recovers to kimi-k3.1-pro
            proxy_state["fail_mode"] = False
            await asyncio.sleep(31.0)
            req_rec = f"chaos-recover-{uuid.uuid4().hex[:8]}"
            r_rec = await ask_stream_sse(client, base, token, conv_id, "年假最晚可以结转到几月几日？请简短回答。", request_id=req_rec)
            await asyncio.sleep(0.2)
            tr_rec = (await client.get(f"{base}/api/v1/traces/{req_rec}", headers=auth_headers(token))).json()

            live_chaos_res = {
                "phase1_healthy": {
                    "ok": r_h["status_code"] == 200 and bool(r_h.get("answer")),
                    "model": tr_h.get("model"),
                    "fallback_used": tr_h.get("fallback_used"),
                },
                "phase2_503_outage_failover": {
                    "requests": 5,
                    "succeeded": sum(1 for x in outage_traces if x["http_status"] == 200 and x["has_answer"]),
                    "all_fallback_used": all(x["fallback_used"] for x in outage_traces),
                    "fallback_models": sorted({str(x["model"]) for x in outage_traces}),
                    "primary_proxy_hits_during_5_reqs": proxy_hits_during_outage,
                    "circuit_breaker_short_circuited": proxy_hits_during_outage < 5,
                    "per_request": outage_traces,
                },
                "phase3_half_open_recovery": {
                    "ok": r_rec["status_code"] == 200 and bool(r_rec.get("answer")),
                    "recovered_model": tr_rec.get("model"),
                    "fallback_used": tr_rec.get("fallback_used"),
                },
            }

            # Also run 1 real Agent chat so both RAG & Agent contribute to the unified token ledger
            ag_conv = (
                await client.post(
                    f"{base}/api/v1/conversations",
                    headers=auth_headers(token),
                    json={"knowledge_base_id": kb_id, "title": "ledger-agent"},
                )
            ).json()["id"]
            ag_resp = await client.post(
                f"{base}/api/v1/agent/chat",
                headers=auth_headers(token),
                json={"conversation_id": ag_conv, "message": "查一下病假工资按多少发放？简短回答。"},
            )
            ag_resp.raise_for_status()

            # ===== 1A: Token Budget Ledger Reconciliation =====
            print("[eval-3] 1A: Reconciling Token Budget ledger (Redis vs /budget/me vs PG16 SQL)...", flush=True)
            await asyncio.sleep(0.3)
            budget_api = (await client.get(f"{base}/api/v1/budget/me", headers=auth_headers(token))).json()
            today_str = datetime.now().strftime("%Y%m%d")
            rds = redis.Redis(host="127.0.0.1", port=6379, db=0, decode_responses=True)
            redis_tokens_raw = rds.get(f"budget:tokens:{user_id}:{today_str}")
            rds.close()
            pg_rag_toks = int(psql_query(f"SELECT COALESCE(SUM(total_tokens), 0) FROM qa_traces WHERE user_id={user_id} AND path <> 'agent';"))
            pg_agent_toks = int(psql_query(f"SELECT COALESCE(SUM(total_tokens), 0) FROM agent_runs WHERE user_id={user_id};"))
            pg_total_toks = pg_rag_toks + pg_agent_toks
            redis_toks = int(redis_tokens_raw) if redis_tokens_raw is not None else None

            ledger_res = {
                "budget_api_used_tokens": budget_api["used_tokens"],
                "budget_api_rag_tokens": budget_api["rag_tokens"],
                "budget_api_agent_tokens": budget_api["agent_tokens"],
                "redis_hot_counter": redis_toks,
                "pg_rag_tokens": pg_rag_toks,
                "pg_agent_tokens": pg_agent_toks,
                "pg_total_tokens": pg_total_toks,
                "api_matches_pg_exact": budget_api["used_tokens"] == pg_total_toks,
                "redis_matches_pg_exact": (redis_toks == pg_total_toks) if redis_toks is not None else False,
            }

            # ===== 1C: Feedback + Badcase Export Loop =====
            print("[eval-3] 1C: Verifying Trace + Feedback + evals/export_badcases.py PII redaction loop...", flush=True)
            msg_id = tr_h.get("message_id")
            fb_r = await client.post(
                f"{base}/api/v1/messages/{msg_id}/feedback",
                headers=auth_headers(token),
                json={
                    "rating": "down",
                    "reason_code": "missing_info",
                    "comment": "请回电 13812345678 或发邮件 alice.test@company.com 核实",
                },
            )
            fb_r.raise_for_status()
            down_traces = (await client.get(f"{base}/api/v1/traces?rating=down", headers=auth_headers(token))).json()
            badcase_out = RESULTS_DIR / "exported_badcases.jsonl"
            if badcase_out.exists():
                badcase_out.unlink()
            exp_proc = subprocess.run(
                [PYTHON_GPU_BIN, str(ROOT / "evals" / "export_badcases.py"), "--since-days", "1", "--output", str(badcase_out)],
                cwd=str(ROOT),
                env=base_runtime_env(),
                capture_output=True,
                text=True,
                check=True,
            )
            exported_text = badcase_out.read_text(encoding="utf-8") if badcase_out.exists() else ""
            exported_lines = [json.loads(ln) for ln in exported_text.splitlines() if ln.strip()]
            badcase_res = {
                "feedback_saved": fb_r.status_code == 200,
                "down_traces_api_count": len(down_traces),
                "exported_jsonl_count": len(exported_lines),
                "phone_redacted_in_export": ("13812345678" not in exported_text) and ("[PHONE]" in exported_text),
                "email_redacted_in_export": ("alice.test@company.com" not in exported_text) and ("[EMAIL]" in exported_text),
                "cli_stdout": exp_proc.stdout.strip()[:200],
            }

            # Scrape Prometheus metrics before shutting down
            java_prom = (await client.get(f"{base}/actuator/prometheus")).text
            py_prom = (await client.get(f"{py_base}/metrics")).text
            metrics_check = {
                "java_has_llm_requests": bool(parse_prometheus_metric(java_prom, "rag_llm_requests_total")),
                "java_has_outbox_events": bool(parse_prometheus_metric(java_prom, "rag_outbox_events_total")),
                "java_has_hikari_active": bool(parse_prometheus_metric(java_prom, "hikaricp_connections_active")),
                "java_has_resilience4j_cb": "resilience4j_circuitbreaker" in java_prom,
                "python_has_llm_requests": bool(parse_prometheus_metric(py_prom, "ai_llm_requests_total")),
                "python_has_stage_duration": bool(parse_prometheus_metric(py_prom, "ai_stage_duration_seconds_count")),
                "python_has_cb_state": bool(parse_prometheus_metric(py_prom, "ai_llm_circuit_state")),
            }

            # ===== 2B & 2C & 2D: Outbox Crash Recovery (Outage Retry, Stale Lock, DLQ Compensation) =====
            print("[eval-3] 2B/2C/2D: Testing Outbox outage recovery, stale-lock reclamation, and DLQ compensation...", flush=True)
            # 2C: Stale-lock reclamation
            stale_doc = await upload_and_wait_ready(
                client, base, token, kb_id, "stale-lock-doc.md", b"# Stale Lock\nTest stale lock recovery."
            )
            stale_doc_id = stale_doc["id"]
            stale_key = f"stale-reclaim-{uuid.uuid4().hex[:10]}"
            psql_query(f"UPDATE documents SET status='pending' WHERE id={stale_doc_id};")
            psql_query(
                "INSERT INTO outbox_events (event_key, aggregate_type, aggregate_id, event_type, payload, status, attempts, max_attempts, next_retry_at, locked_at) "
                f"VALUES ('{stale_key}', 'document', {stale_doc_id}, 'document.ingest.requested', "
                f"'{{\"document_id\": {stale_doc_id}, \"user_id\": {user_id}, \"source\": \"stale_test\"}}'::jsonb, "
                "'processing', 0, 3, NOW() - INTERVAL '5 seconds', NOW() - INTERVAL '120 seconds');"
            )
            stale_status = "processing"
            for _ in range(25):
                stale_status = psql_query(f"SELECT status FROM outbox_events WHERE event_key='{stale_key}';")
                if stale_status == "sent":
                    break
                await asyncio.sleep(0.3)

            # 2B: Downstream Outage Retry -> Bring Python Back -> Auto Recover to sent & ready
            py_proc.stop()
            py_proc = None
            up_r = await client.post(
                f"{base}/api/v1/knowledge-bases/{kb_id}/documents",
                headers=auth_headers(token),
                files={"file": ("outage-recovery.md", b"# Outage Recovery\nPython was down at upload time.", "text/markdown")},
            )
            outage_doc_id = up_r.json()["id"]
            await asyncio.sleep(1.5)
            outbox_during_outage = psql_query(f"SELECT status || ':' || attempts FROM outbox_events WHERE aggregate_id={outage_doc_id} ORDER BY id DESC LIMIT 1;")
            # Bring Python back!
            py_proc = await start_python_ai(
                port=18003,
                name="eval3-py-recovered",
                env_overrides={
                    "EMBEDDING_MODE": "fake",
                    "LLM_MODE": "fake",
                    "RERANK_MODE": "rrf",
                    "CELERY_TASK_ALWAYS_EAGER": "true",
                },
            )
            recovered_doc_status = "pending"
            recovered_outbox_status = "pending"
            for _ in range(40):
                recovered_doc_status = psql_query(f"SELECT status FROM documents WHERE id={outage_doc_id};")
                recovered_outbox_status = psql_query(f"SELECT status FROM outbox_events WHERE aggregate_id={outage_doc_id} ORDER BY id DESC LIMIT 1;")
                if recovered_doc_status == "ready" and recovered_outbox_status == "sent":
                    break
                await asyncio.sleep(0.4)

            # 2D: Permanent Outage -> DLQ ('dead') + Atomic Compensation (documents.status='failed')
            # Use max_attempts=2 on the DLQ event so DLQ exhaustion completes promptly (~4s) while 2B retains 5 attempts
            py_proc.stop()
            py_proc = None
            dlq_r = await client.post(
                f"{base}/api/v1/knowledge-bases/{kb_id}/documents",
                headers=auth_headers(token),
                files={"file": ("dlq-doc.md", b"# DLQ Test\nPermanent downstream failure.", "text/markdown")},
            )
            dlq_doc_id = dlq_r.json()["id"]
            psql_query(f"UPDATE outbox_events SET max_attempts=2 WHERE aggregate_id={dlq_doc_id};")
            dlq_outbox_status = "pending"
            dlq_doc_status = "pending"
            for _ in range(45):
                dlq_outbox_status = psql_query(f"SELECT status FROM outbox_events WHERE aggregate_id={dlq_doc_id} ORDER BY id DESC LIMIT 1;")
                dlq_doc_status = psql_query(f"SELECT status FROM documents WHERE id={dlq_doc_id};")
                if dlq_outbox_status == "dead" and dlq_doc_status == "failed":
                    break
                await asyncio.sleep(0.5)

            outbox_chaos_res = {
                "stale_lock_reclaimed_to_sent": stale_status == "sent",
                "stale_lock_final_status": stale_status,
                "outage_recovery_mid_state": outbox_during_outage,
                "outage_recovery_final_outbox": recovered_outbox_status,
                "outage_recovery_final_doc": recovered_doc_status,
                "outage_recovery_passed": recovered_outbox_status == "sent" and recovered_doc_status == "ready",
                "dlq_final_outbox": dlq_outbox_status,
                "dlq_final_doc": dlq_doc_status,
                "dlq_atomic_compensation_passed": dlq_outbox_status == "dead" and dlq_doc_status == "failed",
            }

            part1 = {
                "token_budget_ledger_reconciliation": ledger_res,
                "dual_layer_ingest_idempotency": idempotency_res,
                "trace_feedback_badcase_loop": badcase_res,
                "prometheus_metrics_completeness": metrics_check,
            }
            part2 = {
                "live_circuit_breaker_and_failover": live_chaos_res,
                "outbox_crash_and_dlq_recovery": outbox_chaos_res,
            }
            return part1, part2
    finally:
        if java_proc:
            java_proc.stop()
        if py_proc:
            py_proc.stop()
        proxy_srv.stop()


async def run_part3_horizontal_scalability() -> dict[str, Any]:
    """Spin up 1 vs 3 live Java Spring Boot instances sharing PG16 + Redis 7."""
    print("[eval-3] Part 3: Multi-Instance Horizontal Scalability (1 vs 3 Java nodes sharing PG16 + Redis 7)...", flush=True)
    reset_postgres_and_redis("rag_agent")
    sink_app, sink_state = build_ingest_sink(delay_s=0.04)
    sink_srv = EmbeddedHttpServer(sink_app, 18295)
    await sink_srv.start()

    nodes: list[Any] = []
    try:
        common_overrides = {
            "RATE_LIMIT_PER_MINUTE": "6",
            "DAILY_TOKEN_LIMIT": "1000",
            "OUTBOX_POLL_INTERVAL_MS": "200",
            "OUTBOX_BATCH_SIZE": "10",
            "OUTBOX_MAX_ATTEMPTS": "3",
            "OUTBOX_BASE_BACKOFF_SECONDS": "1",
        }
        # Start Node 1 first to seed user/KB/doc and measure 1-node Outbox drain rate (60 events)
        n1 = await start_java_api(port=18085, python_port=18295, name="scale-node1", env_overrides=common_overrides)
        nodes.append(n1)

        async with new_local_client(timeout_s=30.0) as client:
            token, user_id = await register_and_login(client, "http://127.0.0.1:18085", "scale3@company.test", name="ScaleUser")
            kb_id = (
                await client.post(
                    "http://127.0.0.1:18085/api/v1/knowledge-bases",
                    headers=auth_headers(token),
                    json={"name": "Scale KB"},
                )
            ).json()["id"]
            # Insert a placeholder document row for FK integrity
            doc_id = int(psql_query(
                "INSERT INTO documents (knowledge_base_id, filename, storage_key, file_type, file_size, status, chunk_count) "
                f"VALUES ({kb_id}, 'scale-dummy.md', 'uploads/dummy.md', 'md', 100, 'pending', 0) RETURNING id;"
            ).splitlines()[0].strip())

            def enqueue_n_events(prefix: str, n: int) -> None:
                vals = []
                for i in range(n):
                    ek = f"{prefix}-{i:04d}"
                    vals.append(
                        f"('{ek}', 'document', {doc_id}, 'document.ingest.requested', "
                        f"'{{\"document_id\": {doc_id}, \"user_id\": {user_id}, \"source\": \"scale\"}}'::jsonb, "
                        "'pending', 0, 3, NOW())"
                    )
                psql_query(
                    "INSERT INTO outbox_events (event_key, aggregate_type, aggregate_id, event_type, payload, status, attempts, max_attempts, next_retry_at) VALUES "
                    + ",".join(vals)
                    + ";"
                )

            # 3A-1: 1-Instance drain of 60 events
            sink_state["deliveries"].clear()
            t0 = time.perf_counter()
            enqueue_n_events("node1-ev", 60)
            while True:
                sent_cnt = int(psql_query("SELECT count(*) FROM outbox_events WHERE event_key LIKE 'node1-ev-%' AND status='sent';"))
                if sent_cnt >= 60:
                    break
                await asyncio.sleep(0.1)
            wall_1node = time.perf_counter() - t0
            deliv_1 = list(sink_state["deliveries"])
            uniq_1 = len({d["event_key"] for d in deliv_1})

            # Start Node 2 and Node 3 simultaneously (3 real Java JVMs sharing PG16 + Redis 7!)
            n2, n3 = await asyncio.gather(
                start_java_api(port=18086, python_port=18295, name="scale-node2", env_overrides=common_overrides),
                start_java_api(port=18087, python_port=18295, name="scale-node3", env_overrides=common_overrides),
            )
            nodes.extend([n2, n3])

            # 3A-2: 3-Instance concurrent SKIP LOCKED drain of 120 events
            sink_state["deliveries"].clear()
            t0 = time.perf_counter()
            enqueue_n_events("node3-ev", 120)
            while True:
                sent_cnt = int(psql_query("SELECT count(*) FROM outbox_events WHERE event_key LIKE 'node3-ev-%' AND status='sent';"))
                if sent_cnt >= 120:
                    break
                await asyncio.sleep(0.1)
            wall_3nodes = time.perf_counter() - t0
            deliv_3 = list(sink_state["deliveries"])
            uniq_3 = len({d["event_key"] for d in deliv_3})

            # 3B: Cross-Node Distributed Rate-Limiting (RATE_LIMIT_PER_MINUTE=6 across 3 JVMs on /ask!)
            rl_token, rl_uid = await register_and_login(client, "http://127.0.0.1:18085", "rl3@company.test", name="RLUser")
            rl_kb = (
                await client.post(
                    "http://127.0.0.1:18085/api/v1/knowledge-bases",
                    headers=auth_headers(rl_token),
                    json={"name": "RL Scale KB"},
                )
            ).json()["id"]
            rl_conv = (
                await client.post(
                    "http://127.0.0.1:18085/api/v1/conversations",
                    headers=auth_headers(rl_token),
                    json={"knowledge_base_id": rl_kb, "title": "RL Conv"},
                )
            ).json()["id"]
            ports = [18085, 18086, 18087]
            rl_statuses = []
            for i in range(9):
                p = ports[i % 3]
                r = await client.post(
                    f"http://127.0.0.1:{p}/api/v1/conversations/{rl_conv}/ask",
                    headers=auth_headers(rl_token),
                    json={"question": f"年假政策查询 #{i}"},
                )
                rl_statuses.append({"seq": i + 1, "node_port": p, "status_code": r.status_code})

            ok_before_limit = sum(1 for x in rl_statuses if x["status_code"] == 200)
            blocked_429 = sum(1 for x in rl_statuses if x["status_code"] == 429)

            # 3C: Cross-Node Shared Token Budget Synchronization (hot Redis warning + DB summary across all 3 nodes)
            b_conv = (
                await client.post(
                    "http://127.0.0.1:18085/api/v1/conversations",
                    headers=auth_headers(token),
                    json={"knowledge_base_id": kb_id, "title": "Budget Scale Conv"},
                )
            ).json()["id"]
            rds = redis.Redis(host="127.0.0.1", port=6379, db=0, decode_responses=True)
            today_str = datetime.now().strftime("%Y%m%d")
            rds.set(f"budget:tokens:{user_id}:{today_str}", "820")
            rds.close()
            node_budgets = []
            for idx_p, p in enumerate(ports):
                r_ask = await client.post(
                    f"http://127.0.0.1:{p}/api/v1/conversations/{b_conv}/ask",
                    headers=auth_headers(token),
                    json={"question": f"跨节点共享预算验证 #{idx_p}"},
                )
                node_budgets.append({
                    "node_port": p,
                    "ask_status": r_ask.status_code,
                    "budget_warning_header": r_ask.headers.get("x-budget-warning"),
                })
            # After 3 asks (+100 tokens each -> 820 + 300 > 1000), a 4th ask on node 1 MUST be rejected with 429!
            r_over = await client.post(
                "http://127.0.0.1:18085/api/v1/conversations/" + str(b_conv) + "/ask",
                headers=auth_headers(token),
                json={"question": "超限跨节点拦截验证"},
            )

            rate_1 = round(60 / wall_1node, 2)
            rate_3 = round(120 / wall_3nodes, 2)
            return {
                "outbox_skip_locked_scaling": {
                    "one_instance": {
                        "events": 60,
                        "total_deliveries": len(deliv_1),
                        "unique_event_keys": uniq_1,
                        "duplicates": len(deliv_1) - uniq_1,
                        "wall_seconds": round(wall_1node, 3),
                        "events_per_second": rate_1,
                    },
                    "three_instances": {
                        "events": 120,
                        "total_deliveries": len(deliv_3),
                        "unique_event_keys": uniq_3,
                        "duplicates": len(deliv_3) - uniq_3,
                        "wall_seconds": round(wall_3nodes, 3),
                        "events_per_second": rate_3,
                    },
                    "speedup_ratio": round(rate_3 / rate_1, 2) if rate_1 > 0 else 0.0,
                    "zero_duplicate_delivery": (len(deliv_3) == uniq_3 == 120),
                },
                "distributed_rate_limit_across_3_nodes": {
                    "configured_limit_per_min": 6,
                    "sent_round_robin": len(rl_statuses),
                    "succeeded": ok_before_limit,
                    "blocked_429": blocked_429,
                    "globally_enforced": blocked_429 > 0 and ok_before_limit <= 6,
                    "trace": rl_statuses,
                },
                "shared_token_budget_across_3_nodes": {
                    "injected_redis_tokens": 820,
                    "daily_limit": 1000,
                    "per_node_asks": node_budgets,
                    "cross_node_over_limit_429": r_over.status_code == 429,
                    "all_nodes_synchronized": (
                        bool(node_budgets[0]["budget_warning_header"])
                        and bool(node_budgets[1]["budget_warning_header"])
                        and (node_budgets[2]["ask_status"] == 429 or r_over.status_code == 429)
                    ),
                },
            }
    finally:
        for nd in nodes:
            nd.stop()
        sink_srv.stop()


async def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    part1, part2 = await run_part1_correctness_and_part2_live_chaos()
    part3 = await run_part3_horizontal_scalability()
    report = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dimension_3_correctness": part1,
        "dimension_4a_reliability_chaos": part2,
        "dimension_4b_horizontal_scalability": part3,
    }
    out_path = RESULTS_DIR / "eval_3_reliability_scale.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval-3] DONE -> {out_path}", flush=True)
    print(json.dumps({
        "ledger_exact": part1["token_budget_ledger_reconciliation"]["api_matches_pg_exact"],
        "idempotency_ok": part1["dual_layer_ingest_idempotency"]["chunks_strictly_invariant"],
        "badcase_redacted": part1["trace_feedback_badcase_loop"]["phone_redacted_in_export"],
        "live_failover_ok": part2["live_circuit_breaker_and_failover"]["phase2_503_outage_failover"]["all_fallback_used"],
        "outbox_dlq_ok": part2["outbox_crash_and_dlq_recovery"]["dlq_atomic_compensation_passed"],
        "scale_3node_0dup": part3["outbox_skip_locked_scaling"]["zero_duplicate_delivery"],
        "scale_speedup": part3["outbox_skip_locked_scaling"]["speedup_ratio"],
        "dist_rl_ok": part3["distributed_rate_limit_across_3_nodes"]["globally_enforced"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
