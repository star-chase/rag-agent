"""Shared full-stack harness for 5-dimension evaluation & stress testing.

Manages real local processes (Python FastAPI + Java Spring Boot JAR instances)
talking to real PostgreSQL 16 (pgvector + pg_jieba) and Redis 7.
Never logs or prints secrets.
"""
from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "benchmarks" / "results" / "eval-20270102"
JAVA_BIN = "/home/asus/.local/opt/jdk-21/bin/java"
JAVA_JAR = ROOT / "java-service" / "target" / "rag-business.jar"
PYTHON_GPU_BIN = "/home/asus/.venvs/rag-gpu/bin/python"
UPLOADS_DIR = ROOT / "uploads"


def load_dotenv(path: Path | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    p = path or (ROOT / ".env")
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s and not s.startswith("#") and "=" in s:
                k, v = s.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def base_runtime_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(load_dotenv())
    env.setdefault("FASTEMBED_CACHE_PATH", "/home/asus/rag-bench-cache/fastembed")
    env.setdefault("HF_HOME", "/home/asus/rag-bench-cache/huggingface")
    env["STORAGE_BACKEND"] = "local"
    env["STORAGE_LOCAL_ROOT"] = str(UPLOADS_DIR)
    env["LOCAL_STORAGE_DIR"] = str(UPLOADS_DIR)
    env["RAG_STATIC_DIR"] = str(ROOT / "app" / "static")
    # Ensure localhost and domestic Volcengine Ark bypass flaky local proxy
    env["NO_PROXY"] = "127.0.0.1,localhost,ark.cn-beijing.volces.com"
    env["no_proxy"] = "127.0.0.1,localhost,ark.cn-beijing.volces.com"
    if overrides:
        env.update({k: str(v) for k, v in overrides.items()})
    return env


@dataclass
class ManagedProcess:
    name: str
    proc: subprocess.Popen[bytes]
    log_path: Path
    port: int
    _log_fh: Any = field(repr=False)

    def stop(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGTERM)
                self.proc.wait(timeout=8)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=4)
                except Exception:
                    pass
        try:
            self._log_fh.close()
        except Exception:
            pass


async def wait_http_ready(
    url: str,
    *,
    timeout_s: float = 60.0,
    headers: dict[str, str] | None = None,
    proc: ManagedProcess | None = None,
) -> None:
    deadline = time.perf_counter() + timeout_s
    async with httpx.AsyncClient(timeout=5.0, trust_env=False) as client:
        while time.perf_counter() < deadline:
            if proc is not None and proc.proc.poll() is not None:
                tail = proc.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"{proc.name} exited early (rc={proc.proc.returncode}):\n{tail}")
            try:
                resp = await client.get(url, headers=headers or {})
                if resp.status_code < 500:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.4)
    tail = proc.log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if proc else ""
    raise TimeoutError(f"Service {url} not ready within {timeout_s}s.\n{tail}")


async def start_python_ai(
    port: int = 18000,
    *,
    name: str = "python-ai",
    env_overrides: dict[str, str] | None = None,
    log_dir: Path | None = None,
    timeout_s: float = 90.0,
) -> ManagedProcess:
    ldir = log_dir or (RESULTS_DIR / "logs")
    ldir.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = ldir / f"{name}-{port}.log"
    fh = log_path.open("wb")
    env = base_runtime_env(env_overrides)
    proc = subprocess.Popen(
        [
            PYTHON_GPU_BIN,
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "info",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=fh,
        stderr=subprocess.STDOUT,
    )
    mp = ManagedProcess(name=name, proc=proc, log_path=log_path, port=port, _log_fh=fh)
    await wait_http_ready(f"http://127.0.0.1:{port}/health", timeout_s=timeout_s, proc=mp)
    return mp


async def start_java_api(
    port: int = 18080,
    *,
    python_port: int = 18000,
    name: str = "java-api",
    env_overrides: dict[str, str] | None = None,
    log_dir: Path | None = None,
    timeout_s: float = 70.0,
) -> ManagedProcess:
    ldir = log_dir or (RESULTS_DIR / "logs")
    ldir.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = ldir / f"{name}-{port}.log"
    fh = log_path.open("wb")
    overrides = {
        "JAVA_SERVER_PORT": str(port),
        "RAG_AI_BASE_URL": f"http://127.0.0.1:{python_port}",
        "SPRING_DATASOURCE_URL": "jdbc:postgresql://127.0.0.1:5432/rag_agent",
        "SPRING_DATASOURCE_USERNAME": "rag",
        "SPRING_DATASOURCE_PASSWORD": "rag",
        "REDIS_URL": "redis://127.0.0.1:6379/0",
    }
    if env_overrides:
        overrides.update({k: str(v) for k, v in env_overrides.items()})
    env = base_runtime_env(overrides)
    proc = subprocess.Popen(
        [JAVA_BIN, "-Xms256m", "-Xmx768m", "-jar", str(JAVA_JAR)],
        cwd=str(ROOT),
        env=env,
        stdout=fh,
        stderr=subprocess.STDOUT,
    )
    mp = ManagedProcess(name=name, proc=proc, log_path=log_path, port=port, _log_fh=fh)
    await wait_http_ready(f"http://127.0.0.1:{port}/api/v1/health", timeout_s=timeout_s, proc=mp)
    return mp


def reset_postgres_and_redis(db_name: str = "rag_agent") -> None:
    """Truncate all application tables and flush Redis DB 0 for a clean test run."""
    tables = (
        "message_feedback, qa_traces, outbox_events, audit_logs, agent_pending_actions, "
        "agent_runs, messages, conversations, chunks, parent_chunks, documents, knowledge_bases, users"
    )
    subprocess.run(
        [
            "docker",
            "exec",
            "rag-eval-pg16",
            "psql",
            "-U",
            "rag",
            "-d",
            db_name,
            "-v",
            "ON_ERROR_STOP=1",
            "-c",
            f"TRUNCATE TABLE {tables} RESTART IDENTITY CASCADE;",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    import redis

    r = redis.Redis(host="127.0.0.1", port=6379, db=0)
    r.flushdb()
    r.close()


def psql_query(sql: str, db_name: str = "rag_agent") -> str:
    res = subprocess.run(
        [
            "docker",
            "exec",
            "rag-eval-pg16",
            "psql",
            "-U",
            "rag",
            "-d",
            db_name,
            "-t",
            "-A",
            "-c",
            sql,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout.strip()


def new_local_client(timeout_s: float = 120.0) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(connect=10.0, read=timeout_s, write=30.0, pool=30.0),
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
        trust_env=False,
    )


async def register_and_login(
    client: httpx.AsyncClient,
    base_url: str,
    email: str,
    password: str = "EvalPass123!",
    name: str = "EvalUser",
) -> tuple[str, int]:
    reg = await client.post(
        f"{base_url}/api/v1/auth/register",
        json={"email": email, "password": password, "name": name},
    )
    if reg.status_code not in (200, 201, 400, 409):
        raise RuntimeError(f"Register failed: {reg.status_code} {reg.text}")
    login = await client.post(
        f"{base_url}/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    login.raise_for_status()
    data = login.json()
    return data["access_token"], int(data["user"]["id"])


def auth_headers(token: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    h = {"Authorization": f"Bearer {token}"}
    if extra:
        h.update(extra)
    return h


async def upload_and_wait_ready(
    client: httpx.AsyncClient,
    base_url: str,
    token: str,
    kb_id: int,
    filename: str,
    content_bytes: bytes,
    *,
    wait_s: float = 90.0,
) -> dict[str, Any]:
    resp = await client.post(
        f"{base_url}/api/v1/knowledge-bases/{kb_id}/documents",
        headers=auth_headers(token),
        files={"file": (filename, content_bytes, "text/markdown")},
    )
    if resp.status_code not in (200, 201, 202):
        raise RuntimeError(f"Upload {filename} failed: {resp.status_code} {resp.text}")
    doc = resp.json()
    doc_id = doc["id"]
    deadline = time.perf_counter() + wait_s
    while time.perf_counter() < deadline:
        st = await client.get(
            f"{base_url}/api/v1/documents/{doc_id}/status",
            headers=auth_headers(token),
        )
        st.raise_for_status()
        status_obj = st.json()
        if status_obj["status"] in ("ready", "failed"):
            return status_obj
        await asyncio.sleep(0.25)
    raise TimeoutError(f"Document {filename} (id={doc_id}) stuck in pending after {wait_s}s")


async def ask_stream_sse(
    client: httpx.AsyncClient,
    base_url: str,
    token: str,
    conv_id: int,
    question: str,
    *,
    request_id: str | None = None,
) -> dict[str, Any]:
    headers = auth_headers(token)
    if request_id:
        headers["X-Request-Id"] = request_id
    t0 = time.perf_counter()
    ttft_ms: float | None = None
    tokens: list[str] = []
    sources: list[dict[str, Any]] = []
    done_payload: dict[str, Any] = {}
    error_payload: str | None = None
    resp_headers: dict[str, str] = {}

    try:
        async with client.stream(
            "POST",
            f"{base_url}/api/v1/conversations/{conv_id}/ask-stream",
            headers=headers,
            json={"question": question},
        ) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            status_code = resp.status_code
            if status_code != 200:
                body = await resp.aread()
                return {
                    "status_code": status_code,
                    "error": body.decode("utf-8", errors="replace")[:500],
                    "headers": resp_headers,
                    "total_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw:
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                ev_type = ev.get("type")
                if ev_type in ("delta", "token"):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000
                    tokens.append(str(ev.get("text") if "text" in ev else ev.get("content", "")))
                elif ev_type == "sources":
                    sources = ev.get("sources") or []
                elif ev_type == "done":
                    done_payload = ev
                elif ev_type == "error":
                    error_payload = str(ev.get("detail") or ev.get("message") or ev)
    except (httpx.HTTPError, TimeoutError) as exc:
        return {
            "status_code": 0,
            "request_id": resp_headers.get("x-request-id"),
            "headers": resp_headers,
            "answer": "".join(tokens).strip(),
            "sources": sources,
            "done": done_payload,
            "error": f"{type(exc).__name__}: {exc}",
            "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else round((time.perf_counter() - t0) * 1000, 1),
            "total_ms": round((time.perf_counter() - t0) * 1000, 1),
            "chunk_count": len(tokens),
        }

    total_ms = (time.perf_counter() - t0) * 1000
    answer = "".join(tokens).strip()
    if not answer and done_payload.get("answer"):
        answer = str(done_payload["answer"])
    return {
        "status_code": 200,
        "request_id": resp_headers.get("x-request-id"),
        "headers": resp_headers,
        "answer": answer,
        "sources": sources,
        "done": done_payload,
        "error": error_payload,
        "ttft_ms": round(ttft_ms, 1) if ttft_ms is not None else round(total_ms, 1),
        "total_ms": round(total_ms, 1),
        "chunk_count": len(tokens),
    }


def parse_prometheus_metric(text: str, metric_name: str) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if line.startswith(metric_name + "{") or line.startswith(metric_name + " "):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    out.append((parts[0], float(parts[1])))
                except ValueError:
                    pass
    return out


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int((p / 100.0) * len(s) + 0.999999) - 1))
    return round(s[idx], 2)
