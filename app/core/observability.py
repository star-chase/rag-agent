"""Python AI 层全链路可观测性：X-Request-Id 上下文透传、Loguru 绑定与 Prometheus 指标暴露。"""
from __future__ import annotations

import re
import sys
import uuid
from contextvars import ContextVar, Token

from fastapi import Request, Response
from loguru import logger
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from starlette.middleware.base import BaseHTTPMiddleware

REQUEST_ID_HEADER = "X-Request-Id"
_SAFE_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

REQUEST_ID_CTX: ContextVar[str] = ContextVar("request_id", default="-")

_STAGE_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)

AI_STAGE_DURATION = Histogram(
    "ai_stage_duration_seconds",
    "Latency of Python AI pipeline stages in seconds",
    labelnames=("stage",),
    buckets=_STAGE_BUCKETS,
)
AI_RERANK_FALLBACK = Counter(
    "ai_rerank_fallback_total",
    "Count of reranker fail-soft fallbacks to RRF order",
    labelnames=("mode", "provider", "reason"),
)
AI_LLM_REQUESTS = Counter(
    "ai_llm_requests_total",
    "Count of Python LLM upstream requests",
    labelnames=("target", "model", "tier", "outcome", "fallback_used"),
)
AI_LLM_CIRCUIT_STATE = Gauge(
    "ai_llm_circuit_state",
    "Python LLM circuit breaker state (0=closed, 1=open, 2=half_open)",
    labelnames=("target",),
)
AI_INGEST_DOCUMENTS = Counter(
    "ai_ingest_documents_total",
    "Document ingestion outcomes in Python worker",
    labelnames=("status",),
)
AI_INGEST_DURATION = Histogram(
    "ai_ingest_duration_seconds",
    "End-to-end document ingestion duration in seconds",
    buckets=(0.05, 0.1, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 60.0),
)

_INITIALIZED = False


def sanitize_request_id(raw: str | None) -> str:
    cleaned = (raw or "").strip()
    if cleaned and _SAFE_REQUEST_ID_RE.match(cleaned):
        return cleaned
    return uuid.uuid4().hex[:16]


def get_request_id() -> str:
    return REQUEST_ID_CTX.get()


def set_request_id(request_id: str | None) -> Token[str]:
    cleaned = (request_id or "").strip()
    safe = cleaned if (cleaned and _SAFE_REQUEST_ID_RE.match(cleaned)) else "-"
    return REQUEST_ID_CTX.set(safe)


def reset_request_id(token: Token[str]) -> None:
    REQUEST_ID_CTX.reset(token)


def configure_logging() -> None:
    """为 Loguru 注入 request_id 上下文补丁，使 HTTP 与 Celery 日志统一携带 req=<id>。"""
    global _INITIALIZED
    if _INITIALIZED:
        return
    _INITIALIZED = True

    def _patch(record: dict) -> None:
        record["extra"].setdefault("request_id", REQUEST_ID_CTX.get())

    logger.configure(patcher=_patch)
    logger.remove()
    logger.add(
        sys.stderr,
        format=(
            "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | [req={extra[request_id]}] "
            "{name}:{function}:{line} - {message}"
        ),
        level="INFO",
    )


def init_observability() -> None:
    """初始化日志补丁与 LLM 熔断/调用 Prometheus 指标钩子（幂等）。"""
    configure_logging()
    from app.services import llm_service

    def _on_llm_request(target: str, model: str, tier: str, outcome: str, fallback_used: bool) -> None:
        AI_LLM_REQUESTS.labels(
            target=target or "unknown",
            model=model or "unknown",
            tier=tier or "primary",
            outcome=outcome or "unknown",
            fallback_used="true" if fallback_used else "false",
        ).inc()

    def _on_breaker_state(target: str, _state_name: str, state_code: int) -> None:
        AI_LLM_CIRCUIT_STATE.labels(target=target or "unknown").set(state_code)

    llm_service.register_metric_hooks(_on_llm_request, _on_breaker_state)


class RequestIdMiddleware(BaseHTTPMiddleware):
    """提取/生成 X-Request-Id，绑定至 ContextVar 与 Loguru，并在响应头回传。"""

    async def dispatch(self, request: Request, call_next):
        req_id = sanitize_request_id(request.headers.get(REQUEST_ID_HEADER))
        token = REQUEST_ID_CTX.set(req_id)
        try:
            with logger.contextualize(request_id=req_id):
                response = await call_next(request)
                response.headers[REQUEST_ID_HEADER] = req_id
                return response
        finally:
            REQUEST_ID_CTX.reset(token)


def metrics_response() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
