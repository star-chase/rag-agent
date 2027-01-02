"""P0-1 Python LLM 容错测试：错误分类、Retry-After、熔断器状态机、多模型主备/Fast 路由与流式首字节不变量。"""
from __future__ import annotations

import json

import httpx
import pytest

from app.config import settings
from app.core.resilience import (
    AsyncCircuitBreaker,
    CircuitBreakerConfig,
    LlmCallError,
    LlmErrorKind,
    classify_http_error,
    parse_retry_after_seconds,
)
from app.services import llm_service


def test_error_classification_and_retry_after_parsing() -> None:
    assert classify_http_error(429) == LlmErrorKind.RATE_LIMITED
    assert classify_http_error(503) == LlmErrorKind.UPSTREAM_5XX
    assert classify_http_error(401) == LlmErrorKind.AUTH_ERROR
    assert classify_http_error(400, '{"error":{"code":"context_length_exceeded"}}') == LlmErrorKind.CONTEXT_LENGTH_EXCEEDED
    assert classify_http_error(400, '{"error":{"code":"content_filter"}}') == LlmErrorKind.CONTENT_FILTER
    assert classify_http_error(400, '{"error":{"message":"bad param"}}') == LlmErrorKind.BAD_REQUEST

    assert parse_retry_after_seconds({"Retry-After": "1.5"}) == pytest.approx(1.5)
    assert parse_retry_after_seconds({"retry-after": "999"}, max_seconds=10.0) == 10.0
    assert parse_retry_after_seconds({}) is None


def test_async_circuit_breaker_full_lifecycle() -> None:
    now = [0.0]
    cb = AsyncCircuitBreaker(
        "primary",
        CircuitBreakerConfig(
            window_size=4,
            min_calls=4,
            failure_rate_threshold=0.5,
            open_duration_s=10.0,
            half_open_calls=2,
        ),
        clock=lambda: now[0],
    )
    assert cb.state == AsyncCircuitBreaker.CLOSED
    for _ in range(2):
        assert cb.try_acquire()
        cb.record_failure(0.1)
    for _ in range(2):
        assert cb.try_acquire()
        cb.record_success(0.1)
    # 2/4 = 50% >= 0.5 -> OPEN
    assert cb.state == AsyncCircuitBreaker.OPEN
    assert cb.try_acquire() is False

    # 推进时间超过 open_duration_s -> HALF_OPEN，2 次探测成功 -> CLOSED
    now[0] = 11.0
    assert cb.state == AsyncCircuitBreaker.HALF_OPEN
    assert cb.try_acquire() is True
    assert cb.try_acquire() is True
    assert cb.try_acquire() is False  # 超出 half_open_calls 探测配额
    cb.record_success(0.1)
    cb.record_success(0.1)
    assert cb.state == AsyncCircuitBreaker.CLOSED


@pytest.mark.asyncio
async def test_python_llm_failover_fast_route_and_400_failfast(monkeypatch: pytest.MonkeyPatch) -> None:
    llm_service.reset_circuit_breakers()
    monkeypatch.setattr(settings, "llm_mode", "api")
    monkeypatch.setattr(settings, "llm_base_url", "http://primary.local/v1")
    monkeypatch.setattr(settings, "llm_api_key", "sk-primary")
    monkeypatch.setattr(settings, "llm_model", "primary-m")
    monkeypatch.setattr(settings, "llm_fallback_base_url", "http://fallback.local/v1")
    monkeypatch.setattr(settings, "llm_fallback_api_key", "sk-fallback")
    monkeypatch.setattr(settings, "llm_fallback_model", "fallback-m")
    monkeypatch.setattr(settings, "llm_fast_base_url", "http://fast.local/v1")
    monkeypatch.setattr(settings, "llm_fast_api_key", "sk-fast")
    monkeypatch.setattr(settings, "llm_fast_model", "fast-m")
    monkeypatch.setattr(settings, "llm_max_retries", 1)
    monkeypatch.setattr(settings, "llm_base_backoff_seconds", 0.001)
    monkeypatch.setattr(settings, "llm_max_backoff_seconds", 0.005)

    calls: list[tuple[str, str]] = []
    primary_responses = [
        httpx.Response(503, text="overloaded"),
        httpx.Response(503, text="overloaded"),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append((str(request.url.host), body["model"]))
        if request.url.host == "primary.local":
            return primary_responses.pop(0)
        if request.url.host == "fallback.local":
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "from-fallback"}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "from-fast"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_service, "_new_async_client", lambda base_url="": httpx.AsyncClient(transport=transport))

    # 1) Primary 连续 503 -> 自动 Failover 到 Fallback，并返回用量元数据
    res = await llm_service.chat_with_meta([{"role": "user", "content": "hi"}], tier="primary")
    assert res.content == "from-fallback"
    assert res.model == "fallback-m"
    assert res.target == "fallback"
    assert res.fallback_used is True
    assert res.attempts == 3
    assert res.usage is not None and res.usage.total_tokens == 18

    # 2) tier="fast" 优先路由至 fast-m
    fast_res = await llm_service.chat_with_meta([{"role": "user", "content": "rewrite"}], tier="fast")
    assert fast_res.content == "from-fast"
    assert fast_res.model == "fast-m"
    assert fast_res.fallback_used is False

    # 3) 400 Bad Request 立刻 Fail-fast，不重试也不切备模型
    calls.clear()
    primary_responses.append(httpx.Response(400, text='{"error":{"code":"context_length_exceeded"}}'))
    with pytest.raises(LlmCallError) as exc_info:
        await llm_service.chat_with_meta([{"role": "user", "content": "huge"}], tier="primary")
    assert exc_info.value.kind == LlmErrorKind.CONTEXT_LENGTH_EXCEEDED
    assert calls == [("primary.local", "primary-m")]

    llm_service.reset_circuit_breakers()


@pytest.mark.asyncio
async def test_python_stream_failover_before_first_delta_and_collects_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm_service.reset_circuit_breakers()
    monkeypatch.setattr(settings, "llm_mode", "api")
    monkeypatch.setattr(settings, "llm_base_url", "http://primary.local/v1")
    monkeypatch.setattr(settings, "llm_api_key", "sk-primary")
    monkeypatch.setattr(settings, "llm_model", "primary-m")
    monkeypatch.setattr(settings, "llm_fallback_base_url", "http://fallback.local/v1")
    monkeypatch.setattr(settings, "llm_fallback_api_key", "sk-fallback")
    monkeypatch.setattr(settings, "llm_fallback_model", "fallback-m")
    monkeypatch.setattr(settings, "llm_max_retries", 0)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "primary.local":
            return httpx.Response(429, headers={"Retry-After": "0"}, text="rate limited")
        sse = (
            'data: {"choices":[{"delta":{"content":"流式"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"成功"}}]}\n\n'
            'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":10,"total_tokens":30}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(llm_service, "_new_async_client", lambda base_url="": httpx.AsyncClient(transport=transport))

    meta = llm_service.StreamMeta()
    pieces = [
        p
        async for p in llm_service.chat_stream_with_meta(
            [{"role": "user", "content": "hi"}], tier="primary", meta=meta
        )
    ]
    assert "".join(pieces) == "流式成功"
    assert meta.fallback_used is True
    assert meta.model == "fallback-m"
    assert meta.target == "fallback"
    assert meta.usage is not None and meta.usage.total_tokens == 30
    llm_service.reset_circuit_breakers()


@pytest.mark.asyncio
async def test_python_stream_slow_call_uses_ttft_and_detects_mid_stream_stall(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """长流式回复流畅输出（TTFT 与片间间隔均短，仅总时长超阈值）不应误熔断；
    但首字后若中途长时间卡顿（片间间隔超阈值）必须被计为慢调用并触发熔断。"""
    import asyncio

    llm_service.reset_circuit_breakers()
    monkeypatch.setattr(settings, "llm_mode", "api")
    monkeypatch.setattr(settings, "llm_base_url", "http://primary.local/v1")
    monkeypatch.setattr(settings, "llm_api_key", "sk-primary")
    monkeypatch.setattr(settings, "llm_model", "primary-m")
    monkeypatch.setattr(settings, "llm_fallback_base_url", "")
    monkeypatch.setattr(settings, "llm_cb_min_calls", 3)
    monkeypatch.setattr(settings, "llm_cb_slow_duration_seconds", 0.08)
    monkeypatch.setattr(settings, "llm_cb_slow_threshold", 0.8)

    # 1) 流畅长流：4 个片段各间隔 35ms，总时长 > 105ms (> 80ms)，但 TTFT 和片间间隔均 < 80ms -> 不应熔断
    class SmoothLongStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for tok in ("a", "b", "c", "d"):
                yield f'data: {{"choices":[{{"delta":{{"content":"{tok}"}}}}]}}\n\n'.encode()
                await asyncio.sleep(0.035)
            yield b"data: [DONE]\n\n"

    transport_smooth = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=SmoothLongStream())
    )
    monkeypatch.setattr(llm_service, "_new_async_client", lambda base_url="": httpx.AsyncClient(transport=transport_smooth))

    for _ in range(4):
        pieces = [
            p async for p in llm_service.chat_stream_with_meta([{"role": "user", "content": "long"}], tier="primary")
        ]
        assert "".join(pieces) == "abcd"
    assert llm_service.get_circuit_breaker("primary").state == AsyncCircuitBreaker.CLOSED

    # 2) 中途卡死流：首字立刻返回，随后片间卡顿 120ms (> 80ms) -> 必须被捕获为慢调用并触发熔断 OPEN
    llm_service.reset_circuit_breakers()

    class MidStallStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
            await asyncio.sleep(0.12)
            yield b'data: {"choices":[{"delta":{"content":"-stalled"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    transport_stall = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=MidStallStream())
    )
    monkeypatch.setattr(llm_service, "_new_async_client", lambda base_url="": httpx.AsyncClient(transport=transport_stall))

    for _ in range(3):
        pieces = [
            p async for p in llm_service.chat_stream_with_meta([{"role": "user", "content": "stall"}], tier="primary")
        ]
        assert "".join(pieces) == "first-stalled"
    assert llm_service.get_circuit_breaker("primary").state == AsyncCircuitBreaker.OPEN
    llm_service.reset_circuit_breakers()
