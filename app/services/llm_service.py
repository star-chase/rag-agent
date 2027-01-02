"""LLM 服务：OpenAI 兼容接口的多模型路由、熔断、分级退避重试与流式用量采集。

只需配 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL（以及可选的 LLM_FALLBACK_* / LLM_FAST_*），
即可对接火山引擎 Ark、DeepSeek、通义、OpenAI、Ollama 等任意 OpenAI 兼容服务。
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

import httpx
from loguru import logger

from app.config import settings
from app.core.resilience import (
    AsyncCircuitBreaker,
    CircuitBreakerConfig,
    LlmCallError,
    LlmErrorKind,
    classify_http_error,
    compute_backoff_seconds,
    parse_retry_after_seconds,
)

_TIMEOUT = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
_KEY_MASK_RE = re.compile(r"sk-[A-Za-z0-9_\-]{4,}")


@dataclass(frozen=True)
class LlmTarget:
    name: str
    base_url: str
    api_key: str
    model: str


@dataclass
class LlmUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class LlmCallResult:
    content: str
    model: str
    target: str
    fallback_used: bool
    usage: LlmUsage | None
    attempts: int
    ttft_ms: int | None = None
    total_ms: int = 0


@dataclass
class StreamMeta:
    """流式调用过程中回填的可观测元数据。"""

    model: str = ""
    target: str = "primary"
    fallback_used: bool = False
    usage: LlmUsage | None = None
    attempts: int = 0
    ttft_ms: int | None = None
    total_ms: int = 0


_BREAKERS: dict[str, AsyncCircuitBreaker] = {}
_METRIC_HOOK = None  # P0-2 可注入回调: hook(target, model, tier, outcome, fallback_used)
_BREAKER_STATE_HOOK = None  # P0-2 可注入回调: hook(target, state_name, state_code)


def register_metric_hooks(metric_hook=None, breaker_state_hook=None) -> None:
    global _METRIC_HOOK, _BREAKER_STATE_HOOK
    _METRIC_HOOK = metric_hook
    _BREAKER_STATE_HOOK = breaker_state_hook
    for name, cb in _BREAKERS.items():
        cb._on_state_change = _BREAKER_STATE_HOOK
        if _BREAKER_STATE_HOOK is not None:
            _BREAKER_STATE_HOOK(name, cb.state, cb.state_code)


def _record_metric(target: str, model: str, tier: str, outcome: str, fallback_used: bool) -> None:
    if _METRIC_HOOK is not None:
        try:
            _METRIC_HOOK(target, model, tier, outcome, fallback_used)
        except Exception:  # noqa: BLE001
            pass


def _breaker_config() -> CircuitBreakerConfig:
    return CircuitBreakerConfig(
        window_size=max(2, settings.llm_cb_window_size),
        min_calls=max(1, settings.llm_cb_min_calls),
        failure_rate_threshold=settings.llm_cb_failure_threshold,
        slow_call_rate_threshold=settings.llm_cb_slow_threshold,
        slow_call_duration_s=settings.llm_cb_slow_duration_seconds,
        open_duration_s=settings.llm_cb_open_seconds,
        half_open_calls=max(1, settings.llm_cb_half_open_calls),
    )


def get_circuit_breaker(target_name: str) -> AsyncCircuitBreaker:
    cb = _BREAKERS.get(target_name)
    if cb is None:
        cb = AsyncCircuitBreaker(
            target_name,
            _breaker_config(),
            on_state_change=_BREAKER_STATE_HOOK,
        )
        _BREAKERS[target_name] = cb
    return cb


def reset_circuit_breakers() -> None:
    _BREAKERS.clear()


def get_circuit_states() -> dict[str, str]:
    return {name: cb.state for name, cb in _BREAKERS.items()}


def resolve_targets(tier: str = "primary") -> list[LlmTarget]:
    """根据档位解析候选模型顺序：primary=[primary, fallback]；fast=[fast, primary, fallback]。"""
    primary = LlmTarget(
        name="primary",
        base_url=settings.llm_base_url.rstrip("/"),
        api_key=settings.llm_api_key,
        model=settings.llm_model,
    )
    fallback = (
        LlmTarget(
            name="fallback",
            base_url=settings.llm_fallback_base_url.rstrip("/"),
            api_key=settings.llm_fallback_api_key,
            model=settings.llm_fallback_model,
        )
        if settings.llm_fallback_base_url.strip()
        and settings.llm_fallback_api_key.strip()
        and settings.llm_fallback_model.strip()
        else None
    )
    fast = (
        LlmTarget(
            name="fast",
            base_url=settings.llm_fast_base_url.rstrip("/"),
            api_key=settings.llm_fast_api_key,
            model=settings.llm_fast_model,
        )
        if settings.llm_fast_base_url.strip()
        and settings.llm_fast_api_key.strip()
        and settings.llm_fast_model.strip()
        else None
    )

    targets: list[LlmTarget] = []
    if tier == "fast":
        if fast is not None:
            targets.append(fast)
        targets.append(primary)
        if fallback is not None:
            targets.append(fallback)
    else:
        targets.append(primary)
        if fallback is not None:
            targets.append(fallback)
    return targets


def _resolve_temperature(model: str, requested: float) -> float:
    """兼容强制要求 temperature=1.0 的推理模型（如火山方舟 kimi-k3 / kimi-k2 系列）。"""
    lower = (model or "").strip().lower()
    if lower.startswith(("kimi-k3", "kimi-k2")):
        return 1.0
    return requested


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def _mask_preview(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text or "")
    cleaned = _KEY_MASK_RE.sub("sk-***", cleaned)
    return cleaned[:300]


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 1) // 2)


def _estimate_usage(messages: list[dict], answer: str) -> LlmUsage:
    prompt_chars = sum(len(str(m.get("content") or "")) for m in messages)
    prompt_tokens = max(1, (prompt_chars + 1) // 2)
    completion_tokens = _estimate_tokens(answer)
    return LlmUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


def _parse_usage(raw: object) -> LlmUsage | None:
    if not isinstance(raw, dict):
        return None
    p = raw.get("prompt_tokens")
    c = raw.get("completion_tokens")
    t = raw.get("total_tokens")
    if isinstance(p, int) and isinstance(c, int):
        total = t if isinstance(t, int) else (p + c)
        return LlmUsage(prompt_tokens=p, completion_tokens=c, total_tokens=total)
    return None


def _fake_answer(messages: list[dict]) -> str:
    """模板回答：提取系统提示中的知识片段，模拟基于引用的回答。"""
    user_text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    chunks = [
        line
        for line in system.split("\n")
        if (line.startswith("[") and "]" in line and "(来源:" in line)
        or line.startswith("<document ")
    ]
    if chunks:
        body = f"根据知识库，关于“{user_text[:40]}”的回答如下：\n\n{chunks[0][:300]}"
        return body + "\n\n参考资料：[1]"
    return f"（fake 模式）未检索到相关片段。问题：{user_text[:80]}"


def _new_async_client(base_url: str = "") -> httpx.AsyncClient:
    # 本地回环地址直连，避免被本机 HTTP_PROXY 劫持导致 mock/压测失败
    if any(h in base_url for h in ("127.0.0.1", "localhost", "::1")):
        return httpx.AsyncClient(timeout=_TIMEOUT, trust_env=False)
    try:
        return httpx.AsyncClient(timeout=_TIMEOUT, trust_env=True)
    except httpx.InvalidURL:
        proxy = (
            os.environ.get("HTTPS_PROXY")
            or os.environ.get("https_proxy")
            or os.environ.get("HTTP_PROXY")
            or os.environ.get("http_proxy")
            or None
        )
        return httpx.AsyncClient(timeout=_TIMEOUT, trust_env=False, proxy=proxy)


async def chat_with_meta(
    messages: list[dict],
    temperature: float | None = None,
    *,
    tier: str = "primary",
) -> LlmCallResult:
    """带完整路由、熔断、分级退避重试与用量元数据的非流式对话。"""
    started = time.perf_counter()
    if settings.llm_mode == "fake":
        answer = _fake_answer(messages)
        usage = _estimate_usage(messages, answer)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        return LlmCallResult(
            content=answer,
            model=f"fake-{tier}",
            target=tier,
            fallback_used=False,
            usage=usage,
            attempts=1,
            ttft_ms=elapsed_ms,
            total_ms=elapsed_ms,
        )

    targets = resolve_targets(tier)
    max_retries = max(0, settings.llm_max_retries)
    resolved_temp = temperature if temperature is not None else settings.llm_temperature
    last_err: LlmCallError | None = None
    total_attempts = 0

    for idx, target in enumerate(targets):
        fallback_used = idx > 0
        cb = get_circuit_breaker(target.name)

        for retry in range(max_retries + 1):
            if not cb.try_acquire():
                _record_metric(target.name, target.model, tier, "circuit_open", fallback_used)
                logger.warning("llm target={} circuit OPEN, skipping", target.name)
                last_err = LlmCallError("LLM 通道熔断保护中", kind=LlmErrorKind.CIRCUIT_OPEN)
                break

            total_attempts += 1
            attempt_start = time.perf_counter()
            payload = {
                "model": target.model,
                "messages": messages,
                "temperature": _resolve_temperature(target.model, resolved_temp),
                "stream": False,
            }
            try:
                async with _new_async_client(target.base_url) as client:
                    resp = await client.post(
                        f"{target.base_url}/chat/completions",
                        json=payload,
                        headers=_headers(target.api_key),
                    )
                if resp.status_code // 100 != 2:
                    body_preview = _mask_preview(resp.text)
                    kind = classify_http_error(resp.status_code, resp.text)
                    retry_after = parse_retry_after_seconds(resp.headers)
                    logger.warning(
                        "llm target={} HTTP {} kind={} retry_after={}s: {}",
                        target.name,
                        resp.status_code,
                        kind.value,
                        retry_after,
                        body_preview,
                    )
                    raise LlmCallError(
                        f"LLM HTTP {resp.status_code}",
                        kind=kind,
                        http_status=resp.status_code,
                        retry_after_s=retry_after,
                    )
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    raise LlmCallError("LLM 响应缺少 choices", kind=LlmErrorKind.BAD_RESPONSE)
                content = (choices[0].get("message") or {}).get("content") or ""
                usage = _parse_usage(data.get("usage")) or _estimate_usage(messages, content)
                duration_s = time.perf_counter() - attempt_start
                cb.record_success(duration_s)
                _record_metric(target.name, target.model, tier, "success", fallback_used)
                total_ms = int((time.perf_counter() - started) * 1000)
                if fallback_used:
                    logger.info(
                        "llm failover succeeded target={} model={} attempts={}",
                        target.name,
                        target.model,
                        total_attempts,
                    )
                return LlmCallResult(
                    content=content,
                    model=target.model,
                    target=target.name,
                    fallback_used=fallback_used,
                    usage=usage,
                    attempts=total_attempts,
                    ttft_ms=total_ms,
                    total_ms=total_ms,
                )
            except LlmCallError as exc:
                duration_s = time.perf_counter() - attempt_start
                if exc.counts_as_breaker_failure:
                    cb.record_failure(duration_s)
                else:
                    cb.release()
                _record_metric(target.name, target.model, tier, exc.kind.value, fallback_used)
                last_err = exc
                if not exc.retryable_same_target:
                    if not exc.failover_eligible:
                        raise
                    break
                if retry < max_retries:
                    delay = compute_backoff_seconds(
                        retry,
                        retry_after_s=exc.retry_after_s,
                        base_s=settings.llm_base_backoff_seconds,
                        max_s=settings.llm_max_backoff_seconds,
                        max_retry_after_s=settings.llm_max_retry_after_seconds,
                    )
                    logger.warning(
                        "llm target={} retryable error {} (attempt {}/{}), backoff {:.2f}s",
                        target.name,
                        exc.kind.value,
                        retry + 1,
                        max_retries + 1,
                        delay,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
            except httpx.TimeoutException as exc:
                duration_s = time.perf_counter() - attempt_start
                cb.record_failure(duration_s)
                _record_metric(target.name, target.model, tier, LlmErrorKind.TIMEOUT.value, fallback_used)
                last_err = LlmCallError(f"LLM 超时: {type(exc).__name__}", kind=LlmErrorKind.TIMEOUT)
                if retry < max_retries:
                    delay = compute_backoff_seconds(
                        retry,
                        base_s=settings.llm_base_backoff_seconds,
                        max_s=settings.llm_max_backoff_seconds,
                    )
                    await asyncio.sleep(delay)
            except (httpx.ConnectError, httpx.RemoteProtocolError, httpx.HTTPError) as exc:
                duration_s = time.perf_counter() - attempt_start
                cb.record_failure(duration_s)
                _record_metric(target.name, target.model, tier, LlmErrorKind.NETWORK.value, fallback_used)
                last_err = LlmCallError(f"LLM 网络错误: {type(exc).__name__}", kind=LlmErrorKind.NETWORK)
                if retry < max_retries:
                    delay = compute_backoff_seconds(
                        retry,
                        base_s=settings.llm_base_backoff_seconds,
                        max_s=settings.llm_max_backoff_seconds,
                    )
                    await asyncio.sleep(delay)
            except ValueError as exc:
                cb.release()
                _record_metric(target.name, target.model, tier, LlmErrorKind.BAD_RESPONSE.value, fallback_used)
                raise LlmCallError(f"LLM 响应 JSON 解析失败: {exc}", kind=LlmErrorKind.BAD_RESPONSE) from exc

    if last_err is not None:
        raise last_err
    raise LlmCallError("无可用的 LLM 通道", kind=LlmErrorKind.NETWORK)


async def chat(messages: list[dict], temperature: float | None = None, *, tier: str = "primary") -> str:
    """普通（非流式）对话，返回完整文本（向后兼容入口）。"""
    result = await chat_with_meta(messages, temperature=temperature, tier=tier)
    return result.content


async def chat_stream_with_meta(
    messages: list[dict],
    temperature: float | None = None,
    *,
    tier: str = "primary",
    meta: StreamMeta | None = None,
) -> AsyncIterator[str]:
    """流式对话：支持首字节前自动重试与主备 Failover，首字节后严禁静默重启，同时采集 stream usage 与 TTFT。"""
    started = time.perf_counter()
    if settings.llm_mode == "fake":
        answer = _fake_answer(messages)
        if meta is not None:
            meta.model = f"fake-{tier}"
            meta.target = tier
            meta.fallback_used = False
            meta.attempts = 1
            meta.usage = _estimate_usage(messages, answer)
            meta.ttft_ms = int((time.perf_counter() - started) * 1000)
        for piece in answer:
            yield piece
        if meta is not None:
            meta.total_ms = int((time.perf_counter() - started) * 1000)
        return

    targets = resolve_targets(tier)
    max_retries = max(0, settings.llm_max_retries)
    resolved_temp = temperature if temperature is not None else settings.llm_temperature
    last_err: LlmCallError | None = None
    total_attempts = 0

    for idx, target in enumerate(targets):
        fallback_used = idx > 0
        cb = get_circuit_breaker(target.name)

        for retry in range(max_retries + 1):
            if not cb.try_acquire():
                _record_metric(target.name, target.model, tier, "circuit_open", fallback_used)
                logger.warning("llm stream target={} circuit OPEN, skipping", target.name)
                last_err = LlmCallError("LLM 通道熔断保护中", kind=LlmErrorKind.CIRCUIT_OPEN)
                break

            total_attempts += 1
            attempt_start = time.perf_counter()
            first_delta_sent = False
            first_delta_latency_s: float | None = None
            last_chunk_ts = attempt_start
            max_chunk_gap_s = 0.0
            collected: list[str] = []
            stream_usage: LlmUsage | None = None
            payload = {
                "model": target.model,
                "messages": messages,
                "temperature": _resolve_temperature(target.model, resolved_temp),
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            try:
                async with _new_async_client(target.base_url) as client:
                    async with client.stream(
                        "POST",
                        f"{target.base_url}/chat/completions",
                        json=payload,
                        headers=_headers(target.api_key),
                    ) as resp:
                        if resp.status_code // 100 != 2:
                            raw_body = (await resp.aread()).decode("utf-8", errors="replace")
                            kind = classify_http_error(resp.status_code, raw_body)
                            retry_after = parse_retry_after_seconds(resp.headers)
                            logger.warning(
                                "llm stream target={} HTTP {} kind={} retry_after={}s: {}",
                                target.name,
                                resp.status_code,
                                kind.value,
                                retry_after,
                                _mask_preview(raw_body),
                            )
                            raise LlmCallError(
                                f"LLM HTTP {resp.status_code}",
                                kind=kind,
                                http_status=resp.status_code,
                                retry_after_s=retry_after,
                            )

                        async for line in resp.aiter_lines():
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[len("data:") :].strip()
                            if not data_str:
                                continue
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            parsed_u = _parse_usage(chunk.get("usage"))
                            if parsed_u is not None:
                                stream_usage = parsed_u
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            piece = delta.get("content")
                            if piece:
                                now_ts = time.perf_counter()
                                if not first_delta_sent:
                                    first_delta_sent = True
                                    first_delta_latency_s = now_ts - attempt_start
                                    if meta is not None:
                                        meta.ttft_ms = int((now_ts - started) * 1000)
                                else:
                                    gap = now_ts - last_chunk_ts
                                    if gap > max_chunk_gap_s:
                                        max_chunk_gap_s = gap
                                last_chunk_ts = now_ts
                                collected.append(piece)
                                yield piece

                duration_s = time.perf_counter() - attempt_start
                # 流式调用按 max(首字延迟 TTFT, 流式中途最大卡顿间隔) 评估慢调用：
                # 既避免长回复正常流畅输出误触熔断，又能捕获首字后中途长时间卡死
                if first_delta_latency_s is not None:
                    cb_latency_s = max(first_delta_latency_s, max_chunk_gap_s)
                else:
                    cb_latency_s = duration_s
                cb.record_success(cb_latency_s)
                _record_metric(target.name, target.model, tier, "success", fallback_used)
                if meta is not None:
                    meta.model = target.model
                    meta.target = target.name
                    meta.fallback_used = fallback_used
                    meta.attempts = total_attempts
                    meta.usage = stream_usage or _estimate_usage(messages, "".join(collected))
                    meta.total_ms = int((time.perf_counter() - started) * 1000)
                return
            except LlmCallError as exc:
                duration_s = time.perf_counter() - attempt_start
                if exc.counts_as_breaker_failure:
                    cb.record_failure(duration_s)
                else:
                    cb.release()
                _record_metric(target.name, target.model, tier, exc.kind.value, fallback_used)
                if first_delta_sent:
                    exc.after_first_delta = True
                    raise
                last_err = exc
                if not exc.retryable_same_target:
                    if not exc.failover_eligible:
                        raise
                    break
                if retry < max_retries:
                    delay = compute_backoff_seconds(
                        retry,
                        retry_after_s=exc.retry_after_s,
                        base_s=settings.llm_base_backoff_seconds,
                        max_s=settings.llm_max_backoff_seconds,
                        max_retry_after_s=settings.llm_max_retry_after_seconds,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)
            except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError, httpx.HTTPError) as exc:
                duration_s = time.perf_counter() - attempt_start
                cb.record_failure(duration_s)
                kind = LlmErrorKind.TIMEOUT if isinstance(exc, httpx.TimeoutException) else LlmErrorKind.NETWORK
                _record_metric(target.name, target.model, tier, kind.value, fallback_used)
                err = LlmCallError(
                    f"LLM 流式请求异常: {type(exc).__name__}",
                    kind=kind,
                    after_first_delta=first_delta_sent,
                )
                if first_delta_sent:
                    raise err from exc
                last_err = err
                if retry < max_retries:
                    delay = compute_backoff_seconds(
                        retry,
                        base_s=settings.llm_base_backoff_seconds,
                        max_s=settings.llm_max_backoff_seconds,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)

    if last_err is not None:
        raise last_err
    raise LlmCallError("无可用的 LLM 通道", kind=LlmErrorKind.NETWORK)


async def chat_stream(
    messages: list[dict],
    temperature: float | None = None,
    *,
    tier: str = "primary",
) -> AsyncIterator[str]:
    """流式对话，逐个产出增量文本（向后兼容入口）。"""
    async for piece in chat_stream_with_meta(messages, temperature=temperature, tier=tier):
        yield piece


async def check_llm() -> bool:
    """健康检查：做一次极短的对话。"""
    try:
        text = await chat([{"role": "user", "content": "ping，只回复 pong"}], temperature=0)
        return "pong" in text.lower() or bool(text)
    except Exception as e:  # noqa: BLE001
        logger.warning("llm health check failed: {}", e)
        return False
