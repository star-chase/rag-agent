"""LLM / 外部 AI 服务弹性治理工具：细粒度错误分类、Full-Jitter 退避与滑动窗口异步熔断器。"""
from __future__ import annotations

import random
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from enum import StrEnum
from typing import Any


class LlmErrorKind(StrEnum):
    RATE_LIMITED = "rate_limited"
    UPSTREAM_5XX = "upstream_5xx"
    TIMEOUT = "timeout"
    NETWORK = "network"
    AUTH_ERROR = "auth_error"
    BAD_REQUEST = "bad_request"
    CONTEXT_LENGTH_EXCEEDED = "context_length"
    CONTENT_FILTER = "content_filter"
    BAD_RESPONSE = "bad_response"
    CIRCUIT_OPEN = "circuit_open"

    @property
    def retryable_same_target(self) -> bool:
        return self in {
            LlmErrorKind.RATE_LIMITED,
            LlmErrorKind.UPSTREAM_5XX,
            LlmErrorKind.TIMEOUT,
            LlmErrorKind.NETWORK,
        }

    @property
    def counts_as_breaker_failure(self) -> bool:
        return self in {
            LlmErrorKind.RATE_LIMITED,
            LlmErrorKind.UPSTREAM_5XX,
            LlmErrorKind.TIMEOUT,
            LlmErrorKind.NETWORK,
            LlmErrorKind.AUTH_ERROR,
        }

    @property
    def failover_eligible(self) -> bool:
        return self in {
            LlmErrorKind.RATE_LIMITED,
            LlmErrorKind.UPSTREAM_5XX,
            LlmErrorKind.TIMEOUT,
            LlmErrorKind.NETWORK,
            LlmErrorKind.AUTH_ERROR,
            LlmErrorKind.CIRCUIT_OPEN,
        }


class LlmCallError(RuntimeError):
    """结构化 LLM 调用异常，携带重试/熔断/首字节安全判定所需元数据。"""

    def __init__(
        self,
        message: str,
        *,
        kind: LlmErrorKind,
        http_status: int | None = None,
        retry_after_s: float | None = None,
        after_first_delta: bool = False,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.http_status = http_status
        self.retry_after_s = retry_after_s
        self.after_first_delta = after_first_delta

    @property
    def retryable_same_target(self) -> bool:
        return not self.after_first_delta and self.kind.retryable_same_target

    @property
    def failover_eligible(self) -> bool:
        return not self.after_first_delta and self.kind.failover_eligible

    @property
    def counts_as_breaker_failure(self) -> bool:
        return self.kind.counts_as_breaker_failure


def classify_http_error(status_code: int, body: str = "") -> LlmErrorKind:
    if status_code == 429:
        return LlmErrorKind.RATE_LIMITED
    if status_code == 408 or status_code >= 500:
        return LlmErrorKind.UPSTREAM_5XX
    if status_code in (401, 403):
        return LlmErrorKind.AUTH_ERROR
    lower = (body or "").lower()
    if "context_length" in lower or "maximum context length" in lower or "too many tokens" in lower:
        return LlmErrorKind.CONTEXT_LENGTH_EXCEEDED
    if "content_filter" in lower or "content_policy" in lower or "content management policy" in lower:
        return LlmErrorKind.CONTENT_FILTER
    return LlmErrorKind.BAD_REQUEST


def parse_retry_after_seconds(headers: Any, *, max_seconds: float = 60.0) -> float | None:
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if not raw:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
        return max(0.0, min(max_seconds, val))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        delta = dt.timestamp() - time.time()
        return max(0.0, min(max_seconds, delta))
    except (TypeError, ValueError):
        return None


def compute_backoff_seconds(
    attempt: int,
    *,
    retry_after_s: float | None = None,
    base_s: float = 0.25,
    max_s: float = 3.0,
    max_retry_after_s: float = 10.0,
) -> float:
    if retry_after_s is not None:
        return max(0.0, min(retry_after_s, max_retry_after_s))
    if base_s <= 0:
        return 0.0
    cap = min(max_s, base_s * (2**attempt))
    floor = min(cap, max(0.01, base_s * 0.5))
    return random.uniform(floor, cap)


@dataclass
class CircuitBreakerConfig:
    window_size: int = 10
    min_calls: int = 5
    failure_rate_threshold: float = 0.5
    slow_call_rate_threshold: float = 0.8
    slow_call_duration_s: float = 45.0
    open_duration_s: float = 30.0
    half_open_calls: int = 3


class AsyncCircuitBreaker:
    """轻量计数滑动窗口熔断器（CLOSED -> OPEN -> HALF_OPEN -> CLOSED）。"""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

    _STATE_CODE = {CLOSED: 0, OPEN: 1, HALF_OPEN: 2}

    def __init__(
        self,
        name: str,
        config: CircuitBreakerConfig | None = None,
        *,
        clock: Callable[[], float] | None = None,
        on_state_change: Callable[[str, str, int], None] | None = None,
    ) -> None:
        self.name = name
        self.config = config or CircuitBreakerConfig()
        self._clock = clock or time.monotonic
        self._on_state_change = on_state_change
        self._state = self.CLOSED
        self._opened_at: float = 0.0
        self._window: deque[tuple[bool, bool]] = deque(maxlen=max(1, self.config.window_size))
        self._half_open_inflight = 0
        self._half_open_results: list[tuple[bool, bool]] = []
        self._emit_state()

    @property
    def state(self) -> str:
        self._maybe_transition_to_half_open()
        return self._state

    @property
    def state_code(self) -> int:
        return self._STATE_CODE[self.state]

    def _emit_state(self) -> None:
        if self._on_state_change is not None:
            self._on_state_change(self.name, self._state, self._STATE_CODE[self._state])

    def _set_state(self, new_state: str) -> None:
        if self._state == new_state:
            return
        self._state = new_state
        if new_state == self.OPEN:
            self._opened_at = self._clock()
            self._half_open_inflight = 0
            self._half_open_results.clear()
        elif new_state == self.HALF_OPEN:
            self._half_open_inflight = 0
            self._half_open_results.clear()
        elif new_state == self.CLOSED:
            self._window.clear()
            self._half_open_inflight = 0
            self._half_open_results.clear()
        self._emit_state()

    def _maybe_transition_to_half_open(self) -> None:
        if self._state == self.OPEN and (self._clock() - self._opened_at) >= self.config.open_duration_s:
            self._set_state(self.HALF_OPEN)

    def try_acquire(self) -> bool:
        self._maybe_transition_to_half_open()
        if self._state == self.CLOSED:
            return True
        if self._state == self.OPEN:
            return False
        # HALF_OPEN: 限制并发探测数量
        if (len(self._half_open_results) + self._half_open_inflight) < self.config.half_open_calls:
            self._half_open_inflight += 1
            return True
        return False

    def release(self) -> None:
        """客户端业务错误（如 400）：不计入失败率，仅释放半开占位。"""
        if self._state == self.HALF_OPEN and self._half_open_inflight > 0:
            self._half_open_inflight -= 1

    def record_success(self, duration_s: float) -> None:
        slow = duration_s >= self.config.slow_call_duration_s
        self._record(failed=False, slow=slow)

    def record_failure(self, duration_s: float) -> None:
        slow = duration_s >= self.config.slow_call_duration_s
        self._record(failed=True, slow=slow)

    def _record(self, *, failed: bool, slow: bool) -> None:
        if self._state == self.HALF_OPEN:
            if self._half_open_inflight > 0:
                self._half_open_inflight -= 1
            self._half_open_results.append((failed, slow))
            if len(self._half_open_results) >= self.config.half_open_calls:
                total = len(self._half_open_results)
                fail_rate = sum(1 for f, _ in self._half_open_results if f) / total
                slow_rate = sum(1 for _, s in self._half_open_results if s) / total
                if (
                    fail_rate >= self.config.failure_rate_threshold
                    or slow_rate >= self.config.slow_call_rate_threshold
                ):
                    self._set_state(self.OPEN)
                else:
                    self._set_state(self.CLOSED)
            return

        if self._state == self.CLOSED:
            self._window.append((failed, slow))
            if len(self._window) >= self.config.min_calls:
                total = len(self._window)
                fail_rate = sum(1 for f, _ in self._window if f) / total
                slow_rate = sum(1 for _, s in self._window if s) / total
                if (
                    fail_rate >= self.config.failure_rate_threshold
                    or slow_rate >= self.config.slow_call_rate_threshold
                ):
                    self._set_state(self.OPEN)

    def reset(self) -> None:
        self._window.clear()
        self._half_open_inflight = 0
        self._half_open_results.clear()
        self._opened_at = 0.0
        self._state = self.CLOSED
        self._emit_state()
