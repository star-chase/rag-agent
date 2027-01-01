"""本地交叉编码器精排：进程内 fastembed TextCrossEncoder（ONNX，CPU）。

- 进程级单例，懒加载；可用 warmup() 在启动时预热。
- 推理放到专用线程池执行，不阻塞事件循环。
- 用 asyncio.Semaphore 限制同时推理数，避免并发推理造成内存暴涨。
- 加载或推理失败时抛出异常，由 rerank_service 统一 fail-soft 退回 RRF 顺序。
"""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor

from loguru import logger

from app.config import settings

_model = None
_model_key: tuple | None = None
_model_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None
_semaphore: asyncio.Semaphore | None = None
_semaphore_loop: asyncio.AbstractEventLoop | None = None
_applied_max_tokens: int | None = None


def _load_model():
    global _model, _model_key, _applied_max_tokens
    key = (settings.rerank_local_model, settings.rerank_threads)
    with _model_lock:
        if _model is None or _model_key != key:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            logger.info("loading local reranker {} threads={}", key[0], key[1])
            _model = TextCrossEncoder(model_name=key[0], threads=key[1] if key[1] > 0 else None)
            _model_key = key
            _applied_max_tokens = None
        _apply_max_tokens(_model)
        return _model


def _apply_max_tokens(model) -> None:
    global _applied_max_tokens
    max_tokens = int(settings.rerank_max_tokens)
    if _applied_max_tokens == max_tokens:
        return
    tok = model.model.tokenizer
    tok.enable_truncation(max_tokens if max_tokens > 0 else 8192)
    _applied_max_tokens = max_tokens


def _get_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        # 推理本身由 semaphore 限流；线程池只负责把同步推理移出事件循环
        _executor = ThreadPoolExecutor(
            max_workers=max(1, int(settings.rerank_local_max_concurrency)),
            thread_name_prefix="local-rerank",
        )
    return _executor


def _get_semaphore() -> asyncio.Semaphore:
    global _semaphore, _semaphore_loop
    loop = asyncio.get_running_loop()
    if _semaphore is None or _semaphore_loop is not loop:
        _semaphore = asyncio.Semaphore(max(1, int(settings.rerank_local_max_concurrency)))
        _semaphore_loop = loop
    return _semaphore


def _score_sync(query: str, contents: list[str]) -> list[float]:
    model = _load_model()
    max_chars = int(settings.rerank_local_max_chars)
    docs = [c[:max_chars] for c in contents] if max_chars > 0 else list(contents)
    return [float(s) for s in model.rerank(query, docs)]


async def local_cross_encoder_score_batch(query: str, contents: list[str]) -> list[float] | None:
    if not contents:
        return []
    async with _get_semaphore():
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_get_executor(), _score_sync, query, contents)


async def warmup() -> bool:
    """启动时预热：加载模型并跑一次打分。失败只记录日志，不影响服务启动。"""
    try:
        await local_cross_encoder_score_batch("预热", ["预热文档"])
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("local reranker warmup failed: {}", exc)
        return False


def reset_for_tests() -> None:
    global _model, _model_key, _applied_max_tokens, _semaphore, _semaphore_loop
    _model = None
    _model_key = None
    _applied_max_tokens = None
    _semaphore = None
    _semaphore_loop = None
