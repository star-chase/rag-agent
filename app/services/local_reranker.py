"""本地交叉编码器精排：进程内 fastembed TextCrossEncoder（ONNX，支持 CPU / CUDA GPU）。

- 进程级单例，懒加载；可用 warmup() 在启动时预热。
- 支持通过 RERANK_LOCAL_PROVIDERS 显式选择 ONNX Runtime Execution Providers，并记录实际会话 provider。
- 内置注册 BAAI/bge-reranker-v2-m3-fp16（FP16 ONNX），适合 NVIDIA GPU 避免 INT8 动态量化回退开销。
- 推理放到专用线程池执行，不阻塞事件循环。
- 用 asyncio.Semaphore 限制同时推理数，避免并发推理造成内存/显存暴涨。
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
_active_providers: list[str] = []
_model_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None
_semaphore: asyncio.Semaphore | None = None
_semaphore_loop: asyncio.AbstractEventLoop | None = None
_applied_max_tokens: int | None = None

CUSTOM_RERANK_MODELS: dict[str, dict] = {
    "BAAI/bge-reranker-v2-m3-fp16": {
        "hf": "onnx-community/bge-reranker-v2-m3-ONNX",
        "model_file": "onnx/model_fp16.onnx",
        "description": "BGE Reranker v2 M3 FP16 ONNX (GPU Tensor Core optimized)",
        "license": "mit",
        "size_in_gb": 1.14,
    },
}


def parse_providers(raw: str | None) -> tuple[str, ...] | None:
    """解析逗号分隔的 ONNX Runtime provider 列表；为空返回 None（交由 fastembed 自动选择）。"""
    if not raw:
        return None
    items = tuple(part.strip() for part in str(raw).split(",") if part.strip())
    return items or None


def register_custom_models(ce_cls=None) -> None:
    """向 fastembed 幂等注册内置自定义精排模型（如 BAAI/bge-reranker-v2-m3-fp16）。"""
    if ce_cls is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder as ce_cls
    if not hasattr(ce_cls, "add_custom_model") or not hasattr(ce_cls, "list_supported_models"):
        return
    try:
        from fastembed.common.model_description import ModelSource

        existing = {m.get("model") for m in ce_cls.list_supported_models()}
        for name, spec in CUSTOM_RERANK_MODELS.items():
            if name in existing:
                continue
            ce_cls.add_custom_model(
                model=name,
                sources=ModelSource(hf=spec["hf"]),
                model_file=spec["model_file"],
                description=spec["description"],
                license=spec["license"],
                size_in_gb=spec["size_in_gb"],
            )
    except Exception as exc:  # noqa: BLE001
        logger.debug("skip custom rerank model registration: {}", exc)


def _preload_cuda_dlls_if_needed(providers: tuple[str, ...] | None) -> None:
    """当使用 CUDAExecutionProvider 时预加载 pip 安装的 CUDA/cuDNN 共享库。"""
    if providers is not None and "CUDAExecutionProvider" not in providers:
        return
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls") and "CUDAExecutionProvider" in ort.get_available_providers():
            ort.preload_dlls()
    except Exception as exc:  # noqa: BLE001
        logger.debug("onnxruntime preload_dlls skipped: {}", exc)


def _extract_session_providers(model) -> list[str]:
    try:
        inner = getattr(model, "model", None)
        session = getattr(inner, "model", None)
        if session is not None and hasattr(session, "get_providers"):
            return [str(p) for p in session.get_providers()]
    except Exception:  # noqa: BLE001
        pass
    return []


def _load_model():
    global _model, _model_key, _active_providers, _applied_max_tokens
    providers_key = parse_providers(settings.rerank_local_providers)
    key = (settings.rerank_local_model, settings.rerank_threads, providers_key)
    with _model_lock:
        if _model is None or _model_key != key:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            if key[0] in CUSTOM_RERANK_MODELS:
                register_custom_models(TextCrossEncoder)
            _preload_cuda_dlls_if_needed(providers_key)
            logger.info(
                "loading local reranker {} threads={} providers={}",
                key[0],
                key[1],
                list(providers_key) if providers_key is not None else "auto",
            )
            kwargs: dict = {
                "model_name": key[0],
                "threads": key[1] if key[1] > 0 else None,
            }
            if providers_key is not None:
                kwargs["providers"] = list(providers_key)
            _model = TextCrossEncoder(**kwargs)
            _model_key = key
            _applied_max_tokens = None
            _active_providers = _extract_session_providers(_model)
            logger.info(
                "local reranker ready {} active_providers={}",
                key[0],
                _active_providers or ["unknown"],
            )
            if (
                providers_key
                and "CUDAExecutionProvider" in providers_key
                and _active_providers
                and "CUDAExecutionProvider" not in _active_providers
            ):
                logger.warning(
                    "local reranker requested CUDAExecutionProvider but session fell back to {}",
                    _active_providers,
                )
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


def get_active_providers() -> list[str]:
    """返回当前已加载 ONNX Runtime 会话实际使用的 Execution Providers。"""
    return list(_active_providers)


def get_runtime_info() -> dict:
    """返回本地精排运行时配置与实际生效 provider 信息（供观测与压测记录）。"""
    return {
        "model": settings.rerank_local_model,
        "requested_providers": list(parse_providers(settings.rerank_local_providers) or []),
        "active_providers": list(_active_providers),
        "max_tokens": int(settings.rerank_max_tokens),
        "max_chars": int(settings.rerank_local_max_chars),
        "threads": int(settings.rerank_threads),
        "max_concurrency": int(settings.rerank_local_max_concurrency),
    }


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
    global _model, _model_key, _active_providers, _applied_max_tokens, _semaphore, _semaphore_loop
    _model = None
    _model_key = None
    _active_providers = []
    _applied_max_tokens = None
    _semaphore = None
    _semaphore_loop = None
