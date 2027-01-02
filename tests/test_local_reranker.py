"""本地精排提供方：provider 切换、token 截断、fail-soft、不阻塞事件循环、并发上限。"""
from __future__ import annotations

import asyncio
import sys
import time
import types
from dataclasses import dataclass

import pytest

from app.config import settings
from app.services import local_reranker, rerank_service


@dataclass
class _Chunk:
    id: int
    content: str


@dataclass
class _Cand:
    chunk: _Chunk
    score: float

    @property
    def context_content(self) -> str:
        return self.chunk.content


def _cands(n=4):
    return [_Cand(chunk=_Chunk(id=i, content=f"文档{i}" + "内容" * 300), score=1.0 / (i + 1)) for i in range(n)]


class _FakeTokenizer:
    def __init__(self):
        self.calls = []
        self.truncation = {"max_length": 8192}

    def enable_truncation(self, n):
        self.calls.append(n)
        self.truncation = {"max_length": n}


class _FakeSession:
    def __init__(self, providers=None):
        self._providers = list(providers) if providers is not None else ["CPUExecutionProvider"]

    def get_providers(self):
        return list(self._providers)


class _FakeInner:
    def __init__(self, providers=None):
        self.tokenizer = _FakeTokenizer()
        self.model = _FakeSession(providers=providers)


class FakeCE:
    instances = 0
    force_session_providers = None

    def __init__(self, model_name, threads=None, providers=None):
        FakeCE.instances += 1
        self.model_name = model_name
        self.threads = threads
        self.providers = providers
        sess_providers = (
            FakeCE.force_session_providers
            if FakeCE.force_session_providers is not None
            else (providers or ["CPUExecutionProvider"])
        )
        self.model = _FakeInner(providers=sess_providers)
        self.seen_docs = []

    def rerank(self, query, docs):
        docs = list(docs)
        self.seen_docs.append(docs)
        # 越靠后的文档分越高，便于确认发生了重排
        return [float(i) for i in range(len(docs))]


def _install_fake_fastembed(monkeypatch: pytest.MonkeyPatch, ce_cls) -> None:
    """注入轻量的 fastembed.rerank.cross_encoder 假模块，避免单测强依赖可选重包 fastembed。"""
    fastembed_pkg = types.ModuleType("fastembed")
    fastembed_pkg.__path__ = []
    rerank_pkg = types.ModuleType("fastembed.rerank")
    rerank_pkg.__path__ = []
    ce_mod = types.ModuleType("fastembed.rerank.cross_encoder")
    ce_mod.TextCrossEncoder = ce_cls
    fastembed_pkg.rerank = rerank_pkg
    rerank_pkg.cross_encoder = ce_mod
    monkeypatch.setitem(sys.modules, "fastembed", fastembed_pkg)
    monkeypatch.setitem(sys.modules, "fastembed.rerank", rerank_pkg)
    monkeypatch.setitem(sys.modules, "fastembed.rerank.cross_encoder", ce_mod)


@pytest.fixture
def fake_ce(monkeypatch):
    FakeCE.instances = 0
    FakeCE.force_session_providers = None
    _install_fake_fastembed(monkeypatch, FakeCE)
    local_reranker.reset_for_tests()
    monkeypatch.setattr(settings, "rerank_mode", "cross_encoder")
    monkeypatch.setattr(settings, "rerank_local_providers", "")
    yield
    FakeCE.force_session_providers = None
    local_reranker.reset_for_tests()


async def test_default_provider_is_remote_and_keeps_remote_path(monkeypatch):
    assert settings.rerank_provider == "remote"
    monkeypatch.setattr(settings, "rerank_mode", "cross_encoder")
    called = {"remote": 0, "local": 0}

    async def remote(q, docs):
        called["remote"] += 1
        return [0.1] * len(docs)

    async def local(q, docs):
        called["local"] += 1
        return [0.1] * len(docs)

    monkeypatch.setattr(rerank_service, "_cross_encoder_score_batch", remote)
    monkeypatch.setattr(local_reranker, "local_cross_encoder_score_batch", local)
    await rerank_service.rerank("q", _cands(), 3)
    assert called == {"remote": 1, "local": 0}


async def test_provider_local_uses_local_model(monkeypatch, fake_ce):
    monkeypatch.setattr(settings, "rerank_provider", "local")

    async def remote(q, docs):
        raise AssertionError("remote must not be called when provider=local")

    monkeypatch.setattr(rerank_service, "_cross_encoder_score_batch", remote)
    out = await rerank_service.rerank("q", _cands(4), 3)
    assert [item.chunk.chunk.id for item in out] == [3, 2, 1]
    assert FakeCE.instances == 1
    # 单例：第二次调用不重新加载
    await rerank_service.rerank("q", _cands(4), 3)
    assert FakeCE.instances == 1


async def test_max_tokens_applied_via_enable_truncation(monkeypatch, fake_ce):
    monkeypatch.setattr(settings, "rerank_max_tokens", 128)
    await local_reranker.local_cross_encoder_score_batch("q", ["a", "b"])
    model = local_reranker._model
    assert model.model.tokenizer.calls[-1] == 128
    monkeypatch.setattr(settings, "rerank_max_tokens", 512)
    await local_reranker.local_cross_encoder_score_batch("q", ["a", "b"])
    assert model.model.tokenizer.calls[-1] == 512
    monkeypatch.setattr(settings, "rerank_max_tokens", 0)
    await local_reranker.local_cross_encoder_score_batch("q", ["a", "b"])
    assert model.model.tokenizer.calls[-1] == 8192


async def test_local_char_truncation_matches_eval(monkeypatch, fake_ce):
    monkeypatch.setattr(settings, "rerank_local_max_chars", 384)
    await local_reranker.local_cross_encoder_score_batch("q", ["x" * 1000])
    assert len(local_reranker._model.seen_docs[-1][0]) == 384


async def test_local_load_failure_falls_back_to_rrf(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("model download failed")

    _install_fake_fastembed(monkeypatch, boom)
    local_reranker.reset_for_tests()
    monkeypatch.setattr(settings, "rerank_mode", "cross_encoder")
    monkeypatch.setattr(settings, "rerank_provider", "local")
    out = await rerank_service.rerank("q", _cands(4), 2)
    assert [item.chunk.chunk.id for item in out] == [0, 1]
    local_reranker.reset_for_tests()


async def test_local_inference_error_falls_back_to_rrf(monkeypatch, fake_ce):
    monkeypatch.setattr(settings, "rerank_provider", "local")

    def bad(self, query, docs):
        raise ValueError("inference failed")

    monkeypatch.setattr(FakeCE, "rerank", bad)
    out = await rerank_service.rerank("q", _cands(4), 2)
    assert [item.chunk.chunk.id for item in out] == [0, 1]


async def test_local_inference_does_not_block_event_loop(monkeypatch, fake_ce):
    def slow(self, query, docs):
        time.sleep(0.6)
        return [float(i) for i in range(len(list(docs)))]

    monkeypatch.setattr(FakeCE, "rerank", slow)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    t = asyncio.create_task(ticker())
    await local_reranker.local_cross_encoder_score_batch("q", ["a", "b"])
    t.cancel()
    # 若推理阻塞事件循环，0.6 s 内 ticker 几乎不会运行
    assert ticks >= 10


async def test_local_concurrency_limited_by_semaphore(monkeypatch, fake_ce):
    monkeypatch.setattr(settings, "rerank_local_max_concurrency", 1)
    local_reranker.reset_for_tests()
    active = 0
    peak = 0
    lock = __import__("threading").Lock()

    def track(self, query, docs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.1)
        with lock:
            active -= 1
        return [0.0] * len(list(docs))

    monkeypatch.setattr(FakeCE, "rerank", track)
    await asyncio.gather(*[local_reranker.local_cross_encoder_score_batch("q", ["a"]) for _ in range(4)])
    assert peak == 1


async def test_local_explicit_providers_and_cache_reload(monkeypatch, fake_ce):
    monkeypatch.setattr(settings, "rerank_provider", "local")
    monkeypatch.setattr(settings, "rerank_local_providers", "CUDAExecutionProvider, CPUExecutionProvider")
    await local_reranker.local_cross_encoder_score_batch("q", ["a", "b"])
    assert FakeCE.instances == 1
    assert local_reranker._model.providers == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert local_reranker.get_active_providers() == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    info = local_reranker.get_runtime_info()
    assert info["requested_providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert info["active_providers"] == ["CUDAExecutionProvider", "CPUExecutionProvider"]

    # 切换 provider 后缓存 key 变化，重新加载模型
    monkeypatch.setattr(settings, "rerank_local_providers", "CPUExecutionProvider")
    await local_reranker.local_cross_encoder_score_batch("q", ["a", "b"])
    assert FakeCE.instances == 2
    assert local_reranker._model.providers == ["CPUExecutionProvider"]
    assert local_reranker.get_active_providers() == ["CPUExecutionProvider"]


async def test_local_cuda_fallback_recorded_in_active_providers(monkeypatch, fake_ce):
    monkeypatch.setattr(settings, "rerank_provider", "local")
    monkeypatch.setattr(settings, "rerank_local_providers", "CUDAExecutionProvider,CPUExecutionProvider")
    FakeCE.force_session_providers = ["CPUExecutionProvider"]
    await local_reranker.local_cross_encoder_score_batch("q", ["a"])
    assert local_reranker.get_active_providers() == ["CPUExecutionProvider"]


def test_parse_providers_handles_empty_and_whitespace():
    assert local_reranker.parse_providers("") is None
    assert local_reranker.parse_providers(" , ") is None
    assert local_reranker.parse_providers(" CUDAExecutionProvider , CPUExecutionProvider ") == (
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    )

