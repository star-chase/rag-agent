#!/usr/bin/env python3
"""真实多模型 API 联调验证脚本（支持火山引擎 Ark / DeepSeek / OpenAI 兼容聚合平台）。

读取环境变量或 .env 中的多模型配置（不打印任何密钥）：
- Primary:  LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
- Fallback: LLM_FALLBACK_BASE_URL / LLM_FALLBACK_API_KEY / LLM_FALLBACK_MODEL
- Fast:     LLM_FAST_BASE_URL / LLM_FAST_API_KEY / LLM_FAST_MODEL

验证 4 项真实线上能力：
1. Primary 非流式对话与真实 Token Usage 采集；
2. Fast 档位轻量模型路由；
3. Primary 流式 SSE（stream_options.include_usage + 真实 TTFT）；
4. 主通道注入认证/不可达故障后，自动 Failover 至真实 Fallback 模型并成功作答。
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import settings  # noqa: E402
from app.services import llm_service  # noqa: E402


def _require_configured() -> None:
    missing = []
    if not settings.llm_base_url or not settings.llm_api_key or settings.llm_api_key == "sk-xxx":
        missing.append("LLM_BASE_URL / LLM_API_KEY / LLM_MODEL")
    if not (
        settings.llm_fallback_base_url.strip()
        and settings.llm_fallback_api_key.strip()
        and settings.llm_fallback_model.strip()
    ):
        missing.append("LLM_FALLBACK_BASE_URL / LLM_FALLBACK_API_KEY / LLM_FALLBACK_MODEL")
    if missing:
        raise SystemExit("缺少真实多模型配置，请先在环境变量或 .env 中配置：" + "；".join(missing))


async def main() -> None:
    _require_configured()
    settings.llm_mode = "api"
    llm_service.reset_circuit_breakers()
    report: dict = {"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "checks": {}}

    prompt = [{"role": "user", "content": "请用不超过 20 个字回答：什么是熔断器模式？"}]

    # 1. Primary 非流式
    res_primary = await llm_service.chat_with_meta(prompt, temperature=0.1, tier="primary")
    report["checks"]["primary_non_stream"] = {
        "ok": bool(res_primary.content.strip()),
        "target": res_primary.target,
        "model": res_primary.model,
        "fallback_used": res_primary.fallback_used,
        "usage": res_primary.usage.to_dict() if res_primary.usage else None,
        "total_ms": res_primary.total_ms,
        "preview": res_primary.content.strip()[:80],
    }

    # 2. Fast 档位路由
    res_fast = await llm_service.chat_with_meta(prompt, temperature=0.1, tier="fast")
    report["checks"]["fast_tier_route"] = {
        "ok": bool(res_fast.content.strip()),
        "target": res_fast.target,
        "model": res_fast.model,
        "fallback_used": res_fast.fallback_used,
        "usage": res_fast.usage.to_dict() if res_fast.usage else None,
        "total_ms": res_fast.total_ms,
        "preview": res_fast.content.strip()[:80],
    }

    # 3. Primary 流式 SSE + TTFT + Usage
    meta = llm_service.StreamMeta()
    chunks: list[str] = []
    async for piece in llm_service.chat_stream_with_meta(prompt, temperature=0.1, tier="primary", meta=meta):
        chunks.append(piece)
    full_stream = "".join(chunks).strip()
    report["checks"]["primary_stream"] = {
        "ok": bool(full_stream),
        "target": meta.target,
        "model": meta.model,
        "chunk_count": len(chunks),
        "ttft_ms": meta.ttft_ms,
        "total_ms": meta.total_ms,
        "usage": meta.usage.to_dict() if meta.usage else None,
        "preview": full_stream[:80],
    }

    # 4. 真实 Failover：将主通道临时指向不可达回环端口，验证自动切换至真实 Fallback 模型
    saved_base = settings.llm_base_url
    saved_retries = settings.llm_max_retries
    try:
        llm_service.reset_circuit_breakers()
        settings.llm_base_url = "http://127.0.0.1:9/v1"
        settings.llm_max_retries = 0
        res_failover = await llm_service.chat_with_meta(prompt, temperature=0.1, tier="primary")
        report["checks"]["live_failover_to_fallback"] = {
            "ok": bool(res_failover.content.strip()) and res_failover.fallback_used,
            "target": res_failover.target,
            "model": res_failover.model,
            "fallback_used": res_failover.fallback_used,
            "attempts": res_failover.attempts,
            "usage": res_failover.usage.to_dict() if res_failover.usage else None,
            "total_ms": res_failover.total_ms,
            "preview": res_failover.content.strip()[:80],
        }
    finally:
        settings.llm_base_url = saved_base
        settings.llm_max_retries = saved_retries
        llm_service.reset_circuit_breakers()

    out_path = ROOT / "benchmarks" / "results" / "verify_live_multimodel.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
