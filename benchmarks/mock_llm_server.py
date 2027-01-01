#!/usr/bin/env python3
"""Deterministic local OpenAI-compatible mock LLM SSE server with optional fault injection.

Default behavior (no /_fault call): identical to the original SSE connection-pool benchmark server.
Supports runtime fault injection via POST /_fault for P0-1 resilience & failover benchmarking.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()

NUM_CHUNKS = int(os.environ.get("MOCK_LLM_NUM_CHUNKS", "25"))
CHUNK_INTERVAL_S = float(os.environ.get("MOCK_LLM_CHUNK_INTERVAL_S", "0.10"))
SERVER_NAME = os.environ.get("MOCK_LLM_NAME", "mock-bench-llm")

_fault_state: dict[str, Any] = {
    "mode": "healthy",  # healthy | error_429 | error_503 | slow_hang | intermittent
    "error_rate": 0.0,
    "error_status": 503,
    "retry_after_s": None,
    "delay_s": 0.0,
}
_stats: dict[str, int] = {"total": 0, "ok": 0, "fault_injected": 0}


@app.post("/_fault")
async def configure_fault(request: Request):
    body = await request.json()
    _fault_state["mode"] = str(body.get("mode", "healthy"))
    _fault_state["error_rate"] = float(body.get("error_rate", 0.0))
    _fault_state["error_status"] = int(body.get("error_status", 503))
    _fault_state["retry_after_s"] = body.get("retry_after_s")
    _fault_state["delay_s"] = float(body.get("delay_s", 0.0))
    if body.get("reset_stats"):
        _stats["total"] = 0
        _stats["ok"] = 0
        _stats["fault_injected"] = 0
    return {"server": SERVER_NAME, "fault": _fault_state, "stats": _stats}


@app.get("/_stats")
async def get_stats():
    return {"server": SERVER_NAME, "fault": _fault_state, "stats": _stats}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    _stats["total"] += 1

    mode = _fault_state["mode"]
    delay_s = float(_fault_state.get("delay_s") or 0.0)
    if delay_s > 0:
        await asyncio.sleep(delay_s)

    if mode == "error_429":
        _stats["fault_injected"] += 1
        headers = {}
        if _fault_state.get("retry_after_s") is not None:
            headers["Retry-After"] = str(_fault_state["retry_after_s"])
        return JSONResponse(
            {"error": {"type": "rate_limit_error", "message": "injected 429"}},
            status_code=429,
            headers=headers,
        )
    if mode == "error_503":
        _stats["fault_injected"] += 1
        return JSONResponse(
            {"error": {"type": "server_error", "message": "injected 503"}},
            status_code=503,
        )
    if mode == "intermittent" and random.random() < float(_fault_state.get("error_rate", 0.5)):
        _stats["fault_injected"] += 1
        status = int(_fault_state.get("error_status", 503))
        headers = {}
        if status == 429 and _fault_state.get("retry_after_s") is not None:
            headers["Retry-After"] = str(_fault_state["retry_after_s"])
        return JSONResponse(
            {"error": {"type": "injected_intermittent", "message": f"injected HTTP {status}"}},
            status_code=status,
            headers=headers,
        )

    _stats["ok"] += 1
    is_stream = bool(body.get("stream", False))
    created = int(time.time())
    model_name = str(body.get("model") or SERVER_NAME)

    if not is_stream:
        return JSONResponse(
            {
                "id": f"chatcmpl-{SERVER_NAME}",
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"根据知识库内容[1]，这是来自 {SERVER_NAME} 的非流式回答。",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            }
        )

    async def event_gen():
        for i in range(NUM_CHUNKS):
            await asyncio.sleep(CHUNK_INTERVAL_S)
            token = f"片段{i+1}" if i < NUM_CHUNKS - 1 else "。[1]"
            payload = {
                "id": f"chatcmpl-{SERVER_NAME}-stream",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": token},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        final_payload = {
            "id": f"chatcmpl-{SERVER_NAME}-stream",
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": NUM_CHUNKS, "total_tokens": 20 + NUM_CHUNKS},
        }
        yield f"data: {json.dumps(final_payload, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
