#!/usr/bin/env python3
"""Deterministic local OpenAI-compatible mock LLM SSE server for SSE connection-pool benchmarking."""
from __future__ import annotations

import asyncio
import json
import time
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI()

NUM_CHUNKS = 25
CHUNK_INTERVAL_S = 0.10  # 25 * 0.10s = 2.5s total streaming duration


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    is_stream = bool(body.get("stream", False))
    created = int(time.time())

    if not is_stream:
        return JSONResponse({
            "id": "chatcmpl-bench",
            "object": "chat.completion",
            "created": created,
            "model": "mock-bench-llm",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "根据知识库内容[1]，这是基准测试的非流式回答。"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
        })

    async def event_gen():
        for i in range(NUM_CHUNKS):
            await asyncio.sleep(CHUNK_INTERVAL_S)
            token = f"片段{i+1}" if i < NUM_CHUNKS - 1 else "。[1]"
            payload = {
                "id": "chatcmpl-bench-stream",
                "object": "chat.completion.chunk",
                "created": created,
                "model": "mock-bench-llm",
                "choices": [{
                    "index": 0,
                    "delta": {"content": token},
                    "finish_reason": None,
                }],
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        final_payload = {
            "id": "chatcmpl-bench-stream",
            "object": "chat.completion.chunk",
            "created": created,
            "model": "mock-bench-llm",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(final_payload)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")
