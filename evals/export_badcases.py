#!/usr/bin/env python3
"""导出线上 Badcase 为离线评测 JSONL（P0-2 线上差评 -> 离线回归闭环）。

默认导出：点踩（rating='down'）、拒答（refused=true）、引用越界（citation_valid=false）或
发生过主备切换（fallback_used=true）的问答 Trace，并自动脱敏常见 PII 片段。

用法：
    python evals/export_badcases.py --since-days 7 --output evals/badcases.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import desc, or_, select

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.db.models.observability import MessageFeedback, QaTrace  # noqa: E402
from app.db.session import AsyncSessionLocal  # noqa: E402

_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-]{6,}")


def redact_text(text: str | None) -> str | None:
    if text is None:
        return None
    out = _PHONE_RE.sub("[PHONE]", text)
    out = _EMAIL_RE.sub("[EMAIL]", out)
    out = _KEY_RE.sub("[SECRET_KEY]", out)
    return out


def format_badcase_row(trace: QaTrace, feedback: MessageFeedback | None) -> dict[str, Any]:
    """将数据库记录转为兼容离线评测脚本（benchmarks/run_rag_eval.py）的 JSONL 样本。"""
    chunks = trace.retrieved_chunks or []
    retrieved_doc_ids = sorted(
        {
            int(c["document_id"])
            for c in chunks
            if isinstance(c, dict) and isinstance(c.get("document_id"), int)
        }
    )
    return {
        "request_id": trace.request_id,
        "path": trace.path,
        "kb_id": trace.knowledge_base_id,
        "query": redact_text(trace.question),
        "rewritten_query": redact_text(trace.rewritten_query),
        "retrieved_doc_ids": retrieved_doc_ids,
        "retrieved_chunks": chunks,
        "answer_preview": redact_text(trace.answer_preview),
        "model": trace.model,
        "model_target": trace.model_target,
        "fallback_used": bool(trace.fallback_used),
        "refused": bool(trace.refused),
        "rerank_fallback": bool(trace.rerank_fallback),
        "citation_valid": trace.citation_valid,
        "guardrail_flags": trace.guardrail_flags or [],
        "timings_ms": {
            "retrieval_ms": trace.retrieval_ms,
            "rerank_ms": trace.rerank_ms,
            "ttft_ms": trace.ttft_ms,
            "total_ms": trace.total_ms,
        },
        "feedback": (
            {
                "rating": feedback.rating,
                "reason_code": feedback.reason_code,
                "comment": redact_text(feedback.comment),
            }
            if feedback is not None
            else None
        ),
        "created_at": trace.created_at.isoformat() if trace.created_at else None,
    }


async def export_badcases(
    *,
    since_days: int = 7,
    include_refused: bool = True,
    include_invalid_citation: bool = True,
    include_fallback: bool = False,
    limit: int = 200,
    session_factory=None,
) -> list[dict[str, Any]]:
    factory = session_factory or AsyncSessionLocal
    since = datetime.now(UTC) - timedelta(days=max(1, since_days))
    conditions = [MessageFeedback.rating == "down"]
    if include_refused:
        conditions.append(QaTrace.refused.is_(True))
    if include_invalid_citation:
        conditions.append(QaTrace.citation_valid.is_(False))
    if include_fallback:
        conditions.append(QaTrace.fallback_used.is_(True))

    stmt = (
        select(QaTrace, MessageFeedback)
        .outerjoin(
            MessageFeedback,
            (MessageFeedback.message_id == QaTrace.message_id)
            & (MessageFeedback.user_id == QaTrace.user_id),
        )
        .where(QaTrace.created_at >= since, or_(*conditions))
        .order_by(desc(QaTrace.created_at))
        .limit(max(1, limit))
    )
    async with factory() as db:
        rows = (await db.execute(stmt)).all()
    return [format_badcase_row(trace, fb) for trace, fb in rows]


async def _cli() -> None:
    parser = argparse.ArgumentParser(description="Export online QA badcases to JSONL for offline regression.")
    parser.add_argument("--since-days", type=int, default=7)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--no-refused", action="store_true")
    parser.add_argument("--no-invalid-citation", action="store_true")
    parser.add_argument("--include-fallback", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("evals/badcases.jsonl"))
    args = parser.parse_args()

    items = await export_badcases(
        since_days=args.since_days,
        include_refused=not args.no_refused,
        include_invalid_citation=not args.no_invalid_citation,
        include_fallback=args.include_fallback,
        limit=args.limit,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Exported {len(items)} badcases -> {args.output}")


if __name__ == "__main__":
    asyncio.run(_cli())
