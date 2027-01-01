"""文档摄入的 Celery 任务（支持 X-Request-Id 全链路透传与终态失败判定）。"""
from __future__ import annotations

import asyncio

from loguru import logger

from app.core.observability import configure_logging, reset_request_id, set_request_id
from app.core.redis import close_redis
from app.db.session import create_ephemeral_session_factory
from app.services.ingest_service import process_document
from app.workers.celery_app import celery_app

configure_logging()


async def _run_process_document_isolated(
    doc_id: int,
    *,
    is_retry: bool = False,
    is_final_attempt: bool = True,
    event_key: str | None = None,
) -> None:
    """在独立事件循环中使用任务级 NullPool 引擎执行文档摄入，并在退出前释放 DB/Redis 资源。"""
    worker_engine, session_factory = create_ephemeral_session_factory()
    try:
        await process_document(
            doc_id,
            session_factory=session_factory,
            is_retry=is_retry,
            is_final_attempt=is_final_attempt,
            event_key=event_key,
        )
    finally:
        await close_redis()
        await worker_engine.dispose()


@celery_app.task(
    name="ingest.process_document",
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=60,
    retry_jitter=True,
    max_retries=3,
)
def process_document_task(
    self,
    doc_id: int,
    request_id: str | None = None,
    event_key: str | None = None,
) -> None:
    """异步处理单篇文档；透传 request_id 至 Worker 日志，失败自动退避重试，仅末次耗尽时标记 failed。"""
    retries = int(getattr(self.request, "retries", 0) or 0)
    max_retries = int(getattr(self, "max_retries", 3) or 0)
    is_final = retries >= max_retries
    token = set_request_id(request_id)
    try:
        with logger.contextualize(request_id=request_id or "-"):
            logger.info(
                "celery task start doc_id={} event_key={} retry={}/{}",
                doc_id,
                event_key or "-",
                retries,
                max_retries,
            )
            try:
                asyncio.run(
                    _run_process_document_isolated(
                        doc_id,
                        is_retry=retries > 0,
                        is_final_attempt=is_final,
                        event_key=event_key,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("celery task failed doc_id={} retry={}/{}", doc_id, retries, max_retries)
                raise self.retry(exc=exc) from None  # type: ignore[misc]
    finally:
        reset_request_id(token)
