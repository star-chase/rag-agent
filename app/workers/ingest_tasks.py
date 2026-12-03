"""文档摄入的 Celery 任务。"""
import asyncio

from loguru import logger

from app.core.redis import close_redis
from app.db.session import create_ephemeral_session_factory
from app.services.ingest_service import process_document
from app.workers.celery_app import celery_app


async def _run_process_document_isolated(doc_id: int) -> None:
    """在独立事件循环中使用任务级 NullPool 引擎执行文档摄入，并在退出前释放 DB/Redis 资源。"""
    worker_engine, session_factory = create_ephemeral_session_factory()
    try:
        await process_document(doc_id, session_factory=session_factory)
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
def process_document_task(self, doc_id: int) -> None:
    """异步处理单篇文档；失败自动退避重试，重试耗尽则任务失败（文档已标记 failed）。"""
    logger.info("celery task start doc_id={}", doc_id)
    try:
        asyncio.run(_run_process_document_isolated(doc_id))
    except Exception as exc:  # noqa: BLE001
        logger.exception("celery task failed doc_id={}", doc_id)
        raise self.retry(exc=exc) from None  # type: ignore[misc]
