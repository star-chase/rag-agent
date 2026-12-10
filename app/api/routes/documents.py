"""文档路由：上传 / 列表 / 详情 / 删除 / 状态。"""
from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.core.deps import get_owned_document, get_owned_knowledge_base
from app.core.storage import get_storage, guess_file_type
from app.db.models import Chunk, Document, KnowledgeBase
from app.db.session import get_db
from app.schemas.document import ChunkOut, DocumentOut, DocumentStatusOut
from app.services.chat_service import invalidate_kb_cache
from app.services.ingest_service import make_storage_key, process_document
from app.workers.ingest_tasks import process_document_task

router = APIRouter(tags=["documents"])

MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10MB


@router.post(
    "/knowledge-bases/{kb_id}/documents",
    response_model=DocumentOut,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    kb_id: int,
    response: Response,
    file: UploadFile = File(...),
    kb: KnowledgeBase = Depends(get_owned_knowledge_base),
    db: AsyncSession = Depends(get_db),
) -> Document:
    """上传文档：先存对象存储，建记录后投递异步摄入任务。"""
    filename = file.filename or "unnamed"
    try:
        file_type = guess_file_type(filename)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from None

    data = await file.read()
    if not data:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="文件内容为空")
    if len(data) > MAX_UPLOAD_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"文件超过 {MAX_UPLOAD_SIZE // 1024 // 1024}MB 限制",
        )

    storage_key = make_storage_key(kb.id, filename)
    storage = get_storage()
    await storage.upload(storage_key, data, content_type=file.content_type)

    doc = Document(
        knowledge_base_id=kb.id,
        filename=filename,
        storage_key=storage_key,
        file_type=file_type,
        file_size=len(data),
    )
    try:
        db.add(doc)
        await db.flush()
        await db.commit()  # 先提交，让异步任务/新会话能看到该文档
        await db.refresh(doc)
    except Exception:
        await db.rollback()
        try:
            await storage.delete(storage_key)
        except Exception as cleanup_exc:  # noqa: BLE001 清理失败只记日志，不掩盖原始落库异常
            logger.warning("cleanup orphan upload failed for key={}: {}", storage_key, cleanup_exc)
        raise

    # 投递异步任务；本地调试（always_eager）时直接 await，避免事件循环嵌套；
    # 若调度失败则将已落库文档标为 failed 并返回 202，客户端可通过 /documents/{id}/retry 重试而非重复上传
    await _dispatch_ingest_or_mark_failed(db, doc, response, default_status=status.HTTP_201_CREATED)
    return doc


async def _dispatch_ingest_or_mark_failed(
    db: AsyncSession,
    doc: Document,
    response: Response | None,
    *,
    default_status: int,
) -> None:
    try:
        if settings.celery_task_always_eager:
            await process_document(doc.id)
            await db.refresh(doc)
        else:
            process_document_task.delay(doc.id)
        if response is not None:
            response.status_code = default_status
    except Exception as exc:  # noqa: BLE001
        logger.warning("dispatch ingest failed for doc_id={}: {}", doc.id, exc)
        await db.refresh(doc)
        if doc.status != "failed":
            doc.status = "failed"
            doc.error_message = str(exc)[:1000]
            await db.commit()
            await db.refresh(doc)
        if response is not None:
            response.status_code = status.HTTP_202_ACCEPTED


@router.post("/documents/{doc_id}/retry", response_model=DocumentOut)
async def retry_document_ingest(
    response: Response,
    doc: Document = Depends(get_owned_document),
    db: AsyncSession = Depends(get_db),
) -> Document:
    """重试失败状态的文档摄入。"""
    if doc.status != "failed":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="仅失败状态的文档支持重试摄入")
    doc.status = "pending"
    doc.error_message = None
    await db.commit()
    await db.refresh(doc)

    await _dispatch_ingest_or_mark_failed(
        db,
        doc,
        response,
        default_status=status.HTTP_200_OK if settings.celery_task_always_eager else status.HTTP_202_ACCEPTED,
    )
    return doc


@router.get("/knowledge-bases/{kb_id}/documents", response_model=list[DocumentOut])
async def list_documents(
    kb_id: int,
    kb: KnowledgeBase = Depends(get_owned_knowledge_base),
    db: AsyncSession = Depends(get_db),
) -> list[Document]:
    rows = await db.scalars(
        select(Document)
        .where(Document.knowledge_base_id == kb.id)
        .order_by(Document.id.desc())
    )
    return list(rows)


@router.get("/documents/{doc_id}", response_model=DocumentOut)
async def get_document(doc: Document = Depends(get_owned_document)) -> Document:
    return doc


@router.get("/documents/{doc_id}/chunks", response_model=list[ChunkOut])
async def list_document_chunks(
    doc: Document = Depends(get_owned_document),
    db: AsyncSession = Depends(get_db),
) -> list[Chunk]:
    """查看文档解析出的分块内容（演示台「查看内容」/排障用）。"""
    rows = await db.scalars(select(Chunk).where(Chunk.document_id == doc.id).order_by(Chunk.seq))
    return list(rows)


@router.get("/documents/{doc_id}/status", response_model=DocumentStatusOut)
async def get_document_status(doc: Document = Depends(get_owned_document)) -> DocumentStatusOut:
    return DocumentStatusOut(
        id=doc.id,
        status=doc.status,
        error_message=doc.error_message,
        chunk_count=doc.chunk_count,
    )


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    doc: Document = Depends(get_owned_document),
    db: AsyncSession = Depends(get_db),
) -> None:
    """删除文档：先提交数据库记录删除（级联删除 chunks），提交成功后再删对象存储文件并清缓存。"""
    kb_id = doc.knowledge_base_id
    storage_key = doc.storage_key
    await db.delete(doc)
    await db.commit()

    storage = get_storage()
    try:
        await storage.delete(storage_key)
    except Exception as exc:  # noqa: BLE001 对象不存在等不阻塞删除
        logger.warning("delete storage object failed after commit for key={}: {}", storage_key, exc)
    await invalidate_kb_cache(kb_id)
