"""文档摄入流水线：下载 -> 解析 -> 分块 -> 向量化 -> 入库。

刻意不用 LangChain/LlamaIndex，自己实现核心逻辑，便于讲清原理。
"""
import re
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from loguru import logger
from pypdf import PdfReader
from sqlalchemy import delete, update

from app.config import settings
from app.core.observability import AI_INGEST_DOCUMENTS, AI_INGEST_DURATION
from app.core.storage import get_storage
from app.db.models import Chunk, Document, ParentChunk
from app.db.models.document import (
    DOC_STATUS_FAILED,
    DOC_STATUS_PENDING,
    DOC_STATUS_PROCESSING,
    DOC_STATUS_READY,
)
from app.db.session import AsyncSessionLocal
from app.services import embedding_service

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
# 中文句末标点直接切；英文句末标点要求后接空白或行尾，避免切碎 3.14 / v1.2 / a@b.com / foo.md
_SENTENCE_END_RE = re.compile(r"(?:[。！？；][”’）】》\"'\)\]]*|[.!?;][\"'\)\]]*(?=\s|$))")


@dataclass(frozen=True)
class ChunkPiece:
    """单个文本分块及其所属章节路径。"""

    content: str
    section: str = ""


@dataclass(frozen=True)
class ParentChunkBundle:
    """父子块结构（Small-to-Big）：大粒度父块供 LLM 生成，细粒度子块建向量/全文索引。"""

    parent: ChunkPiece
    children: list[ChunkPiece]

# ---------- 解析 ----------

async def parse_document(data: bytes, file_type: str) -> str:
    """把原始文件解析为纯文本。"""
    if file_type == "pdf":
        return _parse_pdf(data)
    if file_type in ("md", "txt"):
        return data.decode("utf-8", errors="replace")
    raise ValueError(f"不支持的解析类型: {file_type}")


def _parse_pdf(data: bytes) -> str:
    import io

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append(f"--- page {i + 1} ---\n{text}")
    return "\n".join(pages)


# ---------- 分块 ----------


def _validate_chunk_params(chunk_size: int | None, overlap: int | None) -> tuple[int, int]:
    size = settings.chunk_size if chunk_size is None else chunk_size
    ov = settings.chunk_overlap if overlap is None else overlap
    if size <= 0:
        raise ValueError("chunk_size 必须为正数")
    if not 0 <= ov < size:
        raise ValueError(f"chunk_overlap 必须满足 0 <= overlap < chunk_size，当前 overlap={ov} chunk_size={size}")
    return size, ov


def chunk_text_legacy(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """旧版段落合并 + 超长段字符硬切分块器（保留供评测消融对照）。"""
    chunk_size, overlap = _validate_chunk_params(chunk_size, overlap)

    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}"
            continue
        if current:
            chunks.append(current)
            current = ""
        while len(para) > chunk_size:
            chunks.append(para[:chunk_size])
            para = para[chunk_size - overlap :]
        current = para
    if current:
        chunks.append(current)
    return chunks


def _update_fence_state(line: str, active_fence: tuple[str, int] | None) -> tuple[str, int] | None:
    match = _FENCE_RE.match(line)
    if match is None:
        return active_fence
    marker = match.group(1)
    if active_fence is None:
        return (marker[0], len(marker))
    fence_char, fence_len = active_fence
    if marker[0] == fence_char and len(marker) >= fence_len and line.strip() == marker:
        return None
    return active_fence


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """按 Markdown ATX 标题切分章节，保护围栏代码块内的 `#` 不被误判为标题。"""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_section = ""
    has_body = False
    active_fence: tuple[str, int] | None = None

    for line in normalized.split("\n"):
        prev_fence = active_fence
        active_fence = _update_fence_state(line, active_fence)
        in_code = prev_fence is not None or active_fence is not None

        heading_match = None if in_code else _HEADING_RE.match(line.strip())
        if heading_match is not None:
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            if has_body and current_lines:
                body = "\n".join(current_lines).strip()
                if body:
                    sections.append((current_section, body))
                current_lines = []
                has_body = False
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_section = " > ".join(item[1] for item in heading_stack)
            current_lines.append(line.rstrip())
            continue

        current_lines.append(line.rstrip())
        if line.strip():
            has_body = True

    tail = "\n".join(current_lines).strip()
    if tail:
        sections.append((current_section, tail))
    return sections


def _split_paragraphs(section_text: str) -> list[str]:
    """按空行切分段落，同时保持围栏代码块内部空行不断裂。"""
    paragraphs: list[str] = []
    buf: list[str] = []
    active_fence: tuple[str, int] | None = None

    for line in section_text.split("\n"):
        prev_fence = active_fence
        active_fence = _update_fence_state(line, active_fence)
        in_code = prev_fence is not None or active_fence is not None

        if not in_code and not line.strip():
            para = "\n".join(buf).strip()
            if para:
                paragraphs.append(para)
            buf = []
        else:
            buf.append(line)

    tail = "\n".join(buf).strip()
    if tail:
        paragraphs.append(tail)
    return paragraphs


def _split_sentences(line: str) -> list[str]:
    """按中英文句末标点切分句子，保留末尾标点，不切碎小数/版本号/文件名。"""
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END_RE.finditer(line):
        end = match.end()
        piece = line[start:end].strip()
        if piece:
            sentences.append(piece)
        start = end
    tail = line[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences or ([line.strip()] if line.strip() else [])


def _sentence_joiner(prev_text: str, next_text: str) -> str:
    if not prev_text or not next_text:
        return ""
    if prev_text[-1].isascii() and next_text[0].isascii():
        return " "
    return ""


def _join_units(units: list[tuple[str, str]]) -> str:
    if not units:
        return ""
    parts = [units[0][0]]
    for text, sep in units[1:]:
        parts.append(sep)
        parts.append(text)
    return "".join(parts)


def _split_section(section_path: str, section_text: str, chunk_size: int, overlap: int) -> list[ChunkPiece]:
    if len(section_text) <= chunk_size:
        return [ChunkPiece(content=section_text, section=section_path)]

    raw_prefix = f"[章节: {section_path}]\n" if section_path else ""
    prefix = raw_prefix if raw_prefix and len(raw_prefix) < chunk_size // 3 else ""

    pieces: list[ChunkPiece] = []
    current_units: list[tuple[str, str]] = []

    def current_limit() -> int:
        return chunk_size if not pieces else chunk_size - len(prefix)

    def current_overlap(limit: int) -> int:
        return min(overlap, max(0, limit - 1))

    def emit(body: str) -> None:
        if not body:
            return
        content = f"{prefix}{body}" if pieces and prefix else body
        pieces.append(ChunkPiece(content=content, section=section_path))

    def emit_hard_split(long_text: str) -> None:
        remaining = long_text
        while remaining:
            lim = current_limit()
            if len(remaining) <= lim:
                emit(remaining)
                break
            emit(remaining[:lim])
            ov = current_overlap(lim)
            remaining = remaining[lim - ov :]

    def flush(next_unit: str | None = None, next_sep: str = "\n\n") -> None:
        nonlocal current_units
        if not current_units:
            return
        emit(_join_units(current_units))
        if next_unit is None:
            current_units = []
            return
        next_lim = current_limit()
        ov_budget = current_overlap(next_lim)
        if ov_budget <= 0:
            current_units = []
            return
        tail: list[tuple[str, str]] = []
        for idx in range(len(current_units) - 1, -1, -1):
            candidate = current_units[idx:]
            tail_text = _join_units(candidate)
            if len(tail_text) <= ov_budget and len(tail_text) + len(next_sep) + len(next_unit) <= next_lim:
                tail = candidate
            else:
                break
        current_units = [(tail[0][0], ""), *tail[1:]] if tail else []

    def append_unit(unit: str, sep: str) -> None:
        nonlocal current_units
        lim = current_limit()
        if not current_units:
            if len(unit) <= lim:
                current_units = [(unit, "")]
                return
            emit_hard_split(unit)
            return

        if len(_join_units(current_units)) + len(sep) + len(unit) <= lim:
            current_units.append((unit, sep))
            return

        flush(next_unit=unit, next_sep=sep)
        lim = current_limit()
        if current_units and len(_join_units(current_units)) + len(sep) + len(unit) <= lim:
            current_units.append((unit, sep))
            return
        if len(unit) <= lim:
            current_units = [(unit, "")]
            return
        flush()
        emit_hard_split(unit)

    for para in _split_paragraphs(section_text):
        if len(para) <= current_limit():
            append_unit(para, "\n\n")
            continue
        lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
        for line_idx, line in enumerate(lines):
            line_sep = "\n\n" if line_idx == 0 else "\n"
            if len(line) <= current_limit():
                append_unit(line, line_sep)
                continue
            sentences = _split_sentences(line)
            for sent_idx, sent in enumerate(sentences):
                prev_text = current_units[-1][0] if current_units else ""
                sent_sep = line_sep if sent_idx == 0 else _sentence_joiner(prev_text, sent)
                if len(sent) <= current_limit():
                    append_unit(sent, sent_sep)
                else:
                    flush()
                    emit_hard_split(sent)

    flush()
    return pieces


def chunk_document(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[ChunkPiece]:
    """结构化递归分块：Markdown 标题 -> 段落 -> 换行/句子 -> 字符硬切兜底。"""
    chunk_size, overlap = _validate_chunk_params(chunk_size, overlap)
    pieces: list[ChunkPiece] = []
    for section_path, section_text in _split_markdown_sections(text):
        pieces.extend(_split_section(section_path, section_text, chunk_size, overlap))
    return pieces


def chunk_document_parent_child(
    text: str,
    *,
    parent_size: int | None = None,
    parent_overlap: int | None = None,
    child_size: int | None = None,
    child_overlap: int | None = None,
) -> list[ParentChunkBundle]:
    """父子块分层切分（Small-to-Big）：

    1. 父层：复用结构化递归分块按章节/段落生成大粒度父块（默认 1200 字符），保留完整上下文；
    2. 子层：在每个父块内部进一步按段落/换行/句子切出高语义密度子块（默认 300 字符）建索引；
       若父块本身短于 child_size，则直接作为单子块，不做无意义拆碎。
    """
    p_size = settings.parent_chunk_size if parent_size is None else parent_size
    p_ov = settings.parent_chunk_overlap if parent_overlap is None else parent_overlap
    c_size = settings.child_chunk_size if child_size is None else child_size
    c_ov = settings.child_chunk_overlap if child_overlap is None else child_overlap

    p_size, p_ov = _validate_chunk_params(p_size, p_ov)
    c_size, c_ov = _validate_chunk_params(c_size, c_ov)
    if c_size > p_size:
        raise ValueError(f"child_chunk_size ({c_size}) 不能大于 parent_chunk_size ({p_size})")

    parents = chunk_document(text, chunk_size=p_size, overlap=p_ov)
    bundles: list[ParentChunkBundle] = []
    for parent in parents:
        # 若父块是续块已带 `[章节: ...]\n`，拆子块前先剥掉前缀再由 _split_section 统一注入，避免重复前缀
        raw_prefix = f"[章节: {parent.section}]\n" if parent.section else ""
        clean_body = (
            parent.content[len(raw_prefix) :]
            if raw_prefix and parent.content.startswith(raw_prefix)
            else parent.content
        )
        children = _split_section(parent.section, clean_body, c_size, c_ov) or [parent]
        # 若父块本身带章节前缀且拆出多个子块，确保首子块同样带章节路径（超长路径时遵循 < c_size // 3 保护）
        if (
            raw_prefix
            and parent.content.startswith(raw_prefix)
            and len(raw_prefix) < c_size // 3
            and children
            and not children[0].content.startswith(raw_prefix)
            and len(raw_prefix) + len(children[0].content) <= c_size
        ):
            children[0] = ChunkPiece(content=f"{raw_prefix}{children[0].content}", section=parent.section)
        bundles.append(ParentChunkBundle(parent=parent, children=children))
    return bundles


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """向后兼容的纯文本分块入口，底层走结构化递归分块。"""
    return [piece.content for piece in chunk_document(text, chunk_size=chunk_size, overlap=overlap)]


async def persist_document_chunks(
    db,
    doc: Document,
    text: str,
    *,
    strategy: str | None = None,
    extra_meta: dict[str, object] | None = None,
) -> int:
    """按配置策略分块、批量向量化并写入数据库（支持 recursive / parent_child / legacy）。

    - recursive（默认）：单层结构化递归分块直接写入 chunks；
    - parent_child：先落库 parent_chunks（不向量化），再仅对子块批量向量化并写入 chunks(parent_id=parent.id)；
    - legacy：旧版段落硬切，仅供评测消融对照。
    """
    active_strategy = (strategy or settings.chunk_strategy or "recursive").strip().lower()
    if active_strategy not in {"recursive", "parent_child", "legacy"}:
        raise ValueError(f"不支持的 chunk_strategy: {active_strategy}")

    await db.execute(delete(Chunk).where(Chunk.document_id == doc.id))
    await db.execute(delete(ParentChunk).where(ParentChunk.document_id == doc.id))

    base_extra = dict(extra_meta) if extra_meta else {}

    if active_strategy == "parent_child":
        bundles = chunk_document_parent_child(text)
        if not bundles:
            raise ValueError("文档无法分块")

        flat_children: list[tuple[int, int, int, ChunkPiece]] = []
        parent_rows: list[ParentChunk] = []
        for p_idx, bundle in enumerate(bundles):
            p_meta: dict[str, object] = {
                "filename": doc.filename,
                "parent_index": p_idx,
                "parent_count": len(bundles),
                "child_count": len(bundle.children),
                "strategy": "parent_child",
                **base_extra,
            }
            if bundle.parent.section:
                p_meta["section"] = bundle.parent.section
            parent_row = ParentChunk(
                document_id=doc.id,
                knowledge_base_id=doc.knowledge_base_id,
                seq=p_idx,
                content=bundle.parent.content,
                meta=p_meta,
            )
            db.add(parent_row)
            parent_rows.append(parent_row)
            for c_idx, child_piece in enumerate(bundle.children):
                flat_children.append((p_idx, c_idx, len(bundle.children), child_piece))

        await db.flush()  # 获取 parent_rows[*].id 供子块外键关联
        vectors = await embedding_service.embed_texts([item[3].content for item in flat_children])
        total_children = len(flat_children)
        for seq, ((p_idx, c_idx, siblings_count, child_piece), vec) in enumerate(
            zip(flat_children, vectors, strict=True)
        ):
            c_meta: dict[str, object] = {
                "filename": doc.filename,
                "chunk_index": seq,
                "chunk_count": total_children,
                "strategy": "parent_child",
                "parent_index": p_idx,
                "parent_count": len(bundles),
                "child_index_in_parent": c_idx,
                "child_count_in_parent": siblings_count,
                **base_extra,
            }
            if child_piece.section:
                c_meta["section"] = child_piece.section
            db.add(
                Chunk(
                    document_id=doc.id,
                    knowledge_base_id=doc.knowledge_base_id,
                    parent_id=parent_rows[p_idx].id,
                    seq=seq,
                    content=child_piece.content,
                    embedding=vec,
                    meta=c_meta,
                )
            )
        doc.chunk_count = total_children
        return total_children

    pieces: list[ChunkPiece] = (
        chunk_document(text)
        if active_strategy == "recursive"
        else [ChunkPiece(content=c) for c in chunk_text_legacy(text)]
    )
    if not pieces:
        raise ValueError("文档无法分块")

    vectors = await embedding_service.embed_texts([piece.content for piece in pieces])
    for i, (piece, vec) in enumerate(zip(pieces, vectors, strict=True)):
        meta: dict[str, object] = {
            "filename": doc.filename,
            "chunk_index": i,
            "chunk_count": len(pieces),
            "strategy": active_strategy,
            **base_extra,
        }
        if piece.section:
            meta["section"] = piece.section
        db.add(
            Chunk(
                document_id=doc.id,
                knowledge_base_id=doc.knowledge_base_id,
                parent_id=None,
                seq=i,
                content=piece.content,
                embedding=vec,
                meta=meta,
            )
        )
    doc.chunk_count = len(pieces)
    return len(pieces)


# ---------- 主流程 ----------

async def process_document(
    doc_id: int,
    session_factory=None,
    *,
    is_retry: bool = False,
    is_final_attempt: bool = True,
    event_key: str | None = None,
    require_pending: bool = False,
) -> None:
    """执行单篇文档的完整摄入流程（由 Celery worker 异步调用）。

    当携带 event_key（来自 Outbox / 异步派发）或显式 require_pending=True 时，启用消费端原子条件
    状态机抢占（UPDATE ... WHERE status='pending'），保证重复投递严格幂等跳过。
    """
    factory = session_factory or AsyncSessionLocal
    kb_id: int | None = None
    t0 = time.perf_counter()
    enforce_claim = require_pending or bool(event_key)
    async with factory() as db:
        if enforce_claim:
            allowed_from = (
                (DOC_STATUS_PENDING, DOC_STATUS_PROCESSING, DOC_STATUS_FAILED)
                if is_retry
                else (DOC_STATUS_PENDING,)
            )
            claimed = await db.execute(
                update(Document)
                .where(Document.id == doc_id, Document.status.in_(allowed_from))
                .values(status=DOC_STATUS_PROCESSING)
            )
            if (claimed.rowcount or 0) == 0:
                existing = await db.get(Document, doc_id)
                if existing is None:
                    logger.warning("document {} not found, skip", doc_id)
                    return
                logger.info(
                    "document {} status={} event_key={}, skip duplicate/stale ingest",
                    doc_id,
                    existing.status,
                    event_key or "-",
                )
                AI_INGEST_DOCUMENTS.labels(status="skipped_duplicate").inc()
                return
            await db.commit()

        doc = await db.get(Document, doc_id)
        if doc is None:
            logger.warning("document {} not found, skip", doc_id)
            return

        try:
            if not enforce_claim:
                doc.status = DOC_STATUS_PROCESSING
                await db.flush()
            logger.info("start processing document {} ({}) event_key={}", doc.id, doc.filename, event_key or "-")

            # 1. 下载原始文件
            storage = get_storage()
            raw = await storage.download(doc.storage_key)

            # 2. 解析为文本
            text = await parse_document(raw, doc.file_type)
            if not text.strip():
                raise ValueError("文档解析结果为空")

            # 3-5. 分块 + 批量向量化 + 删除旧块并写入新块（支持 recursive / parent_child）
            chunk_count = await persist_document_chunks(db, doc, text)

            doc.status = DOC_STATUS_READY
            doc.chunk_count = chunk_count
            doc.error_message = None
            kb_id = doc.knowledge_base_id
            await db.commit()
            AI_INGEST_DOCUMENTS.labels(status="ready").inc()
            AI_INGEST_DURATION.observe(time.perf_counter() - t0)
            logger.info(
                "document {} ready, {} chunks (strategy={})",
                doc.id,
                chunk_count,
                settings.chunk_strategy,
            )
        except Exception as exc:  # noqa: BLE001
            try:
                await db.rollback()
                if is_final_attempt:
                    failed_doc = await db.get(Document, doc_id)
                    if failed_doc is not None:
                        failed_doc.status = DOC_STATUS_FAILED
                        failed_doc.error_message = str(exc)[:1000]
                        await db.commit()
                    AI_INGEST_DOCUMENTS.labels(status="failed").inc()
                else:
                    AI_INGEST_DOCUMENTS.labels(status="retrying").inc()
            except Exception as mark_exc:  # noqa: BLE001 回滚或回写失败状态出错只记日志，不掩盖原始异常
                logger.error("document {} mark failed error: {}", doc_id, mark_exc)
                try:
                    await db.rollback()
                except Exception:  # noqa: BLE001
                    pass
            logger.error("document {} failed (final={}): {}", doc_id, is_final_attempt, exc)
            raise

    if kb_id is not None:
        from app.services.chat_service import invalidate_kb_cache

        await invalidate_kb_cache(kb_id)


def make_storage_key(kb_id: int, filename: str) -> str:
    """生成对象存储键：kb/<kb_id>/<uuid>/<filename>，清洗路径分隔符与控制字符。"""
    safe_name = (
        (filename or "unnamed")
        .replace("\\", "_")
        .replace("/", "_")
        .replace("..", "_")
        .replace("\r", "_")
        .replace("\n", "_")
        .replace("\x00", "_")
    )
    return f"kb/{kb_id}/{uuid.uuid4().hex}/{safe_name}"


def split_into_batches(items: Iterable, size: int) -> Iterable[list]:
    """通用分批工具。"""
    batch = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch
