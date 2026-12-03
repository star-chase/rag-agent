"""文档摄入流水线：下载 -> 解析 -> 分块 -> 向量化 -> 入库。

刻意不用 LangChain/LlamaIndex，自己实现核心逻辑，便于讲清原理。
"""
import re
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from loguru import logger
from pypdf import PdfReader
from sqlalchemy import delete

from app.config import settings
from app.core.storage import get_storage
from app.db.models import Chunk, Document
from app.db.models.document import (
    DOC_STATUS_FAILED,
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


def chunk_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    """向后兼容的纯文本分块入口，底层走结构化递归分块。"""
    return [piece.content for piece in chunk_document(text, chunk_size=chunk_size, overlap=overlap)]


# ---------- 主流程 ----------

async def process_document(doc_id: int, session_factory=None) -> None:
    """执行单篇文档的完整摄入流程（由 Celery worker 异步调用）。"""
    factory = session_factory or AsyncSessionLocal
    async with factory() as db:
        doc = await db.get(Document, doc_id)
        if doc is None:
            logger.warning("document {} not found, skip", doc_id)
            return

        try:
            doc.status = DOC_STATUS_PROCESSING
            await db.flush()
            logger.info("start processing document {} ({})", doc.id, doc.filename)

            # 1. 下载原始文件
            storage = get_storage()
            raw = await storage.download(doc.storage_key)

            # 2. 解析为文本
            text = await parse_document(raw, doc.file_type)
            if not text.strip():
                raise ValueError("文档解析结果为空")

            # 3. 分块（结构化递归分块，保留章节路径）
            pieces = chunk_document(text)
            if not pieces:
                raise ValueError("文档无法分块")

            # 4. 向量化（分批）
            vectors = await embedding_service.embed_texts([piece.content for piece in pieces])

            # 5. 删除旧块（支持重新处理）并写入新块
            await db.execute(delete(Chunk).where(Chunk.document_id == doc.id))
            for i, (piece, vec) in enumerate(zip(pieces, vectors, strict=True)):
                meta: dict[str, object] = {
                    "filename": doc.filename,
                    "chunk_index": i,
                    "chunk_count": len(pieces),
                }
                if piece.section:
                    meta["section"] = piece.section
                db.add(
                    Chunk(
                        document_id=doc.id,
                        knowledge_base_id=doc.knowledge_base_id,
                        seq=i,
                        content=piece.content,
                        embedding=vec,
                        meta=meta,
                    )
                )

            doc.status = DOC_STATUS_READY
            doc.chunk_count = len(pieces)
            doc.error_message = None
            kb_id = doc.knowledge_base_id
            await db.commit()
            logger.info("document {} ready, {} chunks", doc.id, len(pieces))
            from app.services.chat_service import invalidate_kb_cache

            await invalidate_kb_cache(kb_id)
        except Exception as exc:  # noqa: BLE001
            doc.status = DOC_STATUS_FAILED
            doc.error_message = str(exc)[:1000]
            await db.commit()
            logger.error("document {} failed: {}", doc.id, exc)
            raise


def make_storage_key(kb_id: int, filename: str) -> str:
    """生成对象存储键：kb/<kb_id>/<uuid>/<filename>。"""
    return f"kb/{kb_id}/{uuid.uuid4().hex}/{filename}"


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
