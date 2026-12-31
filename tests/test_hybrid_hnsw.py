"""混合 CTE 向量分支：使用 HNSW 索引，并保持知识库隔离与候选数量。"""
import math
import uuid

from sqlalchemy import text

from app.config import settings
from app.db.models import Chunk, Document, KnowledgeBase, User
from app.services import rag_service


def _vec(angle: float) -> list[float]:
    v = [0.0] * settings.embedding_dim
    v[0] = math.cos(angle)
    v[1] = math.sin(angle)
    return v


async def test_hybrid_vector_branch_uses_hnsw_and_keeps_kb_isolation(db_session):
    db = db_session
    user = User(email=f"hnsw-{uuid.uuid4().hex}@example.com", hashed_password="x", name="hnsw")
    db.add(user)
    await db.flush()

    # 其他知识库的向量更接近查询向量，目标知识库的候选仍须全部来自自身。
    specs = []
    for name, count, start in [("target", 12, 0.3), ("other", 80, 0.0)]:
        kb = KnowledgeBase(name=name, owner_id=user.id)
        db.add(kb)
        await db.flush()
        doc = Document(knowledge_base_id=kb.id, filename=f"{name}.txt", storage_key=f"test/{name}.txt",
                       file_type="txt", file_size=1, status="ready", chunk_count=count)
        db.add(doc)
        await db.flush()
        for i in range(count):
            db.add(Chunk(document_id=doc.id, knowledge_base_id=kb.id, seq=i,
                         content=f"无关内容{i}", embedding=_vec(start + i * 0.002)))
        specs.append(kb.id)
    await db.flush()
    target, other = specs

    try:
        existed = await db.scalar(text("SELECT to_regclass('idx_chunks_embedding_hnsw') IS NOT NULL"))
        await db.execute(text(
            "CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)"
        ))
        await rag_service._enable_hnsw_iterative_scan(db)
        # 小表上规划器通常偏好顺序扫描；禁用其余路径以验证 SQL 写法允许使用 HNSW。
        for opt in ("enable_seqscan", "enable_bitmapscan", "enable_sort"):
            await db.execute(text(f"SET LOCAL {opt} = off"))

        sql = rag_service._build_hybrid_cte_sql(rag_service._vector_cast_type())
        params = {
            "kb_id": target,
            "qvec": rag_service._vector_literal(_vec(0.0)),
            "query": "zzzzqqqq",
            "cand_limit": 10,
            "term_limit": 16,
            "rrf_k": 60,
        }
        plan_rows = (await db.execute(text("EXPLAIN " + sql.text), params)).all()
        plan = "\n".join(str(r[0]) for r in plan_rows)
        assert "idx_chunks_embedding_hnsw" in plan, plan

        hits, _ = await rag_service._hybrid_search_cte(db, target, _vec(0.0), "zzzzqqqq", cand_limit=10)
        assert len(hits) == 10
        assert all(h.chunk.knowledge_base_id == target for h in hits)
        assert other not in {h.chunk.knowledge_base_id for h in hits}
        sims = [h.similarity for h in hits]
        assert sims == sorted(sims, reverse=True)
        assert [h.chunk.seq for h in hits] == list(range(10))

        # 目标库不足 cand_limit 时返回该库全部记录，不借用其他库。
        hits_all, _ = await rag_service._hybrid_search_cte(db, target, _vec(0.0), "zzzzqqqq", cand_limit=20)
        assert len(hits_all) == 12
        assert all(h.chunk.knowledge_base_id == target for h in hits_all)
        if not existed:
            await db.execute(text("DROP INDEX idx_chunks_embedding_hnsw"))
    finally:
        await db.rollback()
