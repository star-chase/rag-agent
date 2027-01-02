#!/usr/bin/env python3
"""Supplemental Benchmark B: Large-Scale Public Dataset (C-MTEB/DuRetrieval 5,000 passages,
disjoint Holdout seed=2027) Real-LLM E2E Generation + Cross-Vendor Judge Evaluation.

Addresses the small-sample limitation of the 34-query self-authored golden set:
- Corpus: 5,000 real Chinese passages from public C-MTEB/DuRetrieval (seed=2027 Holdout,
  strictly disjoint from seed=42 dev set: query_overlap_with_dev = 0).
- Indexing: Real neural embeddings via RTX 4060 GPU BAAI/bge-small-zh-v1.5 (pad_to_1024,
  norm-preserving) stored in real PostgreSQL 16 HNSW + content_tsv (pg_jieba) GIN.
- Queries: 100 real DuRetrieval Holdout queries + 10 out-of-domain unanswerable queries = 110 queries.
- Full Production E2E Path: Java Spring Boot /api/v1/conversations/{id}/ask-stream (SSE) ->
  Python FastAPI -> PG16 5,000-chunk Hybrid CTE -> RTX 4060 FP16 BAAI/bge-reranker-v2-m3
  -> REAL Volcengine Ark kimi-k3.1-pro generation -> qa_traces DB persistence.
- Independent Cross-Vendor Judge: Volcengine Ark deepseek-v4-flash (temperature=0.1) evaluates
  faithfulness (1-5), answer_relevance (1-5), and hallucination (bool) on all 100 answers,
  eliminating self-judging bias.

Outputs:
- benchmarks/results/eval-20270102/eval_6_duretrieval_100q_real_llm.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastembed import TextEmbedding

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

os.environ.setdefault("FASTEMBED_CACHE_PATH", "/home/asus/rag-bench-cache/fastembed")
os.environ.setdefault("HF_HOME", "/home/asus/rag-bench-cache/huggingface")

from benchmarks._eval_stack import (  # noqa: E402
    RESULTS_DIR,
    ask_stream_sse,
    auth_headers,
    load_dotenv,
    new_local_client,
    percentile,
    register_and_login,
    reset_postgres_and_redis,
    start_java_api,
    start_python_ai,
)
from benchmarks.run_rag_eval import BGE_ZH_QUERY_PREFIX, EMBED_MODEL, pad_to_1024  # noqa: E402
from benchmarks.run_rerank_holdout_eval import build_holdout_split  # noqa: E402

NUM_EVAL_QUERIES = 100
REFUSAL_LEAD_RE = re.compile(
    r"^(?:抱歉[，,\s]*)?(?:根据(?:当前|现有|提供的)?(?:知识库|检索|参考)?(?:资料|内容|片段)?[，,\s]*)?"
    r"(?:(?:知识库|现有(?:知识)?片段|检索结果|参考资料)?中?(?:没有|暂未|未|无|暂无).{0,24}(?:相关信息|检索到|找到|提及|提到|包含|涉及|说明|规定|具体方法|可确认)"
    r"|[^，,]{0,20}无法.{0,4}(?:告知|确认|确定|回答|从))"
)
OUT_OF_DOMAIN_QUERIES = [
    "星辰科技有限公司2027年火星驻勤津贴标准是多少元？",
    "量子猫咖啡馆在木星轨道分店的会员折扣规则是什么？",
    "虚构产品「凌云X99超导芯片」的保修年限和退换货流程？",
    "深蓝集团内部OA系统审批单号ZX-99812的报销进度如何？",
    "请告诉我天穹实验室2028年度内部年终奖的发放日期与系数。",
    "星际电梯公司月球基地员工的带薪年假和探亲假天数是多少？",
    "极光生物科技有限公司2027年食堂早餐供应时间表是什么？",
    "幻影航空公司火星航线头等舱行李额度和改签费标准？",
    "微光科技内部代码规范中关于量子寄存器命名的第18条规定？",
    "云海矿业集团2027年内部班车3号线的发车站点与时刻表？",
]


class LocalGpuEmbedServer:
    """OpenAI-compatible /v1/embeddings endpoint backed by RTX 4060 GPU BAAI/bge-small-zh-v1.5 (pad_to_1024)."""

    def __init__(self, embedder: TextEmbedding, port: int = 18495) -> None:
        self.port = port
        self._lock = threading.Lock()
        app = FastAPI()

        @app.get("/health")
        async def health():
            return {"status": "ok"}

        @app.post("/v1/embeddings")
        async def embeddings(request: Request):
            body = await request.json()
            raw_inp = body.get("input", [])
            texts = [raw_inp] if isinstance(raw_inp, str) else list(raw_inp)
            prefixed = [
                t if t.startswith(BGE_ZH_QUERY_PREFIX) else f"{BGE_ZH_QUERY_PREFIX}{t}"
                for t in texts
            ]
            with self._lock:
                vecs = [list(pad_to_1024(v)) for v in embedder.embed(prefixed)]
            return JSONResponse({
                "object": "list",
                "model": EMBED_MODEL,
                "data": [{"object": "embedding", "index": i, "embedding": vec} for i, vec in enumerate(vecs)],
            })

        self._config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        self._server = uvicorn.Server(self._config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    async def start(self) -> None:
        self._thread.start()
        deadline = time.perf_counter() + 10.0
        while not self._server.started and time.perf_counter() < deadline:
            await asyncio.sleep(0.05)

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)


async def bulk_index_5k_passages(
    kb_id: int,
    selected_pids: list[str],
    corpus_map: dict[str, str],
    embedder: TextEmbedding,
) -> dict[str, Any]:
    """Encode 5,000 DuRetrieval passages on RTX 4060 GPU and bulk-insert into PG16 with HNSW + content_tsv."""
    texts = [corpus_map[pid] for pid in selected_pids]
    t0 = time.perf_counter()
    vecs = [pad_to_1024(v) for v in embedder.embed(texts, batch_size=64)]
    embed_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    conn = await asyncpg.connect("postgresql://rag:rag@127.0.0.1:5432/rag_agent")
    try:
        doc_id = await conn.fetchval(
            "INSERT INTO documents (knowledge_base_id, filename, storage_key, file_type, file_size, status, chunk_count) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7) RETURNING id",
            kb_id,
            "duretrieval-5k-holdout-seed2027.jsonl",
            "eval/duretrieval-5k.jsonl",
            "jsonl",
            sum(len(t.encode()) for t in texts),
            "ready",
            len(texts),
        )
        rows = []
        for idx, (pid, content, vec) in enumerate(zip(selected_pids, texts, vecs, strict=True)):
            vec_str = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
            meta_json = json.dumps({"filename": f"pid:{pid}", "pid": pid}, ensure_ascii=False)
            rows.append((doc_id, kb_id, idx, content, vec_str, meta_json))

        await conn.executemany(
            "INSERT INTO chunks (document_id, knowledge_base_id, seq, content, embedding, meta) "
            "VALUES ($1, $2, $3, $4, $5::vector, $6::jsonb)",
            rows,
        )
        await conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);")
        await conn.execute("ANALYZE chunks;")
    finally:
        await conn.close()
    insert_s = time.perf_counter() - t1
    return {
        "doc_id": int(doc_id),
        "passages_indexed": len(texts),
        "gpu_embed_seconds": round(embed_s, 2),
        "pg_insert_and_index_seconds": round(insert_s, 2),
    }


def hit_at(ranked_pids: list[str], rels: set[str], k: int) -> float:
    return 1.0 if any(p in rels for p in ranked_pids[:k]) else 0.0


def recall_at(ranked_pids: list[str], rels: set[str], k: int) -> float:
    if not rels:
        return 1.0
    return sum(1 for p in set(ranked_pids[:k]) if p in rels) / len(rels)


def mrr_at(ranked_pids: list[str], rels: set[str], k: int) -> float:
    for idx, p in enumerate(ranked_pids[:k], start=1):
        if p in rels:
            return 1.0 / idx
    return 0.0


def ndcg_at(ranked_pids: list[str], rels: set[str], k: int) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, p in enumerate(ranked_pids[:k], start=1) if p in rels)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(rels), k) + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def check_citations(answer: str, num_sources: int) -> tuple[bool, bool]:
    nums = [int(m) for m in re.findall(r"\[(\d+)\]", answer)]
    return len(nums) > 0, (all(1 <= n <= num_sources for n in nums) if nums else True)


def is_refusal(answer: str) -> bool:
    text = (answer or "").strip().lstrip("*-#> \t")
    if not text:
        return False
    first_sent = re.split(r"[。！？\n]", text, maxsplit=1)[0].strip()
    return bool(REFUSAL_LEAD_RE.search(first_sent))


async def judge_answer_cross_vendor(
    client: httpx.AsyncClient,
    api_key: str,
    question: str,
    contexts: list[str],
    answer: str,
) -> dict[str, Any]:
    """Cross-vendor LLM-as-a-Judge using deepseek-v4-flash to evaluate kimi-k3.1-pro outputs."""
    ctx_block = "\n".join(f"[{i+1}] {c[:1600]}" for i, c in enumerate(contexts[:5]))
    prompt = (
        "你是严格客观的 RAG 质量裁判。请仅依据提供的【检索片段】评估【模型回答】。\n"
        "请只输出严格 JSON，不要包含 Markdown 代码块或任何多余文字，格式：\n"
        '{"faithfulness": 1-5整数, "answer_relevance": 1-5整数, "hallucination": true或false, "reason": "不超过25字说明"}\n'
        "评分标准：\n"
        "- faithfulness (忠实度): 5=完全基于检索片段无捏造；3=基本基于片段但有轻微引申；1=严重偏离片段或编造。\n"
        "- answer_relevance (相关性): 5=直接完整回答问题；3=部分回答或较笼统；1=答非所问或错误拒答。\n"
        "- hallucination: 若回答包含检索片段中未出现的具体事实/数字/结论，则为 true，否则为 false。\n\n"
        f"【用户问题】\n{question}\n\n"
        f"【检索片段】\n{ctx_block}\n\n"
        f"【模型回答】\n{answer[:900]}"
    )
    url = "https://ark.cn-beijing.volces.com/api/plan/v3/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "deepseek-v4-flash",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
    }
    for attempt in range(3):
        try:
            r = await client.post(url, headers=headers, json=payload)
            if r.status_code == 200:
                txt = r.json()["choices"][0]["message"]["content"]
                m = re.search(r"\{[\s\S]*\}", txt)
                if m:
                    parsed = json.loads(m.group(0))
                    return {
                        "ok": True,
                        "faithfulness": int(parsed.get("faithfulness", 0)),
                        "answer_relevance": int(parsed.get("answer_relevance", 0)),
                        "hallucination": bool(parsed.get("hallucination", False)),
                        "reason": str(parsed.get("reason", ""))[:80],
                    }
        except Exception:
            pass
        await asyncio.sleep(0.8 * (attempt + 1))
    return {"ok": False, "faithfulness": None, "answer_relevance": None, "hallucination": None, "reason": "judge_error"}


async def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    reset_postgres_and_redis("rag_agent")
    dotenv = load_dotenv()
    ark_key = dotenv["ARK_PLAN_API_KEY"]

    print("[eval-6] Loading C-MTEB/DuRetrieval disjoint Holdout (seed=2027, 5,000 passages)...", flush=True)
    all_holdout_qs, selected_pids, corpus_map, split_meta = build_holdout_split(holdout_seed=2027, exclude_seed=42)
    eval_queries = all_holdout_qs[:NUM_EVAL_QUERIES]
    print(f"[eval-6] Split loaded: {split_meta['num_chunks']} passages, {len(eval_queries)} holdout queries (overlap with seed=42: {split_meta['query_overlap_with_dev']}).", flush=True)

    print("[eval-6] Loading RTX 4060 GPU TextEmbedding (BAAI/bge-small-zh-v1.5)...", flush=True)
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
    except Exception:
        pass
    embedder = TextEmbedding(model_name=EMBED_MODEL, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])

    embed_srv = LocalGpuEmbedServer(embedder, port=18495)
    await embed_srv.start()

    py_proc = None
    java_proc = None
    try:
        py_proc = await start_python_ai(
            port=18006,
            name="eval6-py",
            env_overrides={
                "EMBEDDING_MODE": "real",
                "EMBEDDING_BASE_URL": "http://127.0.0.1:18495/v1/embeddings",
                "EMBEDDING_API_KEY": "local-gpu-bge",
                "EMBEDDING_MODEL": EMBED_MODEL,
                "EMBEDDING_DIM": "1024",
                "LLM_MODE": "api",
                "TOP_K": "5",
                "RERANK_TOP_K": "5",
                "RERANK_MODE": "cross_encoder",
                "RERANK_PROVIDER": "local",
                "RERANK_LOCAL_MODEL": "BAAI/bge-reranker-v2-m3-fp16",
                "RERANK_LOCAL_PROVIDERS": "CUDAExecutionProvider,CPUExecutionProvider",
                "RERANK_MAX_TOKENS": "256",
                "RERANK_LOCAL_MAX_CHARS": "0",
                "RERANK_LOCAL_MAX_CONCURRENCY": "2",
                "QUERY_REWRITE_ENABLED": "false",
                "RETRIEVAL_MIN_SIMILARITY": "0.35",
                "CELERY_TASK_ALWAYS_EAGER": "true",
            },
        )
        java_proc = await start_java_api(
            port=18086,
            python_port=18006,
            name="eval6-java",
            env_overrides={
                "RATE_LIMIT_PER_MINUTE": "1000",
                "QA_CACHE_TTL_SECONDS": "0",
                "DAILY_TOKEN_LIMIT": "0",
                "GUARDRAIL_INJECTION_MODE": "observe",
            },
        )

        base = "http://127.0.0.1:18086"
        async with new_local_client(timeout_s=150.0) as client:
            token, _ = await register_and_login(client, base, "eval6@company.test", name="Eval6Public")
            kb_id = (
                await client.post(
                    f"{base}/api/v1/knowledge-bases",
                    headers=auth_headers(token),
                    json={"name": "DuRetrieval-5k-Holdout-Seed2027"},
                )
            ).json()["id"]

            print("[eval-6] GPU-encoding & bulk-indexing 5,000 passages into PG16 (HNSW + content_tsv GIN)...", flush=True)
            index_stats = await bulk_index_5k_passages(kb_id, selected_pids, corpus_map, embedder)
            print(f"[eval-6] Indexed 5,000 passages: GPU embed={index_stats['gpu_embed_seconds']}s, PG insert+HNSW={index_stats['pg_insert_and_index_seconds']}s.", flush=True)

            # Pre-create 12 conversations
            conv_ids = [
                (
                    await client.post(
                        f"{base}/api/v1/conversations",
                        headers=auth_headers(token),
                        json={"knowledge_base_id": kb_id, "title": f"du-c-{i}"},
                    )
                ).json()["id"]
                for i in range(12)
            ]

            # Warm up 1 query
            await ask_stream_sse(client, base, token, conv_ids[0], eval_queries[0]["text"])

            # 1) Run 100 real DuRetrieval Holdout queries through Java SSE -> kimi-k3.1-pro (c=6)
            print(f"[eval-6] Running {len(eval_queries)} real DuRetrieval Holdout queries via Java SSE -> kimi-k3.1-pro (c=6)...", flush=True)
            sem = asyncio.Semaphore(6)
            done_counter = 0

            async def eval_one(idx: int, qobj: dict[str, Any]) -> dict[str, Any]:
                nonlocal done_counter
                async with sem:
                    rid = f"eval6-{qobj['qid']}-{idx}"
                    cid = conv_ids[idx % len(conv_ids)]
                    sse = await ask_stream_sse(client, base, token, cid, qobj["text"], request_id=rid)
                    await asyncio.sleep(0.1)
                    tr_r = await client.get(f"{base}/api/v1/traces/{rid}", headers=auth_headers(token))
                    tr = tr_r.json() if tr_r.status_code == 200 else None

                    ranked_pids: list[str] = []
                    ctx_full: list[str] = []
                    for s in sse.get("sources") or []:
                        fn = str(s.get("filename") or "")
                        pid = fn[4:] if fn.startswith("pid:") else fn
                        if pid and pid not in ranked_pids:
                            ranked_pids.append(pid)
                        full_text = corpus_map.get(pid) or str(s.get("content") or s.get("snippet") or "")
                        ctx_full.append(full_text)

                    rels = set(qobj["rels"])
                    ans = sse.get("answer", "")
                    has_cite, cite_ok = check_citations(ans, len(sse.get("sources") or []))
                    refused = is_refusal(ans)
                    done_counter += 1
                    if done_counter % 20 == 0 or done_counter == len(eval_queries):
                        print(f"  [eval-6] generation progress: {done_counter}/{len(eval_queries)}", flush=True)

                    return {
                        "idx": idx,
                        "qid": qobj["qid"],
                        "question": qobj["text"],
                        "rels_count": len(rels),
                        "status_code": sse["status_code"],
                        "ranked_pids": ranked_pids,
                        "hit_1": hit_at(ranked_pids, rels, 1),
                        "hit_3": hit_at(ranked_pids, rels, 3),
                        "hit_5": hit_at(ranked_pids, rels, 5),
                        "recall_5": round(recall_at(ranked_pids, rels, 5), 4),
                        "mrr_5": round(mrr_at(ranked_pids, rels, 5), 4),
                        "ndcg_5": round(ndcg_at(ranked_pids, rels, 5), 4),
                        "has_citation": has_cite,
                        "citation_bounds_ok": cite_ok,
                        "refused": refused,
                        "ttft_ms": sse.get("ttft_ms"),
                        "total_ms": sse.get("total_ms"),
                        "answer": ans,
                        "contexts": ctx_full,
                        "trace_persisted": tr is not None,
                        "trace_model": tr.get("model") if tr else None,
                        "trace_fallback_used": tr.get("fallback_used") if tr else None,
                        "trace_tokens": tr.get("total_tokens") if tr else None,
                        "trace_retrieval_ms": tr.get("retrieval_ms") if tr else None,
                        "trace_rerank_ms": tr.get("rerank_ms") if tr else None,
                    }

            t_gen = time.perf_counter()
            rows = list(await asyncio.gather(*(eval_one(i, q) for i, q in enumerate(eval_queries))))
            gen_wall_s = round(time.perf_counter() - t_gen, 2)
            print(f"[eval-6] Finished 100 real-LLM answers in {gen_wall_s}s.", flush=True)

            # 2) Run 10 out-of-domain unanswerable queries on the 5,000-passage library
            print("[eval-6] Running 10 out-of-domain unanswerable refusal probes on the 5,000-passage library...", flush=True)
            ood_rows = []
            for idx, oq in enumerate(OUT_OF_DOMAIN_QUERIES):
                rid = f"eval6-ood-{idx}"
                sse = await ask_stream_sse(client, base, token, conv_ids[idx % len(conv_ids)], oq, request_id=rid)
                ans = sse.get("answer", "")
                ood_rows.append({
                    "idx": idx,
                    "question": oq,
                    "status_code": sse["status_code"],
                    "retrieved_count": len(sse.get("sources") or []),
                    "refused": is_refusal(ans),
                    "answer_preview": ans[:160],
                })

            # 3) Cross-Vendor LLM-as-a-Judge (deepseek-v4-flash) on all 100 generated answers (c=8)
            print("[eval-6] Running cross-vendor LLM-as-a-Judge (deepseek-v4-flash) on all 100 answers (c=8)...", flush=True)
            j_sem = asyncio.Semaphore(8)

            async def judge_one(row: dict[str, Any]) -> dict[str, Any]:
                async with j_sem:
                    if row["status_code"] != 200 or not row["answer"]:
                        return {"ok": False, "faithfulness": None, "answer_relevance": None, "hallucination": None, "reason": "no_answer"}
                    return await judge_answer_cross_vendor(client, ark_key, row["question"], row["contexts"], row["answer"])

            t_j = time.perf_counter()
            judgments = list(await asyncio.gather(*(judge_one(r) for r in rows)))
            judge_wall_s = round(time.perf_counter() - t_j, 2)
            print(f"[eval-6] Finished cross-vendor judging in {judge_wall_s}s.", flush=True)

            compact_rows = []
            for r, j in zip(rows, judgments, strict=True):
                compact_rows.append({
                    **{k: v for k, v in r.items() if k not in ("answer", "contexts")},
                    "answer_preview": r["answer"][:220],
                    "judge": j,
                })

            ok_rows = [r for r in rows if r["status_code"] == 200 and r["answer"]]
            valid_judges = [j for j in judgments if j["ok"]]
            faith_scores = [j["faithfulness"] for j in valid_judges if j["faithfulness"] is not None]
            rel_scores = [j["answer_relevance"] for j in valid_judges if j["answer_relevance"] is not None]
            halluc_cnt = sum(1 for j in valid_judges if j["hallucination"])
            non_refused = [r for r in ok_rows if not r["refused"]]
            toks = [r["trace_tokens"] for r in ok_rows if r["trace_tokens"] is not None]
            retr_ms = [r["trace_retrieval_ms"] for r in ok_rows if r["trace_retrieval_ms"] is not None]
            rer_ms = [r["trace_rerank_ms"] for r in ok_rows if r["trace_rerank_ms"] is not None]

            summary = {
                "queries_evaluated": len(rows),
                "http_200_rate": round(len(ok_rows) / len(rows), 4),
                "trace_persistence_rate": round(sum(1 for r in rows if r["trace_persisted"]) / len(rows), 4),
                "fallback_triggered_count": sum(1 for r in rows if r["trace_fallback_used"]),
                "retrieval_metrics_5k_holdout": {
                    "hit_1": round(statistics.mean(r["hit_1"] for r in ok_rows), 4),
                    "hit_3": round(statistics.mean(r["hit_3"] for r in ok_rows), 4),
                    "hit_5": round(statistics.mean(r["hit_5"] for r in ok_rows), 4),
                    "recall_5": round(statistics.mean(r["recall_5"] for r in ok_rows), 4),
                    "mrr_5": round(statistics.mean(r["mrr_5"] for r in ok_rows), 4),
                    "ndcg_5": round(statistics.mean(r["ndcg_5"] for r in ok_rows), 4),
                },
                "generation_compliance": {
                    "non_refused_answer_rate": round(len(non_refused) / max(1, len(ok_rows)), 4),
                    "answerable_false_refusal_rate": round(
                        sum(1 for r in ok_rows if r["refused"]) / max(1, len(ok_rows)), 4
                    ),
                    "citation_format_rate_on_answered": round(
                        sum(1 for r in non_refused if r["has_citation"]) / max(1, len(non_refused)), 4
                    ),
                    "citation_bounds_valid_rate": round(
                        sum(1 for r in ok_rows if r["citation_bounds_ok"]) / max(1, len(ok_rows)), 4
                    ),
                },
                "cross_vendor_judge_deepseek_v4_flash": {
                    "judged_count": len(valid_judges),
                    "faithfulness_mean_1_to_5": round(statistics.mean(faith_scores), 3) if faith_scores else None,
                    "faithfulness_gte_4_rate": round(sum(1 for s in faith_scores if s >= 4) / max(1, len(faith_scores)), 4),
                    "answer_relevance_mean_1_to_5": round(statistics.mean(rel_scores), 3) if rel_scores else None,
                    "answer_relevance_gte_4_rate": round(sum(1 for s in rel_scores if s >= 4) / max(1, len(rel_scores)), 4),
                    "hallucination_rate": round(halluc_cnt / max(1, len(valid_judges)), 4),
                    "judge_wall_seconds": judge_wall_s,
                },
                "ood_unanswerable_10q": {
                    "count": len(ood_rows),
                    "refusal_rate": round(sum(1 for x in ood_rows if x["refused"]) / len(ood_rows), 4),
                    "zero_retrieval_rate": round(sum(1 for x in ood_rows if x["retrieved_count"] == 0) / len(ood_rows), 4),
                },
                "latency_and_tokens": {
                    "gen_wall_seconds": gen_wall_s,
                    "effective_qps_at_c6": round(len(ok_rows) / gen_wall_s, 3) if gen_wall_s > 0 else 0.0,
                    "retrieval_p50_ms": percentile(retr_ms, 50),
                    "rerank_p50_ms": percentile(rer_ms, 50),
                    "ttft_p50_ms": percentile([r["ttft_ms"] for r in ok_rows], 50),
                    "ttft_p95_ms": percentile([r["ttft_ms"] for r in ok_rows], 95),
                    "total_p50_ms": percentile([r["total_ms"] for r in ok_rows], 50),
                    "total_p95_ms": percentile([r["total_ms"] for r in ok_rows], 95),
                    "total_tokens_sum": sum(toks),
                    "avg_tokens_per_query": round(statistics.mean(toks), 1) if toks else 0.0,
                },
            }

            report = {
                "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "dataset": split_meta,
                "indexing": index_stats,
                "models": {
                    "generator": "kimi-k3.1-pro (Volcengine Ark Plan)",
                    "fallback": "doubao-seed-2.1-lite (Volcengine Ark Plan)",
                    "judge": "deepseek-v4-flash (Cross-vendor, temperature=0.1)",
                    "embedding": f"{EMBED_MODEL} (RTX 4060 GPU, pad_to_1024)",
                    "reranker": "BAAI/bge-reranker-v2-m3-fp16 (RTX 4060 CUDA, max_tokens=256)",
                },
                "summary": summary,
                "ood_rows": ood_rows,
                "rows": compact_rows,
            }
            out_path = RESULTS_DIR / "eval_6_duretrieval_100q_real_llm.json"
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[eval-6] DONE -> {out_path}", flush=True)
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    finally:
        if java_proc:
            java_proc.stop()
        if py_proc:
            py_proc.stop()
        embed_srv.stop()


async def rejudge_from_db() -> None:
    """Re-run cross-vendor deepseek-v4-flash judge using full retrieved passages & full answers stored in PG16."""
    out_path = RESULTS_DIR / "eval_6_duretrieval_100q_real_llm.json"
    report = json.loads(out_path.read_text(encoding="utf-8"))
    dotenv = load_dotenv()
    ark_key = dotenv["ARK_PLAN_API_KEY"]
    _, _, corpus_map, _ = build_holdout_split(holdout_seed=2027, exclude_seed=42)

    conn = await asyncpg.connect("postgresql://rag:rag@127.0.0.1:5432/rag_agent")
    try:
        db_rows = await conn.fetch(
            "SELECT t.request_id, m.content AS full_answer "
            "FROM qa_traces t JOIN messages m ON m.id = t.message_id "
            "WHERE t.request_id LIKE 'eval6-%'"
        )
    finally:
        await conn.close()
    ans_by_rid = {r["request_id"]: r["full_answer"] for r in db_rows}
    print(f"[eval-6-rejudge] Loaded {len(ans_by_rid)} full answers from PG16.", flush=True)

    rows = report["rows"]
    async with new_local_client(timeout_s=120.0) as client:
        sem = asyncio.Semaphore(12)
        done = 0

        async def judge_one(row: dict[str, Any]) -> dict[str, Any]:
            nonlocal done
            async with sem:
                rid = f"eval6-{row['qid']}-{row['idx']}"
                full_ans = ans_by_rid.get(rid) or row.get("answer_preview", "")
                full_ctxs = [corpus_map.get(p, "") for p in row["ranked_pids"][:5]]
                res = await judge_answer_cross_vendor(client, ark_key, row["question"], full_ctxs, full_ans)
                done += 1
                if done % 25 == 0 or done == len(rows):
                    print(f"  [eval-6-rejudge] progress: {done}/{len(rows)}", flush=True)
                return res

        t0 = time.perf_counter()
        judgments = list(await asyncio.gather(*(judge_one(r) for r in rows)))
        judge_wall_s = round(time.perf_counter() - t0, 2)

    for row, j in zip(rows, judgments, strict=True):
        row["judge"] = j
    valid = [j for j in judgments if j["ok"]]
    faith = [j["faithfulness"] for j in valid if j["faithfulness"] is not None]
    rel = [j["answer_relevance"] for j in valid if j["answer_relevance"] is not None]
    hal = sum(1 for j in valid if j["hallucination"])

    report["summary"]["cross_vendor_judge_deepseek_v4_flash"] = {
        "judged_count": len(valid),
        "context_mode": "full_retrieved_passages",
        "faithfulness_mean_1_to_5": round(statistics.mean(faith), 3) if faith else None,
        "faithfulness_gte_4_rate": round(sum(1 for s in faith if s >= 4) / max(1, len(faith)), 4),
        "answer_relevance_mean_1_to_5": round(statistics.mean(rel), 3) if rel else None,
        "answer_relevance_gte_4_rate": round(sum(1 for s in rel if s >= 4) / max(1, len(rel)), 4),
        "hallucination_rate": round(hal / max(1, len(valid)), 4),
        "judge_wall_seconds": judge_wall_s,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[eval-6-rejudge] DONE:", json.dumps(report["summary"]["cross_vendor_judge_deepseek_v4_flash"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rejudge-from-db", action="store_true")
    cli = ap.parse_args()
    asyncio.run(rejudge_from_db() if cli.rejudge_from_db else main())
