# RAG Agent 检索质量评测（evals）

用固定的语料与查询集，对**真实的检索链路**（分块 → 向量化 → 向量 + 关键词 → RRF 融合 → 精排）算指标，
把"我觉得检索效果还行"换成一张可以对比、可以进 CI 的表。

- 语料：`evals/golden/corpus/*.md`（13 篇文档：12 篇企业制度短文档 + 1 篇多章节长文档 `engineering-handbook.md`）
- 查询：`evals/golden/queries.jsonl`（34 条：24 条基准 + 4 条长文档子章节查询 `long_doc` + 6 条错别字查询 `typo`（含 4 条可回答与 2 条不可回答））
- 运行环境：真实 PostgreSQL + pgvector（`docker compose up -d postgres`），复用 app 的分块器、查询改写与向量化服务
- 消融对比：
  - **通道消融**：仅关键词通道 vs 混合检索；
  - **分块消融**：旧版段落硬切（`chunk_text_legacy`）vs 结构化递归分块（`chunk_document`）vs **父子块检索（`chunk_document_parent_child`，Small-to-Big）**，量化句中断裂率、跨章节拼接率与长文档检索指标；
  - **条件改写消融**：关闭改写（`rewrite=off`）vs 开启受限改写（`rewrite=on`），量化错别字子集召回提升、正常问题触发率与延迟增量。

## 指标定义

| 指标 | 含义 |
| --- | --- |
| Recall@1 / @3 / @5 | 期望文档是否出现在前 1 / 3 / 5 条检索结果里（文档级） |
| MRR@5 | 第一条命中结果的排名倒数均值，衡量"正确的答案排得够不够前" |
| nDCG@5 | 考虑排名位置的排序质量 |
| 关键词通道零命中率（不可回答） | 没有召回就没有可引用的内容，是拒答的前置条件 |
| 混合通道零命中率（不可回答） | fake 模式关闭余弦阈值，混合通道几乎总会返回候选；真实向量低于 `RETRIEVAL_MIN_SIMILARITY` 的候选会丢掉 |
| 引用格式覆盖率 | 回答里是否带 `[1]` 引用标注 |
| p50 / p95 延迟 | 单次检索耗时 |

## 怎么跑

```bash
# 1) 起一个带 pgvector 的数据库（宿主机 5432）
docker compose up -d postgres

# 2) 跑评测
TEST_DB_PORT=5432 TEST_DB_PASSWORD=rag PYTHONPATH=.deps python3 -m evals.run_evals --check --report evals/report.md
```

CI（`.github/workflows/ci.yml`）里 Redis 是 service container，PostgreSQL 用带 pg_jieba 的 compose 镜像，然后直接跑：

```bash
python -m evals.run_evals --check --report evals/report.md
```

## 离线模式与真实模式

| 模式 | 环境变量 | 说明 |
| --- | --- | --- |
| 离线（CI 默认） | `EMBEDDING_MODE=fake` `LLM_MODE=fake` | 向量是确定性**伪向量**（无语义），所以离线模式用查询自带的 `terms` 当检索词，指标只反映**管道行为**，用于回归卡口 |
| 真实 | `EMBEDDING_MODE=real` + `EMBEDDING_API_KEY` | 用真实 Embedding 模型跑同一套语料与查询，指标才代表检索质量 |

离线模式用**关键词通道**做阈值卡口（`recall@5 ≥ 0.95`、`recall@1 ≥ 0.85`、`MRR@5 ≥ 0.9`、
不可回答问题零命中率 `≥ 0.9`）；真实模式卡口自动切到混合检索（`recall@5 ≥ 0.9`）。

## 最近一次离线实测（2026-11-05 CI，pg_jieba + fake embedding）

| 通道 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 仅关键词通道 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.5 | 5.3 |
| 混合检索（向量 + 关键词 + RRF + 精排） | 0.833 | 0.889 | 1.000 | 0.889 | 0.916 | 7.7 | 710.6 |

其他指标：不可回答问题关键词零命中率 `1.000`、混合通道零命中率 `0.000`、引用格式覆盖率 `1.000`。
p95 被第一条查询的冷启动拉高。

## 评测发现（这就是评测的价值）

- **离线混合通道对不可回答问题几乎总会返回候选片段**（零命中率 0.000）。fake 向量没有语义，余弦阈值被关掉，拒答靠系统提示词。
- **真实向量会按余弦相似度拒答**。低于 `RETRIEVAL_MIN_SIMILARITY`（默认 0.35）的候选不进模型；一个都不剩就直接回复「知识库中没有相关信息」。

## 最近一次真实向量实测（2026-11-04，豆包 embedding 1024 维）

报告：[`report-real.md`](report-real.md)。同一套 12 篇语料 / 24 条查询（`embedding_mode=real`，`llm_mode=fake`）。

| 通道 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 仅关键词通道 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 7.1 | 8.5 |
| 混合检索（向量 + 关键词 + RRF + 精排） | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2749.2 | 6389.0 |

其他指标：不可回答问题关键词零命中率 `0.167`、混合通道零命中率 `0.667`、引用格式覆盖率 `1.000`。
CI 默认仍走假向量，只做管道回归；这张表不进 CI 卡口。

- 离线模式下混合检索弱于关键词通道，是**伪向量无语义**导致的预期现象，不代表真实模型表现。

## 怎么扩

1. 往 `evals/golden/corpus/` 加 `.md` 文档；
2. 往 `evals/golden/queries.jsonl` 加查询，字段：
   `{"id": "q25", "question": "自然语言问题", "terms": ["关键词1", "关键词2"], "relevant": ["文档文件名.md"], "answerable": true}`；
   不可回答的查询把 `relevant` 留空、`answerable` 设为 `false`；
3. 重跑评测，`evals/report.md` 会连逐条明细一起更新。
