# RAG Agent 检索质量评测（evals）

用固定的语料与查询集，对**真实的检索链路**（分块 → 向量化 → 向量 + 关键词 → RRF 融合 → 精排）算指标，
把"我觉得检索效果还行"换成一张可以对比、可以进 CI 的表。

- 语料：`evals/golden/corpus/*.md`（13 篇文档：12 篇企业制度短文档 + 1 篇多章节长文档 `engineering-handbook.md`）
- 查询：`evals/golden/queries.jsonl`（34 条：24 条基准 + 4 条长文档子章节查询 `long_doc` + 6 条错别字查询 `typo`（含 4 条可回答与 2 条不可回答））
- 运行环境：真实 PostgreSQL + pgvector（`docker compose up -d postgres`），复用 app 的分块器、查询改写与向量化服务
- 消融对比：
  - **通道消融**：仅关键词通道 vs 单条 CTE 混合检索；
  - **三策略全量分块对比**：`legacy`、`recursive`、`parent_child` 三套完整知识库分别跑全量标准题，同时汇报 Recall@k、MRR@5、端到端答案事实覆盖率，以及结构指标（跨章节拼接率、句中断裂率、长文档 Top-1 纯净章节命中率——注：跨章节与纯净命中率在结构上天然偏向新方案）；
  - **精排消融（真实 LLM 模式）**：`rrf` 直出 vs `llm` 批量打分精排；
  - **条件改写消融**：`rewrite=off`（独立实测延迟）vs `rewrite=on`，分别统计 `rewrite_llm_called`（调用改写 LLM 次数）与 `rewrite_applied`（采纳改写次数）；离线可用 `--simulate-rewriter` 在关键词零命中时置空首轮检索以验证改写触发与二次检索链路。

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

## 最近一次离线实测（2026-12-05，pg_jieba + fake embedding）

| 通道 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 仅关键词通道 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 7.7 | 10.8 |
| 混合检索（单条 CTE） | 0.727 | 0.909 | 1.000 | 0.839 | 0.879 | 12.2 | 14.0 |

其他指标：不可回答问题关键词零命中率 `1.000`、混合通道零命中率 `0.000`、引用格式覆盖率 `1.000`。

## 评测发现（这就是评测的价值）

- **离线混合通道对不可回答问题几乎总会返回候选片段**（零命中率 0.000）。fake 向量没有语义，余弦阈值被关掉，拒答靠系统提示词。
- **真实向量会按余弦相似度拒答**。低于 `RETRIEVAL_MIN_SIMILARITY`（默认 0.35）的候选不进模型；一个都不剩就直接回复「知识库中没有相关信息」。
- **改写调用次数与采纳次数必须分开看**：真实评测中，4 道不可回答题因首轮空召回确实调用了改写 LLM（拉高标准组 p95 从 `4565.8ms` 到 `6782.2ms`），但因本身无错字均未被采纳（`called=4, applied=0`）。

## 最近一次真实模式实测（2026-12-05，豆包 embedding 1024 维 + deepseek-flash）

报告：[`report-real.md`](report-real.md)。完整 13 篇语料 / 34 条查询（`embedding_mode=real`，`llm_mode=real`，单条 CTE + `iterative_scan`）。

| 通道 / 精排 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 仅关键词通道 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 9.9 | 13.3 |
| 混合检索（单条 CTE + RRF） | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2770.1 | 4357.2 |
| 混合检索（单条 CTE + LLM 精排） | 0.955 | 1.000 | 1.000 | 0.977 | 0.983 | 5779.0 | 9596.3 |

三策略全量分块对比（28 标准题）：文档级 Recall@1 / MRR@5 均为 `1.000`，端到端答案事实覆盖率 `legacy 0.917` vs `recursive 0.932` / `parent_child 0.932`；引用覆盖率 `1.000`，不可回答拒答率 `1.000`。
CI 默认仍走假向量，只做管道回归；这张表不进 CI 卡口。

- 离线模式下混合检索弱于关键词通道，是**伪向量无语义**导致的预期现象，不代表真实模型表现。

## 怎么扩

1. 往 `evals/golden/corpus/` 加 `.md` 文档；
2. 往 `evals/golden/queries.jsonl` 加查询，字段：
   `{"id": "q25", "question": "自然语言问题", "terms": ["关键词1", "关键词2"], "relevant": ["文档文件名.md"], "answerable": true}`；
   不可回答的查询把 `relevant` 留空、`answerable` 设为 `false`；
3. 重跑评测，`evals/report.md` 会连逐条明细一起更新。
