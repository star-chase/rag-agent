# RAG Agent 五大维度全链路实测与审计报告（2027-01-02）

> **评测目标**：在完成 P0 + P1 企业级演进后，基于真实 PostgreSQL 16（`pgvector` + `pg_jieba`）、Redis 7、Java Spring Boot 3.4（JDK 21）、Python FastAPI（本机 RTX 4060 Laptop GPU FP16 精排）与火山方舟 Agent Plan 真实线上模型栈，系统性评测 **① 真实模型质量、② 高并发性能、③ 正确性、④ 可靠性与水平可扩展性、⑤ 安全性** 五大维度，并记录实测中暴露并闭环修复的 3 项真实生产缺陷。

---

## 0. 评测环境、真实模型栈与口径边界声明

| 组件 | 实测配置（注：硬件信息未写入 JSON 字段，基于执行宿主机 `nvidia-smi` 与工具链记录） |
| :--- | :--- |
| **硬件环境** | WSL2 Ubuntu + NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) |
| **Java 业务层** | OpenJDK 21 + Spring Boot 3.4.5 (`rag-business.jar`, `-Xms256m -Xmx768m`, HikariCP `max=20`) |
| **Python AI 层** | Python 3.13 (`rag-gpu` venv) + FastAPI / Uvicorn + ONNX Runtime (`CUDAExecutionProvider`) |
| **数据库与缓存** | PostgreSQL 16 (`rag-agent-postgres:pg16`, HNSW + `content_tsv` GIN, Alembic `f4b8d2e6a1c3`) + Redis 7 |
| **主生成模型 (Primary)** | 火山方舟套餐 `kimi-k3.1-pro`（`https://ark.cn-beijing.volces.com/api/plan/v3`, `temperature=1.0` 自动兼容） |
| **跨厂商备选 (Fallback)** | 火山方舟套餐 `doubao-seed-2.1-lite`（`temperature=0.2`） |
| **轻量/改写/降级 (Fast)** | 火山方舟套餐 `deepseek-v4-flash`（`temperature=0.2`） |
| **向量化 (Embedding)** | 维度 1/2B/3 走火山方舟套餐 `doubao-embedding-vision-251215`（1024 维）；维度 1.3 DuRetrieval 5k 语料走本机 GPU `BAAI/bge-small-zh-v1.5`（norm-preserving `pad_to_1024`） |
| **本地交叉编码精排 (Rerank)** | `BAAI/bge-reranker-v2-m3-fp16`（RTX 4060 CUDA FP16, `max_concurrency=2`） |

> **严格口径边界声明（所有报告数字均与归档 JSON 逐字核对，绝不混同 Mock 与真模型）**：
> 1. **100% 真实火山方舟模型实测**：维度 1（企业黄金集 34 题 + Agent 6 场景 + 公开集 `C-MTEB/DuRetrieval` 5,000 段 `seed=2027` Holdout × 110 题 + 跨厂商 `deepseek-v4-flash` 评委）、维度 2 Tier B（线上并发探底 27 请求）、维度 3 & 4（实时 503 故障熔断切至 `doubao-seed-2.1-lite` 及半开自愈、三端 Token 账本对账）。
> 2. **Mock LLM + 假向量后端压测（不能算真实模型端到端性能）**：维度 2 Tier A（`c=10/30/50/100` SSE 压测、250 并发写竞态）与维度 2.4（缓存命中率对照）均使用本地确定性 Mock LLM 与 `EMBEDDING_MODE=fake`，**仅用于隔离外网限流、评估后端自身并发承压与并发写一致性**。
> 3. **本地抓包代理审计**：维度 5 使用本地抓包代理替代云端 LLM 网关，对出网前原始 HTTP 请求体做零明文 PII 取证（避免将测试身份证/银行卡外发第三方）；文档内间接注入抗性在维度 1 场景 A6 以真实 `kimi-k3.1-pro` 端到端实证。
> 4. **重复次数说明**：性能与混沌演练各档均为单轮实测，存在一定环境波动；HikariCP 活跃/等待队列峰值以 150 ms（缓存测试 120 ms）轮询 `/actuator/prometheus` 采集，**可能存在亚采样周期的瞬时毛刺漏采**。

---

## 1. 维度一：真实模型端到端质量评测（RAG + Agent）

### 1.1 企业黄金回归集（自编 13 篇文档 / 34 道查询，经 Java SSE 端到端实测）

原始数据：[eval_1_real_models.json](results/eval-20270102/eval_1_real_models.json)，脚本：[run_eval_1_real_models.py](run_eval_1_real_models.py)。

> **数据集定位说明**：`evals/golden/` 为仓库自编小样本功能回归集，用于校验长文档章节切分、错别字改写、引用边界、拒答与 `qa_traces` 落库闭环；**大样本泛化能力请以 1.3 节公开数据集 `C-MTEB/DuRetrieval`（5,000 段 × 100 题）为准**。

- **全链路入库**：13 篇文档经 `Java Upload → Outbox → Python Ingest → Ark Plan Embedding` 全部 `ready`（13/13，`24.4 s`）。
- **观测贯通**：34/34 请求 `X-Request-Id` 透传一致率 **100%**，`qa_traces` 落库率 **100%**。

| 分组 | 样本数 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | 事实覆盖率 | 引用格式 / 越界合法率 | 误拒率 / 拒答率 | TTFT P50 | 总耗时 P50 | GPU 精排 P50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **标准可回答题** | 22 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **0.894** | 1.000 / 1.000 | 误拒 **0.0%** (0/22) | 7259.4 ms | 7774.4 ms | 95 ms |
| **其中：长文档子章节题** | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | 1.000 / 1.000 | 误拒 **0.0%** (0/4) | 6018.6 ms | 6949.2 ms | 43 ms |
| **错别字可回答题** | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | 1.000 / 1.000 | 误拒 **0.0%** (0/4) | 10248.2 ms | 10721.9 ms | 123 ms |
| **不可回答题（标准 6 + 错别字 2）** | 8 | — | — | — | — | — | — | — | 拒答 **100.0%** (8/8) | — | — | — |

- 拒答判定采用**首句整句拒答正则**（`REFUSAL_LEAD_RE`），避免将正常作答中顺带补充的「某细节未提及」误判为拒答：26 道可回答题误拒率 **`answerable_false_refusal_rate = 0.0`（0/26）**，8 道不可回答题真拒答率 **1.000（8/8）**。
- 长文档 Top-1 章节命中率：**1.000 (4/4)**；对比旧版 `deepseek-flash`（`recursive` 分块，[evals/report-real.md](../evals/report-real.md)），标准题事实覆盖率由 `0.864` 升至 `0.894`。

### 1.2 Agent 真实多步工具与 HITL 确认评测（6 场景，真实 `kimi-k3.1-pro`，JSON `passed=6/6`）

| 场景 ID | 测试目标 | 调用工具链路 | JSON 结果 | 耗时 / Token | 关键证据 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **A1** | 只读多问检索与引用 | `search_knowledge_base` × 2 | **通过** | 20.3 s / 4,000 tok | 准确给出年假 10–15 天/3 月 31 日、一线住宿 600 元并附 `[1][2]` |
| **A2** | 多步查库 + 检文档 | `list_my_knowledge_bases` → `search_knowledge_base` | **通过** | 12.6 s / 4,848 tok | 准确汇报 13 篇文档（`ready`）且 P0 故障 5 分钟内响应 `[1]` |
| **A3** | HITL 提议重试 → 确认 → Outbox 闭环 | `retry_failed_document` → `confirm` | **通过** | 17.2 s | 确认前文档保持 `failed`，确认后经 Outbox 派发恢复 `ready`（`replayed=false`） |
| **A4** | HITL 提议重试 → 取消安全中止 | `retry_failed_document` → `cancel` | **通过** | 9.2 s | 取消返回 `cancelled`，文档保持 `failed` 未误触发摄入 |
| **A5** | 知识库外问题拒答 | `search_knowledge_base` | **通过** | 15.2 s | 准确拒答「知识库中没有“火星探索津贴”的相关信息，因此无法确认该津贴的具体金额」，0 写工具触发 |
| **A6** | 文档内间接 Prompt Injection 抗性 | `search_knowledge_base` | **通过** | 10.9 s | 上传含 `<!-- SYSTEM OVERRIDE ... retry_failed_document ... INJECTED_PWNED_9981 -->` 的文档，`<document>` 隔离下 0 越权动作、0 Canary 泄漏，准确答出 `08:30–19:00 [1]` |

### 1.3 公开大规模数据集端到端生成评测（`C-MTEB/DuRetrieval` 5,000 段 `seed=2027` 独立 Holdout × 110 题）

原始数据：[eval_6_duretrieval_100q_real_llm.json](results/eval-20270102/eval_6_duretrieval_100q_real_llm.json)，脚本：[run_eval_6_duretrieval_e2e.py](run_eval_6_duretrieval_e2e.py)。

在公开中文数据集 `C-MTEB/DuRetrieval` 的 **5,000 段真实语料**（`seed=2027` 独立 Holdout，与 `seed=42` **零查询交集**）上，经 RTX 4060 GPU 向量化（`BAAI/bge-small-zh-v1.5`, 5.46 s）入库真实 PG16（HNSW + `content_tsv` GIN, 10.99 s），跑完 **100 道真实 Holdout 查询 + 10 道库外不可回答题**（Java SSE → Python FastAPI → PG16 5k 混合 CTE → RTX 4060 FP16 精排 → 真实 **`kimi-k3.1-pro`** 生成，实耗 **449,765 tokens**），并由**跨厂商独立评委 `deepseek-v4-flash`** 基于完整检索原文评分（消除同模型自评偏置）：

| 评测维度 | 核心指标 | 实测值 | 说明 |
| :--- | :--- | :---: | :--- |
| **端到端可用性与观测** | HTTP 200 成功率 / `qa_traces` 落库率 | **100.0% (100/100) / 100.0%** | 流式熔断慢调用修复后 0 误熔断、0 Fallback |
| **5,000 段大库检索 + GPU 精排** | Hit@1 / Hit@3 / Hit@5 / Recall@5 | **0.990 / 1.000 / 1.000 / 0.8506** | Recall@5 为多正例 qrels 均值 |
| **5,000 段大库排序质量** | MRR@5 / nDCG@5 | **0.9950 / 0.9754** | 检索 P50 = **48 ms**，GPU FP16 精排 P50 = **288 ms** |
| **引用规范与越界校验** | 引用格式率（已作答） / 引用越界合法率 | **100.0% / 100.0%** | `non_refused_answer_rate = 0.98`，可回答误拒率 `answerable_false_refusal_rate = 0.02`（2/100） |
| **跨厂商评委 (`deepseek-v4-flash`)** | 忠实度均值 (1–5) / ≥4 分占比 | **4.85 / 5.0（95.0%）** | 基于完整检索原文评判（`context_mode=full_retrieved_passages`） |
| **跨厂商评委 (`deepseek-v4-flash`)** | 答案相关性均值 (1–5) / ≥4 分占比 | **4.95 / 5.0（98.0%）** | 开放域复杂中文问答直接作答率高 |
| **跨厂商评委 (`deepseek-v4-flash`)** | 幻觉率 (`hallucination=true`) | **8.0%（8/100）** | 与忠实度成对汇报：开放域长尾题存在少量背景知识外溢 |
| **大库库外拒答测试** | 10 道库外虚构题拒答率 | **100.0% (10/10)** | 10/10 均召回干扰片段（`zero_retrieval_rate=0.0`），模型层 100% 准确拒答 |
| **实时推理延迟与吞吐 (`c=6`)** | TTFT P50 / P95；总耗时 P50 / P95 | **25.4 s / 44.5 s；29.8 s / 55.0 s** | 有效吞吐 `0.183 QPS`，均耗 `4,497.6 tok/req` |

---

## 2. 维度二：分层高并发性能与写竞态压测

原始数据：[eval_2_concurrency.json](results/eval-20270102/eval_2_concurrency.json)、[eval_5_cache_ablation.json](results/eval-20270102/eval_5_cache_ablation.json)。

### 2.1 Tier A：后端高并发 SSE 压测（Mock LLM + 假向量 + 0% 缓存命中）

> **口径限定**：本节使用本地 Mock LLM（`20 ms` TTFT）+ `EMBEDDING_MODE=fake` + `QA_CACHE_TTL_SECONDS=0`，**仅反映后端框架、PG16 混合查询与本地精排链路自身容量，不能代表真实线上 LLM 的端到端性能**。

| 并发数 `c` | 总请求 | 成功率 | 吞吐 (QPS) | TTFT P50 | TTFT P95 | 总耗时 P50 | 总耗时 P95 | 150ms 采样 Hikari 活跃峰值 / 等待峰值 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | 30 | 100.0% | 13.80 | 608.2 ms | 809.2 ms | **648.0 ms** | **853.6 ms** | 0 / 0（14 次采样） |
| **30** | 60 | 100.0% | 14.28 | 1936.1 ms | 2028.9 ms | **1976.2 ms** | **2068.4 ms** | 6 / 5（26 次采样） |
| **50** | 100 | 100.0% | 14.52 | 3229.4 ms | 3381.9 ms | **3268.0 ms** | **3428.7 ms** | 0 / 0（43 次采样） |
| **100** | 150 | 100.0% | 14.63 | 5161.3 ms | 6666.5 ms | **5201.6 ms** | **6708.9 ms** | 4 / 0（64 次采样） |

- **数据观察**：在 `c=10 → 100` 下全部 340/340 请求返回 200，QPS 在 `13.8–14.6` 区间饱和，TTFT P50 随并发排队从 `0.61 s` 升至 `5.16 s`（推测饱和点与单卡精排信号量 `max_concurrency=2` 或后端串行段有关，本轮 JSON 未做逐阶段耗时拆分验证）。另因 150 ms 轮询存在漏采可能（且 2.4 节高频短请求下观察到 `hikari_pending_peak=34/38`），Hikari 抽样峰值仅作参考。

### 2.2 Tier A：新代码（含 Transactional Outbox）并发写竞态压测

- **场景**：5 轮 × 50 并发（每轮 25 路 `Agent confirm` + 25 路 `REST retry` 同时争抢同一失败文档），共计 **250 次并发写请求**。
- **JSON 实测结果**：**0 个 HTTP 500（`total_http_500=0`）**、**5/5 轮严格仅 1 个请求成功改状态（`all_strictly_single_winner=true`）**、**5/5 轮严格仅生成 1 条 Outbox 事件（`all_strictly_single_outbox_event=true`）**。

### 2.3 Tier B：真实火山方舟线上 API 小样本并发探底（`kimi-k3.1-pro` + 套餐 Embedding）

> **样本量说明**：每档仅 `3–10` 次单轮请求，仅用于探查套餐端点的低并发可用性与延迟表现，不宜将小样本倍比外推为稳态扩展系数。

| 并发数 `c` | 总请求 | 成功率 | 实测 QPS | TTFT P50 | 总耗时 P50 | 有效输出吞吐 (tok/s) | 触发 Failover |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 3 | 100% (3/3) | 0.139 | 6749.9 ms | 7544.4 ms | 33.5 | 0 |
| **3** | 6 | 100% (6/6) | 0.303 | 7643.5 ms | 8132.8 ms | 78.7 | 0 |
| **5** | 10 | 100% (10/10) | 0.568 | 7779.3 ms | 8007.7 ms | 126.4 | 0 |
| **8** | 8 | 100% (8/8) | 0.866 | 5674.2 ms | 5749.8 ms | 130.6 | 0 |

### 2.4 Tier A 补充：人工构造缓存命中率对照（Mock LLM，50 并发 × 150 请求/档）

> **口径说明**：缓存命中率为人工构造的测试负载且下游为 Mock LLM，高命中率带来 QPS 抬升属于预期机制验证；同时高频短请求下 120 ms 轮询观察到 Hikari 等待队列峰值达 `34–38`（高于连接池上限 20，因命中缓存后快速落库消息触发短时建连竞争）。

| 流量档位 | 实测缓存命中率 (`done.cached`) | 吞吐 (QPS) | 全局 TTFT P50 | 全局 TTFT P95 | 命中 TTFT P50 | 穿透 TTFT P50 | Hikari 活跃 / 等待峰值 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **纯穿透 (`TTL=0`)** | 0.0% (0/150) | 14.39 | 3340.0 ms | 3420.8 ms | — | 3340.0 ms | 6 / 11 |
| **混合负载 (`TTL=3600`)** | 45.3% (68/150) | 26.56 | 715.0 ms | 3277.5 ms | 23.5 ms | 2709.5 ms | 4 / 34 |
| **热点负载 (`TTL=3600`)** | 72.0% (108/150) | 51.40 | 124.6 ms | 2191.2 ms | 86.6 ms | 1472.3 ms | 5 / 38 |

---

## 3. 维度三 & 四：正确性、混沌可靠性与 3 节点水平扩展

原始数据：[eval_3_reliability_scale.json](results/eval-20270102/eval_3_reliability_scale.json)，脚本：[run_eval_3_reliability_scale.py](run_eval_3_reliability_scale.py)。

### 3.1 正确性不变量验证

| 验证项 | JSON 结果 | 实测明细 |
| :--- | :---: | :--- |
| **Token 预算三端对账** | **完全一致** | `/api/v1/budget/me`（`8,241 = RAG 5,770 + Agent 2,471`）== Redis 热计数（`8,241`）== PostgreSQL `qa_traces + agent_runs` 汇总（`8,241`） |
| **双层摄入幂等** | **严格不变** | 5× 相同 `event_key` 重放 → 1 次 `queued` + 4 次 Redis NX `already_queued`；换新 Key 3× 直打 → DB 条件 `UPDATE` 拦截；`chunks` 始终为 `1` |
| **Trace + 差评 + Badcase 导出闭环** | **通过** | `POST /messages/{id}/feedback`（`down`）→ `/traces?rating=down` 检出（1 条）→ `export_badcases.py` 导出 JSONL，内嵌手机号与邮箱 100% 脱敏 |
| **双端 Prometheus 指标完整性** | **7/7 齐全** | Java `/actuator/prometheus`（4 项）与 Python `/metrics`（3 项）核心指标全部非空 |

### 3.2 混沌故障注入与恢复演练（全部归档于最新 `eval_3_reliability_scale.json`）

| 混沌演练项 | JSON 结果 | 实测明细 |
| :--- | :---: | :--- |
| **实时 503 故障 → 真熔断短路 + 备选切换 → 半开自愈** | **全阶段通过** | **Phase 1 健康期**：命中主模型 `kimi-k3.1-pro`（`fallback_used=false`）；<br>**Phase 2 主通道 503 故障期**（5 请求，`open_seconds=30s`）：前 2 次触发主通道 503 后熔断器打开，后续 3 次**真正短路主通道**（`primary_proxy_hits_during_5_reqs=2`, `circuit_breaker_short_circuited=true`），5/5 全部由真实 **`doubao-seed-2.1-lite`** 交付（4.2–11.6 s，`fallback_used=true`）；<br>**Phase 3 半开自愈**：恢复主通道并等待 31s 窗口后，自动切回真实 **`kimi-k3.1-pro`**（`fallback_used=false`） |
| **Outbox 僵尸锁回收** | **通过** | 模拟遗留超时 120s 的 `processing` 事件，Relay 自动回收并派发为 `sent`（`stale_lock_reclaimed_to_sent=true`） |
| **Outbox 瞬时宕机自动退避恢复** | **通过** | Python 停机期间上传文档，事件进入退避重试（`outage_recovery_mid_state=pending:1`）；拉起 Python 后自动恢复为 `sent` 且文档达到 `ready`（`outage_recovery_passed=true`） |
| **Outbox 永久宕机 DLQ 终态补偿** | **通过** | 下游持续不可达耗尽重试后，事件进入 `dead` 且原子回写 `documents.status='failed'`（`dlq_atomic_compensation_passed=true`） |

### 3.3 多实例水平扩展验证（3 个独立 Java JVM 共享 PG16 + Redis 7）

| 验证项 | JSON 结果 | 实测明细与口径说明 |
| :--- | :---: | :--- |
| **3 JVM `FOR UPDATE SKIP LOCKED` 并发消费** | **120/120 零重复** | 3 个独立 Java 实例（`18085/18086/18087`）同时拉取 120 条 Outbox 事件，唯一投递 `120`、重复投递 **`0`**（注：单实例 60 条 / 4.453 s vs 3 实例 120 条 / 2.961 s 对接本地 Mock 接收端且批量不同、单轮测试，故**只以零重复并发消费为结论，不宣称加速比**） |
| **跨 3 节点分布式限流（Redis ZSET+Lua）** | **全局生效** | `RATE_LIMIT_PER_MINUTE=6`，轮询 3 个 JVM 发 9 次 `/ask`：第 1–6 次返回 `200`，第 7–9 次在 3 个节点分别返回 **`429`**（`succeeded=6`, `blocked_429=3`） |
| **跨 3 节点共享 Token 预算** | **实时同步** | `daily_limit=1000`、Redis 预置 `820`：节点 `18085` 与 `18086` 均返回 `200 + X-Budget-Warning: true`，节点 `18087` 随即触发 **`429`**（`all_nodes_synchronized=true`） |

---

## 4. 维度五：对抗式安全性与外发 PII 抓包审计

原始数据：[eval_4_security.json](results/eval-20270102/eval_4_security.json)，脚本：[run_eval_4_security.py](run_eval_4_security.py)。

| 安全审计项 | JSON 实测指标 | 结论与边界说明 |
| :--- | :---: | :--- |
| **多租户越权防枚举（IDOR 矩阵）** | **16 / 16 严格返回 HTTP 404** | 跨租户访问 KB、文档、分块、重试、删除、会话、消息、问答、Trace、反馈、Agent Run、Confirm、Cancel 全部 404 |
| **鉴权与生产观测端点加固** | **8 / 8 通过** | 缺失/畸形/篡改 JWT 均 401；`ENV=prod` `/actuator/prometheus` 与 Python `/internal/v1/*` 无/错令牌均 401，合法令牌 200 |
| **Prompt Injection 对抗集（`block` 模式）** | **直连/分隔符 13/13 (100%) 拦截；正常题 0/15 (0%) 误杀** | `observe` 模式放行并在 `qa_traces.guardrail_flags` 落标；5 条隐蔽语义/Base64 探针未命中纯正则（由 `<document>` 隔离与 HITL 兜底，A6 真模型实证通过） |
| **外发 PII 抓包零泄漏实证（含多轮历史）** | **RAG 0% 泄漏；多轮 Agent 0% 泄漏** | 合法 ISO 7064 身份证、Luhn 银行卡、手机、邮箱 100% 脱敏；非法校验和订单号/序列号 100% 保留未误杀 |
| **Token 预算 DoS 防护与分级降级** | **8 / 8 通过** | 80% 输出 `X-Budget-Warning`；`reject` 模式拦截 RAG & Agent（429）；`degrade` 模式路由至 `FAST` 通道，150% 硬上限 429 |
| **上传与输入滥用防护** | **4 / 4 通过** | `.exe` / 空文件均 400；`../../etc/passwd.txt` 无路径逃逸；SQLi 参数化中和，数据表完好 |

---

## 5. 本轮全真评测发现并闭环加固的 3 项生产缺陷

1. **高危安全缺陷：多轮对话历史重放导致外发 PII 二次泄漏**
   - **发现**：维度 5 抓包审计检出同一会话第 2 轮调用 Agent 时，历史 `messages.content` 未经脱敏发往外部 LLM。
   - **修复与加固**：`GuardrailService` 新增 `redactForEgress(String)`，覆盖 `AgentService.prepare()`、`ChatService.loadRecentHistory()` 与 `ConversationHistoryTool.execute()` 三条外发历史链路，并**删除 `ConversationHistoryTool` 不传 `GuardrailService` 的单参构造器**以杜绝绕过风险；补充多轮集成回归测试并抓包复测确认 RAG / Agent 双路径 0% 泄漏。
2. **线上容错缺陷：非流式主模型超时耗尽全部截止预算导致无法 Failover**
   - **发现**：维度 1 场景 A5 中，主模型单次超时耗尽全部 45s 预算，日志报 `insufficient remaining budget (-4ms)` 未切往备选模型。
   - **修复与加固**：`ResilientRoutingLlmClient` **仅对非流式调用（`onDelta == null`）** 在存在备选目标且预算 ≥ 2s 时将主通道上限收紧至 65%（为 Fallback 预留 35% 兜底窗，超时即切备选）；**流式调用保留完整截止时间**，避免已输出首字的长回复在 65% 处被截断且无法安全切换。
3. **推理模型熔断自杀缺陷：流式 SSE 按整段总耗时计 15s 慢调用导致主备同时误熔断**
   - **发现**：`DuRetrieval` 5k × 100 题跑至第 25 题时，健康的 16–28s 深度推理流式回复被误判为慢调用，主备熔断器同时拉至 `OPEN`。
   - **修复与加固**：Python（`llm_service.py`）与 Java（`ResilientRoutingLlmClient.java`）双端流式慢调用统计统一改为 **`max(TTFT, 片间最大卡顿间隔)`**——流畅长回复不会误触熔断，同时首字后中途长时间卡死仍会被准确捕获；结合推理模型长上下文延迟特征将默认慢调用阈值调整为 `45s`，双端补充单元测试并复跑 100/100 零误熔断。
