# RAG Agent — 多租户企业级知识库问答与 Agent 后端平台

[![CI](https://github.com/star-chase/rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/star-chase/rag-agent/actions/workflows/ci.yml)

基于 **Java 业务层（Spring Boot 3.4 · Java 21）+ Python AI 计算层（FastAPI · Celery · ONNX Runtime）** 双服务架构构建的生产级 RAG & Agent 后端平台。覆盖文档解析、结构化递归 / 父子块分块、向量化、`pgvector` + `pg_jieba` 混合检索、本地 GPU/CPU 交叉编码精排、多模型容错路由、Java 原生 Function Calling Agent（含 HITL 确认）、Transactional Outbox 最终一致性、全链路可观测、统一 Token 预算治理与确定性安全护栏。

> 核心 RAG 检索、分块器、RRF 融合、Agent 循环、熔断路由与 Outbox 中继均为手写自研，不依赖 LangChain / LlamaIndex，链路透明且全量可测试。

---

## ✨ 核心能力一览

| 领域 | 能力与工程落地 |
|---|---|
| **认证与多租户隔离** | JWT + BCrypt（Java/Python 互通）；跨租户访问统一返回 **404** 防资源枚举；Redis ZSET + Lua 分布式滑动窗口限流 |
| **文档摄入与一致性（P1-1）** | PDF/MD/TXT 解析、结构化递归分块 + 可切换 Parent-Child 父子块（Small-to-Big）；**Transactional Outbox**（上传/重试/Agent 确认与 `outbox_events` 同事务提交、`FOR UPDATE SKIP LOCKED` 多实例消费、僵尸锁回收、指数退避、DLQ 原子终态补偿）+ Python Redis `event_key` 去重 + Celery 条件 `UPDATE` 双层幂等 |
| **PostgreSQL 混合检索与调优** | 单条 SQL CTE 同库完成 `pgvector` HNSW（`iterative_scan=relaxed_order`、内层按距离取 Top-K 修复索引失效）+ `pg_jieba` 持久化 `content_tsv` STORED 生成列 GIN 索引 + RRF 融合；`vector`/`halfvec` 自适应；SQLAlchemy 禁用 overflow + 启动预热 `pg_jieba` 消除冷加载抖动 |
| **精排服务化（远程 / 本地 GPU）** | 支持 `rrf` / `llm` / `cross_encoder`（远程 `/v1/rerank` 或进程内 fastembed ONNX）；内置注册 `BAAI/bge-reranker-v2-m3-fp16` 适配 CUDA FP16 Tensor Core，线程池异步推理 + `Semaphore` 并发限流 + 异常 fail-soft 回退 RRF |
| **流式问答与多轮缓存** | **两段短事务 SSE**（`sources → delta* → done`，流式生成期间零 DB 连接占用）；条件受限查询改写 + 多轮指代消解；按知识库与上下文指纹隔离的 Redis 热点缓存 |
| **Java 原生 Agent（HITL）** | Java 进程内手写 OpenAI 兼容 Function Calling 循环，直接复用业务层租户权限；高危写操作收敛为「模型提议 → 用户确认（行锁 + 条件更新 + 同事务审计 + Outbox）」两阶段流程 |
| **多模型路由与容错（P0-1）** | Java（Resilience4j）与 Python 双端异构三档路由（`Primary / Fallback / Fast`）：滑动窗口熔断、舱壁隔离、`Retry-After` 退避、首字节输出后禁止切模型；流式慢调用按 `max(TTFT, 片间最大间隔)` 统计防推理模型误熔断；Embedding 坚持 Fail-fast 不退化纯关键词 |
| **可观测与 Badcase 闭环（P0-2）** | `X-Request-Id` 贯穿 Java（含 Reactor SSE）→ Python → Celery；`/actuator/prometheus`（非 dev 需 `X-Internal-Token`）+ Python `/metrics` + Grafana 看板；`qa_traces` / `message_feedback` 落库与 `evals/export_badcases.py` 脱敏导出 |
| **成本治理与安全护栏（P1-2）** | RAG 与 Agent 共享每日 Token 预算账本（Redis 热计数 + PG 兜底，80% 预警头，100% 支持 `reject` 429 或 `degrade` 降级 `FAST` + 150% 硬顶）；双语 Prompt Injection 检测、ISO 7064 身份证 / Luhn 银行卡校验和级外发 PII 脱敏（覆盖单轮与多轮历史）、`<document>` 间接注入隔离、引用越界校验 |
| **MCP 双传输 & 演示前端** | 复用同一纯函数 JSON-RPC 2.0 协议层：`stdio` + Streamable HTTP（`POST /mcp` + Bearer JWT 多租户透传）；零依赖原生演示台托管于 `/` |

---

## 🏗️ 系统架构

```text
┌──────────────┐   HTTP / SSE (:8080)  ┌──────────────────────────────────────────────────────┐
│  Web 演示台   │ ────────────────────▶ │       Java 业务网关与 Agent 层 (Spring Boot 3.4 · J21) │
│  API / MCP   │                       │  ├─ Auth / KB / Document / Conversation (2-Phase SSE) │
└──────────────┘                       │  ├─ Native Agent (/api/v1/agent/*, HITL Confirm)      │
                                       │  ├─ Governance: TokenBudgetService + GuardrailService │
                                       │  │    (Prompt Injection / 校验和 PII 脱敏 / 引用校验)  │
                                       │  ├─ OutboxRelayService (SKIP LOCKED / 僵尸锁 / DLQ)    │
                                       │  ├─ ResilientRoutingLlmClient (Primary/Fallback/Fast) │
                                       │  ├─ Observability: qa_traces / feedback / Prometheus  │
                                       │  └─ MCP Proxy (POST /mcp) + Static UI (/)             │
                                       └──────┬────────────────┬───────────────────┬───────────┘
                                              │                │                   │
                 ┌────────────────────────────▼──┐      ┌──────▼──────┐     ┌──────▼──────────────────────────┐
                 │ PostgreSQL 16                 │      │   Redis 7   │     │ Python AI 计算层 (:8000 内网)    │
                 │ ├─ pgvector (HNSW+iterative)  │      │ ├─ Lua 限流  │     │ /internal/v1/* (X-Internal-Token)│
                 │ ├─ pg_jieba (content_tsv GIN) │      │ ├─ 多轮缓存  │     │ ├─ Ingest (Redis NX 幂等入口)    │
                 │ ├─ 业务表 / chunks / parent   │      │ ├─ Token计数 │     │ ├─ 单条 CTE 混合检索 + 父子回溯  │
                 │ ├─ agent_* / audit_logs       │      │ ├─ 幂等去重  │     │ ├─ 精排 (RRF / Remote / GPU FP16)│
                 │ └─ outbox / qa_traces / fb    │      │ └─ Celery队列│     │ ├─ 条件改写(Fast) + 多模型路由   │
                 └────────────────────────────▲──┘      └──────┬──────┘     │ └─ /metrics + MCP Server        │
                                              │                │            └────────────────┬────────────────┘
                                              │       ┌────────▼────────┐                    │
                                              └───────┤  Celery Worker  │                    ▼
                                                      │ 条件UPDATE幂等   │         线上多模型 API（OpenAI 兼容）
                                                      │ 解析→分块→向量化 │         Primary / Fallback / Fast
                                                      └────────┬────────┘         + Embedding / Rerank API
                                                               │
                                                      ┌────────▼────────┐         ┌──────────────────────────┐
                                                      │  MinIO / Local  │         │ Prometheus + Grafana     │
                                                      └─────────────────┘         │ (--profile observability)│
                                                                                  └──────────────────────────┘
```

### Java 与 Python 职责边界

| 层级 | 技术栈 | 核心职责 |
|---|---|---|
| **Java 业务层**（`java-service/`，`:8080`） | Java 21 / Spring Boot 3.4 / MyBatis-Plus / Resilience4j / Micrometer & Prometheus / Auth0 JWT / MinIO | 对外统一网关与业务底座：认证鉴权、多租户 404 隔离、知识库/文档/会话治理、Transactional Outbox 中继、原生 Agent 循环与 HITL 确认、统一 Token 预算账本、外发 PII 脱敏与安全护栏、Redis Lua 限流与多轮缓存、两段短事务 SSE 透传、Trace/Feedback 落库、同源演示前端与 `/mcp` 代理 |
| **Python AI 计算层**（`app/`，`:8000`） | Python 3.12+ / FastAPI / SQLAlchemy 2.0 Async / Alembic / Celery / ONNX Runtime (fastembed) / Prometheus | 专注 AI 计算与检索底座：`/internal/v1/*` 内部接口（`X-Internal-Token` 鉴权）、PDF/MD/TXT 解析、结构化递归/父子块分块、Embedding 批量向量化、PG16 单条 CTE 混合检索（HNSW + `content_tsv` GIN）、进程内 GPU/CPU 交叉编码精排、多轮指代消解、条件改写、多模型熔断路由与 MCP 双传输服务 |

### 延伸架构文档

- Java 原生 Agent 层设计、事务与安全边界：[docs/java-agent-layer.md](docs/java-agent-layer.md)
- 企业级 P0 + P1 演进架构与故障注入实测：[docs/p0-p1-enterprise-hardening.md](docs/p0-p1-enterprise-hardening.md)
- 数据库 `content_tsv`/HNSW 调优与本机 GPU FP16 精排报告：[benchmarks/REPORT-20270101-LOCAL-GPU.md](benchmarks/REPORT-20270101-LOCAL-GPU.md)
- 五大维度全链路实测与审计报告（2027-01-02）：[benchmarks/REPORT-20270102-FIVE-DIM-EVAL.md](benchmarks/REPORT-20270102-FIVE-DIM-EVAL.md)

---

## 🧱 技术栈

- **Java 业务层**：Java 21 / Spring Boot 3.4 / Maven / MyBatis-Plus 3.5 / Resilience4j / Spring WebClient & RestClient / Micrometer + Prometheus / Auth0 JWT / BCrypt / MinIO SDK / SpringDoc OpenAPI（`/docs`）
- **Python AI 层**：Python 3.12+ / FastAPI / Pydantic v2 / SQLAlchemy 2.0 Async / Alembic / Celery / httpx / pypdf / prometheus-client / fastembed + ONNX Runtime（可选本地 CPU/CUDA 精排）
- **基础与观测组件**：PostgreSQL 16（`pgvector` + `pg_jieba`）、Redis 7、MinIO / S3、Prometheus + Grafana、Docker + docker-compose、pytest、ruff、JUnit 5 / MockMvc / MockWebServer

---

## 🚀 快速开始

### 方式一：Docker Compose（推荐，一键全栈）

```bash
# 1. 准备环境变量
cp .env.example .env
# 编辑 .env：
#   - 必填强随机 JWT_SECRET 与 INTERNAL_API_TOKEN（>=32 字符，可用 openssl rand -hex 32 生成）
#   - 离线验证可保持 LLM_MODE=fake、EMBEDDING_MODE=fake；接入真实模型时配置 Primary / Fallback / Fast 与 Embedding Key
#   - 确保 CELERY_TASK_ALWAYS_EAGER=false（容器环境走 Celery worker）

# 2. 启动核心全栈（自动建表、pgvector/pg_jieba 扩展、HNSW/GIN 索引与 MinIO bucket）
docker compose up -d --build

# （可选）同时拉起 Prometheus (:9090) 与 Grafana (:3001) 观测栈
docker compose --profile observability up -d

# 3. 访问入口
open http://localhost:8080/        # Java 统一入口（含零依赖演示前端）
open http://localhost:8080/docs    # Java OpenAPI / Swagger 文档（Python :8000 仅容器内网可见）
```

> `init` 与 `minio-init` 是一次性幂等初始化服务，数据持久化在命名卷 `pgdata` / `miniodata`。

### 方式二：本机开发（无 Docker 运行应用层）

```bash
# 1. 拉起基础设施（PostgreSQL 16 + pg_jieba 与 Redis）
docker compose up -d postgres redis

# 2. 启动 Python AI 层
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
alembic upgrade head               # 或 python -m app.db.init_db
uvicorn app.main:app --port 8000
# 非 eager 模式另启 worker：celery -A app.workers.celery_app worker -l info

# 3. 启动 Java 业务层（对外 8080，自动读取根目录 .env，需要 JDK 21 + Maven）
mvn -f java-service/pom.xml spring-boot:run
# 或打包运行：mvn -f java-service/pom.xml package -DskipTests && java -jar java-service/target/rag-business.jar
```

> 如需启用本机 GPU FP16 交叉编码精排，可另装可选依赖 `fastembed-gpu` + `onnxruntime-gpu`，并在 `.env` 设置 `RERANK_MODE=cross_encoder`、`RERANK_PROVIDER=local`、`RERANK_LOCAL_MODEL=BAAI/bge-reranker-v2-m3-fp16`、`RERANK_LOCAL_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`。

### 最小演示（fake 模式，无需 API Key）

```bash
# 通过 Java 统一入口 (:8080) 注册 → 登录 → 建库 → 上传 → 流式问答
curl -X POST localhost:8080/api/v1/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"email":"a@b.com","password":"password123","name":"demo"}'

TOKEN=$(curl -X POST localhost:8080/api/v1/auth/login \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  -d 'username=a@b.com&password=password123' | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

KB_ID=$(curl -X POST localhost:8080/api/v1/knowledge-bases \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"demo"}' | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")

printf '弹性打卡时间九点到十点。' > doc.txt
curl -X POST localhost:8080/api/v1/knowledge-bases/$KB_ID/documents \
  -H "Authorization: Bearer $TOKEN" -F file=@doc.txt

CONV_ID=$(curl -X POST localhost:8080/api/v1/conversations \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d "{\"knowledge_base_id\":$KB_ID}" | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")

curl -N -X POST localhost:8080/api/v1/conversations/$CONV_ID/ask-stream \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"几点上班？"}'
```

---

## 📚 API 一览（默认前缀 `/api/v1`）

| 模块 | 方法 | 路径 | 说明 |
|---|---|---|---|
| **认证** | POST | `/auth/register`、`/auth/login` | 注册与登录（支持 Form / JSON），签发 JWT |
| **知识库** | GET / POST / PATCH / DELETE | `/knowledge-bases`、`/knowledge-bases/{id}` | 多租户知识库管理（越权统一 404） |
| **文档** | GET / POST / DELETE | `/knowledge-bases/{id}/documents`、`/documents/{id}` | 上传（同事务写 Outbox）、详情、删除 |
| **文档运维** | GET / POST | `/documents/{id}/status`、`/documents/{id}/chunks`、`/documents/{id}/retry` | 摄入状态、分块预览、失败重试 |
| **会话与 RAG** | GET / POST / DELETE | `/conversations`、`/conversations/{id}/messages` | 会话管理与消息历史 |
| **问答** | POST | `/conversations/{id}/ask`、`/conversations/{id}/ask-stream` | 非流式问答 / 两段短事务 SSE 流式问答 |
| **Agent (HITL)** | POST / GET | `/agent/chat`、`/agent/chat-stream`、`/agent/actions/{token}/confirm\|cancel`、`/agent/runs/{id}` | 原生 Function Calling Agent、两阶段确认/取消与执行追踪 |
| **可观测与反馈** | POST / GET | `/messages/{id}/feedback`、`/traces`、`/traces/{requestId}` | 点赞/点踩反馈与全链路 Trace 查询 |
| **成本治理** | GET | `/budget/me` | 查询当前用户当日 RAG + Agent 合并 Token 用量与预算档位 |
| **MCP 与运维** | POST / GET | `/mcp`（根路径）、`/api/v1/health`、`/actuator/prometheus` | MCP Streamable HTTP 代理、聚合健康检查、Prometheus 指标 |

---

## 🔬 核心设计与工程原理

### 1. 数据模型与多租户隔离（Alembic 单头 `f4b8d2e6a1c3`）

```text
users (1) ──────▶ (N) knowledge_bases (owner_id)
  │                      │
  │                      ├── (1:N) documents (knowledge_base_id, status)
  │                      │            ├── (1:N) parent_chunks (大上下文，不存向量)
  │                      │            └── (1:N) chunks (parent_id, embedding HNSW,
  │                      │                              content_tsv STORED GIN)
  ├── (1:N) conversations ──▶ (1:N) messages ──▶ (0..N) message_feedback
  ├── (1:N) agent_runs ────▶ (0..N) agent_pending_actions (部分唯一索引防重复待确认)
  ├── (1:N) qa_traces / audit_logs
  └──       outbox_events (event_key 唯一，pending/processing 部分索引 + SKIP LOCKED)
```

- **单表 HNSW 过滤与索引重写**：`chunks` 冗余 `knowledge_base_id` 直接过滤；检索前在 `SAVEPOINT` 内启用 `SET LOCAL hnsw.iterative_scan = relaxed_order` 防小租户召回退化；通过**内层先按 `<=>` 距离取 Top-K 再外层窗口编号**修复原窗口函数导致 HNSW 退化全表扫的问题；全文检索改读 `content_tsv` STORED 生成列 + GIN 索引消除查询期逐行分词。
- **连接池与 `pg_jieba` 冷加载治理**：Java 侧采用两段短事务 SSE 避免流式生成占住 Hikari 连接；Python 侧 SQLAlchemy 设 `DB_POOL_SIZE=30`、`DB_MAX_OVERFLOW=0` 并在启动时预热池内连接的 `pg_jieba` 词典，避免突发并发新建 overflow 连接触发秒级冷加载。
- **多轮缓存与两阶段写一致**：自包含问题走 `qa:{kb_id}:{md5}`，多轮追问经指代消解走 `qa:{kb_id}:ctx:{md5}` 或历史指纹 `qa:{kb_id}:hist:{fp}:{md5}`；所有文档写操作与 `outbox_events` 同事务提交，提交后即时异步派发 + Relay 周期补偿，耗尽重试后 DLQ 原子回写 `documents.status='failed'`。

### 2. 分块、混合检索与两阶段精排

- **分块策略（`CHUNK_STRATEGY`）**：支持 `recursive`（默认，四级结构化递归分块：Markdown 标题栈 → 段落 → 句子/标点保护 → 字符兜底，代码块与版本号/小数保护）与 `parent_child`（Small-to-Big 父子块，子块 300/50 建索引、父块 1200/150 批量回表去重供精排与生成）。
- **单条 CTE 混合检索 + 条件改写**：1 次 SQL 往返完成向量路 + 关键词路 `FULL OUTER JOIN` 与 RRF 融合；正常问题零改写开销，仅在空召回或低相似度且关键词零命中时最多触发 1 次受限纠错改写（默认走 `fast` 模型档位）。
- **精排（`RERANK_MODE`）**：`rrf`（零开销）/ `llm` / `cross_encoder`（`RERANK_PROVIDER=remote` 调用 `/v1/rerank`，或 `local` 进程内 fastembed ONNX，内置 `BAAI/bge-reranker-v2-m3-fp16` 与并发信号量限流，异常统一 fail-soft 退回 RRF）。

### 3. 容错、治理与安全护栏

- **三档多模型路由与熔断**：Java（Resilience4j）与 Python 共享 `Primary / Fallback / Fast` 语义；流式响应已输出首字节后绝不切模型；非流式在存在备选时为主通道设 65% 超时上限保留 35% Failover 窗口，流式保留完整截止时间；流式慢调用统一按 `max(TTFT, 片间最大间隔)` 统计（默认 45s 阈值），既防长推理回复误熔断，又可捕获中途卡死。
- **确定性零 LLM 成本护栏**：入口检测双语 Prompt Injection（默认 `observe` 记标，可切 `block` 返回 400）；外发前对当前问题、RAG/Agent 多轮历史与工具输出统一执行校验和级 PII 脱敏（保留无效校验和的订单号/编号）；检索片段以 `<document>` 包裹防文档内间接注入；输出端校验 `[n]` 引用编号不越界。

---

## 📊 评测与全链路基准数据

> **严格口径原则**：下表所有数字均与仓库归档 JSON 逐字核对；**真实线上模型评测**与 **Mock LLM 后端压测**严格区分，不将小样本或人工缓存命中率外推为稳态倍率。

### 1. 公开大规模数据集端到端生成评测（真实线上模型）

在公开中文数据集 **`C-MTEB/DuRetrieval` 5,000 段独立 Holdout（`seed=2027`，与调参集 `seed=42` 零查询交集）** 上，全链路跑完 **100 道真实查询 + 10 道库外不可回答题**（Java SSE → Python FastAPI → PG16 5k 混合 CTE → RTX 4060 FP16 精排 → 真实 **`kimi-k3.1-pro`** 生成，实耗 449,765 tokens），并由**跨厂商评委 `deepseek-v4-flash`** 基于完整检索原文评分（原始 JSON：[eval_6_duretrieval_100q_real_llm.json](benchmarks/results/eval-20270102/eval_6_duretrieval_100q_real_llm.json)）：

| 评测维度 | 核心指标 | 实测值 | 口径说明 |
|---|---|---:|---|
| **可用性与观测** | HTTP 200 / `qa_traces` 落库率 | **100.0% (100/100) / 100.0%** | 0 误熔断、0 异常中断 |
| **5k 检索 + GPU 精排** | Hit@1 / Hit@3 / Hit@5 / MRR@5 / nDCG@5 | **0.990 / 1.000 / 1.000 / 0.9950 / 0.9754** | 检索 P50 48 ms，GPU FP16 精排 P50 288 ms |
| **引用与拒答校准** | 引用格式 & 越界合法率 / 可答题误拒率 / 库外拒答率 | **100% / 2.0% (2/100) / 100% (10/10)** | 采用首句整句拒答判定，避免误伤正常作答 |
| **跨厂商评委（全量原文）** | 忠实度 / 答案相关性 / 幻觉率 | **4.85/5 (95% ≥4) / 4.95/5 (98% ≥4) / 8.0%** | 忠实度与幻觉率成对汇报 |

同时在自编企业回归集（13 篇文档 / 34 题 + 6 项真实 Agent 场景，[eval_1_real_models.json](benchmarks/results/eval-20270102/eval_1_real_models.json)）上：22 道标准题 Recall@1/@3/@5 均 **1.000**、事实覆盖 **89.4%**；长文档子章节命中 **4/4**；错别字题事实覆盖 **4/4**；26 道可答题误拒率 **0.0%**，8 道不可答题拒答 **8/8**；**真实 Agent 6/6 全过**（含 HITL 确认→Outbox 闭环、取消中止、库外拒答及文档内间接注入 0 越权 / 0 Canary 泄漏）。

### 2. 数据库、连接池与 GPU FP16 精排性能（本机 PG16 + RTX 4060）

完整实验见 [benchmarks/REPORT-20270101-LOCAL-GPU.md](benchmarks/REPORT-20270101-LOCAL-GPU.md) 与 [benchmarks/REPORT-20270102-FIVE-DIM-EVAL.md](benchmarks/REPORT-20270102-FIVE-DIM-EVAL.md)：

| 优化项与实验口径 | 优化前 | 优化后 | 关键结论 |
|---|---:|---:|---|
| **50k 段落单并发混合 CTE**（`content_tsv` + HNSW） | P50 1192.9 ms / 0.80 QPS | **P50 23.4 ms / 39.84 QPS** | 50/50 查询命中 HNSW，EXPLAIN 累计提速 58.2× |
| **50k 段落 50 并发混合 CTE**（`content_tsv` + HNSW） | P50 2948.1 ms / 8.45 QPS | **P50 234.7 ms / 51.93 QPS** | 0 错误，纯关键词 50 并发 P50 2006.7 → 124.9 ms |
| **Python 连接池预热 `pg_jieba`**（50 并发 SSE，Hikari=10） | TTFT P50 2607.8 ms | **TTFT P50 1429.8 ms (-45.2%)** | 50/50 成功、0 超时、Java Hikari 活跃连接峰值 1 |
| **精排模型切换 CUDA FP16**（DuRetrieval 5k×200，`c15_tok512_char384`） | CPU INT8 P50 3132.6 ms (nDCG 0.9567) | **GPU FP16 P50 112.1 ms (nDCG 0.9572)** | 根治 INT8 在 CUDA 大量 Memcpy 回退 CPU 问题，提速约 **28×** 且精度持平 |
| **后端高并发 SSE 阶梯**（**Mock LLM + 假向量 + 0% 缓存**，仅测后端容量） | `c=10`: 13.80 QPS / P50 648.0 ms | `c=100`: **14.63 QPS / P50 5201.6 ms** | `c=10/30/50/100` 共 **340/340** HTTP 200，无报错 |

### 3. 一致性、可靠性、多实例扩展与安全对抗审计

原始归档：[eval_2_concurrency.json](benchmarks/results/eval-20270102/eval_2_concurrency.json)、[eval_3_reliability_scale.json](benchmarks/results/eval-20270102/eval_3_reliability_scale.json)、[eval_4_security.json](benchmarks/results/eval-20270102/eval_4_security.json)、[bench_fault_injection.json](benchmarks/results/bench_fault_injection.json)。

| 维度 | 验证项 | 实测结果 |
|---|---|---|
| **写并发一致性** | 新代码（含 Outbox）5 轮 × 50 并发 `confirm + REST retry`（共 250 请求） | **0 个 HTTP 500**；5/5 轮严格单赢家、每轮仅生成 **1 条 Outbox 事件** |
| **多实例扩展** | 3 个独立 Java JVM 并发消费 120 条 Outbox（`FOR UPDATE SKIP LOCKED`） | **120 / 120 零重复投递**；跨 3 节点 Redis Lua 限流与共享 Token 预算全局生效 |
| **正确性对账** | Token 预算三端对账 & 双层摄入幂等 | Redis / API / PG16 精确一致（`8,241 = RAG 5,770 + Agent 2,471`）；重放与直打下 `chunks` 恒为 1 |
| **实时混沌恢复** | 主通道 503 故障注入 → 真熔断短路 → 备选交付 → 半开自愈 | 5 请求中第 2 次后短路主通道，**5/5 由 `doubao-seed-2.1-lite` 交付**，恢复后自动切回 `kimi-k3.1-pro` |
| **Outbox 容灾** | 僵尸锁回收 / 瞬时宕机退避恢复 / 永久宕机 DLQ 补偿 | 3/3 全部通过（超时锁回收 `sent`；重启恢复 `ready`；耗尽重试原子回写 `dead & failed`） |
| **安全对抗审计** | IDOR 越权 / 鉴权边界 / 注入拦截 / 外发 PII 抓包 / 预算 DoS | 跨租户 **16/16 返回 404**；鉴权 **8/8**；直连注入 **13/13 拦截**、正常题 **0/15 误杀**；**RAG 与多轮 Agent 外发抓包 PII 0% 泄漏**；预算 DoS **8/8** |

> 完整实测过程中额外暴露并闭环修复了 3 项真实缺陷：多轮历史外发 PII 漏脱敏（已全链路补齐并删除可绕过的构造器）、非流式主通道超时耗尽预算导致无法 Failover（仅对非流式收紧主通道至 65%，流式保留完整窗口）、以及推理模型长流式回复触发 15s 慢调用误熔断（双端改按 `max(TTFT, 片间最大间隔)` + 45s 阈值）。

### 4. CI 回归评测（`evals`）

CI 每次提交自动执行检索质量回归卡口（离线 fake embedding + 真实 PG16 `pg_jieba`，报告归档于 [evals/report.md](evals/report.md)，真实向量分块/改写消融见 [evals/report-real.md](evals/report-real.md)）：

```bash
docker compose up -d postgres
TEST_DB_PORT=5432 TEST_DB_PASSWORD=rag python -m evals.run_evals --check --report evals/report.md
```

---

## 🧪 自动化测试

- **Python（PG16 + Redis）**：`python -m pytest -v` — **133 passed**（分块/父子块、HNSW 混合 CTE、`pg_jieba` 预热、双层摄入幂等、回滚保护、多模型熔断与流式卡顿检测、可观测/Badcase 脱敏导出、MCP 双传输、多租户隔离）
- **Java（Spring Boot / MockMvc / MockWebServer）**：`mvn -f java-service/pom.xml test` — **104 passed**（另有 1 组线上多模型联调用例通过 `RUN_LIVE_LLM_TEST=true` 按需触发；`AGENT_IT_PG_URL=...` 可在真实 PG16 上运行 `OutboxIntegrationTest` 与 `AgentConcurrencyIntegrationTest`）
- **CI 流水线**：[.github/workflows/ci.yml](.github/workflows/ci.yml) 自动校验 `ruff`、前端语法、133 项 Python 测试、MCP 工具自检、`evals` 回归卡口、104 项 Java 测试以及双服务 Docker 镜像构建。

---

## 🔌 MCP Server（stdio + Streamable HTTP 双传输）

复用同一纯函数 JSON-RPC 2.0 协议层（`app/mcp/server.py::handle_message`），暴露 `search_knowledge`、`ask_knowledge`、`list_knowledge_bases` 以及默认关闭的写工具 `upload_document`（`MCP_ALLOW_WRITE=1`）：

- **远程模式（Streamable HTTP：`POST /mcp`）**：Bearer JWT 鉴权，`ContextVar` 按协程隔离多租户身份，支持水平扩展；
- **本机模式（stdio）**：通过环境变量 `MCP_USER_EMAIL` 指定租户身份，stdout 仅输出换行分隔 JSON-RPC 消息：

```bash
python -m app.mcp.server --list-tools
MCP_USER_EMAIL=you@example.com MCP_DEFAULT_KB_ID=1 python -m app.mcp.server
```

---

## 📁 项目结构

```text
rag-agent/
├── java-service/                   # Java 业务网关与 Agent 层（Spring Boot 3.4 · Java 21，:8080）
│   └── src/main/java/com/ragagent/
│       ├── agent/                  # 原生 Function Calling Agent、工具集、ResilientRoutingLlmClient
│       ├── outbox/                 # OutboxService / OutboxRelayService (SKIP LOCKED / DLQ)
│       ├── governance/             # TokenBudgetService / GuardrailService / PiiRedactor / CitationValidator
│       ├── observability/          # RagMetrics / MetricsAccessFilter / QaTraceService / FeedbackService
│       ├── client/                 # PythonAiClient（同步 + WebClient SSE + MCP 代理）
│       ├── security/               # RequestIdFilter / JwtAuthFilter / JwtService / PasswordService
│       ├── service/ & controller/  # 认证 / 知识库 / 文档 / 限流(Lua) / 多轮缓存 / 两段短事务 SSE
│       └── entity/ & mapper/ & storage/
├── app/                            # Python AI 计算层（FastAPI，:8000）
│   ├── api/routes/                 # internal(供 Java 调用) + 对外兼容路由 + mcp_http
│   ├── core/                       # resilience(熔断/退避) / observability(Prometheus/RequestId) / security / redis / storage
│   ├── db/                         # session(预热) / models(含 observability & outbox) / init_db / seed_demo
│   ├── services/                   # ingest / embedding / rag(单条CTE) / rerank / local_reranker(GPU FP16) / llm / query_rewrite
│   ├── mcp/                        # JSON-RPC 2.0 协议层 + 工具表 + stdio 服务
│   ├── workers/                    # Celery 应用与条件 UPDATE 幂等摄入任务
│   └── static/                     # 零依赖演示前端（Java/Python 同源共用）
├── alembic/                        # 统一数据库迁移链（当前 head: f4b8d2e6a1c3）
├── observability/                  # Prometheus 抓取配置与 Grafana 仪表盘 provisioning
├── evals/                          # CI 检索评测集、报告与 export_badcases.py 脱敏导出
├── benchmarks/                     # 数据库/GPU 精排/故障注入/五大维度全链路实测脚本与 JSON 归档
├── docs/                           # Agent 架构与 P0+P1 企业级演进设计文档
├── tests/                          # Python 自动化测试（133 项）
└── docker-compose.yml              # PostgreSQL(pgvector+pg_jieba) / Redis / MinIO / Java / Python / 可观测栈
```

---

## 🔭 演进记录与后续方向

- [x] Parent-Child 父子块（Small-to-Big）与四级结构化递归分块
- [x] 远程 / 本地 GPU FP16 Cross-Encoder 精排服务化与 fail-soft 回退
- [x] PG16 `content_tsv` STORED 生成列 GIN + HNSW 内层重写与 `pg_jieba` 连接池预热
- [x] Java 原生 Function Calling Agent 与 HITL 两阶段确认 + Transactional Outbox + 双层幂等
- [x] P0-1 多模型三档容错路由与滑动窗口熔断（含流式慢调用防误触发）
- [x] P0-2 全链路 `X-Request-Id`、Prometheus + Grafana 观测栈与 Trace/Feedback/Badcase 闭环
- [x] P1-2 统一 Token 预算分级降级与零额外 LLM 成本安全护栏（注入 / PII 脱敏 / 引用越界）
- [x] 大规模公开集（`DuRetrieval` 5k Holdout）端到端生成 + 跨厂商 LLM-as-a-Judge 忠实度评测
- [x] MCP `stdio` + Streamable HTTP 双传输 & 零依赖演示前端
- [ ] 文档增量更新与 `content_hash` 自动去重重嵌

## 📄 License

MIT
