# RAG Agent 企业级演进（P0 + P1）架构设计与实测报告

> **日期**：2027-01-01  
> **覆盖范围**：P0-1 分布式容错与多模型路由 · P0-2 全链路可观测与 Badcase 闭环 · P1-1 Transactional Outbox 与双层幂等 · P1-2 统一 Token 预算与安全护栏

---

## 1. 演进目标与架构约束

在不破坏既有 **Java 业务层 + Python AI 检索层** 职责边界及 **两段短事务 SSE** 核心不变量的前提下，补齐生产级企业 RAG / Agent 平台的关键短板：

- **P0-1 容错与多模型路由**：仅面向在线 LLM Chat API 提供 `Primary / Fallback / Fast` 三档异构路由、滑动窗口熔断、舱壁隔离、截止时间感知重试与首字节安全边界；**Embedding 保持 Fail-fast，不降级为纯关键词检索**。
- **P0-2 全链路可观测与 Badcase 闭环**：统一 `X-Request-Id` 贯穿 Java（含 Reactor SSE 线程切换）→ Python FastAPI → Celery Worker；暴露标准 Prometheus 指标与 Grafana 看板；落库 `qa_traces` / `message_feedback` 并打通 Badcase JSONL 导出闭环。
- **P1-1 Transactional Outbox 与双层幂等**：将文档上传 / 重试 / Agent 确认写操作与 `outbox_events` 纳入同一 ACID 事务提交；提交后立即异步触发 + `@Scheduled` Relay 兜底（PostgreSQL `FOR UPDATE SKIP LOCKED` / H2 兼容回落 + 僵尸锁回收 + 指数退避 + DLQ 终态补偿）；Python 入口 Redis `event_key` 去重 + Celery Worker 条件 `UPDATE` 原子抢占。
- **P1-2 统一成本管控与确定性安全护栏**：RAG 与 Agent 共享每日 Token 预算账本（Redis 热计数 + DB 兜底，80% 预警头，100% 支持 `reject` 429 或 `degrade` 降级 `FAST`）；零额外 LLM 调用成本的安全护栏（双语 Prompt Injection 检测、ISO 7064 Mod 11-2 身份证与 Luhn 银行卡校验和级外发 PII 脱敏、`<document>` 间接注入隔离、输出引用越界校验）。

---

## 2. 核心落地清单

| 里程碑 | 核心模块与文件 | 关键机制 |
| :--- | :--- | :--- |
| **P0-1** | `java-service/.../agent/llm/ResilientRoutingLlmClient.java`<br>`java-service/.../agent/llm/OpenAiCompatibleLlmClient.java`<br>`java-service/.../agent/llm/LlmErrorKind.java`<br>`java-service/.../client/PythonAiClient.java`<br>`app/core/resilience.py`<br>`app/services/llm_service.py`<br>`app/services/query_rewrite_service.py` | Resilience4j 滑动窗口熔断 + 舱壁 + `Retry-After` 退避；SSE 已输出首字节后禁止切换模型；`kimi-k3*` `temperature=1.0` 自动兼容；Python `query_rewrite_service` 默认走 `fast` 通道；流式 `stream_options.include_usage=true` |
| **P0-2** | `alembic/versions/f4b8d2e6a1c3_add_outbox_traces_feedback.py`<br>`app/core/observability.py`<br>`java-service/.../observability/RagMetrics.java`<br>`java-service/.../observability/MetricsAccessFilter.java`<br>`java-service/.../controller/ObservabilityController.java`<br>`evals/export_badcases.py`<br>`observability/grafana/dashboards/rag-agent-overview.json` | 统一 Alembic 迁移落地 `outbox_events` / `qa_traces` / `message_feedback`；`/actuator/prometheus`（非 dev 要求 `X-Internal-Token`）+ Python `/metrics`；`POST /api/v1/messages/{id}/feedback`、`GET /api/v1/observability/traces` 与 Badcase 导出脚本 |
| **P1-1** | `java-service/.../outbox/OutboxService.java`<br>`java-service/.../outbox/OutboxRelayService.java`<br>`java-service/.../service/DocumentService.java`<br>`java-service/.../agent/AgentActionService.java`<br>`app/api/routes/internal.py`<br>`app/services/ingest_service.py`<br>`app/workers/ingest_tasks.py` | 写状态与 `outbox_events` 同事务提交；提交后即时派发 + Relay 周期补偿；PG `FOR UPDATE SKIP LOCKED` 并发安全抢占；僵尸锁超时回收；DLQ 原子回写文档/动作终态；Worker 中间重试不提前闪回 `failed` |
| **P1-2** | `java-service/.../governance/TokenBudgetService.java`<br>`java-service/.../controller/BudgetController.java`<br>`java-service/.../governance/GuardrailService.java`<br>`java-service/.../governance/PiiRedactor.java`<br>`java-service/.../governance/CitationValidator.java`<br>`app/services/rag_service.py` | `GET /api/v1/budget/me` 统一预算查询；80% 返回 `X-Token-Budget-Warning`；外发外部 LLM 前执行 PII 校验和脱敏；Prompt Injection 默认 `observe` 记标（可切 `block` 返回 400）；文档上下文 `<document>` 隔离与引用编号越界检测 |

---

## 3. 自动化测试与真实数据库验证

| 验证项 | 命令 | 结果 |
| :--- | :--- | :--- |
| **Java 全量单元测试与集成测试** | `mvn -f java-service/pom.xml test` | **102 / 102 通过**（含新增 18 项容错、可观测、Outbox、预算与护栏测试） |
| **Python 全量测试**（直连本机 PostgreSQL 16 `rag_agent_test`） | `pytest -q` | **132 / 132 通过** |
| **Python 代码规范检查** | `ruff check app evals ...` | **All checks passed** |
| **真实 PostgreSQL 16 Alembic 可逆迁移** | `alembic upgrade head` → `downgrade -1` → `upgrade head` | **通过**（`e3a7c1b9d4f0` ↔ `f4b8d2e6a1c3` 无残留） |
| **真实 PostgreSQL 16 `SKIP LOCKED` 与并发竞态验证** | `AGENT_IT_PG_URL=... mvn test -Dtest=OutboxIntegrationTest,AgentConcurrencyIntegrationTest` | **全部通过**（PG `FOR UPDATE SKIP LOCKED`、JSONB、部分索引实测通过） |

---

## 4. P0-1 故障注入压测实测数据

压测脚本：[benchmarks/run_fault_injection_bench.py](../benchmarks/run_fault_injection_bench.py)，原始结果：[benchmarks/results/bench_fault_injection.json](../benchmarks/results/bench_fault_injection.json)。

| 故障场景 | 方案 | 可用率 | P50 延迟 | 总耗时 (Wall) | 主节点实际受压 | 说明 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **100% 503 宕机窗** (40 req, c=8) | 基线（无熔断/无备选） | **0.0%** (0/40) | 41.02 ms | 239.93 ms | 40 次 | 全量报错 |
| **100% 503 宕机窗** (40 req, c=8) | **熔断 + 主备 Failover** | **100.0%** (40/40) | 43.98 ms | 294.04 ms | **仅 8 次** | 熔断后自动跳过主节点；主节点恢复后半开探测 4/4 自动恢复 `closed` |
| **50% 429 限流风暴** (40 req, c=8) | 基线（无重试/无备选） | **52.5%** (21/40) | 33.90 ms | 198.76 ms | 40 次 | 近半数失败 |
| **50% 429 限流风暴** (40 req, c=8) | **重试 + 熔断 + Failover** | **100.0%** (40/40) | 40.52 ms | 276.28 ms | **仅 8 次** | 零失败交付 |
| **长尾超时卡死** (20 req, c=4) | 基线（无熔断） | **0.0%** (0/20) | 263.27 ms | 1340.57 ms | 20 次 | 全部撞超时 |
| **长尾超时卡死** (20 req, c=4) | **熔断 + Failover** | **100.0%** (20/20) | **27.18 ms (-89.7%)** | **437.66 ms (-67.4%)** | **仅 4 次** | 4 次超时即打开熔断器，后续流量直走备节点避免长尾阻塞 |

---

## 5. 线上真实多模型三档异构路由联调

基于 OpenAI 兼容聚合平台（火山方舟 Agent Plan）完成异构三档配置与 Python / Java 双端真实联调：

- **Primary（主模型）**：`kimi-k3.1-pro`（`temperature=1.0` 自动适配）
- **Fallback（跨厂商备选）**：`doubao-seed-2.1-lite`（`temperature=0.2`）
- **Fast（改写 / 轻量 / 预算降级）**：`deepseek-v4-flash`（`temperature=0.2`）

原始结果：[benchmarks/results/verify_live_multimodel.json](../benchmarks/results/verify_live_multimodel.json)（Python）与 `java-service/src/test/java/com/ragagent/agent/LiveMultiModelRoutingTest.java`（Java，通过 `RUN_LIVE_LLM_TEST=true` 按需触发，不影响离线 CI）。

| 链路与场景 | 路由通道 | 实际模型 | 状态 | 实测 Token Usage / 延迟 |
| :--- | :--- | :--- | :---: | :--- |
| **Python Primary 非流式** | `primary` | `kimi-k3.1-pro` | 通过 | `99 + 504 = 603 tokens` / `10483 ms` |
| **Python Fast 轻量路由** | `fast` | `deepseek-v4-flash` | 通过 | `98 + 86 = 184 tokens` / `5588 ms` |
| **Python Primary SSE 流式** | `primary` | `kimi-k3.1-pro` | 通过 | `chunks=4`, `ttft=7784 ms`, `99 + 370 = 469 tokens`（`include_usage` 实测生效） |
| **Python 故障自动 Failover** | `primary` 断连 → `fallback` | `doubao-seed-2.1-lite` | 通过 | `fallback_used=true`, `attempts=2`, `62 + 1359 = 1421 tokens` / `25291 ms` |
| **Java Primary Function Calling** | `primary` | `kimi-k3.1-pro` | 通过 | 准确触发 `search_knowledge_base`, `278 tokens` |
| **Java Fast 档位路由** | `fast` | `deepseek-v4-flash` | 通过 | `target=fast`, `224 tokens` |
| **Java Primary SSE 流式** | `primary` | `kimi-k3.1-pro` | 通过 | `chunks=3`, `ttft=8554 ms`, `863 tokens` |
| **Java 故障自动 Failover** | `primary` 断连 → `fallback` | `doubao-seed-2.1-lite` | 通过 | `fallback_used=true`, `attempts=2`, `956 tokens` |
