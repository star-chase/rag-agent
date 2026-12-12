# Java 原生 Agent 层设计（feat/java-agent-layer）

> 日期：2026-12-12 · 基于 `feat/java-business-layer`（56b38dc）· Spring Boot 3.4.5 / JDK 21 不变

## 1. 目标与一句话结论

把 "下一步做什么" 的 **AI 决策循环** 从 Python 挪到 Java 业务侧：Java 进程里跑一个手写的工具调用循环（OpenAI 兼容 function calling，默认 DeepSeek），
工具直接调用 Java 的业务 Service；Python 继续只负责 **模型能力**（embedding、混合检索、精排）。

## 2. 为什么 Agent 编排放在 Java 业务侧、模型能力放在 Python 侧

| 关注点 | 编排放 Python（原结构） | 编排放 Java（本分支） |
|---|---|---|
| 工具访问业务数据 | 每个工具都要再开一个内部接口、再传一遍身份，Python 侧重新做租户校验 | 工具在同一进程直接调 `DocumentService` / `KnowledgeBaseService` / Mapper，天然带着 JWT 解析出的当前用户 |
| 写操作一致性 | 跨服务只能做补偿（N10 已踩过） | "改文档状态 + 写审计 + 标记操作已执行" 在 **一个本地事务** 里，失败整体回滚 |
| 权限边界 | 模型可见的参数要逐个防越权 | 用户/会话/知识库 ID 由服务端放进 `ToolContext`，模型无法指定；模型给的资源 ID 一律走 owner 过滤 SQL |
| 可观测 | 分散在两个服务 | 每次运行一条 `agent_runs`：步数、每次工具调用、耗时、token |
| 模型能力 | — | embedding / 检索 / 精排仍在 Python（生态更好、已有评测），Java 通过 `/internal/v1/rag/search` 调用 |

所以这不是 "换语言重写"，而是按 **职责** 切分：业务决策靠近业务数据与事务，模型计算靠近 Python 生态。

## 3. 架构

```mermaid
flowchart LR
    U[客户端] -->|JWT| GW[Java 8080<br/>JwtAuthFilter + RateLimit]
    GW --> AC[AgentController<br/>/api/v1/agent/*]
    AC --> AS[AgentService<br/>两段短事务 + SSE]
    AS --> AR[AgentRunner<br/>手写工具调用循环]
    AR -->|function calling| LLM[(DeepSeek<br/>OpenAI 兼容 API)]
    AR --> TR[ToolRegistry]
    TR --> T1[search_knowledge_base]
    TR --> T2[list_my_knowledge_bases]
    TR --> T3[retry_failed_document<br/>只提议]
    TR --> T4[get_conversation_history]
    T1 -->|X-Internal-Token<br/>kb_id + user_id| PY[Python 8000<br/>/internal/v1/rag/search<br/>混合检索 + 精排]
    T2 --> SVC[KnowledgeBaseService / DocumentService]
    T3 --> AAS[AgentActionService]
    T4 --> MM[MessageMapper]
    AC -->|confirm / cancel| AAS
    AAS -->|同一事务| DB[(PostgreSQL<br/>documents / agent_pending_actions / audit_logs)]
    AS --> DB
    PY --> DB
```

写操作确认时序：

```mermaid
sequenceDiagram
    participant U as 用户
    participant J as Java Agent
    participant L as LLM
    participant DB as PostgreSQL
    participant P as Python
    U->>J: POST /agent/chat(-stream) "帮我重试失败文档"
    J->>L: messages + tools
    L-->>J: tool_call retry_failed_document{document_id}
    J->>DB: owner 校验 + 状态校验 + 插入 pending action + 审计(propose)
    J-->>L: {status: confirmation_required}（不含 action_token）
    L-->>J: "请在界面确认"
    J-->>U: answer + pending_actions[action_token]（SSE: confirmation_required 事件）
    U->>J: POST /agent/actions/{token}/confirm（本人 JWT）
    J->>DB: BEGIN; SELECT action FOR UPDATE; SELECT document FOR UPDATE;<br/>failed→pending; 审计(document.retry_ingest); action=executed; COMMIT
    J->>P: 提交后触发摄入 /internal/v1/ingest/documents/{id}
    U->>J: 再次 confirm
    J-->>U: replayed=true（不再触发摄入）
```

## 4. 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/agent/chat` | 非流式。body: `{"conversation_id", "message"}`；返回 run_id、status、answer、tool_calls、pending_actions、sources、usage、latency_ms |
| POST | `/api/v1/agent/chat-stream` | SSE。事件：`run_started` → (`step` → `tool_call` → [`confirmation_required`] → `tool_result`)* → `delta`* → `done` / `error` |
| POST | `/api/v1/agent/actions/{token}/confirm` | 用户确认写操作，幂等（重复确认 `replayed=true`） |
| POST | `/api/v1/agent/actions/{token}/cancel` | 取消待确认操作 |
| GET | `/api/v1/agent/runs/{id}` | 查看本人某次运行的步数、工具调用、耗时、token |

复用：JWT（`@CurrentUser`）、Redis Lua 限流（每次 chat 计 1 次）、会话归属校验（`ChatService.requireOwnedConversation`）、`messages` 表落库（user + assistant，assistant 带检索 sources）。
流式约定：最终回答 = 最后一个 `tool_result` 之后收到的全部 `delta`；兜底文案（超步数/超时/失败）会补发一个 `delta`。

## 5. 工具清单

| 工具 | 读/写 | 参数（JSON Schema，`additionalProperties:false`） | 实现 |
|---|---|---|---|
| `search_knowledge_base` | 读 | `query`(1~500 字, 必填)、`top_k`(1~8) | 调 Python `/internal/v1/rag/search`（新增，纯检索不调 LLM），kb_id 取自会话、user_id 取自 JWT；结果按 chunk_id 去重后给全局编号 ref，与落库 sources 顺序一致 |
| `list_my_knowledge_bases` | 读 | `knowledge_base_id`(≥1)、`status`(enum) | 直接调 `KnowledgeBaseService.listKnowledgeBases` / `requireOwned` + `DocumentService.listDocuments`，owner 过滤在 SQL |
| `retry_failed_document` | **写（只提议）** | `document_id`(≥1, 必填)、`reason`(≤200) | `AgentActionService.proposeRetry`：owner + failed 校验，生成 10 分钟有效的 pending action，同文档未过期提议复用；action_token 不回给模型 |
| `get_conversation_history` | 读 | `limit`(1~50)、`keyword`(≤100)、`role`(enum) | 只查 `ToolContext.conversationId`（服务端校验过的当前会话），排除本轮提问 |

## 6. 安全与事务边界

**身份与租户**：`ToolContext` 里的 userId / conversationId / knowledgeBaseId / runId 全部由服务端在鉴权后填入；模型能给的只有资源 ID，且每个都经 owner 过滤（越权与不存在统一 "不存在"，不泄露其它租户数据）。Python 内部接口按 user_id 再校验一次（纵深防御）。

**写操作**：模型只能 *提议*；执行必须由用户本人带 JWT 调 confirm。confirm 事务：
1. `SELECT … FROM agent_pending_actions WHERE action_token=? AND user_id=? FOR UPDATE`（并发双击串行化）；
2. 已 executed/rejected → 幂等重放；cancelled/expired → 409；过期则先落 expired 再 409；
3. `SELECT … FROM documents WHERE id=? FOR UPDATE`，再判 failed（补上了原 REST retry 没加行锁的问题）；
4. failed→pending（显式 `SET error_message = NULL`）+ 审计 `document.retry_ingest` + action=executed，同一事务提交；
5. 提交后再调 Python 摄入（外部副作用不进事务），失败沿用 `DocumentService` 的补偿逻辑置回 failed。

PG 侧另有部分唯一索引 `uq_agent_pending_actions_open (user_id, tool_name, resource_id) WHERE status='pending'` 兜底并发提议。

**循环防护**（`rag.agent.*`，均可用环境变量覆盖）：

| 配置 | 默认 | 作用 |
|---|---|---|
| `max-steps` | 6 | 单次运行最多调用 LLM 次数，超过返回 `status=max_steps` 兜底文案 |
| `max-tool-calls` | 8 | 工具调用总预算（并行调用逐个计） |
| `run-timeout-seconds` | 90 | 总超时，每步前检查 |
| `llm-timeout-seconds` | 45 | 单次 LLM 调用，取 min(本值, 剩余时间) |
| `tool-timeout-seconds` | 30 | 单次工具执行（虚拟线程 + Future 超时） |
| `max-tool-result-chars` | 6000 | 回填给模型的工具结果上限 |

**错误不外泄**：参数错误 → `invalid_arguments`（我们自己写的文案）；`ApiException` → `business_error`（detail 本就是面向用户的文案）；其它异常 → `tool_internal_error` "工具执行失败"，堆栈只进服务端日志。LLM HTTP 错误只返回 "LLM 服务返回 HTTP xxx"，供应商响应体只进日志且做 `sk-***` 脱敏。

**密钥**：`rag.agent.api-key` 只来自环境变量 `AGENT_LLM_API_KEY` / `DEEPSEEK_API_KEY`；未配置时 `/agent/**` 返回 503，其它接口不受影响。

**可观测**：`agent_runs` 记录 status / model / steps / llm_calls / tool_calls(JSONB: step,name,参数预览,ok,error_code,latency_ms) / prompt·completion·total tokens（模型返回什么记什么，不返回就是 NULL，不估算）/ latency_ms / error_code。

## 7. 选型理由：手写循环，而不是 Spring AI / LangChain4j

先确认了兼容性：Spring AI 1.0 官方文档写明 "supports Spring Boot 3.4.x and 3.5.x"，并有 DeepSeek Chat 模块，所以 **不升级 Boot 也能用 Spring AI**。最终仍选择手写最小循环（约 250 行 `AgentRunner` + 约 280 行 `OpenAiCompatibleLlmClient`），原因：

1. **循环必须可控**：我们需要在 "模型决定调用写工具" 与 "真正执行" 之间插入确认、在每步之间检查步数/总超时/取消、逐次记录耗时和 token。框架默认的内部工具执行（自动循环）把这些藏起来，关掉它之后剩下的也就是一次 HTTP 调用。
2. **依赖与测试成本**：现有 35 个测试 + H2 集成测试环境很干净；引入框架 starter 会带来额外自动配置（启动即需要 key 等），而手写客户端只依赖 JDK HttpClient + Jackson。
3. **协议本身很薄**：OpenAI 兼容的 `tools` / `tool_calls` / `tool_call_id` / SSE 增量拼接就几十行，单测（MockWebServer）覆盖了非流式、流式 tool_calls 分片拼接、usage、错误脱敏、超时。
4. **面试可讲**：能讲清 function calling 协议细节、ReAct 循环、为什么写操作要两阶段确认，而不是 "调了个框架 API"。

**关于升级 Spring Boot 4 + Spring AI 2.x**：用户允许升级，但本功能不需要——Spring AI 1.0 已兼容 Boot 3.4，而手写方案不依赖任何 AI 框架。升级 Boot 大版本会牵动 MyBatis-Plus starter、springdoc、Redis、测试基础设施等所有依赖，并要重新验证现有 35 个测试，风险与收益不成比例，所以本分支 **不升级**，留作独立任务。

**模型名**：走配置 `AGENT_LLM_MODEL`，默认 `deepseek-flash`——2026-12-12 调用 DeepSeek `GET /models` 返回的列表是 `deepseek-flash`、`deepseek-v4-pro`。

## 8. 数据表（Alembic `c5e1d7a3b9f2`，down_revision `a8c4e2f91b30`）

- `agent_runs`：一次运行一行（见 §6 可观测）。
- `agent_pending_actions`：action_token（32 位随机 hex，唯一）、user_id、conversation_id、agent_run_id、tool_name、resource_type/id、status(pending/executed/rejected/cancelled/expired)、result_message、expires_at、executed_at。
- `audit_logs`：user_id、actor(agent/user)、action、resource_type/id、agent_run_id、pending_action_id、detail。

Schema 仍由 Alembic 统一管理（Python 侧同步加了 ORM 声明，Python 不写这些表）；Java 测试的 H2 schema 同步追加。已在真实 PG16 上验证 `upgrade head` → `downgrade -1` → `upgrade head`。

## 9. 测试

| 范围 | 文件 | 覆盖 |
|---|---|---|
| 单测（mock LLM） | `AgentRunnerTest`（11） | 工具选择与 tool 消息回填、token 累加、usage 为 NULL、缺参/越界/未知字段/非法 JSON、数字字符串严格接受、未知工具、异常不泄露（含密码的异常信息不进模型）、业务异常文案、超步数、工具预算、工具超时、LLM 超时/HTTP 错误、总超时、取消、流式事件顺序 |
| 协议单测 | `OpenAiCompatibleLlmClientTest`（5） | 请求体（tools / tool_call_id / additionalProperties）、tool_calls 解析、流式分片拼接、include_usage、HTTP 错误不回传响应体、超时 |
| 集成测试（H2 + MockWebServer，RagApiIntegrationTest 风格） | `AgentApiIntegrationTest`（3） | 只提议不执行、同文档提议复用、诱导越权重试他人文档、他人 token 确认 404、确认后同事务改状态+审计+提交后调 Python、重复确认幂等不重复调用、已执行不可取消、非 failed 拒绝、他人会话 404、空消息 422、未登录 401、运行记录归属；检索工具带 kb_id/user_id、sources 落库、历史工具只读本会话且排除本轮、Python 500 不泄露 traceback；SSE 事件序列与前置校验 404 |
| Python | `tests/test_agent_support.py`（3） | `/internal/v1/rag/search`：返回片段不写 messages、截断、401、空库空结果、跨租户 404、参数 422；迁移链单头 |

结果（2026-12-12，本机）：**mvn 54/54 通过**（原 35 + 新 19），**pytest 105/105 通过**（原 102 + 新 3）。
`tests/test_p0_fixes.py` 中 "迁移链 head 必须是 a8c4e2f91b30" 的断言改成 "单头 + a8c4e2f91b30 仍包含 parent_chunks/jieba"，因为新增迁移后 head 必然变化。

## 10. 真实环境冒烟（2026-12-12）

条件：真实 PostgreSQL 16（pgvector + pg_jieba，新库 `rag_agent_agent`，Alembic 迁到 head）+ 真实 Redis；Python `EMBEDDING_MODE=fake`、`LLM_MODE=fake`；Java Agent 用真实 DeepSeek（`deepseek-flash`）做工具调用。脚本 `java-service/scripts/agent_smoke.py`，每轮 3 次 Agent 对话。

最后一轮（第 3 轮）**17/17 检查通过**：

| 请求 | 模型选择的工具 | 步数 | prompt / completion / total tokens | 运行耗时 |
|---|---|---|---|---|
| Q1 非流式 "公司年假有几天？" | search_knowledge_base | 2 | 2371 / 76 / 2447 | 2357 ms |
| Q2 SSE "哪些文档失败了？帮我重试" | list_my_knowledge_bases → retry_failed_document | 3 | 3932 / 240 / 4172 | 3299 ms |
| Q3 非流式 "总结一下这次对话" | get_conversation_history | 2 | 2901 / 244 / 3145 | 2182 ms |

其它检查：Q2 生成 `confirmation_required` 事件且确认前文档仍为 failed；B 用户确认 A 的 action → 404；A 确认 → executed（broken.pdf 重新摄入仍失败，document_status=failed 符合预期）；重复确认 → replayed=true；B 对 A 的会话发起 Agent 对话 → 404；3 轮对话落库 6 条消息；Java/Python 日志中无 `sk-` 字样。

说明：以上是 **单次运行** 的数字，tokens 与耗时随模型输出波动，不代表稳定性能；embedding 为 fake，不评价检索与回答质量。第 1 轮冒烟因环境变量把 Java 的本地存储目录和 Python（固定用 `cwd/uploads`）配成了不同目录导致上传文档摄入失败（15/17），修正环境后第 2、3 轮均 17/17；第 3 轮前把提示词里的引用格式从 "[ref]" 改成 "[1][2]"（第 2 轮模型输出了 "[ref:1]"）。

## 11. 已知局限

- 流式模式下若模型在 "带 tool_calls 的那一步" 也输出了文字，这些文字会作为 delta 先推给前端（按 §4 约定由前端以最后一个 tool_result 之后的 delta 为准）；落库只存最终一步的回答。
- 工具超时用 Future.cancel 中断，阻塞中的 JDBC/HTTP 调用不一定立刻停止，只是不再等待结果。
- 流式读取时总超时在每行之间检查，若供应商长时间不发任何字节，依赖 HttpClient 的连接层表现。
- 只实现了一个写工具（重试摄入）；确认机制是通用的 pending action，但 confirm 里目前只识别 `retry_failed_document`。
- 运行记录里的工具参数预览（≤300 字）来自模型输出，可能包含用户原话。
- 未做 LLM 层的结果缓存，也未与现有问答缓存打通；每次 Agent 对话都会真实调用模型。
- H2 不支持部分唯一索引，"并发提议去重" 的数据库兜底只在 PG 生效（H2 测试覆盖的是代码层去重）。
