# RAG Agent — 智能知识库问答平台

[![CI](https://github.com/star-chase/rag-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/star-chase/rag-agent/actions/workflows/ci.yml)


面向「Agent 后端」方向校招的项目一：一个生产级 RAG（检索增强生成）问答后端。
用户上传文档，系统完成 **解析 → 分块 → 向量化 → 混合检索 → 大模型生成（带引用）** 全流程，
并覆盖传统后端的核心能力：认证鉴权、按用户隔离知识库（越权 404）、异步任务、缓存、限流、可观测、容器化部署。

> 核心代码自研（分块器、混合检索、RRF 融合、Agent 式引用回答），不依赖 LangChain/LlamaIndex，
> 便于在面试中讲清每一步的原理。

---

## ✨ 功能一览

| 模块 | 能力 |
|---|---|
| 用户认证 | 注册 / 登录（JWT + bcrypt）；登录表单兼容 OAuth2 Password，供 Swagger Authorize |
| 按用户隔离的知识库 | 每个用户独立知识库，资源归属校验（越权访问返回 404，不泄露存在性） |
| 文档管理 | 上传（txt/md/pdf，≤10MB）→ 状态机（pending→processing→ready/failed）→ 删除 |
| 文档摄入 | PDF 解析（pypdf）、结构化递归分块（chunk_size/overlap 可配）、批量向量化、幂等 HNSW 索引 |
| RAG 检索 | **单条 SQL CTE 混合检索（pgvector HNSW + `iterative_scan` + `pg_jieba` + RRF）+ 可切换精排（RRF / LLM / Cross-Encoder `/v1/rerank`）** |
| 智能问答 | 基于引用的回答（[1][2] 标注）、引用溯源、无答案拒答、**条件纠错改写 + 多轮追问指代消解** |
| 流式输出 | **两段短事务 SSE 流式问答**（`sources → delta* → done`，LLM 流式生成期间零 DB 连接占用） |
| 热点缓存 | 相同问题 1 小时缓存（Redis，按知识库与多轮上文指纹/指代独立隔离，杜绝跨会话串答） |
| 限流 | 滑动窗口限流（Redis 有序集合 + Lua，每用户最近 60 秒 N 次） |
| 异步任务 | Celery（Redis broker）处理文档摄入，**任务级 `NullPool` 引擎 + 跨事件循环自动轮换 Redis 池**，失败自动退避重试 |
| MCP 接口 | 双向传输复用同一纯函数协议层：本地 **`stdio`**（fd 级 stdout 接管）+ 远程 **Streamable HTTP（`POST /mcp` + Bearer JWT 多租户透传）** |
| 健康检查 | /health 汇总 DB / Redis / 组件状态 |
| 部署 | docker-compose 一键启动（自建 Postgres 镜像：pgvector + pg_jieba / redis / minio / api / worker） |
| 演示前端 | 同源托管在 `/`（`/demo/` 亦可）：登录 / 知识库 / 文档上传与状态 / **查看分块内容** / **SSE 流式问答 + 引用卡片** / 健康检查；零依赖零构建 |

## 🏗️ 架构

```text
┌─────────────┐   HTTP/SSE   ┌──────────────────────────────┐
│  Web 前端     │ ──────────▶ │  FastAPI (api)                │
└─────────────┘              │  ├─ /auth      认证/JWT        │
                             │  ├─ /knowledge-bases  用户 KB   │
                             │  ├─ /documents    上传/状态    │
                             │  ├─ /conversations 问答/SSE   │
                             │  └─ /health       探活        │
                             └───────┬──────────────┬────────┘
                                     │              │
                          ┌──────────▼───┐   ┌─────▼─────┐
                          │ PostgreSQL   │   │  Redis    │
                          │ + pgvector   │   │ 缓存/限流  │
                          │ (chunks 向量) │   │ Celery broker│
                          └──────────────┘   └─────┬─────┘
                                                   │ 任务
                                          ┌────────▼────────┐
                                          │ Celery worker   │
                                          │ 解析→分块→向量化 │
                                          └─────────────────┘
                                   ┌─────────────────────────┐
                                   │ 对象存储（MinIO/S3 或本地）│
                                   └─────────────────────────┘
```

## 🧱 技术栈

- **Python 3.12+ / FastAPI / Pydantic v2 / SQLAlchemy 2.0（异步）**
- **PostgreSQL + pgvector**（HNSW 向量索引）
- **Redis**（缓存 / 限流 / Celery broker）
- **Celery**（异步任务，acks_late + 自动重试）
- **httpx**（OpenAI 兼容 LLM / Embedding 客户端）
- **MinIO / S3**（对象存储，本地调试可用 local 后端）
- **Docker + docker-compose**、pytest、ruff

## 🚀 快速开始

### 方式一：Docker Compose（推荐，一键全栈）

```bash
# 1. 准备环境变量
cp .env.example .env
# 编辑 .env：
#   - 填入 EMBEDDING_API_KEY。当前嵌入是豆包 doubao-embedding-vision-251215，1024 维
#   - 对话模型可继续用 LLM_MODE=fake，或填入 LLM_API_KEY（OpenAI 兼容，如 DeepSeek/通义）
#   - 修改 JWT_SECRET 为随机长字符串
#   - 确保 CELERY_TASK_ALWAYS_EAGER=false（生产走 Celery worker）

# 2. 一键启动（自动完成：建表 + pgvector 扩展 + HNSW 索引 + MinIO 桶初始化）
docker compose up -d --build

# 3. 查看状态与日志
docker compose ps              # 全部 healthy 即成功
docker compose logs -f api     # API 日志
docker compose logs -f worker  # 文档处理任务日志

# 4. 访问
open http://localhost:8000/docs

# 停止 / 清理（保留数据卷）
docker compose down
# 彻底清理（删数据卷，慎用）
docker compose down -v
```

> 说明：compose 里的 `init` 与 `minio-init` 是一次性初始化服务，
> 首次启动自动执行（幂等），完成后退出；api/worker 等待其成功后才启动。
> 数据库/对象存储数据保存在命名卷 `pgdata` / `miniodata`，`docker compose down` 不会丢失。

### 方式二：本机开发（无 Docker）

需要：Python 3.12+、PostgreSQL（启用 pgvector）、Redis。

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# 本地无 API key 调试：LLM_MODE=fake、EMBEDDING_MODE=fake（确定性伪向量，可跑通全链路）
# 本地无 Redis 调试：CELERY_TASK_ALWAYS_EAGER=true（文档处理同步执行）

python -m app.db.init_db          # 建表 + 扩展 + 索引
uvicorn app.main:app --reload     # 启动 API
celery -A app.workers.celery_app worker -l info   # 启动 worker（eager 模式可跳过）
```

### 最小演示（fake 模式，无需任何 API key）

```bash
# 注册 → 登录 → 建知识库 → 上传文档 → 提问
curl -X POST localhost:8000/api/v1/auth/register \
  -H 'Content-Type: application/json' \
  -d '{"email":"a@b.com","password":"password123","name":"demo"}'

TOKEN=$(curl -X POST localhost:8000/api/v1/auth/login \
  -H 'Content-Type: application/x-www-form-urlencoded' \
  -d 'username=a@b.com&password=password123' | python3 -c "import sys,json;print(json.load(sys.stdin)['access_token'])")

KB_ID=$(curl -X POST localhost:8000/api/v1/knowledge-bases \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"name":"demo"}' | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")

printf '弹性打卡时间九点到十点。' > doc.txt
curl -X POST localhost:8000/api/v1/knowledge-bases/$KB_ID/documents \
  -H "Authorization: Bearer $TOKEN" -F file=@doc.txt

CONV_ID=$(curl -X POST localhost:8000/api/v1/conversations \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d "{\"knowledge_base_id\":$KB_ID}" | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")

curl -N -X POST localhost:8000/api/v1/conversations/$CONV_ID/ask-stream \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"几点上班？"}'   # SSE 流式
```

### 演示前端（`/`，也可用 `/demo/`）

浏览器里的完整演示台：登录 → 建知识库 → 上传文档（看摄取状态）→ 点「查看」看分块内容
→ 流式问答（引用卡片可点、缓存命中标记）→ 健康检查。
前端是零依赖的原生 HTML/CSS/JS，由后端同源托管，不吃 CORS、不需要 node/npm。

```bash
# 0) 起数据库（本机 Redis 已就绪则跳过）
docker compose up -d postgres
#    注意 .env 的 DATABASE_URL 要与 compose 一致：postgresql+asyncpg://rag:rag@127.0.0.1:5432/rag_agent

# 1) 建表 + 灌演示数据（幂等：demo 用户 + 12 篇制度语料，可重复执行）
PYTHONPATH=.deps python3 -m app.db.init_db
PYTHONPATH=.deps python3 -m app.db.seed_demo        # 打印演示账号与可试问题

# 2) 启动 API
PYTHONPATH=.deps python3 -m uvicorn app.main:app --port 8000

# 3) 打开演示台（演示账号 demo@example.com / demo12345）
open http://127.0.0.1:8000/          # 根路径就是演示台；/demo/ 同样可访问
#    接口文档仍在 http://127.0.0.1:8000/docs
```

Docker 方式下镜像里已包含 `app/static/`，直接访问 `http://localhost:8000/` 即可。
静态资源挂在所有 API 路由之后，因此 `/docs`、`/api/v1/*` 不会被抢走。
演示页用的是 `.env` 里的模型配置：`LLM_MODE=fake / EMBEDDING_MODE=fake` 时不需任何 API key
（回答来自模板、向量无真实语义），换成真实 key 即可体现模型与检索质量。

## 📚 API 一览（前缀 /api/v1）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | /auth/register | 注册 |
| POST | /auth/login | 登录（OAuth2 form），返回 JWT |
| GET/POST | /knowledge-bases | 知识库列表 / 创建 |
| GET/PATCH/DELETE | /knowledge-bases/{id} | 详情 / 更新 / 删除 |
| GET/POST | /knowledge-bases/{id}/documents | 文档列表 / 上传 |
| GET/DELETE | /documents/{id} | 文档详情 / 删除 |
| GET | /documents/{id}/status | 处理状态 |
| GET | /documents/{id}/chunks | 分块内容（演示台「查看」按钮） |
| POST | /conversations | 创建会话 |
| GET | /conversations | 会话列表 |
| GET | /conversations/{id}/messages | 消息历史 |
| POST | /conversations/{id}/ask | 非流式问答 |
| POST | /conversations/{id}/ask-stream | **两段短事务 SSE 流式问答**（流式期零 DB 占用） |
| POST | /mcp | **MCP Streamable HTTP 单端点**（Bearer JWT 鉴权 + 多租户隔离，挂在根路径） |
| GET | /health | 健康检查 |

交互式文档：`/docs`（Swagger，支持 Authorize 按钮直接登录）。

## 🔬 RAG 链路设计（面试重点）

### 数据模型与多租户隔离

```text
users (1) ──────▶ (N) knowledge_bases (owner_id)
  │                      │
  │ (1:N)                ├── (1:N) documents (knowledge_base_id)
  ▼                      │            │
conversations            │            └── (1:N) chunks (document_id, knowledge_base_id,
(user_id, kb_id)         │                              content, embedding, meta)
  │                      │
  └── (1:N) messages     └── 问答缓存 key: qa:{kb_id}:{md5(question)}
```

- **知识库 ID 怎么存**：`chunks` 表同时存 `document_id` 与冗余的 `knowledge_base_id`（独立索引 `idx_chunks_kb_id`），向量路与关键词路 SQL 都直接按 `chunks.knowledge_base_id = :kb_id` 过滤，避免检索时逐条回表关联 `documents`。
- **怎么识别查哪个库**：
  - HTTP 问答：会话创建时绑定 `knowledge_base_id`，每次请求经 `get_owned_knowledge_base` / `get_owned_document` / `_require_owned_kb` 校验归属，越权与不存在统一返回 404（不泄露存在性）；
  - MCP / Agent 联动：Agent 可先调 `list_knowledge_bases` 读取当前身份可见的库列表，再按需传入 `kb_id`，服务端 `_resolve_kb_id` 再次强制按 `owner_id` 过滤。
- **单表 HNSW 过滤优化与已知边界**：当前所有知识库的向量共存 `chunks` 单表并共用一个 HNSW 索引。检索前自动在 `SAVEPOINT` 内执行 `SET LOCAL hnsw.iterative_scan = relaxed_order`（可由 `PGVECTOR_ITERATIVE_SCAN` 配置，低版本 pgvector 自动优雅降级），缓解极小租户占比下的过滤召回退化；`init_db` 在维度未变时采用 `CREATE INDEX IF NOT EXISTS` 避免重启无条件重建索引。超大规模多租户场景可进一步按 `knowledge_base_id` 分区。
- **多轮隔离缓存与两段短事务流式**：
  - 单轮/自包含问题走 `qa:{kb_id}:{md5}`；多轮依赖上文的追问（如“怎么申请？”、“那报销呢？”）先做受限指代消解落入 `qa:{kb_id}:ctx:{md5}`，未改写则退化为历史指纹键 `qa:{kb_id}:hist:{fp}:{md5}`，彻底避免不同对话上文间的同名追问串答，且所有键统一保留 `qa:{kb_id}:` 前缀支持文档变更一键失效。
  - `/ask-stream` 采用 `get_current_user_short_lived` + 两段短事务（流前提交 `user` 消息立即释放连接 → LLM 流式期零 DB 会话占用 → 流后新开短事务提交 `assistant` 消息），防止高并发流式请求拖垮连接池。
  - Celery Worker 侧每次 `asyncio.run` 使用任务级 `NullPool` 引擎并配合按运行中事件循环 ID 自动轮换的 Redis 池，杜绝 prefork 进程连续处理多篇文档时触发 `Event loop is closed`。
- **隔离验证**：[`tests/test_isolation.py`](tests/test_isolation.py) 与 [`tests/test_p0_fixes.py`](tests/test_p0_fixes.py) 覆盖跨用户 HTTP 全端点 404、同用户跨库检索与多轮缓存隔离、流式零 DB 占用、Celery 跨事件循环与 MCP 双传输隔离。

### 摄入流水线（Celery 异步）

```text
上传 → 存对象存储 → 建 Document(pending) → Celery 任务
     → 下载 → 解析(pdf/txt/md) → 结构化递归分块
     → 批量 Embedding → 写 Chunk(含向量与章节元数据) → Document(ready)
```

**分块策略（结构化递归分块）**：
1. 先按 Markdown 标题（`#`~`######`）切分章节并维护标题层级栈，围栏代码块内的 `#` 不误判为标题，**不跨章节拼接正文**；
2. 章节内按空行切段落并贪心合并，大章节拆出的续块自动补简短 `[章节: ...]` 上下文前缀并写入 `meta["section"]`；
3. 超长段落按单换行与中英文句末标点递归切分（不切碎 `3.14` / `v1.2` / `foo.md`），相邻块保留句子级 overlap；
4. 仅当单句仍超过 `chunk_size` 时才退化为字符硬切兜底。
（未直接上 Semantic Chunking：每句算 Embedding 吞吐开销大且对短条款/代码块边界不稳定；Parent-Child 作为后续候选项。）

### 单条 SQL CTE 混合检索 + RRF 融合 + 条件受限改写

```text
         ┌─ 向量检索（pgvector HNSW + iterative_scan）─ Top 2K ─┐
问题 ────┤                单条 SQL CTE (FULL OUTER JOIN)         ├─▶ RRF 融合 + 余弦阈值过滤
         └─ 关键词检索（pg_jieba + ts_rank）────────── Top 2K ─┘
                    │
        ┌─ 有可靠候选 ──────────────────────────────────┐
        └─ 无结果 / 真实向量低质且关键词零命中           │
             └─▶ 受限改写 1 次（仅纠错，保留原问）        │
                  └─▶ 再检索 + 合并去重（仍过阈值） ─────┤
                                                       ▼
                                          rerank 精排（rrf / llm / cross_encoder）→ LLM 生成（带 [1][2] 引用）
```

为什么用单条 CTE 混合检索？既兼顾语义相似与专有名词/编号精确命中（RRF 不依赖分数归一化），又把原本 3 次串行 SQL（向量 + 关键词 + 余弦重算）合并为 **1 次数据库往返**。

**条件受限查询改写（`QUERY_REWRITE_ENABLED`）与多轮指代消解**：
- 正常独立问题首轮即命中，**不触发改写（零常规延迟增量）**；
- 仅当首轮无结果，或真实向量下关键词零命中且最高相似度低于 `QUERY_REWRITE_LOW_SIM_THRESHOLD`（默认 0.45）时，最多触发 **1 次**受限改写（仅纠正错别字/形近音近字，禁止发散扩写）；多轮依赖上文的追问支持先做指代补全再检索；
- 改写输出经 JSON 解析 + 长度护栏 + 等价判定（与原问等价直接跳过二次检索），二次结果同样过相似度阈值并与首轮合并去重；最终生成、消息落库始终保留**原问题**，仍无可靠依据则直接拒答。

**两阶段精排**（`RERANK_MODE` 可切换）：
1. **RRF 融合初筛**：单条 SQL CTE 融合向量 top_k×2 + 关键词 top_k×2 → 取候选 top_k×2（保证召回）；
2. **rerank 精排**：
   - `rrf`（默认）：直接按融合分数排序，零成本；
   - `llm`：一次请求让 LLM 给全部候选打 0-10 分（JSON 数组）再排序；解析失败则保留 RRF 顺序；
   - `cross_encoder`：调用兼容 Cohere / Jina / SiliconFlow / 本地 TEI 的标准 `/v1/rerank` 交叉编码器接口（配置 `RERANK_API_URL` / `RERANK_API_KEY` / `RERANK_MODEL`，默认 `BAAI/bge-reranker-v2-m3`），未配置或异常时 fail-soft 退回 RRF 顺序。

### 引用溯源与防幻觉

- 系统提示强制：**仅依据片段回答，无答案时明确拒答，不编造**；
- 真实向量模式下，余弦相似度低于 `RETRIEVAL_MIN_SIMILARITY`（默认 0.35）的候选在调用模型前丢弃；一个都不剩则直接拒答；
- 回答中用 [1][2] 标注引用，响应携带 sources 元数据（文档名、片段、分数）；

## 🧪 测试

```bash
# 需要本机 PostgreSQL（含 pgvector）+ Redis；测试自动创建 rag_agent_test 库
PYTHONPATH=.deps python3 -m pytest -v
```

覆盖（**73 passed**）：分块器、密码/JWT、注册登录、知识库归属与多轮缓存隔离、两段短事务流式问答、Celery 跨事件循环、单条 CTE 混合检索、`cross_encoder` 重排、条件改写、MCP `stdio` 与 `Streamable HTTP` 多租户隔离。

## 🔌 MCP Server（stdio + Streamable HTTP 双传输）

MCP（[Model Context Protocol](https://modelcontextprotocol.io/)）让任何 MCP 客户端（Claude Desktop、Cursor、Agent 平台）直接把本服务当成工具集来调。本项目提供**两种传输模式**并复用同一份纯函数 JSON-RPC 2.0 协议层（`app/mcp/server.py::handle_message`）：

- **远程 / 跨容器模式（Streamable HTTP：`POST /mcp`）**：挂载在 FastAPI 根路径，通过标准 `Authorization: Bearer <JWT>` 鉴权，利用 `ContextVar`（`mcp_identity_context`）按请求协程隔离多租户身份，支持无状态水平扩展与并发多用户调用（无需静态 `MCP_USER_EMAIL`；通知类消息返回 `202 Accepted`，响应携带 `MCP-Protocol-Version` 头）；
- **本机模式（stdio）**：供 Claude Desktop / Cursor / 本地子进程直连，身份由环境变量 `MCP_USER_EMAIL` 指定：

```bash
# 自检：打印工具 schema 后退出（不进入协议会话，CI 里跑的就是它）
python -m app.mcp.server --list-tools

# 作为 MCP server 跑，客户端通过 stdio 连接
MCP_USER_EMAIL=you@example.com MCP_DEFAULT_KB_ID=1 python -m app.mcp.server
```

| 工具 | 说明 |
| --- | --- |
| `search_knowledge` | 混合检索（向量 + 关键词 + RRF + 精排），返回片段、来源文件名与分数 |
| `ask_knowledge` | 带 `[1][2]` 引用的回答；知识库没有依据时明确拒答 |
| `list_knowledge_bases` | 当前身份可见的知识库与文档数 |
| `upload_document` | 写工具，**默认不挂载**，设置 `MCP_ALLOW_WRITE=1` 才出现 |

环境变量：`MCP_USER_EMAIL`（必填，检索身份，所有查询强制按该用户过滤）、
`MCP_DEFAULT_KB_ID`（可选，未传 `kb_id` 时用它）、`MCP_ALLOW_WRITE=1`（可选，开启写工具）。

实现说明（面试要点）：

- stdio 传输是**换行分隔的 JSON-RPC 2.0**（不是 LSP 的 `Content-Length` 分帧）；**stdout 只写协议消息**，日志走 stderr；
- 约定：工具执行失败返回正常 result + `isError: true`（模型能看到失败原因并自己决定下一步），
  只有编解码失败 / 方法不存在 / 参数非法才走 JSON-RPC error（`-32700 / -32601 / -32602`）；
- 协议层是纯函数（`app/mcp/server.py::handle_message`），所以协议测试不需要数据库；
  另外用真子进程断言 stdout 每一行都是合法 JSON（防日志污染协议）；
- 不引入官方 `mcp` SDK：协议层两百行，手写换来零新依赖 + 能离线测协议本身。

客户端配置示例（Claude Desktop / Cursor 的 `mcpServers` 段）：

```json
{
  "mcpServers": {
    "rag-agent": {
      "command": "python",
      "args": ["-m", "app.mcp.server"],
      "cwd": "/path/to/rag-agent",
      "env": { "MCP_USER_EMAIL": "you@example.com", "MCP_DEFAULT_KB_ID": "1" }
    }
  }
}
```

已知限制：只实现 tools（没有 resources / prompts / sampling）；`stdio` 模式身份来自环境变量，`POST /mcp` Streamable HTTP 模式使用现有 JWT Bearer 鉴权（完整 OAuth 2.1 动态元数据发现留作后续演进）。
真实向量下，余弦相似度低于 `RETRIEVAL_MIN_SIMILARITY` 的候选不会返回。fake 模式关闭这个阈值，
混合检索仍可能返回不相关片段，这时拒答靠提示词。

## 📊 评测（evals）

检索质量不靠"感觉还行"，靠固定的语料 + 查询集出一张可对比的表：

- 语料 12 篇 / 查询 24 条（18 条可回答 + 6 条不可回答），跑在真实 PostgreSQL + pgvector 上；
- 指标：Recall@1/@3/@5、MRR@5、nDCG@5（文档级）、不可回答问题的零命中率、引用格式覆盖率、p50/p95 延迟；
- 通道消融：仅关键词通道 vs 混合检索（向量 + 关键词 + RRF + 精排）。

```bash
docker compose up -d postgres
TEST_DB_PORT=5432 TEST_DB_PASSWORD=rag PYTHONPATH=.deps python3 -m evals.run_evals --check --report evals/report.md
```

CI 默认 `EMBEDDING_MODE=fake`：向量没有语义，用查询自带的 `terms` 检索，指标只反映**管道行为**，用于回归卡口（关键词通道阈值：`recall@5 ≥ 0.95`、`recall@1 ≥ 0.85`、`MRR@5 ≥ 0.9`、不可回答零命中率 `≥ 0.9`）。下面是 2026-11-05 CI 的离线结果（pg_jieba + fake embedding）：

| 通道 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 仅关键词通道 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 3.5 | 5.3 |
| 混合检索 | 0.833 | 0.889 | 1.000 | 0.889 | 0.916 | 7.7 | 710.6 |

关键词通道对 6 条不可回答问题的零命中率是 1.000，可回答问题的引用格式覆盖率是 1.000。
混合通道零命中率是 0.000：fake 模式会关掉 `RETRIEVAL_MIN_SIMILARITY`，拒答靠提示词。p95 被第一条查询的冷启动拉高。

真实语义质量要看 `EMBEDDING_MODE=real` 的复跑。2026-11-04 用豆包 embedding（1024 维）跑同一套 12 篇 / 24 条，报告见 [`evals/report-real.md`](evals/report-real.md)：

| 通道 | Recall@1 | Recall@3 | Recall@5 | MRR@5 | nDCG@5 | p50 (ms) | p95 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 仅关键词通道 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 7.1 | 8.5 |
| 混合检索 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2749.2 | 6389.0 |

混合通道对不可回答问题的零命中率是 0.667：余弦相似度低于 `RETRIEVAL_MIN_SIMILARITY`（默认 0.35）的候选会在调用模型前丢掉。细节见 [`evals/README.md`](evals/README.md)。

## 📁 项目结构

```text
rag-agent/
├── app/
│   ├── main.py                 # FastAPI 入口（路由注册 / CORS / lifespan / /demo 静态托管）
│   ├── static/                 # 演示前端（index.html + app.js + styles.css，零依赖）
│   ├── config.py               # pydantic-settings 配置（.env）
│   ├── api/routes/             # 路由层：auth / knowledge_bases / documents / conversations / health
│   ├── core/                   # 公共能力：security(JWT/bcrypt) / deps(依赖) / redis / storage
│   ├── db/                     # session / base / models（user/kb/document/chunk/conversation）+ seed_demo
│   ├── schemas/                # Pydantic 请求/响应模型
│   ├── services/               # 业务层：auth / kb / ingest / embedding / llm / rag / chat
│   ├── mcp/                    # MCP server：JSON-RPC 协议层 + 工具表 + stdio 服务
│   └── workers/                # Celery 应用与任务（文档摄入）
├── tests/                      # pytest（单元 + API 集成）
├── evals/                      # 检索质量评测（golden 语料 + 查询集 + 报告）
├── Dockerfile / docker-compose.yml
└── requirements.txt
```

## 🔭 可扩展方向（简历加分）

- [x] 接入 Cross-Encoder Rerank 接口（`RERANK_MODE=cross_encoder`，兼容 bge-reranker / Jina / SiliconFlow `/v1/rerank`）
- [x] RAG 质量评测集与消融报告（召回率 / MRR / nDCG / 分块消融 / 条件改写消融，可扩展 RAGAS 生成忠实度）
- [x] 条件受限纠错改写 + 多轮追问指代消解与上下文隔离缓存
- [x] MCP Streamable HTTP 单端点（`POST /mcp` + Bearer JWT 多租户透传）
- [ ] 文档增量更新与 content hash 自动去重重嵌
- [ ] Prometheus + Grafana / OpenTelemetry GenAI 指标面板
- [x] 前端演示界面（聊天 + 引用卡片 + 知识库管理，见 `/`）

## 📄 License

MIT
