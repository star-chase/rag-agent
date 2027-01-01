"""应用配置：基于 pydantic-settings，从环境变量 / .env 读取。"""
from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEV_ENVS = frozenset({"dev", "development", "local", "test"})
TEST_ENVS = frozenset({"test"})
DEFAULT_DEV_JWT_SECRET = "please-change-me-to-a-long-random-string"
FORBIDDEN_JWT_SECRETS = frozenset({DEFAULT_DEV_JWT_SECRET, "please-change-me"})
FORBIDDEN_INTERNAL_TOKENS = frozenset({"rag-internal-dev-token"})
MIN_INTERNAL_TOKEN_LENGTH = 32
MIN_INTERNAL_TOKEN_UNIQUE_CHARS = 8
MIN_JWT_SECRET_LENGTH = 32
MIN_JWT_SECRET_UNIQUE_CHARS = 8


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # 应用
    app_name: str = "rag-agent"
    env: str = "dev"
    debug: bool = True
    api_v1_prefix: str = "/api/v1"

    # CORS（前端地址，逗号分隔）
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    # 数据库 / Redis
    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag_agent"
    # Python 侧 SQLAlchemy 连接池。overflow 连接在归还时会被关闭，下次突发并发再新建连接时
    # 每个新连接首次调用 pg_jieba 都要加载词典（单连接约 1 s，并发新建时更久），所以默认不留 overflow，
    # 并在启动时对池内连接预热 pg_jieba（见 app.db.session.warm_jieba_pool）。
    db_pool_size: int = 30
    db_max_overflow: int = 0
    db_warm_jieba_on_startup: bool = True
    redis_url: str = "redis://localhost:6379/0"

    # JWT
    jwt_secret: str = DEFAULT_DEV_JWT_SECRET
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60 * 24  # 1 天

    # LLM（OpenAI 兼容；mode=fake 时返回模板回答，便于无 key 调试）
    llm_mode: str = "api"  # api | fake
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = "sk-xxx"
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.2
    # 备选与轻量 LLM 通道（OpenAI 兼容协议，支持主备 Failover 与轻量查询改写/预算降级路由）
    llm_fallback_base_url: str = ""
    llm_fallback_api_key: str = ""
    llm_fallback_model: str = ""
    llm_fast_base_url: str = ""
    llm_fast_api_key: str = ""
    llm_fast_model: str = ""
    # LLM 熔断与分级退避重试参数
    llm_max_retries: int = 1
    llm_base_backoff_seconds: float = 0.25
    llm_max_backoff_seconds: float = 3.0
    llm_max_retry_after_seconds: float = 10.0
    llm_cb_window_size: int = 10
    llm_cb_min_calls: int = 5
    llm_cb_failure_threshold: float = 0.5
    llm_cb_slow_threshold: float = 0.8
    llm_cb_slow_duration_seconds: float = 15.0
    llm_cb_open_seconds: float = 30.0
    llm_cb_half_open_calls: int = 3

    # Embedding。base 以 /embeddings/multimodal 结尾时走豆包多模态，dimensions=embedding_dim。
    # mode=fake 时用确定性伪向量，不请求接口。
    embedding_mode: str = "api"  # api | fake
    embedding_base_url: str = "https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal"
    embedding_api_key: str = "sk-xxx"
    embedding_model: str = "doubao-embedding-vision-251215"
    embedding_dim: int = 1024

    # 对象存储（local=本机目录调试；s3=MinIO/S3 生产）
    storage_backend: str = "local"
    s3_endpoint: str = "http://localhost:9000"
    s3_access_key: str = "rag"
    s3_secret_key: str = "ragsecret"
    s3_bucket: str = "rag-documents"
    s3_secure: bool = False

    # Celery（always_eager=true 时同步执行，便于无 Redis 本地调试）
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_task_always_eager: bool = False

    # RAG 检索（rerank_mode: rrf=融合重排；llm=LLM 一次打分重排；cross_encoder=专用交叉编码器 API）
    top_k: int = 5
    rerank_top_k: int = 3
    rerank_mode: str = "rrf"
    rerank_api_url: str = ""
    rerank_api_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_timeout_seconds: float = 10.0
    # cross_encoder 提供方：remote=调用 /v1/rerank API（原有行为，默认）；local=进程内 fastembed ONNX 精排。
    # 默认 remote，保证已有部署和测试在升级后行为不变；要用本地模型需显式设置 RERANK_PROVIDER=local。
    rerank_provider: str = "remote"  # remote | local
    rerank_local_model: str = "BAAI/bge-reranker-v2-m3-int8"
    # ONNX Runtime Execution Providers，逗号分隔（如 CPUExecutionProvider 或 CUDAExecutionProvider,CPUExecutionProvider）；
    # 留空由 fastembed 自动选择。
    rerank_local_providers: str = ""
    # 本地精排 token 截断长度（query+document），通过 tokenizer.enable_truncation 生效；<=0 表示不额外截断（模型默认 8192）
    rerank_max_tokens: int = 128
    # 与第七节评测口径一致：送入模型前按字符截断文档；<=0 表示不截断
    rerank_local_max_chars: int = 384
    rerank_threads: int = 8
    # 同时进行的本地推理上限，防止并发推理导致内存暴涨
    rerank_local_max_concurrency: int = 1
    # 启动时预热本地精排模型（仅 rerank_mode=cross_encoder 且 provider=local 时）
    rerank_local_warmup: bool = True
    # pgvector 0.8+ 过滤检索防召回退化（relaxed_order | strict_order | off）
    pgvector_iterative_scan: str = "relaxed_order"
    # 真实 embedding 下，余弦相似度低于该值的候选在调用模型前丢弃。0 表示不启用。
    # 假向量没有语义，检索代码会忽略这个值。0.35 只是起点，要用评测集重标定。
    retrieval_min_similarity: float = 0.35
    # 条件受限查询改写：检索为空，或真实向量下关键词零命中且最高相似度低于该阈值时触发一次改写。
    query_rewrite_enabled: bool = True
    query_rewrite_low_sim_threshold: float = 0.45
    query_rewrite_max_chars: int = 200
    chunk_strategy: str = "recursive"  # recursive=单层结构化递归分块；parent_child=父子块(Small-to-Big)
    chunk_size: int = 800
    chunk_overlap: int = 100
    parent_chunk_size: int = 1200
    parent_chunk_overlap: int = 150
    child_chunk_size: int = 300
    child_chunk_overlap: int = 50
    embedding_batch_size: int = 16

    # 限流
    rate_limit_per_minute: int = 30

    # 内部服务鉴权（Java 业务层 -> Python AI 层 X-Internal-Token，无公开默认值，服务启动必填强随机串）
    internal_api_token: str = ""

    def is_test_mode(self) -> bool:
        """仅当 ENV=test 时视为测试模式；不允许通过 TESTING=1 在 prod/staging 绕过安全校验。"""
        env_name = (self.env or "").strip().lower()
        return env_name in TEST_ENVS

    def require_strong_internal_api_token(self) -> None:
        if self.is_test_mode():
            return
        token = (self.internal_api_token or "").strip()
        if (
            not token
            or token.lower() in FORBIDDEN_INTERNAL_TOKENS
            or len(token) < MIN_INTERNAL_TOKEN_LENGTH
            or len(set(token)) < MIN_INTERNAL_TOKEN_UNIQUE_CHARS
        ):
            raise ValueError(
                f"必须配置足够强的 INTERNAL_API_TOKEN（ENV={self.env!r}，"
                f"不可为空或已知弱默认值，长度至少 {MIN_INTERNAL_TOKEN_LENGTH} 字符且包含至少"
                f" {MIN_INTERNAL_TOKEN_UNIQUE_CHARS} 个不同字符；可用 openssl rand -hex 32 生成）"
            )

    def require_strong_jwt_secret(self) -> None:
        env_name = (self.env or "").strip().lower()
        if env_name in DEV_ENVS:
            return
        secret = (self.jwt_secret or "").strip()
        if (
            not secret
            or secret.lower() in FORBIDDEN_JWT_SECRETS
            or len(secret) < MIN_JWT_SECRET_LENGTH
            or len(set(secret)) < MIN_JWT_SECRET_UNIQUE_CHARS
        ):
            raise ValueError(
                f"非开发环境（ENV={self.env!r}）必须配置足够强的 JWT_SECRET"
                f"（不可为空或默认占位符，长度至少 {MIN_JWT_SECRET_LENGTH} 字符且包含至少"
                f" {MIN_JWT_SECRET_UNIQUE_CHARS} 个不同字符；可用 openssl rand -hex 32 生成）"
            )

    @model_validator(mode="after")
    def validate_security_settings(self) -> "Settings":
        if self.is_test_mode():
            return self
        env_name = (self.env or "").strip().lower()
        token = (self.internal_api_token or "").strip()
        # 非 dev 环境始终强制校验强 INTERNAL_API_TOKEN 与强 JWT_SECRET；
        # dev 环境下只要配置了非空 token 也立即校验强度，禁止使用旧公开默认令牌
        if env_name not in DEV_ENVS:
            self.require_strong_internal_api_token()
            self.require_strong_jwt_secret()
        elif token:
            self.require_strong_internal_api_token()
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
