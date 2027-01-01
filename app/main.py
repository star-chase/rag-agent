"""FastAPI 应用入口。"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger

from app.api.routes import auth, conversations, documents, health, internal, knowledge_bases, mcp_http
from app.config import settings
from app.core.observability import RequestIdMiddleware, init_observability, metrics_response
from app.core.redis import close_redis
from app.db.session import warm_jieba_pool

init_observability()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 启动：强制校验内部通信令牌强度（非 test 环境下无论 ENV 是否为 dev 均必填强随机串）
    settings.require_strong_internal_api_token()
    if settings.db_warm_jieba_on_startup and os.environ.get("TESTING") != "1":
        warmed = await warm_jieba_pool()
        logger.info("pg_jieba pool warmup: {} connections", warmed)
    if (
        settings.rerank_local_warmup
        and settings.rerank_mode == "cross_encoder"
        and settings.rerank_provider == "local"
        and os.environ.get("TESTING") != "1"
    ):
        from app.services import local_reranker

        ok = await local_reranker.warmup()
        logger.info(
            "local reranker warmup: {} active_providers={}",
            "ok" if ok else "failed (fail-soft to RRF)",
            local_reranker.get_active_providers(),
        )
    yield
    # 关闭：释放资源
    await close_redis()


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    debug=settings.debug,
    lifespan=lifespan,
)

app.add_middleware(RequestIdMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/metrics", include_in_schema=False)
async def prometheus_metrics():
    """内网 Prometheus 抓取端点（docker-compose 仅 expose 8000，不对外发布）。"""
    return metrics_response()

# 路由注册
app.include_router(health.router, prefix=settings.api_v1_prefix)
app.include_router(auth.router, prefix=settings.api_v1_prefix)
app.include_router(knowledge_bases.router, prefix=settings.api_v1_prefix)
app.include_router(documents.router, prefix=settings.api_v1_prefix)
app.include_router(conversations.router, prefix=settings.api_v1_prefix)
app.include_router(internal.router)
app.include_router(mcp_http.router)

# 演示前端：与 API 同源托管（/ 与 /demo 都指向同一份静态资源），前端用相对路径 /api/v1，无需 CORS
# 挂在所有 API 路由之后，因此 /docs、/api/v1/* 仍优先匹配，不会被静态资源抢走
STATIC_DIR = Path(__file__).parent / "static"
if STATIC_DIR.is_dir():
    app.mount("/demo", StaticFiles(directory=STATIC_DIR, html=True), name="demo")
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="web")
