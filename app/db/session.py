"""异步数据库引擎与会话管理。"""
import asyncio
import os
from collections.abc import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.config import settings

# 测试环境使用 NullPool：连接用完即断，避免跨事件循环复用
engine_kwargs: dict = {"echo": settings.debug, "pool_pre_ping": True}
if os.environ.get("TESTING") == "1":
    engine_kwargs["poolclass"] = NullPool
else:
    engine_kwargs["pool_size"] = settings.db_pool_size
    engine_kwargs["max_overflow"] = settings.db_max_overflow

engine = create_async_engine(settings.database_url, **engine_kwargs)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


def create_ephemeral_session_factory() -> tuple:
    """为短生命周期事件循环（如 Celery 每次 asyncio.run）创建独立 NullPool 引擎与会话工厂。

    避免模块级连接池在旧事件循环关闭后残留失效的 asyncpg 连接，导致后续任务触发跨 loop 异常。
    调用方必须在事件循环退出前 await ephemeral_engine.dispose()。
    """
    ephemeral_engine = create_async_engine(
        settings.database_url,
        echo=settings.debug,
        poolclass=NullPool,
    )
    factory = async_sessionmaker(
        bind=ephemeral_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    return ephemeral_engine, factory


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI 依赖：每个请求一个会话。"""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def warm_jieba_pool(target_engine=None, size: int | None = None) -> int:
    """启动时并发取出池内连接并各执行一次 pg_jieba 分词，让词典在连接建立后立即加载，
    避免首批并发请求在各自连接上串行承担约 1 s 的词典加载。返回成功预热的连接数。"""
    from sqlalchemy import text

    eng = target_engine or engine
    if eng.dialect.name != "postgresql":
        return 0
    n = size if size is not None else settings.db_pool_size
    if n <= 0:
        return 0

    async def _warm_one() -> bool:
        try:
            async with eng.connect() as conn:
                await conn.execute(text("SELECT to_tsvector('jiebacfg', '预热')"))
            return True
        except Exception:  # noqa: BLE001
            return False

    results = await asyncio.gather(*[_warm_one() for _ in range(n)])
    return sum(1 for ok in results if ok)
