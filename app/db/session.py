"""异步数据库引擎与会话管理。"""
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
    engine_kwargs["pool_size"] = 10
    engine_kwargs["max_overflow"] = 20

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
