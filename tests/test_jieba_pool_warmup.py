"""连接池配置与 pg_jieba 预热。"""
import os

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlalchemy.pool import NullPool

from app.config import settings
from app.db import session as session_mod


def test_pool_defaults_keep_no_overflow():
    # overflow 连接归还即关闭，会让突发并发反复新建连接并重新加载 pg_jieba 词典
    assert settings.db_pool_size >= 30
    assert settings.db_max_overflow == 0
    assert settings.db_warm_jieba_on_startup is True


def test_engine_uses_configured_pool():
    if os.environ.get("TESTING") == "1":
        assert isinstance(session_mod.engine.pool, NullPool)
    else:
        assert session_mod.engine.pool.size() == settings.db_pool_size


async def test_warm_jieba_pool_noop_on_non_postgres():
    eng = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        assert await session_mod.warm_jieba_pool(eng, 3) == 0
    finally:
        await eng.dispose()


async def test_warm_jieba_pool_zero_size():
    assert await session_mod.warm_jieba_pool(size=0) == 0
