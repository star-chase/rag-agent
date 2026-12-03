"""Redis 异步客户端。"""
import asyncio

from redis.asyncio import Redis
from redis.asyncio.connection import ConnectionPool

from app.config import settings

_pool: ConnectionPool | None = None
_pool_loop_id: int | None = None


def _current_loop_id() -> int | None:
    try:
        return id(asyncio.get_running_loop())
    except RuntimeError:
        return None


def get_redis() -> Redis:
    """返回共享的异步 Redis 客户端（按运行中事件循环隔离，避免跨 asyncio.run 复用失效连接）。"""
    global _pool, _pool_loop_id
    loop_id = _current_loop_id()
    if _pool is None or (loop_id is not None and _pool_loop_id != loop_id):
        _pool = ConnectionPool.from_url(settings.redis_url, decode_responses=True)
        _pool_loop_id = loop_id
    return Redis(connection_pool=_pool)


async def close_redis() -> None:
    global _pool, _pool_loop_id
    if _pool is not None:
        try:
            await _pool.disconnect()
        finally:
            _pool = None
            _pool_loop_id = None
