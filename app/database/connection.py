from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from psycopg import AsyncConnection, Error as PsycopgError
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from app.config import get_settings

logger = logging.getLogger(__name__)

_pool: AsyncConnectionPool | None = None


async def init_db_pool() -> AsyncConnectionPool:
    """Initialize and open the asynchronous PostgreSQL connection pool."""
    global _pool
    if _pool is not None:
        return _pool

    settings = get_settings()
    conninfo = settings.database_url.get_secret_value()

    pool = AsyncConnectionPool(
        conninfo=conninfo,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        timeout=settings.db_connect_timeout,
        kwargs={"connect_timeout": int(settings.db_connect_timeout)},
        open=False,
    )

    try:
        await pool.open(wait=True, timeout=settings.db_connect_timeout)
        _pool = pool
        logger.info(
            "PostgreSQL connection pool initialized (min_size=%s, max_size=%s).",
            settings.db_pool_min_size,
            settings.db_pool_max_size,
        )
        return _pool
    except (PsycopgError, PoolTimeout, OSError) as exc:
        await pool.close()
        logger.error("Failed to initialize PostgreSQL connection pool: %s", type(exc).__name__)
        raise RuntimeError("Database connection pool initialization failed.") from exc


async def close_db_pool() -> None:
    """Gracefully close the asynchronous PostgreSQL connection pool."""
    global _pool
    if _pool is None:
        return

    try:
        await _pool.close()
        logger.info("PostgreSQL connection pool closed.")
    except Exception as exc:  # noqa: BLE001
        logger.error("Error while closing PostgreSQL connection pool: %s", type(exc).__name__)
    finally:
        _pool = None


@asynccontextmanager
async def get_db_connection() -> AsyncIterator[AsyncConnection]:
    """Acquire a connection from the pool and release it on exit."""
    if _pool is None:
        raise RuntimeError("Database connection pool is not initialized.")

    try:
        async with _pool.connection() as conn:
            yield conn
    except (PsycopgError, PoolTimeout, OSError) as exc:
        logger.error("Database connection error: %s", type(exc).__name__)
        raise RuntimeError("Database operation failed.") from exc
