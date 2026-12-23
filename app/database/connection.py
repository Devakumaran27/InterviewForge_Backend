from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from psycopg import AsyncConnection, Error as PsycopgError
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from app.config import get_settings

logger = logging.getLogger(__name__)

_pool: AsyncConnectionPool | None = None


def is_db_pool_initialized() -> bool:
    """Return True when the shared PostgreSQL connection pool is open."""
    return _pool is not None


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
        max_idle=180.0,
        check=AsyncConnectionPool.check_connection,
        kwargs={"connect_timeout": int(settings.db_connect_timeout)},
        open=False,
    )

    try:
        await pool.open(wait=True, timeout=float(settings.db_pool_init_timeout))
        _pool = pool
        logger.info(
            "PostgreSQL connection pool initialized (min_size=%s, max_size=%s, init_timeout=%.1fs).",
            settings.db_pool_min_size,
            settings.db_pool_max_size,
            settings.db_pool_init_timeout,
        )
        return _pool
    except (PsycopgError, PoolTimeout, OSError) as exc:
        await pool.close(timeout=2.0)
        logger.error("Failed to initialize PostgreSQL connection pool: %s", type(exc).__name__)
        raise RuntimeError(f"Database connection pool initialization failed: {type(exc).__name__}") from exc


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


@asynccontextmanager
async def read_only_transaction(conn: AsyncConnection) -> AsyncIterator[AsyncConnection]:
    """Enforce a PostgreSQL READ ONLY transaction and fail closed if not active."""
    async with conn.transaction():
        async with conn.cursor() as cur:
            await cur.execute("SET TRANSACTION READ ONLY;")
            await cur.execute("SHOW transaction_read_only;")
            row = await cur.fetchone()
        if not row or str(row[0]).strip().lower() != "on":
            raise RuntimeError("Failed to enforce PostgreSQL transaction_read_only=on.")
        yield conn
