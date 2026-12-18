"""Phase 9.4 PostgreSQL checkpointer lifecycle manager for LangGraph."""

from __future__ import annotations

import asyncio
import logging

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import Error as PsycopgError
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from app.config import get_settings

logger = logging.getLogger(__name__)


class PostgresCheckpointManager:
    """Manages a bounded AsyncConnectionPool and AsyncPostgresSaver in interviewforge."""

    def __init__(
        self,
        *,
        conninfo: str | None = None,
        schema_name: str = "interviewforge",
        min_size: int = 1,
        max_size: int = 2,
        connect_timeout: float = 10.0,
        init_timeout: float = 25.0,
    ) -> None:
        self._conninfo = conninfo
        self._schema_name = schema_name
        self._min_size = min_size
        self._max_size = max_size
        self._connect_timeout = connect_timeout
        self._init_timeout = init_timeout
        self._pool: AsyncConnectionPool | None = None
        self._saver: AsyncPostgresSaver | None = None

    def _resolve_conninfo(self) -> str:
        if self._conninfo:
            return self._conninfo
        return get_settings().database_url.get_secret_value()

    async def open(self) -> AsyncPostgresSaver:
        """Open the checkpoint connection pool and return AsyncPostgresSaver."""
        if self._saver is not None:
            return self._saver
        conn_kwargs = {
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "connect_timeout": int(self._connect_timeout),
            "options": f"-c search_path={self._schema_name},public",
        }
        pool = AsyncConnectionPool(
            conninfo=self._resolve_conninfo(),
            min_size=self._min_size,
            max_size=self._max_size,
            timeout=self._connect_timeout,
            max_idle=180.0,
            check=AsyncConnectionPool.check_connection,
            kwargs=conn_kwargs,
            open=False,
        )
        try:
            await pool.open(wait=True, timeout=float(self._init_timeout))
            self._pool = pool
            self._saver = AsyncPostgresSaver(conn=pool)
            return self._saver
        except asyncio.CancelledError:
            await pool.close(timeout=2.0)
            raise
        except (PsycopgError, PoolTimeout, OSError) as exc:
            await pool.close(timeout=2.0)
            logger.error("Failed to open PostgreSQL checkpointer: %s", type(exc).__name__)
            raise RuntimeError(f"Checkpointer initialization failed: {type(exc).__name__}") from exc

    async def setup_once(self) -> None:
        """Run AsyncPostgresSaver.setup() idempotently when initializing schema."""
        saver = await self.open()
        await saver.setup()
        logger.info("LangGraph PostgreSQL checkpoint tables verified in schema '%s'.", self._schema_name)

    async def close(self) -> None:
        """Close the checkpoint connection pool cleanly."""
        if self._pool is None:
            return
        try:
            await self._pool.close(timeout=5.0)
        except Exception as exc:  # noqa: BLE001
            logger.error("Error closing checkpointer pool: %s", type(exc).__name__)
        finally:
            self._pool = None
            self._saver = None
