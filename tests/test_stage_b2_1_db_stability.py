"""Stage B.2.1 regression tests for database pool stability and pre-claim ordering."""

from __future__ import annotations

import ast
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from psycopg_pool import PoolTimeout
from pydantic import SecretStr, ValidationError

import app.database.connection as db_conn
from app.config import Settings
from app.main import database_health_check


def test_db_pool_init_timeout_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify db_pool_init_timeout default and bounds validation."""
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost:5432/postgres")
    settings = Settings(_env_file=None)
    assert settings.db_pool_init_timeout == 25.0

    valid_low = Settings(_env_file=None, database_url=SecretStr("postgresql://u:p@h:5432/d"), db_pool_init_timeout=5.0)
    valid_high = Settings(_env_file=None, database_url=SecretStr("postgresql://u:p@h:5432/d"), db_pool_init_timeout=60.0)
    assert valid_low.db_pool_init_timeout == 5.0
    assert valid_high.db_pool_init_timeout == 60.0

    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_url=SecretStr("postgresql://u:p@h:5432/d"), db_pool_init_timeout=4.9)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_url=SecretStr("postgresql://u:p@h:5432/d"), db_pool_init_timeout=60.1)


def test_init_db_pool_uses_db_pool_init_timeout_and_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """init_db_pool should pass db_pool_init_timeout to pool.open and store pool."""
    fake_settings = SimpleNamespace(
        database_url=SecretStr("postgresql://user:secret@localhost:5432/postgres"),
        db_pool_min_size=1,
        db_pool_max_size=3,
        db_connect_timeout=10.0,
        db_pool_init_timeout=25.0,
    )
    fake_pool = MagicMock()
    fake_pool.open = AsyncMock(return_value=None)
    fake_pool.close = AsyncMock(return_value=None)
    pool_ctor = MagicMock(return_value=fake_pool)

    monkeypatch.setattr(db_conn, "_pool", None)
    monkeypatch.setattr(db_conn, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(db_conn, "AsyncConnectionPool", pool_ctor)

    async def _run() -> None:
        await db_conn.init_db_pool()
        try:
            fake_pool.open.assert_awaited_once_with(wait=True, timeout=25.0)
            assert db_conn._pool is fake_pool
        finally:
            await db_conn.close_db_pool()
            fake_pool.close.assert_awaited_once()
            assert db_conn._pool is None

    asyncio.run(_run())


def test_init_db_pool_timeout_closes_pool_and_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PoolTimeout during init_db_pool should close pool with bounded timeout and raise RuntimeError."""
    fake_settings = SimpleNamespace(
        database_url=SecretStr("postgresql://user:supersecret@localhost:5432/postgres"),
        db_pool_min_size=1,
        db_pool_max_size=3,
        db_connect_timeout=10.0,
        db_pool_init_timeout=15.0,
    )
    fake_pool = MagicMock()
    fake_pool.open = AsyncMock(side_effect=PoolTimeout("pool initialization incomplete after 15.0 sec"))
    fake_pool.close = AsyncMock(return_value=None)

    monkeypatch.setattr(db_conn, "_pool", None)
    monkeypatch.setattr(db_conn, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(db_conn, "AsyncConnectionPool", MagicMock(return_value=fake_pool))

    async def _run() -> None:
        with pytest.raises(RuntimeError) as exc_info:
            await db_conn.init_db_pool()
        assert "PoolTimeout" in str(exc_info.value)
        assert "supersecret" not in str(exc_info.value)
        fake_pool.close.assert_awaited_once_with(timeout=2.0)
        assert db_conn._pool is None

    asyncio.run(_run())


def test_health_db_endpoint_healthy_and_degraded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """/health/db should return 200 when DB & pgvector respond, and 503 when pool is unavailable."""

    class FakeCursor:
        def __init__(self) -> None:
            self._results = [(1,), ("0.8.2",)]
            self._idx = 0

        async def __aenter__(self) -> FakeCursor:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def execute(self, _query: str, _params: object = None) -> None:
            return None

        async def fetchone(self) -> tuple[object, ...]:
            res = self._results[self._idx]
            self._idx += 1
            return res

    class FakeConn:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

    @asynccontextmanager
    async def healthy_conn():
        yield FakeConn()

    @asynccontextmanager
    async def failing_conn():
        raise RuntimeError("Database connection pool is not initialized.")
        yield  # pragma: no cover

    async def _run() -> None:
        monkeypatch.setattr("app.main.get_db_connection", healthy_conn)
        ok_resp = await database_health_check()
        assert ok_resp.status_code == 200
        ok_body = json.loads(ok_resp.body.decode("utf-8"))
        assert ok_body["status"] == "healthy"
        assert ok_body["pgvector"] == "available"

        monkeypatch.setattr("app.main.get_db_connection", failing_conn)
        err_resp = await database_health_check()
        assert err_resp.status_code == 503
        err_body = json.loads(err_resp.body.decode("utf-8"))
        assert err_body["status"] == "unhealthy"

    asyncio.run(_run())


def test_live_script_initializes_db_pool_before_claiming_authorization() -> None:
    """verify_rag_generation_live.py must call init_db_pool() before claim_once()."""
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "verify_rag_generation_live.py"
    source = script_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    init_lines: list[int] = []
    claim_lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "init_db_pool":
            init_lines.append(node.lineno)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "claim_once"
        ):
            claim_lines.append(node.lineno)

    assert init_lines, "init_db_pool() call not found in verify_rag_generation_live.py"
    assert claim_lines, "claim_once() call not found in verify_rag_generation_live.py"
    assert min(init_lines) < min(claim_lines)


def test_read_only_transaction_enforces_on_and_fails_closed_when_off() -> None:
    """read_only_transaction must verify transaction_read_only=on and fail closed otherwise."""

    class FakeTx:
        async def __aenter__(self) -> None:
            return None

        async def __aexit__(self, *_args: object) -> None:
            return None

    class FakeCursor:
        def __init__(self, row: tuple[str, ...]) -> None:
            self._row = row
            self.queries: list[str] = []

        async def __aenter__(self) -> FakeCursor:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def execute(self, query: str) -> None:
            self.queries.append(query)

        async def fetchone(self) -> tuple[str, ...]:
            return self._row

    class FakeConn:
        def __init__(self, row: tuple[str, ...]) -> None:
            self.last_cursor = FakeCursor(row)

        def transaction(self) -> FakeTx:
            return FakeTx()

        def cursor(self) -> FakeCursor:
            return self.last_cursor

    async def _run() -> None:
        ok_conn = FakeConn(("on",))
        async with db_conn.read_only_transaction(ok_conn) as yielded:  # type: ignore[arg-type]
            assert yielded is ok_conn
        assert ok_conn.last_cursor.queries == [
            "SET TRANSACTION READ ONLY;",
            "SHOW transaction_read_only;",
        ]

        bad_conn = FakeConn(("off",))
        with pytest.raises(RuntimeError, match="transaction_read_only=on"):
            async with db_conn.read_only_transaction(bad_conn):  # type: ignore[arg-type]
                pass

    asyncio.run(_run())
