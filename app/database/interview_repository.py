"""Phase 9.3 Asynchronous PostgreSQL repository for interview sessions and durable locks."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import logging
from typing import Any

from psycopg import AsyncConnection, Error as PsycopgError

from app.database.connection import get_db_connection
from app.schemas.interview import InterviewLockTimeoutError, InterviewRecord, InterviewStatus

logger = logging.getLogger(__name__)
ConnProvider = Callable[[], Any]


def _row_to_interview(row: tuple[Any, ...]) -> InterviewRecord:
    return InterviewRecord(
        interview_id=row[0],
        thread_id=row[1],
        job_description=row[2],
        target_role=row[3],
        seniority=row[4],
        interview_status=InterviewStatus(row[5]),
        planned_rounds=int(row[6]),
        completed_scored_rounds=int(row[7]),
        current_competency_id=row[8],
        current_difficulty=row[9],
        created_at=row[10],
        updated_at=row[11],
        completed_at=row[12],
    )


class PostgresInterviewRepository:
    """Persists interview session projections and per-interview PostgreSQL advisory locks."""

    def __init__(self, conn_provider: ConnProvider = get_db_connection) -> None:
        self._conn_provider = conn_provider

    async def create_interview(self, record: InterviewRecord) -> InterviewRecord:
        """Insert a new interview session row inside a transaction."""
        sql = """
        INSERT INTO interviewforge.interviews (
            interview_id, thread_id, job_description, target_role, seniority,
            interview_status, planned_rounds, completed_scored_rounds,
            current_competency_id, current_difficulty, created_at, updated_at, completed_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        RETURNING interview_id, thread_id, job_description, target_role, seniority,
                  interview_status, planned_rounds, completed_scored_rounds,
                  current_competency_id, current_difficulty, created_at, updated_at, completed_at;
        """
        params = (
            record.interview_id,
            record.thread_id,
            record.job_description,
            record.target_role,
            record.seniority,
            record.interview_status.value,
            record.planned_rounds,
            record.completed_scored_rounds,
            record.current_competency_id,
            record.current_difficulty,
            record.created_at,
            record.updated_at,
            record.completed_at,
        )
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(sql, params)
                    row = await cur.fetchone()
        return _row_to_interview(row)

    async def get_interview(self, interview_id: str) -> InterviewRecord | None:
        """Retrieve an interview session by interview_id."""
        sql = """
        SELECT interview_id, thread_id, job_description, target_role, seniority,
               interview_status, planned_rounds, completed_scored_rounds,
               current_competency_id, current_difficulty, created_at, updated_at, completed_at
        FROM interviewforge.interviews WHERE interview_id = %s;
        """
        async with self._conn_provider() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, (interview_id,))
                row = await cur.fetchone()
        return _row_to_interview(row) if row else None

    async def update_interview_status(
        self,
        interview_id: str,
        *,
        status: InterviewStatus,
        completed_scored_rounds: int | None = None,
        current_competency_id: str | None = None,
        current_difficulty: str | None = None,
        completed_at: datetime | None = None,
    ) -> None:
        """Update interview status, round count, and cursor metadata."""
        now = datetime.now(timezone.utc)
        sql = """
        UPDATE interviewforge.interviews
        SET interview_status = %s,
            completed_scored_rounds = COALESCE(%s, completed_scored_rounds),
            current_competency_id = COALESCE(%s, current_competency_id),
            current_difficulty = COALESCE(%s, current_difficulty),
            completed_at = COALESCE(%s, completed_at),
            updated_at = %s
        WHERE interview_id = %s;
        """
        params = (
            status.value,
            completed_scored_rounds,
            current_competency_id,
            current_difficulty,
            completed_at,
            now,
            interview_id,
        )
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(sql, params)

    @asynccontextmanager
    async def acquire_interview_lock(
        self,
        interview_id: str,
        *,
        timeout_seconds: float = 10.0,
    ) -> AsyncIterator[None]:
        """Acquire a durable session-level PostgreSQL advisory lock for an interview."""
        deadline = asyncio.get_running_loop().time() + timeout_seconds
        async with self._conn_provider() as conn:
            acquired = False
            try:
                while not acquired:
                    async with conn.cursor() as cur:
                        await cur.execute(
                            "SELECT pg_try_advisory_lock(hashtextextended(%s, 0));",
                            (interview_id,),
                        )
                        row = await cur.fetchone()
                        acquired = bool(row and row[0])
                    if acquired:
                        break
                    if asyncio.get_running_loop().time() >= deadline:
                        raise InterviewLockTimeoutError(
                            f"Timed out waiting for interview lock '{interview_id}'."
                        )
                    await asyncio.sleep(0.05)
                yield
            finally:
                if acquired:
                    await _release_lock_safe(conn, interview_id)


async def _release_lock_safe(conn: AsyncConnection, interview_id: str) -> None:
    try:
        async with conn.cursor() as cur:
            await cur.execute(
                "SELECT pg_advisory_unlock(hashtextextended(%s, 0));",
                (interview_id,),
            )
    except PsycopgError as exc:
        logger.warning("Failed to release advisory lock for %s: %s", interview_id, type(exc).__name__)
