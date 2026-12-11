"""Phase 9.3 & 9.6 Asynchronous PostgreSQL repository for idempotent submissions."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from psycopg.types.json import Jsonb

from app.database.connection import get_db_connection
from app.schemas.interview import (
    InterviewSubmissionRecord,
    SubmissionConflictError,
    SubmissionProcessingStatus,
)

ConnProvider = Callable[[], Any]


def _row_to_submission(row: tuple[Any, ...]) -> InterviewSubmissionRecord:
    return InterviewSubmissionRecord(
        submission_id=row[0],
        interview_id=row[1],
        question_id=row[2],
        payload_fingerprint=row[3],
        processing_status=SubmissionProcessingStatus(row[4]),
        candidate_safe_result=dict(row[5]) if row[5] is not None else None,
        recovery_metadata=dict(row[6] or {}),
        created_at=row[7],
        updated_at=row[8],
    )


class PostgresSubmissionRepository:
    """Tracks submission idempotency keys, payload fingerprints, and recovery state."""

    def __init__(self, conn_provider: ConnProvider = get_db_connection) -> None:
        self._conn_provider = conn_provider

    async def register_submission(
        self,
        record: InterviewSubmissionRecord,
    ) -> tuple[str, InterviewSubmissionRecord]:
        """Register a submission or return existing one; reject fingerprint mismatches."""
        insert_sql = """
        INSERT INTO interviewforge.interview_submissions (
            submission_id, interview_id, question_id, payload_fingerprint,
            processing_status, candidate_safe_result, recovery_metadata, created_at, updated_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (interview_id, submission_id) DO NOTHING
        RETURNING submission_id, interview_id, question_id, payload_fingerprint,
                  processing_status, candidate_safe_result, recovery_metadata, created_at, updated_at;
        """
        select_sql = """
        SELECT submission_id, interview_id, question_id, payload_fingerprint,
               processing_status, candidate_safe_result, recovery_metadata, created_at, updated_at
        FROM interviewforge.interview_submissions
        WHERE interview_id = %s AND submission_id = %s;
        """
        params = (
            record.submission_id,
            record.interview_id,
            record.question_id,
            record.payload_fingerprint,
            record.processing_status.value,
            Jsonb(record.candidate_safe_result) if record.candidate_safe_result is not None else None,
            Jsonb(record.recovery_metadata),
            record.created_at,
            record.updated_at,
        )
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(insert_sql, params)
                    row = await cur.fetchone()
                    if row is not None:
                        return ("new", _row_to_submission(row))
                    await cur.execute(select_sql, (record.interview_id, record.submission_id))
                    existing = _row_to_submission(await cur.fetchone())
        if existing.payload_fingerprint != record.payload_fingerprint:
            raise SubmissionConflictError(
                f"submission_id '{record.submission_id}' already used with a different payload."
            )
        return ("existing", existing)

    async def mark_submission_completed(
        self,
        interview_id: str,
        submission_id: str,
        result: dict[str, Any],
    ) -> None:
        """Record a completed submission and its candidate-safe response."""
        sql = """
        UPDATE interviewforge.interview_submissions
        SET processing_status = %s,
            candidate_safe_result = %s,
            updated_at = %s
        WHERE interview_id = %s AND submission_id = %s;
        """
        now = datetime.now(timezone.utc)
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        sql,
                        (
                            SubmissionProcessingStatus.COMPLETED.value,
                            Jsonb(result),
                            now,
                            interview_id,
                            submission_id,
                        ),
                    )

    async def mark_submission_failed(
        self,
        interview_id: str,
        submission_id: str,
        metadata: dict[str, Any],
    ) -> None:
        """Record a failed or interrupted submission for safe recovery."""
        sql = """
        UPDATE interviewforge.interview_submissions
        SET processing_status = %s,
            recovery_metadata = %s,
            updated_at = %s
        WHERE interview_id = %s AND submission_id = %s;
        """
        now = datetime.now(timezone.utc)
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        sql,
                        (
                            SubmissionProcessingStatus.FAILED.value,
                            Jsonb(metadata),
                            now,
                            interview_id,
                            submission_id,
                        ),
                    )

    async def get_incomplete_submissions(
        self,
        interview_id: str,
    ) -> list[InterviewSubmissionRecord]:
        """Retrieve pending or failed submissions for reconciliation/recovery."""
        sql = """
        SELECT submission_id, interview_id, question_id, payload_fingerprint,
               processing_status, candidate_safe_result, recovery_metadata, created_at, updated_at
        FROM interviewforge.interview_submissions
        WHERE interview_id = %s AND processing_status IN ('pending', 'failed')
        ORDER BY created_at ASC;
        """
        async with self._conn_provider() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, (interview_id,))
                rows = await cur.fetchall()
        return [_row_to_submission(r) for r in rows]
