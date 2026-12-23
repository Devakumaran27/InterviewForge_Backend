"""Phase 17A.3 Asynchronous PostgreSQL repository for ownership and invitations."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any
from uuid import UUID

from app.api.errors import InterviewStateConflictError, ResourceNotFoundError
from app.database.connection import get_db_connection
from app.schemas.interview import InterviewRecord, InterviewStatus
from app.schemas.ownership import (
    InterviewOwnershipRecord,
    OwnedInterviewSummary,
    UserAccountRecord,
    UserRole,
)
from app.services.interview_access_service import AuthorizationError

ConnProvider = Callable[[], Any]


class PostgresOwnershipRepository:
    """Persists user accounts, interview ownership, and single-use invitations."""

    def __init__(self, conn_provider: ConnProvider = get_db_connection) -> None:
        self._conn_provider = conn_provider

    async def upsert_user_account(self, user_id: UUID, email: str) -> UserAccountRecord:
        """Insert default candidate account or update email without altering role."""
        sql = """
        INSERT INTO interviewforge.user_accounts (user_id, email, role)
        VALUES (%s, %s, 'candidate')
        ON CONFLICT (user_id) DO UPDATE
            SET email = EXCLUDED.email,
                updated_at = NOW()
        RETURNING user_id, email, role, created_at, updated_at;
        """
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(sql, (user_id, email.strip()))
                    row = await cur.fetchone()
        return UserAccountRecord(
            user_id=row[0], email=row[1], role=UserRole(row[2]), created_at=row[3], updated_at=row[4]
        )

    async def get_user_by_email(self, email: str) -> UserAccountRecord | None:
        """Look up a user account by normalized email."""
        sql = """
        SELECT user_id, email, role, created_at, updated_at
        FROM interviewforge.user_accounts
        WHERE lower(email) = %s;
        """
        async with self._conn_provider() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, (email.strip().lower(),))
                row = await cur.fetchone()
        if not row:
            return None
        return UserAccountRecord(
            user_id=row[0], email=row[1], role=UserRole(row[2]), created_at=row[3], updated_at=row[4]
        )

    async def create_managed_interview_bundle(
        self,
        record: InterviewRecord,
        *,
        hiring_manager_user_id: UUID,
        invitation_id: UUID,
        invite_hash: str,
        intended_email: str,
        expires_at: datetime,
    ) -> InterviewRecord:
        """Atomically create interview, ownership, and hashed invitation in one transaction."""
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO interviewforge.interviews (
                            interview_id, thread_id, job_description, target_role, seniority,
                            interview_status, planned_rounds, completed_scored_rounds,
                            current_competency_id, current_difficulty, created_at, updated_at, completed_at
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);
                        """,
                        (
                            record.interview_id, record.thread_id, record.job_description, record.target_role,
                            record.seniority, record.interview_status.value, record.planned_rounds,
                            record.completed_scored_rounds, record.current_competency_id,
                            record.current_difficulty, record.created_at, record.updated_at, record.completed_at,
                        ),
                    )
                    await cur.execute(
                        "INSERT INTO interviewforge.interview_ownership (interview_id, candidate_user_id, hiring_manager_user_id) VALUES (%s, NULL, %s);",
                        (record.interview_id, hiring_manager_user_id),
                    )
                    await cur.execute(
                        "INSERT INTO interviewforge.interview_invitations (invitation_id, interview_id, invite_hash, intended_email, expires_at) VALUES (%s, %s, %s, %s, %s);",
                        (invitation_id, record.interview_id, invite_hash, intended_email, expires_at),
                    )
        return record

    async def get_ownership(self, interview_id: str) -> InterviewOwnershipRecord | None:
        """Return ownership record for interview_id or None if unmanaged."""
        sql = """
        SELECT interview_id, candidate_user_id, hiring_manager_user_id, assigned_at
        FROM interviewforge.interview_ownership
        WHERE interview_id = %s;
        """
        async with self._conn_provider() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, (interview_id,))
                row = await cur.fetchone()
        if not row:
            return None
        return InterviewOwnershipRecord(
            interview_id=row[0],
            candidate_user_id=row[1],
            hiring_manager_user_id=row[2],
            assigned_at=row[3],
        )

    async def list_user_interviews(self, user_id: UUID) -> list[OwnedInterviewSummary]:
        """List interviews owned or managed by user_id."""
        sql = """
        SELECT i.interview_id, i.target_role, i.seniority, i.interview_status,
               i.planned_rounds, i.completed_scored_rounds,
               o.candidate_user_id, o.hiring_manager_user_id,
               i.created_at, i.updated_at
        FROM interviewforge.interview_ownership o
        JOIN interviewforge.interviews i ON i.interview_id = o.interview_id
        WHERE o.candidate_user_id = %s OR o.hiring_manager_user_id = %s
        ORDER BY i.updated_at DESC;
        """
        async with self._conn_provider() as conn:
            async with conn.cursor() as cur:
                await cur.execute(sql, (user_id, user_id))
                rows = await cur.fetchall()
        results: list[OwnedInterviewSummary] = []
        for r in rows:
            role = UserRole.HIRING_MANAGER if r[7] == user_id else UserRole.CANDIDATE
            results.append(
                OwnedInterviewSummary(
                    interview_id=r[0],
                    target_role=r[1],
                    seniority=r[2],
                    interview_status=r[3],
                    planned_rounds=int(r[4]),
                    completed_scored_rounds=int(r[5]),
                    ownership_role=role,
                    created_at=r[8],
                    updated_at=r[9],
                )
            )
        return results

    async def create_invitation(
        self,
        invitation_id: UUID,
        interview_id: str,
        invite_hash: str,
        intended_email: str,
        expires_at: datetime,
    ) -> None:
        """Persist a hashed single-use invitation inside a transaction."""
        sql = """
        INSERT INTO interviewforge.interview_invitations (
            invitation_id, interview_id, invite_hash, intended_email, expires_at
        ) VALUES (%s, %s, %s, %s, %s);
        """
        async with self._conn_provider() as conn:
            async with conn.transaction():
                async with conn.cursor() as cur:
                    await cur.execute(sql, (invitation_id, interview_id, invite_hash, intended_email, expires_at))

    async def accept_invitation_atomic(
        self,
        invite_hash: str,
        accepting_user_id: UUID,
        accepting_email: str,
        now: datetime,
    ) -> InterviewOwnershipRecord:
        """Atomically lock, validate, mark accepted, and assign candidate ownership."""
        domain_err: Exception | None = None
        updated: tuple[Any, ...] | None = None
        async with self._conn_provider() as conn:
            try:
                async with conn.transaction():
                    async with conn.cursor() as cur:
                        inv = await self._lock_and_validate_invite(cur, invite_hash, accepting_email, now)
                        own = await self._lock_and_validate_ownership(cur, inv["interview_id"], accepting_user_id)
                        await cur.execute(
                            "UPDATE interviewforge.interview_invitations "
                            "SET accepted_by_user_id = %s, accepted_at = %s "
                            "WHERE invitation_id = %s AND accepted_at IS NULL;",
                            (accepting_user_id, now, inv["invitation_id"]),
                        )
                        await cur.execute(
                            "UPDATE interviewforge.interview_ownership "
                            "SET candidate_user_id = %s, assigned_at = %s "
                            "WHERE interview_id = %s AND candidate_user_id IS NULL "
                            "RETURNING interview_id, candidate_user_id, hiring_manager_user_id, assigned_at;",
                            (accepting_user_id, now, own[0]),
                        )
                        updated = await cur.fetchone()
            except (AuthorizationError, ResourceNotFoundError, InterviewStateConflictError) as exc:
                domain_err = exc
        if domain_err is not None:
            raise domain_err
        if not updated:
            raise InterviewStateConflictError("Interview ownership could not be assigned.")
        return InterviewOwnershipRecord(
            interview_id=updated[0],
            candidate_user_id=updated[1],
            hiring_manager_user_id=updated[2],
            assigned_at=updated[3],
        )

    async def _lock_and_validate_invite(
        self, cur: Any, invite_hash: str, accepting_email: str, now: datetime
    ) -> dict[str, Any]:
        await cur.execute(
            "SELECT invitation_id, interview_id, intended_email, expires_at, accepted_at "
            "FROM interviewforge.interview_invitations WHERE invite_hash = %s FOR UPDATE;",
            (invite_hash,),
        )
        row = await cur.fetchone()
        if not row:
            raise ResourceNotFoundError("Invitation not found.")
        if row[4] is not None:
            raise InterviewStateConflictError("Invitation has already been accepted.")
        if row[3] <= now:
            raise InterviewStateConflictError("Invitation has expired.")
        if str(row[2]).strip().lower() != accepting_email.strip().lower():
            raise AuthorizationError("Invitation is not intended for this account.")
        return {"invitation_id": row[0], "interview_id": row[1]}

    async def _lock_and_validate_ownership(
        self, cur: Any, interview_id: str, accepting_user_id: UUID
    ) -> tuple[Any, ...]:
        await cur.execute(
            "SELECT interview_id, candidate_user_id, hiring_manager_user_id "
            "FROM interviewforge.interview_ownership WHERE interview_id = %s FOR UPDATE;",
            (interview_id,),
        )
        own = await cur.fetchone()
        if not own:
            raise ResourceNotFoundError("Interview ownership record not found.")
        if own[1] is not None:
            raise InterviewStateConflictError("Interview is already assigned to a candidate.")
        if own[2] == accepting_user_id:
            raise InterviewStateConflictError("Hiring manager cannot accept a candidate invitation.")
        return own
