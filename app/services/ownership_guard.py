"""Phase 17A.3.1 Shared REST & WebSocket ownership authorization guard."""

from __future__ import annotations

import logging
from typing import Any

from app.database.connection import is_db_pool_initialized
from app.database.ownership_repository import PostgresOwnershipRepository
from app.services.interview_access_service import AuthorizationError, InterviewAccessService

logger = logging.getLogger(__name__)


def _is_pre_migration_missing_table(exc: Exception) -> bool:
    return getattr(exc, "sqlstate", None) == "42P01"


async def authorize_interview_token(
    access_service: InterviewAccessService,
    token: str,
    *,
    expected_interview_id: str,
    ownership_repo: Any | None = None,
) -> str:
    """Verify HMAC claims and enforce interview_ownership when the interview is managed."""
    interview_id, subject_user_id = access_service.verify_session_token_claims(
        token, expected_interview_id=expected_interview_id
    )
    repo = ownership_repo
    if repo is None:
        if not is_db_pool_initialized():
            return interview_id
        repo = PostgresOwnershipRepository()
    try:
        ownership = await repo.get_ownership(interview_id)
    except Exception as exc:  # noqa: BLE001
        if _is_pre_migration_missing_table(exc):
            return interview_id
        logger.warning("Ownership lookup failed for %s: %s", interview_id, type(exc).__name__)
        raise RuntimeError("Ownership verification failed.") from exc
    if ownership is None:
        return interview_id
    if ownership.candidate_user_id is None:
        raise AuthorizationError("Interview is not assigned to a candidate.")
    if not subject_user_id or subject_user_id != str(ownership.candidate_user_id):
        raise AuthorizationError("Access token is not authorized for this interview.")
    return interview_id
