"""Phase 17A.3 Isolated ownership, invitation, and session-token exchange service."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import secrets
from uuid import UUID, uuid4

from app.config import Settings, get_settings
from app.database.ownership_repository import PostgresOwnershipRepository
from app.schemas.ownership import (
    AcceptInvitationResponse,
    CreateInvitationResponse,
    OwnedInterviewSummary,
    SessionTokenExchangeResponse,
    UserRole,
)
from app.services.interview_access_service import AuthorizationError, InterviewAccessService
from app.services.supabase_auth_service import AuthoritativeSupabaseIdentity


def _parse_user_uuid(user_id: str) -> UUID:
    try:
        return UUID(user_id.strip())
    except ValueError as exc:
        raise AuthorizationError("Invalid authenticated user identifier.") from exc


class OwnershipService:
    """Enforces server-side interview ownership, invitations, and token exchange."""

    def __init__(
        self,
        repo: PostgresOwnershipRepository | None = None,
        access_service: InterviewAccessService | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._repo = repo or PostgresOwnershipRepository()
        self._access = access_service or InterviewAccessService(self._settings)

    async def list_my_interviews(
        self, identity: AuthoritativeSupabaseIdentity
    ) -> list[OwnedInterviewSummary]:
        """Upsert verified user account and list only interviews they own or manage."""
        uid = _parse_user_uuid(identity.user_id)
        await self._repo.upsert_user_account(uid, identity.email)
        return await self._repo.list_user_interviews(uid)

    async def create_invitation(
        self,
        identity: AuthoritativeSupabaseIdentity,
        interview_id: str,
        intended_email: str,
        ttl_seconds: int | None = None,
    ) -> CreateInvitationResponse:
        """Create a single-use hashed invitation if caller is owning hiring manager."""
        uid = _parse_user_uuid(identity.user_id)
        account = await self._repo.upsert_user_account(uid, identity.email)
        if account.role != UserRole.HIRING_MANAGER:
            raise AuthorizationError("Hiring manager role is required to create invitations.")
        ownership = await self._repo.get_ownership(interview_id)
        if ownership is None or ownership.hiring_manager_user_id != uid:
            raise AuthorizationError("You are not authorized to invite candidates to this interview.")
        norm_email = intended_email.strip().lower()
        if "@" not in norm_email:
            raise ValueError("A valid intended_email address is required.")
        raw_token = secrets.token_urlsafe(32)
        invite_hash = hashlib.sha256(raw_token.encode("utf-8")).hexdigest()
        effective_ttl = min(ttl_seconds or self._settings.invitation_ttl_seconds, self._settings.invitation_ttl_seconds)
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=max(effective_ttl, 300))
        invitation_id = uuid4()
        await self._repo.create_invitation(invitation_id, interview_id, invite_hash, norm_email, expires_at)
        return CreateInvitationResponse(
            invitation_id=invitation_id,
            interview_id=interview_id,
            invitation_token=raw_token,
            expires_at=expires_at,
        )

    async def accept_invitation(
        self,
        identity: AuthoritativeSupabaseIdentity,
        invitation_token: str,
    ) -> AcceptInvitationResponse:
        """Atomically accept a single-use invitation and assign candidate ownership."""
        uid = _parse_user_uuid(identity.user_id)
        await self._repo.upsert_user_account(uid, identity.email)
        invite_hash = hashlib.sha256(invitation_token.strip().encode("utf-8")).hexdigest()
        ownership = await self._repo.accept_invitation_atomic(
            invite_hash=invite_hash,
            accepting_user_id=uid,
            accepting_email=identity.email,
            now=datetime.now(timezone.utc),
        )
        return AcceptInvitationResponse(
            interview_id=ownership.interview_id,
            assigned_to_user_id=uid,
            assigned_at=ownership.assigned_at,
        )

    async def exchange_session_token(
        self,
        identity: AuthoritativeSupabaseIdentity,
        interview_id: str,
    ) -> SessionTokenExchangeResponse:
        """Issue an interview-bound HMAC token only for the assigned candidate."""
        uid = _parse_user_uuid(identity.user_id)
        await self._repo.upsert_user_account(uid, identity.email)
        ownership = await self._repo.get_ownership(interview_id)
        if ownership is None or ownership.candidate_user_id != uid:
            raise AuthorizationError("Interview is not assigned to this candidate account.")
        token, ttl = self._access.issue_session_token(interview_id, subject_user_id=str(uid))
        return SessionTokenExchangeResponse(
            interview_id=interview_id,
            access_token=token,
            token_expires_in_seconds=ttl,
        )
