"""Phase 17A.3 Isolated ownership, invitation, and session-token exchange service."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import secrets
from uuid import UUID, uuid4

from app.api.errors import InterviewStateConflictError
from app.config import Settings, get_settings
from app.database.ownership_repository import PostgresOwnershipRepository
from app.schemas.interview import InterviewRecord, InterviewStatus
from app.schemas.interview_api import CreateInterviewRequest, CreateInterviewResponse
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

    async def create_managed_interview(
        self,
        body: CreateInterviewRequest,
        interviews_repo: Any,
    ) -> CreateInterviewResponse:
        """Create an ownership-managed interview and single-use invitation for the authorized manager."""
        manager_email = (self._settings.n8n_authorized_manager_email or "").strip().lower()
        if not manager_email:
            raise AuthorizationError("Authorized n8n hiring manager is not configured.")
        if body.manager_email and body.manager_email.strip().lower() != manager_email:
            raise AuthorizationError("Submitted manager identity is not authorized.")
        cand_email = (body.candidate_email or "").strip().lower()
        if "@" not in cand_email or cand_email == manager_email:
            raise ValueError("A valid candidate_email distinct from the hiring manager is required.")
        manager = await self._repo.get_user_by_email(manager_email)
        if manager is None or manager.role != UserRole.HIRING_MANAGER:
            raise AuthorizationError("Configured hiring manager account is not provisioned.")

        iid = (
            f"int_{hashlib.sha256(str(body.idempotency_key).encode('utf-8')).hexdigest()[:16]}"
            if body.idempotency_key
            else f"int_{uuid4().hex[:16]}"
        )
        async with interviews_repo.acquire_interview_lock(iid):
            existing = await interviews_repo.get_interview(iid)
            if existing is not None:
                return await self._reuse_managed_interview(existing, body, manager.user_id, cand_email)
            return await self._insert_managed_interview(iid, body, manager.user_id, cand_email)

    async def _reuse_managed_interview(
        self, existing: InterviewRecord, body: CreateInterviewRequest, manager_id: UUID, cand_email: str
    ) -> CreateInterviewResponse:
        if existing.job_description != body.job_description or existing.planned_rounds != body.planned_rounds:
            raise InterviewStateConflictError("idempotency_key already used with a different interview payload.")
        ownership = await self._repo.get_ownership(existing.interview_id)
        if ownership is None or ownership.hiring_manager_user_id != manager_id:
            raise AuthorizationError("Existing interview ownership does not match authorized manager.")
        if ownership.candidate_user_id is not None:
            return CreateInterviewResponse(
                interview_id=existing.interview_id, interview_status=existing.interview_status,
                target_role=existing.target_role, seniority=body.seniority, planned_rounds=existing.planned_rounds,
                ownership_managed=True, created_at=existing.created_at,
            )
        raw_tok = secrets.token_urlsafe(32)
        inv_hash = hashlib.sha256(raw_tok.encode("utf-8")).hexdigest()
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=self._settings.invitation_ttl_seconds)
        inv_id = uuid4()
        await self._repo.create_invitation(inv_id, existing.interview_id, inv_hash, cand_email, expires_at)
        return CreateInterviewResponse(
            interview_id=existing.interview_id, interview_status=existing.interview_status,
            target_role=existing.target_role, seniority=body.seniority, planned_rounds=existing.planned_rounds,
            ownership_managed=True, invitation_id=inv_id, invitation_token=raw_tok,
            invitation_expires_at=expires_at, created_at=existing.created_at,
        )

    async def _insert_managed_interview(
        self, iid: str, body: CreateInterviewRequest, manager_id: UUID, cand_email: str
    ) -> CreateInterviewResponse:
        raw_tok = secrets.token_urlsafe(32)
        inv_hash = hashlib.sha256(raw_tok.encode("utf-8")).hexdigest()
        expires_at = datetime.now(timezone.utc) + timedelta(seconds=self._settings.invitation_ttl_seconds)
        inv_id = uuid4()
        record = InterviewRecord(
            interview_id=iid, thread_id=iid, job_description=body.job_description, target_role=body.target_role,
            seniority=body.seniority, interview_status=InterviewStatus.CREATED, planned_rounds=body.planned_rounds,
        )
        created = await self._repo.create_managed_interview_bundle(
            record, hiring_manager_user_id=manager_id, invitation_id=inv_id,
            invite_hash=inv_hash, intended_email=cand_email, expires_at=expires_at,
        )
        return CreateInterviewResponse(
            interview_id=created.interview_id, interview_status=created.interview_status,
            target_role=created.target_role, seniority=body.seniority, planned_rounds=created.planned_rounds,
            ownership_managed=True, invitation_id=inv_id, invitation_token=raw_tok,
            invitation_expires_at=expires_at, created_at=created.created_at,
        )
