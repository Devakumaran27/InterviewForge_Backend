"""Phase 17A.3 Schemas for user ownership, invitations, and token exchange."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class UserRole(str, Enum):
    """Supported application roles in interviewforge.user_accounts."""

    CANDIDATE = "candidate"
    HIRING_MANAGER = "hiring_manager"


class UserAccountRecord(BaseModel):
    """Persisted user account record."""

    model_config = ConfigDict(extra="forbid")

    user_id: UUID
    email: str
    role: UserRole
    created_at: datetime
    updated_at: datetime


class InterviewOwnershipRecord(BaseModel):
    """Persisted interview ownership record."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str
    candidate_user_id: UUID | None = None
    hiring_manager_user_id: UUID
    assigned_at: datetime


class OwnedInterviewSummary(BaseModel):
    """Candidate/manager-safe summary returned by GET /me/interviews."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str
    target_role: str | None = None
    seniority: str
    interview_status: str
    planned_rounds: int
    completed_scored_rounds: int
    ownership_role: UserRole
    created_at: datetime
    updated_at: datetime


class MyInterviewsResponse(BaseModel):
    """Response for GET /me/interviews."""

    model_config = ConfigDict(extra="forbid")

    interviews: list[OwnedInterviewSummary]


class CreateInvitationRequest(BaseModel):
    """Request body for POST /interviews/{interview_id}/invitations."""

    model_config = ConfigDict(extra="forbid")

    intended_email: str = Field(..., min_length=3, max_length=320)
    ttl_seconds: int | None = Field(default=None, ge=300, le=604800)


class CreateInvitationResponse(BaseModel):
    """Response body containing the single-use raw invitation token (returned once)."""

    model_config = ConfigDict(extra="forbid")

    invitation_id: UUID
    interview_id: str
    invitation_token: str
    expires_at: datetime


class AcceptInvitationRequest(BaseModel):
    """Request body for POST /invitations/accept."""

    model_config = ConfigDict(extra="forbid")

    invitation_token: str = Field(..., min_length=16, max_length=512)


class AcceptInvitationResponse(BaseModel):
    """Response body for POST /invitations/accept."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str
    assigned_to_user_id: UUID
    assigned_at: datetime


class SessionTokenExchangeResponse(BaseModel):
    """Response body for POST /interviews/{interview_id}/session-token."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str
    access_token: str
    token_expires_in_seconds: int
