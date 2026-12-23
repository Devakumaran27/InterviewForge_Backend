"""Phase 17A.3 Protected ownership, invitation, and token-exchange routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status

from app.api.routes.auth import require_verified_oauth_user
from app.schemas.interview_api import APIErrorResponse
from app.schemas.ownership import (
    AcceptInvitationRequest,
    AcceptInvitationResponse,
    CreateInvitationRequest,
    CreateInvitationResponse,
    MyInterviewsResponse,
    SessionTokenExchangeResponse,
)
from app.services.ownership_service import OwnershipService
from app.services.supabase_auth_service import AuthoritativeSupabaseIdentity

router = APIRouter(
    tags=["ownership"],
    responses={
        401: {"model": APIErrorResponse},
        403: {"model": APIErrorResponse},
        404: {"model": APIErrorResponse},
        409: {"model": APIErrorResponse},
        422: {"model": APIErrorResponse},
        503: {"model": APIErrorResponse},
    },
)
_NO_STORE = {"Cache-Control": "no-store", "Pragma": "no-cache"}


def get_ownership_service(request: Request) -> OwnershipService:
    """Retrieve or lazily construct shared OwnershipService on app.state."""
    svc = getattr(request.app.state, "ownership_service", None)
    if svc is None:
        svc = OwnershipService()
        request.app.state.ownership_service = svc
    return svc


@router.get("/me/interviews", response_model=MyInterviewsResponse)
async def get_my_interviews(
    response: Response,
    identity: AuthoritativeSupabaseIdentity = Depends(require_verified_oauth_user),
    ownership_svc: OwnershipService = Depends(get_ownership_service),
) -> MyInterviewsResponse:
    """List interviews assigned to or managed by the verified OAuth user."""
    response.headers.update(_NO_STORE)
    items = await ownership_svc.list_my_interviews(identity)
    return MyInterviewsResponse(interviews=items)


@router.post(
    "/interviews/{interview_id}/invitations",
    response_model=CreateInvitationResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_interview_invitation(
    interview_id: str,
    body: CreateInvitationRequest,
    response: Response,
    identity: AuthoritativeSupabaseIdentity = Depends(require_verified_oauth_user),
    ownership_svc: OwnershipService = Depends(get_ownership_service),
) -> CreateInvitationResponse:
    """Create a single-use candidate invitation for an owned interview."""
    response.headers.update(_NO_STORE)
    return await ownership_svc.create_invitation(
        identity, interview_id, body.intended_email, body.ttl_seconds
    )


@router.post("/invitations/accept", response_model=AcceptInvitationResponse)
async def accept_interview_invitation(
    body: AcceptInvitationRequest,
    response: Response,
    identity: AuthoritativeSupabaseIdentity = Depends(require_verified_oauth_user),
    ownership_svc: OwnershipService = Depends(get_ownership_service),
) -> AcceptInvitationResponse:
    """Accept a single-use invitation and bind candidate ownership."""
    response.headers.update(_NO_STORE)
    return await ownership_svc.accept_invitation(identity, body.invitation_token)


@router.post("/interviews/{interview_id}/session-token", response_model=SessionTokenExchangeResponse)
async def exchange_interview_session_token(
    interview_id: str,
    response: Response,
    identity: AuthoritativeSupabaseIdentity = Depends(require_verified_oauth_user),
    ownership_svc: OwnershipService = Depends(get_ownership_service),
) -> SessionTokenExchangeResponse:
    """Exchange verified candidate ownership for an interview-bound HMAC token."""
    response.headers.update(_NO_STORE)
    return await ownership_svc.exchange_session_token(identity, interview_id)
