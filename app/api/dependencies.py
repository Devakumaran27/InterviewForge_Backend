"""Phase 10 FastAPI dependency injection and authorization guards."""

from __future__ import annotations

from uuid import uuid4

from fastapi import Depends, Header, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.services.interview_access_service import (
    AuthenticationError,
    AuthorizationError,
    InterviewAccessService,
)
from app.services.ownership_guard import authorize_interview_token
from app.services.interview_recovery_service import PersistenceRepositories
from app.services.interview_workflow_service import InterviewWorkflowService
from app.services.pdf_report_service import PDFReportService


def get_request_id(request: Request) -> str:
    """Return or generate a correlation request ID."""
    rid = getattr(request.state, "request_id", None)
    if not rid:
        rid = request.headers.get("X-Request-ID") or f"req_{uuid4().hex[:12]}"
        request.state.request_id = rid
    return str(rid)


def get_access_service(request: Request) -> InterviewAccessService:
    """Retrieve shared InterviewAccessService from app.state."""
    svc = getattr(request.app.state, "interview_access_service", None)
    if svc is None:
        svc = InterviewAccessService()
        request.app.state.interview_access_service = svc
    return svc


def get_workflow_service(request: Request) -> InterviewWorkflowService:
    """Retrieve shared InterviewWorkflowService from app.state."""
    svc = getattr(request.app.state, "interview_workflow_service", None)
    if svc is None:
        raise RuntimeError("InterviewWorkflowService is not initialized.")
    return svc


def get_persistence_repos(request: Request) -> PersistenceRepositories:
    """Retrieve shared PersistenceRepositories from app.state."""
    repos = getattr(request.app.state, "persistence_repos", None)
    if repos is None:
        raise RuntimeError("PersistenceRepositories are not initialized.")
    return repos


def get_pdf_report_service(request: Request) -> PDFReportService:
    """Retrieve or lazily initialize shared PDFReportService from app.state."""
    svc = getattr(request.app.state, "pdf_report_service", None)
    if svc is None:
        svc = PDFReportService()
        request.app.state.pdf_report_service = svc
    return svc


def require_hiring_manager_auth(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    access_svc: InterviewAccessService = Depends(get_access_service),
) -> None:
    """Require valid X-API-Key for trusted hiring-manager session creation."""
    access_svc.verify_hiring_manager_key(x_api_key)


_candidate_bearer = HTTPBearer(
    auto_error=False,
    scheme_name="CandidateBearerAuth",
    description="Interview-bound candidate Bearer session token.",
)


async def require_candidate_session(
    interview_id: str,
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_candidate_bearer),
    access_svc: InterviewAccessService = Depends(get_access_service),
) -> str:
    """Require Bearer session token bound to interview_id and verified ownership."""
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials.strip():
        raise AuthenticationError("Missing Bearer authorization token.")
    ownership_repo = getattr(request.app.state, "ownership_repository", None)
    return await authorize_interview_token(
        access_svc,
        credentials.credentials.strip(),
        expected_interview_id=interview_id,
        ownership_repo=ownership_repo,
    )
