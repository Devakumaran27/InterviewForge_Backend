"""Phase 17A.2.3 Isolated OAuth identity verification route (GET /auth/me)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.api.dependencies import get_request_id
from app.config import get_settings
from app.schemas.auth import AuthenticatedUserResponse
from app.schemas.interview_api import APIErrorResponse
from app.services.interview_access_service import AuthenticationError
from app.services.supabase_auth_service import (
    AuthoritativeSupabaseIdentity,
    OAuthConfigurationError,
    OAuthDependencyUnavailableError,
    OAuthVerificationError,
    SupabaseIdentityService,
)

router = APIRouter(prefix="/auth", tags=["auth"])
_bearer_scheme = HTTPBearer(auto_error=False)
_NO_STORE_HEADERS = {"Cache-Control": "no-store", "Pragma": "no-cache"}


def get_supabase_identity_service(request: Request) -> SupabaseIdentityService:
    """Retrieve or construct shared SupabaseIdentityService on app.state."""
    svc = getattr(request.app.state, "supabase_identity_service", None)
    if svc is None:
        svc = SupabaseIdentityService(get_settings())
        request.app.state.supabase_identity_service = svc
    return svc


async def require_verified_oauth_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    identity_service: SupabaseIdentityService = Depends(get_supabase_identity_service),
) -> AuthoritativeSupabaseIdentity:
    """Reusable FastAPI dependency requiring verified OAuth JWT and /auth/v1/user confirmation."""
    if not identity_service.oauth_enabled:
        raise RuntimeError("Google OAuth authentication is disabled.")
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials.strip():
        raise AuthenticationError("Missing or invalid Bearer authentication token.")
    try:
        return await identity_service.verify_user(credentials.credentials.strip())
    except OAuthVerificationError as exc:
        raise AuthenticationError(str(exc)) from exc
    except (OAuthConfigurationError, OAuthDependencyUnavailableError) as exc:
        raise RuntimeError(str(exc)) from exc


def _auth_error(
    status_code: int,
    *,
    error_code: str,
    message: str,
    request_id: str,
    retryable: bool = False,
) -> JSONResponse:
    body = APIErrorResponse(
        error_code=error_code,
        message=message,
        request_id=request_id,
        retryable=retryable,
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(), headers=_NO_STORE_HEADERS)


@router.get("/me", response_model=AuthenticatedUserResponse)
async def get_authenticated_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    identity_service: SupabaseIdentityService = Depends(get_supabase_identity_service),
) -> JSONResponse:
    """Verify Supabase OAuth bearer token and return minimal confirmed identity."""
    request_id = get_request_id(request)
    if not identity_service.oauth_enabled:
        return _auth_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="oauth_disabled",
            message="Google OAuth authentication is disabled.",
            request_id=request_id,
        )
    if credentials is None or credentials.scheme.lower() != "bearer" or not credentials.credentials.strip():
        return _auth_error(
            status.HTTP_401_UNAUTHORIZED,
            error_code="unauthorized",
            message="Missing or invalid Bearer authentication token.",
            request_id=request_id,
        )
    try:
        identity = await identity_service.verify_user(credentials.credentials.strip())
    except OAuthConfigurationError:
        return _auth_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="oauth_not_configured",
            message="Google OAuth authentication is not configured.",
            request_id=request_id,
        )
    except OAuthDependencyUnavailableError:
        return _auth_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="service_unavailable",
            message="Authentication provider is temporarily unavailable.",
            request_id=request_id,
            retryable=True,
        )
    except OAuthVerificationError as exc:
        return _auth_error(
            status.HTTP_401_UNAUTHORIZED,
            error_code="unauthorized",
            message=str(exc),
            request_id=request_id,
        )
    payload = AuthenticatedUserResponse(
        user_id=identity.user_id,
        email=identity.email,
        email_verified=identity.email_verified,
        role="authenticated",
    )
    return JSONResponse(status_code=status.HTTP_200_OK, content=payload.model_dump(), headers=_NO_STORE_HEADERS)
