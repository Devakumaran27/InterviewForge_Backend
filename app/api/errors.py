"""Phase 10.8 Sanitized HTTP exception mapping for Interview REST APIs."""

from __future__ import annotations

import asyncio
import logging

from fastapi import status
from fastapi.responses import JSONResponse

from app.ai.agents.mcp_client import MCPToolInvocationError
from app.ai.core.answer_analyzer import AnswerAnalysisValidationError
from app.ai.llm.exceptions import (
    LLMConfigurationError,
    LLMDailyQuotaExhaustedError,
    LLMLiveDisabledError,
    LLMQuotaWaitExceededError,
    LLMRateLimitError,
    LLMRequestBudgetExhaustedError,
    LLMTimeoutError,
    LLMTransientError,
)
from app.ai.security.exceptions import InputSecurityError, PromptInjectionBlockedError
from app.schemas.interview import (
    InterviewCompletedError,
    InterviewLockTimeoutError,
    StaleQuestionError,
    SubmissionConflictError,
)
from app.schemas.interview_api import APIErrorResponse
from app.services.interview_access_service import AuthenticationError, AuthorizationError
from app.services.pdf_report_service import PDFRenderError

logger = logging.getLogger(__name__)


class ResourceNotFoundError(LookupError):
    """Raised when an interview or report is not found."""


class InterviewStateConflictError(ValueError):
    """Raised when an operation conflicts with the current interview lifecycle state."""


def _error_response(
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
    return JSONResponse(status_code=status_code, content=body.model_dump())


def map_exception_to_http(exc: Exception, request_id: str) -> JSONResponse:
    """Map domain, security, and dependency exceptions to sanitized HTTP responses."""
    if isinstance(exc, asyncio.CancelledError):
        raise exc
    if isinstance(exc, AuthenticationError):
        logger.warning("Interview authentication failed [%s]: %s", request_id, type(exc).__name__)
        return _error_response(status.HTTP_401_UNAUTHORIZED, error_code="unauthorized", message=str(exc), request_id=request_id)
    if isinstance(exc, AuthorizationError):
        logger.warning("Interview authorization denied [%s]: %s", request_id, type(exc).__name__)
        return _error_response(status.HTTP_403_FORBIDDEN, error_code="forbidden", message="Access denied for this interview.", request_id=request_id)
    if isinstance(exc, (KeyError, ResourceNotFoundError)):
        return _error_response(status.HTTP_404_NOT_FOUND, error_code="not_found", message="Requested interview resource was not found.", request_id=request_id)
    if isinstance(exc, (SubmissionConflictError, StaleQuestionError, InterviewCompletedError, InterviewStateConflictError)):
        return _error_response(status.HTTP_409_CONFLICT, error_code="conflict", message=str(exc), request_id=request_id)
    if isinstance(exc, AnswerAnalysisValidationError):
        logger.warning("Answer evaluation validation failed [%s]: %s", request_id, type(exc).__name__)
        return _error_response(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="evaluation_validation_failed",
            message="Answer evaluation output could not be grounded safely. Please retry.",
            request_id=request_id,
            retryable=True,
        )
    if isinstance(exc, (PromptInjectionBlockedError, InputSecurityError, ValueError)):
        return _error_response(status.HTTP_422_UNPROCESSABLE_CONTENT, error_code="invalid_request", message=str(exc), request_id=request_id)
    if isinstance(exc, LLMLiveDisabledError):
        logger.warning("Live LLM disabled [%s]: %s", request_id, type(exc).__name__)
        return _error_response(status.HTTP_503_SERVICE_UNAVAILABLE, error_code="llm_live_disabled", message="Live AI generation is currently disabled in this environment.", request_id=request_id, retryable=False)
    if isinstance(exc, (LLMRateLimitError, LLMDailyQuotaExhaustedError, LLMQuotaWaitExceededError)):
        return _error_response(status.HTTP_429_TOO_MANY_REQUESTS, error_code="rate_limited", message="AI service quota or rate limit reached. Please retry shortly.", request_id=request_id, retryable=True)
    if isinstance(exc, (TimeoutError, LLMTimeoutError)):
        return _error_response(status.HTTP_504_GATEWAY_TIMEOUT, error_code="dependency_timeout", message="Upstream operation timed out.", request_id=request_id, retryable=True)
    if isinstance(exc, PDFRenderError):
        logger.error("PDF rendering failure [%s]: %s", request_id, type(exc).__name__)
        return _error_response(status.HTTP_500_INTERNAL_SERVER_ERROR, error_code="pdf_render_error", message="Failed to generate PDF assessment report.", request_id=request_id, retryable=False)
    if isinstance(exc, (LLMConfigurationError, LLMRequestBudgetExhaustedError, LLMTransientError, MCPToolInvocationError, InterviewLockTimeoutError, RuntimeError)):
        logger.warning("Transient dependency failure [%s]: %s", request_id, type(exc).__name__)
        return _error_response(status.HTTP_503_SERVICE_UNAVAILABLE, error_code="service_unavailable", message="Temporary backend dependency failure. Please retry safely.", request_id=request_id, retryable=True)
    logger.error("Unhandled interview API error [%s]: %s", request_id, type(exc).__name__)
    return _error_response(status.HTTP_500_INTERNAL_SERVER_ERROR, error_code="internal_error", message="An unexpected internal error occurred.", request_id=request_id)
