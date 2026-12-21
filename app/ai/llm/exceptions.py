"""Typed exception hierarchy for provider-independent LLM operations."""

from __future__ import annotations

import re
from typing import Any

from app.ai.rag.embeddings.models import sanitize_sensitive_data

GENERIC_BEARER_PATTERN = re.compile(
    r"(?:Bearer\s+|sk-[A-Za-z0-9\-_]{16,})",
    re.IGNORECASE,
)


def sanitize_llm_error_message(message: str) -> str:
    """Sanitize API keys, bearer tokens, and database URLs from error messages."""
    sanitized = str(sanitize_sensitive_data(message))
    return GENERIC_BEARER_PATTERN.sub("***REDACTED_TOKEN***", sanitized)


class LLMServiceError(Exception):
    """Base exception for all LLM infrastructure and provider failures."""

    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        sanitized = sanitize_llm_error_message(message)
        super().__init__(sanitized)
        self.message = sanitized
        self.provider = provider
        self.status_code = status_code
        if retryable is not None:
            self.retryable = retryable


class LLMConfigurationError(LLMServiceError):
    """Raised when LLM configuration is invalid or missing required fields."""

    retryable: bool = False


class LLMUnsupportedProviderError(LLMConfigurationError):
    """Raised when an unknown or unsupported LLM provider name is requested."""

    retryable: bool = False


class LLMProviderNotImplementedError(LLMServiceError):
    """Raised when a recognized provider does not yet have an active adapter."""

    retryable: bool = False


class LLMAuthenticationError(LLMServiceError):
    """Raised when provider credentials are missing, invalid, or rejected."""

    retryable: bool = False


class LLMPermissionError(LLMAuthenticationError):
    """Raised when provider rejects access permissions (HTTP 403)."""

    retryable: bool = False


class LLMModelNotFoundError(LLMConfigurationError):
    """Raised when the configured model or resource is unavailable (HTTP 404)."""

    retryable: bool = False


class LLMSchemaUnsupportedError(LLMConfigurationError):
    """Raised when a response schema uses unsupported or recursive features."""

    retryable: bool = False


class LLMTransientError(LLMServiceError):
    """Raised on temporary upstream network or 5xx service errors."""

    retryable: bool = True


class LLMRateLimitError(LLMServiceError):
    """Raised when short-term RPM or TPM rate limits are exceeded."""

    retryable: bool = True

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message, provider=provider, status_code=status_code)
        self.retry_after_seconds = retry_after_seconds


class LLMDailyQuotaExhaustedError(LLMServiceError):
    """Raised when a daily generation quota is exhausted."""

    retryable: bool = False


class LLMTimeoutError(LLMServiceError):
    """Raised when an LLM request exceeds its configured timeout."""

    retryable: bool = True


class LLMResponseValidationError(LLMServiceError):
    """Raised when provider output fails schema or structural validation."""

    retryable: bool = False


class LLMInvalidJSONError(LLMResponseValidationError):
    """Raised when structured output is not valid standards-compliant JSON."""

    retryable: bool = False


class LLMDuplicateJSONKeyError(LLMInvalidJSONError):
    """Raised when structured JSON contains duplicate keys in an object."""

    retryable: bool = False


class LLMResponseSizeExceededError(LLMResponseValidationError):
    """Raised when structured output exceeds the configured byte/character limit."""

    retryable: bool = False


class LLMPydanticValidationError(LLMResponseValidationError):
    """Raised when parsed JSON fails strict Pydantic model validation."""

    retryable: bool = False


class LLMTruncatedResponseError(LLMResponseValidationError):
    """Raised when structured output was truncated (e.g., MAX_TOKENS)."""

    retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        usage: Any | None = None,
        finish_reason: str | None = None,
        configured_max_output_tokens: int | None = None,
        request_id: str | None = None,
        latency_ms: float | None = None,
    ) -> None:
        super().__init__(message, provider=provider, status_code=status_code)
        self.usage = usage
        self.finish_reason = finish_reason
        self.configured_max_output_tokens = configured_max_output_tokens
        self.request_id = request_id
        self.latency_ms = latency_ms


class LLMEmptyResponseError(LLMResponseValidationError):
    """Raised when the provider returns no candidates or empty structured text."""

    retryable: bool = False


class LLMContentFilteredError(LLMServiceError):
    """Raised when generation is blocked by provider safety or recitation filters."""

    retryable: bool = False


class LLMLiveDisabledError(LLMServiceError):
    """Raised when live LLM execution is attempted while LLM_LIVE_ENABLED is false."""

    retryable: bool = False


class LLMQuotaWaitExceededError(LLMDailyQuotaExhaustedError):
    """Raised when required quota wait exceeds max wait or daily quota is exhausted."""

    retryable: bool = False


class LLMRequestBudgetExhaustedError(LLMServiceError):
    """Raised when the execution-scope external request budget is exhausted."""

    retryable: bool = False


class LLMUsageLedgerError(LLMServiceError):
    """Raised when the persistent usage ledger is corrupted or locked."""

    retryable: bool = False


class LLMTokenBudgetExceededError(LLMConfigurationError):
    """Raised when estimated input, output, or total tokens exceed configured budgets."""

    retryable: bool = False
