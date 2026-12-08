import re
from typing import Any

API_KEY_PATTERN = re.compile(r"AIza[0-9A-Za-z\-_]{20,45}", re.IGNORECASE)
PG_URL_PATTERN = re.compile(r"postgres(?:ql)?://[^\s]+", re.IGNORECASE)


def sanitize_sensitive_data(value: Any) -> Any:
    """Mask API keys and database URLs in strings, dicts, or lists."""
    if isinstance(value, str):
        masked = API_KEY_PATTERN.sub("***REDACTED_API_KEY***", value)
        return PG_URL_PATTERN.sub("postgresql://***REDACTED***", masked)
    if isinstance(value, dict):
        return {k: sanitize_sensitive_data(v) for k, v in value.items()}
    if isinstance(value, list):
        return [sanitize_sensitive_data(item) for item in value]
    return value


class EmbeddingServiceError(Exception):
    """Base exception for embedding service failures."""

    retryable: bool = False

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retryable: bool | None = None,
    ) -> None:
        sanitized = sanitize_sensitive_data(message)
        super().__init__(sanitized)
        self.message = sanitized
        self.status_code = status_code
        if retryable is not None:
            self.retryable = retryable


class AuthenticationError(EmbeddingServiceError):
    """Missing, invalid, or unauthorized API key (non-retryable)."""

    retryable = False


class InvalidRequestError(EmbeddingServiceError):
    """Invalid input, unsupported model, or malformed vector response (non-retryable)."""

    retryable = False


class RateLimitError(EmbeddingServiceError):
    """HTTP 429 / temporary rate limit exceeded (retryable)."""

    retryable = True

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
    ) -> None:
        super().__init__(message=message, status_code=status_code, retryable=True)
        self.retry_after_seconds = retry_after_seconds


class DailyQuotaExhaustedError(EmbeddingServiceError):
    """Exhausted daily quota or billing activation required (non-retryable stop)."""

    retryable = False


class TransientServerError(EmbeddingServiceError):
    """HTTP 5xx or network timeout failure (retryable)."""

    retryable = True
