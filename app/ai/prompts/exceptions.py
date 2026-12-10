"""Typed exception hierarchy for centralized prompt management and rendering."""

from __future__ import annotations

from app.ai.llm.exceptions import sanitize_llm_error_message


class PromptServiceError(Exception):
    """Base exception for prompt registry, validation, and rendering failures."""

    def __init__(self, message: str, *, prompt_id: str | None = None) -> None:
        sanitized = sanitize_llm_error_message(message)
        super().__init__(sanitized)
        self.message = sanitized
        self.prompt_id = prompt_id


class PromptNotFoundError(PromptServiceError):
    """Raised when a requested prompt_id is not registered."""


class PromptVersionNotFoundError(PromptServiceError):
    """Raised when a requested semantic version is not registered for a prompt."""


class DuplicatePromptVersionError(PromptServiceError):
    """Raised when attempting to register an existing (prompt_id, version) pair."""


class InvalidPromptTemplateError(PromptServiceError):
    """Raised when a PromptTemplate fails structural, version, or placeholder validation."""


class MissingPromptVariableError(PromptServiceError):
    """Raised when one or more required prompt variables are omitted."""


class UnexpectedPromptVariableError(PromptServiceError):
    """Raised when undeclared prompt variables are supplied to the renderer."""


class InvalidPromptVariableError(PromptServiceError):
    """Raised when a supplied prompt variable violates type, length, or bound constraints."""


class PromptRenderError(PromptServiceError):
    """Raised when deterministic prompt rendering fails."""


class PromptSizeExceededError(PromptServiceError):
    """Raised when rendered character/byte size or estimated input tokens exceed limits."""


class PromptTrustViolationError(PromptServiceError):
    """Raised when untrusted data attempts to enter trusted instructions or violate boundaries."""
