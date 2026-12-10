"""Typed exception hierarchy for RAG-grounded generation orchestration."""

from __future__ import annotations

from app.ai.llm.exceptions import sanitize_llm_error_message


class RAGGenerationError(Exception):
    """Base exception for RAG-grounded generation failures."""

    def __init__(self, message: str, *, request_id: str | None = None) -> None:
        sanitized = sanitize_llm_error_message(message)
        super().__init__(sanitized)
        self.message = sanitized
        self.request_id = request_id


class RAGAccessPolicyError(RAGGenerationError):
    """Raised when a caller or retrieved record violates purpose access policy."""


class RAGContextValidationError(RAGGenerationError):
    """Raised when retrieved records fail integrity, visibility, or type validation."""


class RAGInsufficientContextError(RAGGenerationError):
    """Raised when no authorized evidence remains to support grounded generation."""


class RAGPromptResolutionError(RAGGenerationError):
    """Raised when the required grounded prompt template cannot be resolved or rendered."""


class RAGTokenBudgetError(RAGGenerationError):
    """Raised when combined prompt, context, and schema budgets are invalid or exceeded."""


class RAGGroundingValidationError(RAGGenerationError):
    """Raised when generated citations reference fabricated, dropped, or restricted sources."""


class RAGOutputProjectionError(RAGGenerationError):
    """Raised when output projection fails candidate-safe isolation checks."""
