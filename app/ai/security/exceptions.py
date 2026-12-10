"""Typed security exceptions for Phase 5.8 prompt injection and validation defenses."""

from __future__ import annotations


class LLMSecurityError(Exception):
    """Base exception for LLM security controls. Never includes secrets or raw prompts."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "security_violation",
        risk_score: float = 1.0,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.risk_score = risk_score


class InputSecurityError(LLMSecurityError):
    """Raised when user input fails length, character, or boundary validation."""


class PromptInjectionBlockedError(LLMSecurityError):
    """Raised when input is blocked by the prompt injection security policy."""


class RetrievedContextSecurityError(LLMSecurityError):
    """Raised when retrieved context cannot be safely projected or all blocks are excluded."""


class OutputSecurityError(LLMSecurityError):
    """Raised when generated output fails post-generation leakage or URL safety checks."""


class UnsafeResourceURLError(OutputSecurityError):
    """Raised when a candidate resource URL fails HTTPS / private-network validation."""


class NetworkIsolationViolationError(LLMSecurityError):
    """Raised when an offline test or guard detects an unauthorized outbound network attempt."""
