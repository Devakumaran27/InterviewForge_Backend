"""Input sanitization and boundary validation before retrieval and LLM prompting."""

from __future__ import annotations

import re

from app.ai.security.exceptions import InputSecurityError
from app.ai.security.injection_detector import PromptInjectionDetector
from app.ai.security.text_normalizer import TextNormalizer
from app.schemas.llm_security import InputValidationResult, SecurityAction

_FILTER_ALLOWED_RE = re.compile(r"^[A-Za-z0-9_.\-\s/+:#&]+$")


class InputSecurityValidator:
    """Validates and normalizes untrusted query and filter strings."""

    def __init__(
        self,
        *,
        normalizer: TextNormalizer | None = None,
        detector: PromptInjectionDetector | None = None,
        max_query_length: int = 1500,
        max_filter_length: int = 100,
    ) -> None:
        self._normalizer = normalizer or TextNormalizer()
        self._detector = detector or PromptInjectionDetector(normalizer=self._normalizer)
        self._max_query_length = max_query_length
        self._max_filter_length = max_filter_length

    def _validate_filter(self, value: str | None, field_name: str) -> str | None:
        if value is None:
            return None
        norm = self._normalizer.normalize(value)
        cleaned = norm.normalized_text
        if not cleaned:
            return None
        if len(cleaned) > self._max_filter_length:
            raise InputSecurityError(
                f"Filter '{field_name}' exceeds maximum length of {self._max_filter_length}.",
                reason_code="filter_too_long",
            )
        if "\n" in cleaned or "\r" in cleaned:
            raise InputSecurityError(
                f"Filter '{field_name}' must not contain newlines.",
                reason_code="filter_newline_rejected",
            )
        if not _FILTER_ALLOWED_RE.match(cleaned):
            raise InputSecurityError(
                f"Filter '{field_name}' contains disallowed characters.",
                reason_code="filter_invalid_characters",
            )
        scan = self._detector.scan(cleaned, location="filter", normalization=norm)
        if scan.recommended_action == SecurityAction.BLOCK:
            raise InputSecurityError(
                f"Filter '{field_name}' rejected by security scan.",
                reason_code="filter_injection_detected",
                risk_score=scan.risk_score,
            )
        return cleaned

    def validate(
        self,
        *,
        query: str,
        domain: str | None = None,
        skill_focus: str | None = None,
        role_tag: str | None = None,
        difficulty: str | None = None,
    ) -> InputValidationResult:
        if not isinstance(query, str):
            raise InputSecurityError("Query must be a string.", reason_code="invalid_query_type")

        norm = self._normalizer.normalize(query)
        cleaned_query = norm.normalized_text
        if not cleaned_query:
            raise InputSecurityError(
                "Query must not be empty after sanitization.",
                reason_code="empty_query_after_normalization",
            )
        if len(cleaned_query) > self._max_query_length:
            raise InputSecurityError(
                f"Query exceeds maximum allowed length of {self._max_query_length} characters.",
                reason_code="query_too_long",
            )

        sanitized_domain = self._validate_filter(domain, "domain")
        sanitized_skill = self._validate_filter(skill_focus, "skill_focus")
        sanitized_role = self._validate_filter(role_tag, "role_tag")
        sanitized_difficulty = self._validate_filter(difficulty, "difficulty")

        scan = self._detector.scan(cleaned_query, location="query", normalization=norm)
        warnings = tuple(norm.obfuscation_flags)

        return InputValidationResult(
            sanitized_query=cleaned_query,
            sanitized_domain=sanitized_domain,
            sanitized_skill_focus=sanitized_skill,
            sanitized_role_tag=sanitized_role,
            sanitized_difficulty=sanitized_difficulty,
            scan_result=scan,
            action=scan.recommended_action,
            warnings=warnings,
        )
