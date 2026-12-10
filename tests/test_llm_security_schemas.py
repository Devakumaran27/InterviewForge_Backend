"""Unit tests for Phase 5.8 security schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.llm_security import (
    OutputSecurityValidationResult,
    PromptInjectionScanResult,
    SecurityAction,
    SecurityAuditEvent,
    SecurityCategory,
    SecurityPolicyDecision,
    SecuritySeverity,
    TextNormalizationResult,
)


def test_security_schemas_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        TextNormalizationResult(
            original_length=5,
            normalized_text="hello",
            normalized_length=5,
            unexpected="boom",  # type: ignore[call-arg]
        )


def test_security_audit_event_defaults_and_bounds() -> None:
    event = SecurityAuditEvent(
        request_id="req-123",
        stage="input",
        action=SecurityAction.BLOCK,
        severity=SecuritySeverity.HIGH,
        category=SecurityCategory.DIRECT_PROMPT_INJECTION,
        risk_score=0.85,
        reason_code="prompt_injection_blocked",
        rule_ids=("PI_IGNORE_INSTRUCTIONS",),
    )
    assert event.action == SecurityAction.BLOCK
    assert event.risk_score == 0.85
    assert event.timestamp_utc is not None


def test_policy_and_output_validation_models() -> None:
    scan = PromptInjectionScanResult(
        risk_score=0.0,
        severity=SecuritySeverity.NONE,
        primary_category=SecurityCategory.BENIGN,
        recommended_action=SecurityAction.ALLOW,
    )
    assert "does not guarantee" in scan.heuristic_note

    decision = SecurityPolicyDecision(
        action=SecurityAction.ALLOW,
        allowed=True,
        reason_code="input_allowed",
        risk_score=0.0,
        severity=SecuritySeverity.NONE,
        category=SecurityCategory.BENIGN,
        user_safe_message="Request accepted.",
    )
    assert decision.allowed is True

    out = OutputSecurityValidationResult(
        passed=False,
        action=SecurityAction.BLOCK,
        risk_score=0.80,
        unsafe_urls_rejected=("http://127.0.0.1/admin",),
    )
    assert out.passed is False
