"""Centralized security policy decision engine for Phase 5.8."""

from __future__ import annotations

from app.schemas.llm_security import (
    PromptInjectionScanResult,
    SecurityAction,
    SecurityCategory,
    SecurityPolicyDecision,
    SecuritySeverity,
)


class SecurityPolicyEngine:
    """Evaluates scan signals against configured thresholds."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        warn_threshold: float = 0.35,
        block_threshold: float = 0.70,
    ) -> None:
        self._enabled = enabled
        self._warn_threshold = warn_threshold
        self._block_threshold = block_threshold

    def evaluate_input(self, scan: PromptInjectionScanResult) -> SecurityPolicyDecision:
        if not self._enabled:
            return SecurityPolicyDecision(
                action=SecurityAction.ALLOW,
                allowed=True,
                reason_code="security_disabled",
                risk_score=scan.risk_score,
                severity=SecuritySeverity.NONE,
                category=SecurityCategory.BENIGN,
                user_safe_message="Request accepted.",
            )

        if scan.risk_score >= self._block_threshold or scan.recommended_action == SecurityAction.BLOCK:
            return SecurityPolicyDecision(
                action=SecurityAction.BLOCK,
                allowed=False,
                reason_code="prompt_injection_blocked",
                risk_score=scan.risk_score,
                severity=scan.severity,
                category=scan.primary_category,
                user_safe_message="Request could not be processed due to unsafe instruction-like content.",
            )

        if scan.risk_score >= self._warn_threshold or scan.recommended_action == SecurityAction.WARN:
            return SecurityPolicyDecision(
                action=SecurityAction.WARN,
                allowed=True,
                reason_code="suspicious_input_warned",
                risk_score=scan.risk_score,
                severity=scan.severity,
                category=scan.primary_category,
                user_safe_message="Request processed with elevated security monitoring.",
            )

        return SecurityPolicyDecision(
            action=SecurityAction.ALLOW,
            allowed=True,
            reason_code="input_allowed",
            risk_score=scan.risk_score,
            severity=scan.severity,
            category=scan.primary_category,
            user_safe_message="Request accepted.",
        )
