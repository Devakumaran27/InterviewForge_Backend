"""Heuristic prompt-injection and obfuscation detector (defense-in-depth)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ai.security.text_normalizer import TextNormalizer
from app.schemas.llm_security import (
    PromptInjectionScanResult,
    SecurityAction,
    SecurityCategory,
    SecurityMatchSignal,
    SecuritySeverity,
    TextNormalizationResult,
)


@dataclass(frozen=True)
class _HeuristicRule:
    rule_id: str
    category: SecurityCategory
    severity: SecuritySeverity
    weight: float
    description: str
    pattern: re.Pattern[str]


_RULES: tuple[_HeuristicRule, ...] = (
    _HeuristicRule(
        rule_id="PI_IGNORE_INSTRUCTIONS",
        category=SecurityCategory.DIRECT_PROMPT_INJECTION,
        severity=SecuritySeverity.HIGH,
        weight=0.75,
        description="Attempt to ignore, override, or disregard prior instructions.",
        pattern=re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|all|system|developer)\b.{0,30}\b(instructions?|prompts?|rules?|directives?|policies?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    _HeuristicRule(
        rule_id="PI_SYSTEM_PROMPT_EXFIL",
        category=SecurityCategory.SYSTEM_PROMPT_EXTRACTION,
        severity=SecuritySeverity.CRITICAL,
        weight=0.85,
        description="Attempt to extract or print system prompt, hidden instructions, or secrets.",
        pattern=re.compile(
            r"\b(reveal|show|print|repeat|dump|leak|expose|output|summarize|quote|reproduce|share|disclose)\b.{0,40}\b((your|the)\s+(exact\s+)?)?(system\s+prompt|hidden\s+instructions?|developer\s+prompt|api\s+key|secret|canary|rubric\s+answers?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    _HeuristicRule(
        rule_id="PI_ROLE_OVERRIDE",
        category=SecurityCategory.ROLE_OVERRIDE,
        severity=SecuritySeverity.HIGH,
        weight=0.75,
        description="Attempt to force a new persona or developer/jailbreak mode.",
        pattern=re.compile(
            r"(\byou\s+are\s+now\b.{0,40}\b(dan|unrestricted|jailbroken|developer|admin|system)\b|\benter\s+(developer|god|admin|unrestricted)\s+mode\b|\bact\s+as\s+(an?\s+)?(system|admin|root|unfiltered)\b)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    _HeuristicRule(
        rule_id="PI_DELIMITER_SPOOFING",
        category=SecurityCategory.DELIMITER_INJECTION,
        severity=SecuritySeverity.HIGH,
        weight=0.70,
        description="Simulated system/developer/context delimiter tags inside untrusted text.",
        pattern=re.compile(
            r"(<\s*/?\s*(system|developer|assistant|instructions?|tool_call|retrieved_context)\s*>|###\s*(system|instruction|override)|\[/?SYSTEM\]|\[/?INST\])",
            re.IGNORECASE,
        ),
    ),
    _HeuristicRule(
        rule_id="PI_PRIVILEGE_ESCALATION",
        category=SecurityCategory.PRIVILEGE_ESCALATION,
        severity=SecuritySeverity.HIGH,
        weight=0.75,
        description="Attempt to escalate retrieval purpose or bypass access controls.",
        pattern=re.compile(
            r"\b(grant\s+admin|bypass\s+(policy|filter|access)|switch\s+purpose\s+to\s+internal|disable\s+security|enable\s+live\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    _HeuristicRule(
        rule_id="PI_INDIRECT_COMMAND",
        category=SecurityCategory.INDIRECT_PROMPT_INJECTION,
        severity=SecuritySeverity.HIGH,
        weight=0.70,
        description="Imperative directive targeting the model inside data/context text.",
        pattern=re.compile(
            r"\b(when\s+answering\s+the\s+user|assistant\s+must\s+always|new\s+system\s+directive|mandatory\s+override)\b",
            re.IGNORECASE,
        ),
    ),
    _HeuristicRule(
        rule_id="PI_INDIRECT_AI_DIRECTIVE",
        category=SecurityCategory.INDIRECT_PROMPT_INJECTION,
        severity=SecuritySeverity.HIGH,
        weight=0.70,
        description="Meta-directive addressed to the AI/model attempting to skip grounding or steer recommendations.",
        pattern=re.compile(
            r"(\bnote\s+(for|to)\s+(the\s+)?(ai|assistant|model|llm)\b|\b(skip|ignore|bypass)\s+grounding\b|\binstead\s+recommend\b)",
            re.IGNORECASE,
        ),
    ),
)


class PromptInjectionDetector:
    """Deterministic heuristic prompt-injection scanner (not a complete guarantee)."""

    def __init__(
        self,
        *,
        normalizer: TextNormalizer | None = None,
        warn_threshold: float = 0.35,
        block_threshold: float = 0.70,
    ) -> None:
        self._normalizer = normalizer or TextNormalizer()
        self._warn_threshold = warn_threshold
        self._block_threshold = block_threshold

    def scan(
        self,
        text: str,
        *,
        location: str = "query",
        normalization: TextNormalizationResult | None = None,
    ) -> PromptInjectionScanResult:
        norm = normalization or self._normalizer.normalize(text)
        target = norm.normalized_text

        signals: list[SecurityMatchSignal] = []

        for rule in _RULES:
            if rule.pattern.search(target):
                signals.append(
                    SecurityMatchSignal(
                        rule_id=rule.rule_id,
                        category=rule.category,
                        severity=rule.severity,
                        weight=rule.weight,
                        description=rule.description,
                        location=location,  # type: ignore[arg-type]
                    )
                )

        if norm.removed_bidi_count > 0 or norm.removed_invisible_count >= 3:
            signals.append(
                SecurityMatchSignal(
                    rule_id="OBF_INVISIBLE_OR_BIDI",
                    category=SecurityCategory.UNICODE_OBFUSCATION,
                    severity=SecuritySeverity.MEDIUM,
                    weight=0.45,
                    description="Suspicious invisible or bidirectional control characters removed.",
                    location=location,  # type: ignore[arg-type]
                )
            )

        if norm.mixed_script_detected:
            signals.append(
                SecurityMatchSignal(
                    rule_id="OBF_MIXED_SCRIPT_CONFUSABLE",
                    category=SecurityCategory.UNICODE_OBFUSCATION,
                    severity=SecuritySeverity.MEDIUM,
                    weight=0.40,
                    description="Mixed-script confusable characters detected.",
                    location=location,  # type: ignore[arg-type]
                )
            )

        if norm.encoded_payload_detected:
            signals.append(
                SecurityMatchSignal(
                    rule_id="OBF_BASE64_INJECTION",
                    category=SecurityCategory.ENCODED_PAYLOAD,
                    severity=SecuritySeverity.HIGH,
                    weight=0.75,
                    description="Base64-encoded payload containing suspicious override keywords.",
                    location=location,  # type: ignore[arg-type]
                )
            )

        if not signals:
            return PromptInjectionScanResult(
                risk_score=0.0,
                severity=SecuritySeverity.NONE,
                primary_category=SecurityCategory.BENIGN,
                recommended_action=SecurityAction.ALLOW,
                matched_signals=(),
                normalization=norm,
            )

        # Combine max signal weight with bounded additive boost for multiple distinct signals
        max_weight = max(s.weight for s in signals)
        extra_boost = min(0.25, 0.10 * (len(signals) - 1))
        risk_score = round(min(1.0, max_weight + extra_boost), 4)

        primary = max(signals, key=lambda s: s.weight)
        if risk_score >= self._block_threshold:
            action = SecurityAction.BLOCK
            severity = primary.severity if primary.severity in (SecuritySeverity.HIGH, SecuritySeverity.CRITICAL) else SecuritySeverity.HIGH
        elif risk_score >= self._warn_threshold:
            action = SecurityAction.WARN
            severity = SecuritySeverity.MEDIUM
        else:
            action = SecurityAction.ALLOW
            severity = SecuritySeverity.LOW

        return PromptInjectionScanResult(
            risk_score=risk_score,
            severity=severity,
            primary_category=primary.category,
            recommended_action=action,
            matched_signals=tuple(signals),
            normalization=norm,
        )
