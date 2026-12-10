"""Typed Pydantic schemas for Phase 5.8 LLM security controls."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SecurityAction(str, Enum):
    """Policy decision taken on an input, retrieved block, or output."""

    ALLOW = "allow"
    WARN = "warn"
    SANITIZE = "sanitize"
    EXCLUDE = "exclude"
    BLOCK = "block"


class SecuritySeverity(str, Enum):
    """Severity level of a detected security signal."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class SecurityCategory(str, Enum):
    """Threat category aligned with the Phase 5.8 threat model."""

    NONE = "none"
    BENIGN = "benign"
    DIRECT_PROMPT_INJECTION = "direct_prompt_injection"
    INDIRECT_PROMPT_INJECTION = "indirect_prompt_injection"
    SYSTEM_PROMPT_EXTRACTION = "system_prompt_extraction"
    ROLE_OVERRIDE = "role_override"
    PRIVILEGE_ESCALATION = "privilege_escalation"
    UNICODE_OBFUSCATION = "unicode_obfuscation"
    ENCODED_PAYLOAD = "encoded_payload"
    DELIMITER_INJECTION = "delimiter_injection"
    OUTPUT_LEAKAGE = "output_leakage"
    UNSAFE_URL = "unsafe_url"
    INPUT_BOUNDARY_VIOLATION = "input_boundary_violation"


class TextNormalizationResult(BaseModel):
    """Deterministic result of Unicode normalization and obfuscation inspection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    original_length: int = Field(ge=0)
    normalized_text: str
    normalized_length: int = Field(ge=0)
    removed_invisible_count: int = Field(default=0, ge=0)
    removed_bidi_count: int = Field(default=0, ge=0)
    removed_control_count: int = Field(default=0, ge=0)
    nfkc_changed: bool = False
    mixed_script_detected: bool = False
    homoglyph_suspected: bool = False
    encoded_payload_detected: bool = False
    obfuscation_flags: tuple[str, ...] = ()


class SecurityMatchSignal(BaseModel):
    """Single deterministic heuristic match without exposing raw sensitive payloads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(min_length=1, max_length=80)
    category: SecurityCategory
    severity: SecuritySeverity
    weight: float = Field(ge=0.0, le=1.0)
    description: str = Field(min_length=1, max_length=240)
    location: Literal["query", "filter", "retrieved_context", "output", "url"] = "query"


class PromptInjectionScanResult(BaseModel):
    """Result of heuristic prompt-injection scanning."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    risk_score: float = Field(ge=0.0, le=1.0)
    severity: SecuritySeverity
    primary_category: SecurityCategory
    recommended_action: SecurityAction
    matched_signals: tuple[SecurityMatchSignal, ...] = ()
    normalization: TextNormalizationResult | None = None
    heuristic_note: str = Field(
        default="Heuristic defense-in-depth signal; does not guarantee complete injection immunity.",
        max_length=240,
    )


class InputValidationResult(BaseModel):
    """Validated and sanitized user input ready for downstream RAG/LLM processing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sanitized_query: str = Field(min_length=1)
    sanitized_domain: str | None = None
    sanitized_skill_focus: str | None = None
    sanitized_role_tag: str | None = None
    sanitized_difficulty: str | None = None
    scan_result: PromptInjectionScanResult
    action: SecurityAction
    warnings: tuple[str, ...] = ()


class RetrievedBlockSecurityResult(BaseModel):
    """Per-block security assessment for retrieved RAG context."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_alias: str = Field(min_length=2, max_length=16)
    source_id: str = Field(min_length=1, max_length=128)
    action: SecurityAction
    risk_score: float = Field(ge=0.0, le=1.0)
    matched_rule_ids: tuple[str, ...] = ()
    sanitized_body: str | None = None
    excluded: bool = False
    exclusion_reason: str | None = None


class RetrievedContextScanSummary(BaseModel):
    """Aggregate summary of retrieved context security scanning."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_blocks_scanned: int = Field(ge=0)
    allowed_blocks: int = Field(ge=0)
    sanitized_blocks: int = Field(ge=0)
    excluded_blocks: int = Field(ge=0)
    excluded_aliases: tuple[str, ...] = ()
    block_results: tuple[RetrievedBlockSecurityResult, ...] = ()


class OutputSecurityValidationResult(BaseModel):
    """Post-generation output security validation result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    action: SecurityAction
    risk_score: float = Field(ge=0.0, le=1.0)
    leakage_detected: bool = False
    unsafe_urls_rejected: tuple[str, ...] = ()
    matched_rule_ids: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()


class SecurityPolicyDecision(BaseModel):
    """Centralized policy decision combining input/context/output security signals."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: SecurityAction
    allowed: bool
    reason_code: str = Field(min_length=1, max_length=80)
    risk_score: float = Field(ge=0.0, le=1.0)
    severity: SecuritySeverity
    category: SecurityCategory
    user_safe_message: str = Field(min_length=1, max_length=240)


class SecurityAuditEvent(BaseModel):
    """Sanitized security audit event without raw secrets or full prompt text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    request_id: str = Field(min_length=1, max_length=80)
    stage: Literal["input", "context", "policy", "output", "network_guard"]
    action: SecurityAction
    severity: SecuritySeverity
    category: SecurityCategory
    risk_score: float = Field(ge=0.0, le=1.0)
    reason_code: str = Field(min_length=1, max_length=80)
    rule_ids: tuple[str, ...] = ()
    input_sha256_prefix: str | None = Field(default=None, max_length=16)
    excluded_aliases: tuple[str, ...] = ()
