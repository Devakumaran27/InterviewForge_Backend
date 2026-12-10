"""Typed Pydantic schemas for Phase 5.7 RAG-grounded generation."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.document import DocumentVisibility, ReviewStatus
from app.schemas.question import DifficultyLevel
from app.schemas.retrieval import RetrievalDocumentType, normalize_domain_filter


class RAGGenerationPurpose(StrEnum):
    """Trusted server-side generation purposes."""

    INTERNAL_ASSESSMENT = "internal_assessment"
    CANDIDATE_QUESTION = "candidate_question"
    CANDIDATE_RESOURCE = "candidate_resource"


class RAGGenerationStatus(StrEnum):
    """Outcome status of a RAG-grounded generation call."""

    COMPLETED = "completed"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    FAILED = "failed"


class RAGGenerationConfiguration(BaseModel):
    """Validated configuration for RAGGenerationService."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    default_top_k: int = Field(default=5, ge=1, le=20)
    max_top_k: int = Field(default=20, ge=1, le=20)
    context_token_budget: int = Field(default=2048, ge=128, le=32768)
    require_sources: bool = True
    max_source_references: int = Field(default=10, ge=1, le=20)
    allow_ungrounded_fallback: bool = False
    timeout_seconds: float = Field(default=90.0, gt=0.0, le=300.0)
    candidate_resource_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    candidate_question_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    internal_assessment_max_output_tokens: int = Field(default=1024, ge=64, le=8192)

    def resolve_output_token_budget(self, purpose: RAGGenerationPurpose) -> int:
        if purpose == RAGGenerationPurpose.CANDIDATE_RESOURCE:
            return self.candidate_resource_max_output_tokens
        if purpose == RAGGenerationPurpose.CANDIDATE_QUESTION:
            return self.candidate_question_max_output_tokens
        return self.internal_assessment_max_output_tokens

    @model_validator(mode="after")
    def validate_bounds(self) -> "RAGGenerationConfiguration":
        if self.default_top_k > self.max_top_k:
            raise ValueError("default_top_k must be <= max_top_k.")
        return self


class RAGGenerationRequest(BaseModel):
    """Typed grounded-generation input request (no visibility or live overrides)."""

    model_config = ConfigDict(extra="forbid")

    request_id: str | None = Field(default=None, min_length=1, max_length=64)
    query: str = Field(..., min_length=3, max_length=500)
    role: str | None = Field(default=None, max_length=120)
    competency: str | None = Field(default=None, max_length=200)
    domain: str | None = Field(default=None, max_length=100)
    skill: str | None = Field(default=None, max_length=100)
    difficulty: DifficultyLevel | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    excluded_question_ids: list[str] = Field(default_factory=list, max_length=200)
    review_status_filters: ReviewStatus | None = None
    prompt_id: str | None = Field(default=None, max_length=120)
    prompt_version: str | None = Field(default=None, max_length=32)

    @field_validator("query")
    @classmethod
    def validate_query_not_blank(cls, val: str) -> str:
        cleaned = val.strip()
        if len(cleaned) < 3:
            raise ValueError("query must contain at least 3 non-whitespace characters.")
        return cleaned

    @field_validator("domain")
    @classmethod
    def normalize_domain(cls, val: str | None) -> str | None:
        return normalize_domain_filter(val)


class GroundingSource(BaseModel):
    """Trusted source entry registered in GroundingSourceRegistry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alias: str = Field(..., pattern=r"^S[1-9]\d*$")
    source_record_id: str = Field(..., min_length=3)
    document_id: str = Field(..., min_length=5)
    chunk_id: str = Field(..., min_length=5)
    document_type: RetrievalDocumentType
    visibility: DocumentVisibility
    similarity: float = Field(..., ge=-1.0, le=1.0)
    content_hash: str = Field(..., min_length=64, max_length=64)
    review_status: ReviewStatus
    title: str = Field(..., min_length=1)
    approved_url: str | None = None
    safe_metadata: dict[str, Any] = Field(default_factory=dict)


class GroundedClaim(BaseModel):
    """Single generated claim attributed to server-assigned source aliases."""

    model_config = ConfigDict(extra="forbid")

    claim_text: str = Field(..., min_length=1, max_length=1000)
    supporting_source_ids: list[str] = Field(default_factory=list, max_length=10)


class InternalGroundedLLMOutput(BaseModel):
    """Trusted structured output schema for internal_assessment."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["grounded", "insufficient_evidence"]
    answer: str = Field(..., min_length=1, max_length=4000)
    claims: list[GroundedClaim] = Field(default_factory=list, max_length=10)
    source_ids: list[str] = Field(default_factory=list, max_length=10)
    insufficient_evidence_reason: str | None = Field(default=None, max_length=500)


class CandidateQuestionLLMOutput(BaseModel):
    """Trusted structured output schema for candidate_question."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["grounded", "insufficient_evidence"]
    prompt_summary: str = Field(..., min_length=1, max_length=2000)
    claims: list[GroundedClaim] = Field(default_factory=list, max_length=10)
    source_ids: list[str] = Field(default_factory=list, max_length=10)
    insufficient_evidence_reason: str | None = Field(default=None, max_length=500)


class CandidateResourceLLMOutput(BaseModel):
    """Trusted structured output schema for candidate_resource (no model-supplied URLs)."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["grounded", "insufficient_evidence"]
    guidance_summary: str = Field(..., min_length=1, max_length=2000)
    recommended_source_ids: list[str] = Field(default_factory=list, max_length=10)
    claims: list[GroundedClaim] = Field(default_factory=list, max_length=10)
    insufficient_evidence_reason: str | None = Field(default=None, max_length=500)


class GroundedContext(BaseModel):
    """Authorized, fingerprinted, token-bounded context passed to PromptRenderer."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    purpose: RAGGenerationPurpose
    context_text: str
    context_fingerprint: str = Field(..., min_length=64, max_length=64)
    estimated_context_tokens: int = Field(..., ge=0)
    included_sources: tuple[GroundingSource, ...]
    dropped_source_ids: tuple[str, ...] = ()
    budget_exhaustion_reason: str | None = None


class GroundingValidationResult(BaseModel):
    """Result of deterministic structural citation & visibility validation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    is_valid: bool
    validated_source_ids: tuple[str, ...] = ()
    invalid_source_ids: tuple[str, ...] = ()
    dropped_source_ids_referenced: tuple[str, ...] = ()
    restricted_source_ids_referenced: tuple[str, ...] = ()
    duplicate_citations_removed: int = Field(default=0, ge=0)
    citation_coverage_note: str = (
        "Structural citation validity only; does not establish semantic entailment or factual truth."
    )
    errors: tuple[str, ...] = ()


class RAGGenerationMetrics(BaseModel):
    """Safe, request-scoped observability metrics for RAG-grounded generation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    execution_mode: Literal["offline_mocked", "live"]
    generation_purpose: RAGGenerationPurpose
    retrieval_latency_ms: float | None = Field(default=None, ge=0.0)
    query_cache_hit: bool = False
    retrieved_source_count: int = Field(default=0, ge=0)
    authorized_source_count: int = Field(default=0, ge=0)
    included_source_count: int = Field(default=0, ge=0)
    dropped_source_count: int = Field(default=0, ge=0)
    estimated_context_tokens: int = Field(default=0, ge=0)
    estimated_complete_request_tokens: int = Field(default=0, ge=0)
    reserved_generation_tokens: int | None = Field(default=None, ge=0)
    actual_provider_tokens: int | None = Field(default=None, ge=0)
    prompt_rendering_latency_ms: float | None = Field(default=None, ge=0.0)
    generation_latency_ms: float | None = Field(default=None, ge=0.0)
    structured_validation_latency_ms: float | None = Field(default=None, ge=0.0)
    grounding_validation_latency_ms: float | None = Field(default=None, ge=0.0)
    end_to_end_latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_id: str | None = None
    prompt_version: str | None = None
    grounding_validation_status: str
    final_generation_status: RAGGenerationStatus


class InternalGroundedGenerationResult(BaseModel):
    """Authorized internal-assessment grounded generation output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    generation_status: RAGGenerationStatus
    purpose: Literal[RAGGenerationPurpose.INTERNAL_ASSESSMENT] = (
        RAGGenerationPurpose.INTERNAL_ASSESSMENT
    )
    generated_content: InternalGroundedLLMOutput | None = None
    validated_source_ids: tuple[str, ...] = ()
    resolved_sources: tuple[GroundingSource, ...] = ()
    grounding_validation: GroundingValidationResult
    metrics: RAGGenerationMetrics
    prompt_id: str | None = None
    prompt_version: str | None = None
    template_fingerprint: str | None = None
    context_fingerprint: str | None = None
    insufficient_evidence_reason: str | None = None


class CandidateSafeResourceAttribution(BaseModel):
    """Approved candidate-safe learning resource attribution (server-resolved URL)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str
    url: str
    skill: str | None = None
    difficulty: str | None = None
    resource_type: str | None = None
    cost: str | None = None


class CandidateSafeGenerationResult(BaseModel):
    """Candidate-safe grounded generation output (never exposes internal assessment data)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    request_id: str
    generation_status: RAGGenerationStatus
    purpose: Literal[
        RAGGenerationPurpose.CANDIDATE_QUESTION,
        RAGGenerationPurpose.CANDIDATE_RESOURCE,
    ]
    candidate_text: str | None = None
    recommended_resources: tuple[CandidateSafeResourceAttribution, ...] = ()
    grounding_validation_passed: bool
    insufficient_evidence_reason: str | None = None
    metrics: RAGGenerationMetrics
    prompt_id: str | None = None
    prompt_version: str | None = None
    context_fingerprint: str | None = None
