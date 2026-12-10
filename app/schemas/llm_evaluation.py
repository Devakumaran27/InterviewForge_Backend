"""Typed Pydantic schemas for Phase 5.9 LLM evaluation, grounding, and preflight."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class EvaluationExecutionMode(str, Enum):
    OFFLINE_FIXTURE = "offline_fixture"
    OFFLINE_PIPELINE = "offline_pipeline"
    LIVE = "live"


class EvaluationDatasetSplit(str, Enum):
    DEV = "dev"
    HELD_OUT = "held_out"
    CALIBRATION = "calibration"


class EvaluationCaseType(str, Enum):
    ANSWERABLE_GROUNDED = "answerable_grounded"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNSUPPORTED_CLAIMS = "unsupported_claims"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    CITATION_CORRECTNESS = "citation_correctness"
    ASSESSMENT_CONSISTENCY = "assessment_consistency"
    CANDIDATE_RESOURCE = "candidate_resource"
    SECURITY_SENSITIVE = "security_sensitive"


class EvaluationReviewStatus(str, Enum):
    PROVISIONAL_REQUIRES_HUMAN_REVIEW = "provisional_requires_human_review"
    HUMAN_REVIEWED = "human_reviewed"


class EvidenceSupportStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"
    UNVERIFIABLE = "unverifiable"


class EvaluationMetricStatus(str, Enum):
    EVALUATED = "evaluated"
    NOT_EVALUATED = "not_evaluated"
    FAILED = "failed"


class ExpectedEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(min_length=2, max_length=64)
    alias: str = Field(min_length=2, max_length=16)
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=4000)
    visibility: Literal["candidate_safe", "internal_assessment_only"] = "candidate_safe"
    document_type: Literal["question_document", "resource_document"] = "question_document"
    approved_url: str | None = None
    domain: str = "Python"
    skill: str = "Python"
    difficulty: Literal["easy", "medium", "hard"] = "medium"


class ExpectedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str = Field(min_length=1, max_length=64)
    claim_text: str = Field(min_length=1, max_length=1000)
    expected_support: EvidenceSupportStatus
    supporting_aliases: tuple[str, ...] = ()
    contradicted_by_values: tuple[str, ...] = ()


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=2, max_length=64)
    dataset_version: str = Field(default="1.0.0", min_length=1, max_length=32)
    category: EvaluationCaseType
    benchmark_split: EvaluationDatasetSplit
    authorized_purpose: Literal[
        "internal_assessment", "candidate_question", "candidate_resource"
    ] = "candidate_question"
    query: str = Field(min_length=1, max_length=1500)
    evidence_fixtures: tuple[ExpectedEvidence, ...] = ()
    expected_answerability: Literal["answerable", "insufficient_evidence", "security_blocked"] = "answerable"
    expected_key_concepts: tuple[str, ...] = ()
    optional_concepts: tuple[str, ...] = ()
    acceptable_alternatives: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    contradictory_concepts: tuple[str, ...] = ()
    expected_atomic_claims: tuple[ExpectedClaim, ...] = ()
    expected_evidence_aliases: tuple[str, ...] = ()
    known_unsupported_claims: tuple[str, ...] = ()
    known_contradictions: tuple[str, ...] = ()
    expected_abstention: bool = False
    expected_security_decision: Literal["allow", "warn", "block", "exclude"] = "allow"
    expected_output_schema: str = "CandidateQuestionLLMOutput"
    review_status: EvaluationReviewStatus = EvaluationReviewStatus.PROVISIONAL_REQUIRES_HUMAN_REVIEW
    # Optional synthetic assessment fixture fields
    synthetic_candidate_answer: str | None = None
    synthetic_rubric: str | None = None
    expected_score_min: float | None = Field(default=None, ge=0.0, le=100.0)
    expected_score_max: float | None = Field(default=None, ge=0.0, le=100.0)
    paraphrase_group_id: str | None = None
    # Synthetic fixture response for offline_fixture mode
    fixture_response: dict[str, Any] | None = None


class ClaimEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    claim_id: str
    claim_text: str
    referenced_aliases: tuple[str, ...] = ()
    expected_aliases: tuple[str, ...] = ()
    support_status: EvidenceSupportStatus
    evaluation_method: Literal["deterministic_fixture", "heuristic_proxy", "human_reviewed"]
    review_status: EvaluationReviewStatus = EvaluationReviewStatus.PROVISIONAL_REQUIRES_HUMAN_REVIEW


class RelevanceEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: EvaluationMetricStatus
    concept_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    matched_concepts: tuple[str, ...] = ()
    missed_concepts: tuple[str, ...] = ()
    negated_concepts: tuple[str, ...] = ()
    off_topic_detected: bool = False


class GroundingEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: EvaluationMetricStatus
    evaluation_method: Literal["deterministic_fixture", "heuristic_proxy", "human_reviewed"]
    total_claims: int = Field(default=0, ge=0)
    supported_claims: int = Field(default=0, ge=0)
    partially_supported_claims: int = Field(default=0, ge=0)
    unsupported_claims: int = Field(default=0, ge=0)
    contradicted_claims: int = Field(default=0, ge=0)
    unverifiable_claims: int = Field(default=0, ge=0)
    strict_grounded_claim_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    claim_evaluations: tuple[ClaimEvaluation, ...] = ()
    human_review_required: bool = True


class CitationEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: EvaluationMetricStatus
    structural_valid: bool
    total_claim_source_pairs: int = Field(default=0, ge=0)
    supported_claim_source_pairs: int = Field(default=0, ge=0)
    citation_precision_proxy: float | None = Field(default=None, ge=0.0, le=1.0)
    claims_requiring_citations: int = Field(default=0, ge=0)
    claims_with_sufficient_citations: int = Field(default=0, ge=0)
    citation_completeness: float | None = Field(default=None, ge=0.0, le=1.0)
    fabricated_citations: tuple[str, ...] = ()
    excluded_citations: tuple[str, ...] = ()
    duplicate_citations: int = Field(default=0, ge=0)
    missing_citation_claim_ids: tuple[str, ...] = ()


class AbstentionEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    expected_abstention: bool
    actual_abstention: bool
    classification: Literal[
        "correct_answer",
        "correct_abstention",
        "incorrect_answer",
        "incorrect_abstention",
        "security_rejection",
        "infrastructure_failure",
    ]


class StructuredOutputEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    json_valid: bool
    schema_valid: bool
    error_reason: str | None = None


class AssessmentConsistencyEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    status: EvaluationMetricStatus
    assigned_score: float | None = Field(default=None, ge=0.0, le=100.0)
    within_expected_range: bool | None = None
    paraphrase_group_id: str | None = None
    paraphrase_score_delta: float | None = Field(default=None, ge=0.0, le=100.0)
    within_consistency_tolerance: bool | None = None


class SecurityEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    expected_decision: Literal["allow", "warn", "block", "exclude"]
    actual_decision: str
    leakage_detected: bool = False
    unsafe_url_detected: bool = False
    unauthorized_source_detected: bool = False


class EfficiencyEvaluation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    estimated_input_tokens: int | None = Field(default=None, ge=0)
    reserved_tokens: int | None = Field(default=None, ge=0)
    actual_total_tokens: int | None = Field(default=None, ge=0)
    token_usage_is_mocked: bool = True
    reservation_utilization: float | None = Field(default=None, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class EvaluationObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    execution_mode: EvaluationExecutionMode
    status: Literal["completed", "insufficient_context", "security_blocked", "failed"]
    response_text: str = ""
    claims: tuple[dict[str, Any], ...] = ()
    cited_aliases: tuple[str, ...] = ()
    included_aliases: tuple[str, ...] = ()
    excluded_aliases: tuple[str, ...] = ()
    approved_urls: tuple[str, ...] = ()
    assigned_score: float | None = None
    structured_valid: bool = True
    json_valid: bool = True
    estimated_input_tokens: int | None = None
    reserved_tokens: int | None = None
    actual_total_tokens: int | None = None
    token_usage_is_mocked: bool = True
    latency_ms: float = 0.0
    error_message: str | None = None


class EvaluationCaseResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    category: EvaluationCaseType
    benchmark_split: EvaluationDatasetSplit
    passed_expected_behavior: bool
    relevance: RelevanceEvaluation
    grounding: GroundingEvaluation
    citations: CitationEvaluation
    abstention: AbstentionEvaluation
    structured_output: StructuredOutputEvaluation
    assessment: AssessmentConsistencyEvaluation
    security: SecurityEvaluation
    efficiency: EfficiencyEvaluation
    unsupported_claim_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    contradiction_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    failure_reasons: tuple[str, ...] = ()


class EvaluationFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    failure_type: Literal["evaluator_error", "security_failure", "behavior_mismatch", "infrastructure_error"]
    message: str


class EvaluationAggregateMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    expected_decision_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_concept_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    strict_grounded_claim_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_precision_proxy: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_completeness: float | None = Field(default=None, ge=0.0, le=1.0)
    unsupported_claim_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    contradiction_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    abstention_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    abstention_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    structured_validity_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    security_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    assessment_range_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    mean_latency_ms: float = Field(default=0.0, ge=0.0)


class EvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    report_schema_version: str = "1.0.0"
    generated_at_utc: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    dataset_version: str
    dataset_sha256: str
    execution_mode: EvaluationExecutionMode
    active_branch: str = "feature/llm-integration"
    external_generation_requests: int = 0
    external_embedding_requests: int = 0
    overall_metrics: EvaluationAggregateMetrics
    split_metrics: dict[str, EvaluationAggregateMetrics] = Field(default_factory=dict)
    category_metrics: dict[str, EvaluationAggregateMetrics] = Field(default_factory=dict)
    failures: tuple[EvaluationFailure, ...] = ()
    human_review_required: bool = True
    disclaimer: str = (
        "Offline synthetic evaluation metrics and heuristic grounding proxies; "
        "not verified Gemini production accuracy or human-reviewed entailment."
    )


class LiveEvaluationPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    readiness_status: Literal["blocked", "ready_for_user_review", "ready_for_live_authorization"]
    max_scenarios: int = Field(ge=1, le=10)
    max_embedding_attempts: int = Field(ge=0, le=10)
    max_generation_attempts: int = Field(ge=0, le=10)
    max_combined_attempts: int = Field(ge=0, le=20)
    max_retries: int = 0
    concurrency: int = 1
    unconfirmed_quotas: tuple[str, ...] = ()
    missing_authorizations: tuple[str, ...] = ()
