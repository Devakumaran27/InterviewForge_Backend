"""Strict Phase 6 Core AI and unified multimodal answer schemas."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.question import DifficultyLevel
from app.schemas.rubric import RubricRecord

SeniorityOrUnknown = Literal["easy", "medium", "hard", "unknown"]
CompetencyPriority = Literal["required", "preferred"]
QuestionGenerationMethod = Literal["retrieval_selected", "llm_reformulated", "exhausted"]


class AnswerInputMode(StrEnum):
    """Supported candidate answer input modalities (finalized text only)."""

    TEXT = "text_to_text"
    VOICE_TO_TEXT = "voice_to_text"
    VOICE_TO_VOICE = "voice_to_voice"


class UnifiedCandidateAnswer(BaseModel):
    """Unified finalized candidate answer contract across text and Phase 13A speech modes.

    Audio metadata, accent, pitch, and inferred emotion fields are explicitly excluded
    and rejected by ``extra="forbid"``. Partial transcripts are rejected by
    ``is_finalized=True`` enforcement.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(..., min_length=1, max_length=128)
    question_id: str = Field(..., min_length=1, max_length=128)
    input_mode: AnswerInputMode
    final_transcript_text: str = Field(..., min_length=1, max_length=20000)
    is_finalized: bool = True
    was_manual_completion: bool = False

    @field_validator("session_id", "question_id", "final_transcript_text")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("is_finalized")
    @classmethod
    def _require_finalized(cls, value: bool) -> bool:
        if not value:
            raise ValueError(
                "Partial transcripts cannot enter final evaluation; is_finalized must be True."
            )
        return value


class ExperienceRequirement(BaseModel):
    """Structured years-of-experience bounds extracted from a job description."""

    model_config = ConfigDict(extra="forbid")

    min_years: int | None = Field(default=None, ge=0, le=50)
    max_years: int | None = Field(default=None, ge=0, le=50)
    raw_text: str | None = Field(default=None, max_length=200)

    @field_validator("raw_text")
    @classmethod
    def _normalize_raw_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _validate_range(self) -> ExperienceRequirement:
        if (
            self.min_years is not None
            and self.max_years is not None
            and self.min_years > self.max_years
        ):
            raise ValueError("min_years cannot exceed max_years.")
        return self


class JobDescriptionAnalysisRequest(BaseModel):
    """Input contract for JobDescriptionAnalyzer."""

    model_config = ConfigDict(extra="forbid")

    raw_jd_text: str = Field(..., min_length=10, max_length=15000)
    target_role: str | None = Field(default=None, max_length=100)

    @field_validator("raw_jd_text")
    @classmethod
    def _validate_raw_jd_text(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("raw_jd_text must contain at least 10 non-whitespace characters.")
        return cleaned

    @field_validator("target_role")
    @classmethod
    def _normalize_target_role(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


def _dedupe_strings(items: list[str]) -> list[str]:
    seen: set[str] = set()
    cleaned_list: list[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            cleaned_list.append(cleaned)
    return cleaned_list


class JobDescriptionAnalysisResult(BaseModel):
    """Structured output contract for JobDescriptionAnalyzer.

    ``domain_weights`` is optional and deferred to Phase 6.3 (CompetencyExtractor)
    for final competency weighting.
    """

    model_config = ConfigDict(extra="forbid")

    role_title: str = Field(..., min_length=2, max_length=150)
    seniority: SeniorityOrUnknown
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    experience_requirements: ExperienceRequirement = Field(
        default_factory=ExperienceRequirement
    )
    evidence_quotes: list[str] = Field(default_factory=list)
    conflicting_signals: list[str] = Field(default_factory=list)
    domain_weights: dict[str, float] | None = None

    @field_validator("role_title")
    @classmethod
    def _validate_role_title(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("role_title must contain at least 2 non-whitespace characters.")
        return cleaned

    @field_validator(
        "required_skills",
        "preferred_skills",
        "responsibilities",
        "evidence_quotes",
        "conflicting_signals",
    )
    @classmethod
    def _validate_string_lists(cls, value: list[str]) -> list[str]:
        return _dedupe_strings(value)

    @field_validator("domain_weights")
    @classmethod
    def _validate_domain_weights(
        cls, value: dict[str, float] | None
    ) -> dict[str, float] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("domain_weights must not be an empty dict when provided.")
        normalized: dict[str, float] = {}
        for raw_domain, weight in value.items():
            domain = raw_domain.strip()
            if not domain:
                raise ValueError("domain_weights keys must be non-empty strings.")
            if not (0.0 <= weight <= 1.0):
                raise ValueError("domain_weights values must be between 0.0 and 1.0.")
            normalized[domain] = float(weight)
        if sum(normalized.values()) <= 0.0:
            raise ValueError("domain_weights must have a positive total weight.")
        return normalized


class CompetencyExtractionRequest(BaseModel):
    """Input contract for CompetencyExtractor."""

    model_config = ConfigDict(extra="forbid")

    jd_analysis: JobDescriptionAnalysisResult
    target_seniority: SeniorityOrUnknown | None = None
    planned_rounds: int = Field(default=8, ge=1, le=20)


class CompetencyItem(BaseModel):
    """Single normalized, weighted competency derived from a validated JD."""

    model_config = ConfigDict(extra="forbid")

    competency_id: str = Field(..., min_length=2, max_length=80)
    skill: str = Field(..., min_length=1, max_length=100)
    domain: str = Field(..., min_length=1, max_length=100)
    priority: CompetencyPriority
    weight: float = Field(..., gt=0.0, le=1.0)
    evidence: list[str] = Field(default_factory=list)
    initial_difficulty: DifficultyLevel
    knowledge_base_supported: bool = True

    @field_validator("competency_id", "skill", "domain")
    @classmethod
    def _strip_id_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("evidence")
    @classmethod
    def _dedupe_evidence(cls, value: list[str]) -> list[str]:
        return _dedupe_strings(value)


class CompetencyProfile(BaseModel):
    """Structured competency profile driving question selection and scoring."""

    model_config = ConfigDict(extra="forbid")

    job_title: str = Field(..., min_length=2, max_length=150)
    seniority: SeniorityOrUnknown
    competencies: list[CompetencyItem] = Field(..., min_length=1)
    total_weight: float = Field(..., gt=0.0, le=1.0005)
    unsupported_skills: list[str] = Field(default_factory=list)
    coverage_warnings: list[str] = Field(default_factory=list)

    @field_validator("unsupported_skills", "coverage_warnings")
    @classmethod
    def _dedupe_lists(cls, value: list[str]) -> list[str]:
        return _dedupe_strings(value)

    @model_validator(mode="after")
    def _validate_profile_invariants(self) -> CompetencyProfile:
        seen_ids: set[str] = set()
        seen_skills: set[str] = set()
        weight_sum = 0.0
        for item in self.competencies:
            cid = item.competency_id.lower()
            if cid in seen_ids:
                raise ValueError(f"Duplicate competency_id: {item.competency_id}")
            seen_ids.add(cid)

            skill_key = item.skill.lower()
            if skill_key in seen_skills:
                raise ValueError(f"Duplicate normalized skill: {item.skill}")
            seen_skills.add(skill_key)
            weight_sum += item.weight

        if abs(weight_sum - 1.0) > 1e-4:
            raise ValueError(f"Competency weights must sum to 1.0 (got {weight_sum:.6f}).")
        if abs(self.total_weight - weight_sum) > 1e-4:
            raise ValueError("total_weight must match sum of competency weights.")
        return self


class QuestionGenerationRequest(BaseModel):
    """Input contract for InterviewQuestionGenerator."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str = Field(..., min_length=1, max_length=128)
    competency_id: str = Field(..., min_length=2, max_length=80)
    skill: str = Field(..., min_length=1, max_length=100)
    domain: str = Field(..., min_length=1, max_length=100)
    seniority: SeniorityOrUnknown
    difficulty: DifficultyLevel
    round_number: int = Field(..., ge=1, le=30)
    asked_question_ids: list[str] = Field(default_factory=list)
    previous_question_texts: list[str] = Field(default_factory=list)
    knowledge_gap: str | None = Field(default=None, max_length=500)
    use_llm_formulation: bool = False

    @field_validator("interview_id", "competency_id", "skill", "domain")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank.")
        return cleaned

    @field_validator("knowledge_gap")
    @classmethod
    def _strip_optional_gap(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None

    @field_validator("asked_question_ids", "previous_question_texts")
    @classmethod
    def _dedupe_history(cls, value: list[str]) -> list[str]:
        return _dedupe_strings(value)


class LLMQuestionFormulationOutput(BaseModel):
    """Strict structured output schema for core_ai.question_generation."""

    model_config = ConfigDict(extra="forbid")

    question_text: str = Field(..., min_length=10, max_length=1000)
    preserves_original_scope: bool
    target_concepts: list[str] = Field(default_factory=list)

    @field_validator("question_text")
    @classmethod
    def _clean_question_text(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if len(cleaned) < 10:
            raise ValueError("question_text must contain at least 10 characters.")
        return cleaned

    @field_validator("target_concepts")
    @classmethod
    def _clean_concepts(cls, value: list[str]) -> list[str]:
        return _dedupe_strings(value)


class CandidateQuestion(BaseModel):
    """Candidate-safe question projection (never exposes reference answers or rubrics)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=128)
    competency_id: str = Field(..., min_length=2, max_length=80)
    skill: str = Field(..., min_length=1, max_length=100)
    question_text: str = Field(..., min_length=1, max_length=2000)
    difficulty: DifficultyLevel
    round_number: int = Field(..., ge=1, le=30)


class InternalGeneratedQuestion(BaseModel):
    """Internal assessment question contract with rubric & reference linkage."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=128)
    source_question_id: str | None = Field(default=None, max_length=128)
    competency_id: str = Field(..., min_length=2, max_length=80)
    skill: str = Field(..., min_length=1, max_length=100)
    question_text: str = Field(..., min_length=1, max_length=2000)
    difficulty: DifficultyLevel
    question_type: str = Field(default="technical", min_length=2, max_length=50)
    reference_answer: str | None = None
    expected_concepts: list[str] = Field(default_factory=list)
    rubric_id: str | None = Field(default=None, max_length=128)
    source_ids: list[str] = Field(default_factory=list)
    generation_method: QuestionGenerationMethod
    fallback_reason: str | None = Field(default=None, max_length=500)

    def to_candidate_question(self, round_number: int) -> CandidateQuestion:
        """Project into a strictly candidate-safe payload."""
        return CandidateQuestion(
            question_id=self.question_id,
            competency_id=self.competency_id,
            skill=self.skill,
            question_text=self.question_text,
            difficulty=self.difficulty,
            round_number=round_number,
        )


ConceptAssessmentStatus = Literal["correct", "partial", "incorrect", "missing"]
AnswerRelevanceStatus = Literal[
    "relevant",
    "partially_relevant",
    "off_topic",
    "empty_or_invalid",
    "explicit_unknown",
]
AnalysisExecutionStatus = Literal["completed", "invalid_input", "blocked_security", "failed"]
PerformanceBand = Literal["strong", "moderate", "weak"]
RubricEvaluationStatus = Literal["completed", "unresolved", "invalid_rubric", "failed"]
KnowledgeGapType = Literal["missing_knowledge", "partial_understanding", "misconception"]
KnowledgeGapSeverity = Literal["low", "medium", "high"]
AdaptiveNextAction = Literal[
    "increase_difficulty",
    "maintain_difficulty",
    "decrease_difficulty",
    "probe_knowledge_gap",
    "switch_competency",
    "complete_interview",
]


class ExpectedConceptSpec(BaseModel):
    """Expected technical concept derived from question/rubric for answer analysis."""

    model_config = ConfigDict(extra="forbid")

    concept_id: str = Field(..., min_length=1, max_length=64)
    concept_name: str = Field(..., min_length=1, max_length=200)
    required: bool = True


class AnswerAnalysisRequest(BaseModel):
    """Input contract for CandidateAnswerAnalyzer (Phase 6.5)."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str = Field(..., min_length=1, max_length=128)
    round_number: int = Field(..., ge=1, le=30)
    internal_question: InternalGeneratedQuestion
    candidate_answer: UnifiedCandidateAnswer
    selected_competency: CompetencyItem
    rubric: RubricRecord | None = None

    @field_validator("interview_id")
    @classmethod
    def _strip_interview_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("interview_id must not be blank.")
        return cleaned

    @model_validator(mode="after")
    def _validate_question_alignment(self) -> AnswerAnalysisRequest:
        if self.candidate_answer.question_id != self.internal_question.question_id:
            raise ValueError(
                "candidate_answer.question_id must match internal_question.question_id."
            )
        return self


class ConceptAssessment(BaseModel):
    """Semantic assessment of a single expected technical concept."""

    model_config = ConfigDict(extra="forbid")

    concept_id: str = Field(..., min_length=1, max_length=64)
    concept_name: str = Field(..., min_length=1, max_length=200)
    status: ConceptAssessmentStatus
    evidence_quote: str | None = Field(default=None, max_length=1000)
    explanation: str = Field(..., min_length=3, max_length=800)

    @field_validator("evidence_quote")
    @classmethod
    def _normalize_quote(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class LLMAnswerAnalysisOutput(BaseModel):
    """Strict structured output contract for core_ai.answer_analysis."""

    model_config = ConfigDict(extra="forbid")

    concept_assessments: list[ConceptAssessment] = Field(..., min_length=1)
    strengths: list[str] = Field(default_factory=list)
    misconceptions: list[str] = Field(default_factory=list)
    missing_concepts: list[str] = Field(default_factory=list)
    answer_relevance: AnswerRelevanceStatus
    assessment_summary: str = Field(..., min_length=5, max_length=1200)

    @field_validator("strengths", "misconceptions", "missing_concepts")
    @classmethod
    def _dedupe_summary_lists(cls, value: list[str]) -> list[str]:
        return _dedupe_strings(value)


class AnswerAnalysisResult(BaseModel):
    """Validated backend output contract for CandidateAnswerAnalyzer."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=128)
    competency_id: str = Field(..., min_length=2, max_length=80)
    concept_assessments: list[ConceptAssessment] = Field(..., min_length=1)
    strengths: list[str] = Field(default_factory=list)
    misconceptions: list[str] = Field(default_factory=list)
    missing_concepts: list[str] = Field(default_factory=list)
    answer_relevance: AnswerRelevanceStatus
    assessment_summary: str = Field(..., min_length=5, max_length=1200)
    analysis_status: AnalysisExecutionStatus


class CriterionEvaluation(BaseModel):
    """Deterministic score and feedback for a single rubric criterion."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str = Field(..., min_length=1, max_length=64)
    concept: str = Field(..., min_length=1, max_length=200)
    maximum_score: int = Field(..., ge=1, le=100)
    awarded_score: float = Field(..., ge=0.0, le=100.0)
    assessment_status: ConceptAssessmentStatus
    evidence: str | None = Field(default=None, max_length=1000)
    feedback: str = Field(..., min_length=3, max_length=800)

    @model_validator(mode="after")
    def _validate_bounds(self) -> CriterionEvaluation:
        if self.awarded_score > float(self.maximum_score):
            raise ValueError("awarded_score cannot exceed criterion maximum_score.")
        return self


class RubricEvaluationResult(BaseModel):
    """Validated deterministic rubric evaluation output (Phase 6.6)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=128)
    rubric_id: str = Field(..., min_length=3, max_length=128)
    competency_id: str = Field(..., min_length=2, max_length=80)
    criterion_results: list[CriterionEvaluation] = Field(..., min_length=1)
    raw_score: float = Field(..., ge=0.0)
    maximum_score: float = Field(..., gt=0.0)
    normalized_score: float = Field(..., ge=0.0, le=100.0)
    performance_band: PerformanceBand
    strengths: list[str] = Field(default_factory=list)
    improvement_areas: list[str] = Field(default_factory=list)
    evaluation_status: RubricEvaluationStatus

    @model_validator(mode="after")
    def _validate_rubric_invariants(self) -> RubricEvaluationResult:
        seen_ids: set[str] = set()
        for item in self.criterion_results:
            cid = item.criterion_id.strip().lower()
            if cid in seen_ids:
                raise ValueError(f"Duplicate criterion_id: {item.criterion_id}")
            seen_ids.add(cid)
        if self.raw_score > self.maximum_score:
            raise ValueError("raw_score cannot exceed maximum_score.")
        return self


class KnowledgeGap(BaseModel):
    """Single identified technical knowledge gap for a concept."""

    model_config = ConfigDict(extra="forbid")

    competency_id: str = Field(..., min_length=2, max_length=80)
    concept_id: str = Field(..., min_length=1, max_length=64)
    concept_name: str = Field(..., min_length=1, max_length=200)
    gap_type: KnowledgeGapType
    severity: KnowledgeGapSeverity
    supporting_evidence: str = Field(..., min_length=3, max_length=1000)
    improvement_focus: str = Field(..., min_length=3, max_length=500)
    follow_up_recommended: bool = True


class KnowledgeGapAnalysisResult(BaseModel):
    """Structured knowledge-gap analysis output (Phase 6.7)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=128)
    competency_id: str = Field(..., min_length=2, max_length=80)
    demonstrated_concepts: list[str] = Field(default_factory=list)
    knowledge_gaps: list[KnowledgeGap] = Field(default_factory=list)
    priority_gap: KnowledgeGap | None = None
    recommended_focus: str | None = Field(default=None, max_length=500)
    observation_scope: str = Field(default="single_question_observation", max_length=100)


class CompetencyAssessmentRecord(BaseModel):
    """Per-competency historical tracking record for adaptive routing."""

    model_config = ConfigDict(extra="forbid")

    competency_id: str = Field(..., min_length=2, max_length=80)
    rounds_assessed: int = Field(default=0, ge=0, le=50)
    latest_score: float | None = Field(default=None, ge=0.0, le=100.0)
    latest_difficulty: DifficultyLevel | None = None


class AdaptiveDifficultyRequest(BaseModel):
    """Input contract for AdaptiveDifficultyEngine (Phase 6.8)."""

    model_config = ConfigDict(extra="forbid")

    current_competency_id: str = Field(..., min_length=2, max_length=80)
    current_difficulty: DifficultyLevel
    evaluation_result: RubricEvaluationResult
    knowledge_gap_result: KnowledgeGapAnalysisResult
    competency_profile: CompetencyProfile
    completed_scored_rounds: int = Field(..., ge=0, le=50)
    planned_scored_rounds: int = Field(default=8, ge=8, le=30)
    competency_history: list[CompetencyAssessmentRecord] = Field(default_factory=list)
    available_difficulties: list[DifficultyLevel] | None = None
    fallback_reason: str | None = Field(default=None, max_length=300)


class AdaptiveDifficultyDecision(BaseModel):
    """Deterministic adaptive routing decision (Phase 6.8)."""

    model_config = ConfigDict(extra="forbid")

    previous_difficulty: DifficultyLevel
    next_difficulty: DifficultyLevel
    next_action: AdaptiveNextAction
    target_competency_id: str = Field(..., min_length=2, max_length=80)
    target_concept: str | None = Field(default=None, max_length=200)
    reason_code: str = Field(..., min_length=2, max_length=100)
    decision_summary: str = Field(..., min_length=5, max_length=500)
    completed_scored_rounds: int = Field(..., ge=0, le=50)
    fallback_reason: str | None = Field(default=None, max_length=300)


class CandidateSafeEvaluationProjection(BaseModel):
    """Candidate-safe summary of a scored round (omits reference answers & internal rubrics)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    competency_id: str
    normalized_score: float = Field(..., ge=0.0, le=100.0)
    performance_band: PerformanceBand
    strengths: list[str] = Field(default_factory=list)
    improvement_areas: list[str] = Field(default_factory=list)
    next_difficulty: DifficultyLevel
    next_action: AdaptiveNextAction
    decision_summary: str
    completed_scored_rounds: int


class BatchBEvaluationPipelineResult(BaseModel):
    """LangGraph-ready typed output of the complete Batch B evaluation pipeline."""

    model_config = ConfigDict(extra="forbid")

    answer_analysis: AnswerAnalysisResult
    evaluation: RubricEvaluationResult
    knowledge_gaps: KnowledgeGapAnalysisResult
    difficulty_decision: AdaptiveDifficultyDecision
    candidate_safe_summary: CandidateSafeEvaluationProjection
    completed_scored_rounds: int


FollowUpGenerationStatus = Literal["generated", "completed", "exhausted"]
DecisionExplanationType = Literal[
    "adaptive_follow_up",
    "off_topic_redirect",
    "invalid_answer_retry",
    "interview_complete",
    "question_exhausted",
]
InterviewTurnStatus = Literal[
    "scored_and_advanced",
    "redirected_off_topic",
    "invalid_answer_retry",
    "completed",
    "questions_exhausted",
]


class FollowUpGenerationRequest(BaseModel):
    """Input contract for FollowUpQuestionGenerator (Phase 6.9)."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str = Field(..., min_length=1, max_length=128)
    current_question: InternalGeneratedQuestion
    competency_profile: CompetencyProfile
    answer_analysis: AnswerAnalysisResult
    evaluation_result: RubricEvaluationResult
    knowledge_gap_result: KnowledgeGapAnalysisResult
    adaptive_decision: AdaptiveDifficultyDecision
    asked_question_ids: list[str] = Field(default_factory=list)
    previous_question_texts: list[str] = Field(default_factory=list)
    completed_scored_rounds: int = Field(..., ge=0, le=50)
    planned_scored_rounds: int = Field(default=8, ge=8, le=30)
    use_llm_formulation: bool = False

    @field_validator("asked_question_ids", "previous_question_texts")
    @classmethod
    def _dedupe_lists(cls, value: list[str]) -> list[str]:
        return _dedupe_strings(value)


class FollowUpGenerationResult(BaseModel):
    """Output contract for FollowUpQuestionGenerator (Phase 6.9)."""

    model_config = ConfigDict(extra="forbid")

    next_action: AdaptiveNextAction
    next_question: InternalGeneratedQuestion | None = None
    candidate_next_question: CandidateQuestion | None = None
    target_competency_id: str = Field(..., min_length=2, max_length=80)
    target_concept: str | None = Field(default=None, max_length=200)
    next_difficulty: DifficultyLevel
    reason_code: str = Field(..., min_length=2, max_length=100)
    generation_status: FollowUpGenerationStatus
    fallback_reason: str | None = Field(default=None, max_length=500)


class OffTopicDetectionResult(BaseModel):
    """Output contract for OffTopicDetector (Phase 6.10)."""

    model_config = ConfigDict(extra="forbid")

    relevance: AnswerRelevanceStatus
    is_off_topic: bool
    should_redirect: bool
    consumes_scored_round: bool
    reason_code: str = Field(..., min_length=2, max_length=100)
    redirect_message: str | None = Field(default=None, max_length=500)


class DecisionExplanationResult(BaseModel):
    """Candidate-safe explanation of the interview agent's next action (Phase 6.11)."""

    model_config = ConfigDict(extra="forbid")

    decision_type: DecisionExplanationType
    reason_code: str = Field(..., min_length=2, max_length=100)
    explanation: str = Field(..., min_length=5, max_length=500)
    previous_difficulty: DifficultyLevel
    next_difficulty: DifficultyLevel
    target_competency_id: str = Field(..., min_length=2, max_length=80)


class CandidateSafeTurnProjection(BaseModel):
    """Strictly candidate-safe interview turn projection (never exposes rubrics/answers)."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str
    current_question_id: str
    turn_status: InterviewTurnStatus
    consumes_scored_round: bool
    completed_scored_rounds: int
    normalized_score: float | None = Field(default=None, ge=0.0, le=100.0)
    performance_band: PerformanceBand | None = None
    next_question: CandidateQuestion | None = None
    redirect_message: str | None = None
    decision_explanation: DecisionExplanationResult
    is_completed: bool


class InterviewTurnResult(BaseModel):
    """Complete typed output of one Core AI interview evaluation & routing turn (Phase 6.12)."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str
    current_question_id: str
    turn_status: InterviewTurnStatus
    consumes_scored_round: bool
    completed_scored_rounds: int
    answer_analysis: AnswerAnalysisResult
    off_topic_result: OffTopicDetectionResult
    evaluation_result: RubricEvaluationResult | None = None
    knowledge_gap_result: KnowledgeGapAnalysisResult | None = None
    adaptive_decision: AdaptiveDifficultyDecision | None = None
    follow_up_result: FollowUpGenerationResult | None = None
    next_question: InternalGeneratedQuestion | None = None
    redirect_message: str | None = None
    decision_explanation: DecisionExplanationResult
    candidate_projection: CandidateSafeTurnProjection
    is_completed: bool
