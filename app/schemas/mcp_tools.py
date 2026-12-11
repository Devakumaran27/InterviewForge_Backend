"""Strict Pydantic v2 input and output contracts for the 6 InterviewForge MCP tools."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.core_ai import (
    AnswerAnalysisResult,
    CompetencyPriority,
    ConceptAssessmentStatus,
    KnowledgeGap,
    PerformanceBand,
    RubricEvaluationResult,
)
from app.schemas.question import DifficultyLevel


def _clean_str(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Field must not be blank.")
    return cleaned


class SearchQuestionsInput(BaseModel):
    """Input schema for search_questions MCP tool."""

    model_config = ConfigDict(extra="forbid")

    competency_or_skill: str = Field(..., min_length=1, max_length=100)
    domain: str | None = Field(default=None, max_length=100)
    difficulty: DifficultyLevel | None = None
    target_concept: str | None = Field(default=None, max_length=200)
    excluded_question_ids: list[str] = Field(default_factory=list, max_length=100)
    limit: int = Field(default=5, ge=1, le=10)

    @field_validator("competency_or_skill")
    @classmethod
    def _validate_skill(cls, value: str) -> str:
        return _clean_str(value)


class QuestionCandidateItem(BaseModel):
    """Single retrieved question candidate returned by search_questions."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question_text: str
    competency_or_domain: str
    skill: str
    difficulty: DifficultyLevel
    rubric_id: str | None = None
    similarity: float | None = Field(default=None, ge=-1.0, le=1.0)


class SearchQuestionsOutput(BaseModel):
    """Output schema for search_questions MCP tool."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "empty"]
    questions: list[QuestionCandidateItem] = Field(default_factory=list)
    returned_count: int = Field(..., ge=0)


class GetRubricInput(BaseModel):
    """Input schema for get_rubric MCP tool (internal orchestration only)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=128)
    rubric_id: str | None = Field(default=None, min_length=3, max_length=128)

    @field_validator("question_id")
    @classmethod
    def _validate_qid(cls, value: str) -> str:
        return _clean_str(value)


class RubricCriterionProjection(BaseModel):
    """Validated criterion projection inside GetRubricOutput."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    concept: str
    max_score: int = Field(..., ge=1, le=100)
    scoring_guidance: str
    partial_credit_rules: str


class GetRubricOutput(BaseModel):
    """Output schema for get_rubric MCP tool."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["found", "not_found", "mismatch"]
    rubric_id: str | None = None
    question_id: str
    criteria: list[RubricCriterionProjection] = Field(default_factory=list)
    maximum_score: int | None = Field(default=None, ge=1)
    error_message: str | None = None


class CriterionScoreInput(BaseModel):
    """Single validated criterion assessment input for calculate_score."""

    model_config = ConfigDict(extra="forbid")

    criterion_id: str = Field(..., min_length=1, max_length=64)
    concept: str = Field(..., min_length=1, max_length=200)
    awarded_score: float = Field(..., ge=0.0, le=100.0)
    assessment_status: ConceptAssessmentStatus
    evidence: str | None = Field(default=None, max_length=1000)
    feedback: str = Field(..., min_length=3, max_length=800)


class CalculateScoreInput(BaseModel):
    """Input schema for calculate_score MCP tool (internal orchestration only)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str = Field(..., min_length=1, max_length=128)
    rubric_id: str = Field(..., min_length=3, max_length=128)
    criterion_assessments: list[CriterionScoreInput] = Field(..., min_length=1, max_length=20)


class CalculateScoreOutput(BaseModel):
    """Output schema for calculate_score MCP tool."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    rubric_id: str
    raw_score: float = Field(..., ge=0.0)
    maximum_score: float = Field(..., gt=0.0)
    normalized_score: float = Field(..., ge=0.0, le=100.0)
    performance_band: PerformanceBand
    evaluation_status: Literal["completed"]


class CheckDuplicateQuestionInput(BaseModel):
    """Input schema for check_duplicate_question MCP tool."""

    model_config = ConfigDict(extra="forbid")

    question_id: str | None = Field(default=None, max_length=128)
    question_text: str = Field(..., min_length=1, max_length=2000)
    asked_question_ids: list[str] = Field(default_factory=list, max_length=200)
    previous_question_texts: list[str] = Field(default_factory=list, max_length=200)


class CheckDuplicateQuestionOutput(BaseModel):
    """Output schema for check_duplicate_question MCP tool."""

    model_config = ConfigDict(extra="forbid")

    is_duplicate: bool
    reason_code: Literal[
        "unique_question",
        "duplicate_question_id",
        "duplicate_normalized_text",
        "blank_question_text",
    ]
    matched_question_id: str | None = None


class AnalyzeSkillGapInput(BaseModel):
    """Input schema for analyze_skill_gap MCP tool (internal orchestration only)."""

    model_config = ConfigDict(extra="forbid")

    analysis: AnswerAnalysisResult
    evaluation: RubricEvaluationResult
    competency_priority: CompetencyPriority = "required"


class AnalyzeSkillGapOutput(BaseModel):
    """Output schema for analyze_skill_gap MCP tool."""

    model_config = ConfigDict(extra="forbid")

    competency_id: str
    demonstrated_concepts: list[str] = Field(default_factory=list)
    knowledge_gaps: list[KnowledgeGap] = Field(default_factory=list)
    priority_gap: KnowledgeGap | None = None
    severity: Literal["low", "medium", "high"] | None = None
    recommended_focus: str | None = None
    observation_scope: str


class RecommendResourcesInput(BaseModel):
    """Input schema for recommend_resources MCP tool (candidate-safe)."""

    model_config = ConfigDict(extra="forbid")

    competency_or_skill: str = Field(..., min_length=1, max_length=100)
    target_concepts: list[str] = Field(default_factory=list, max_length=10)
    difficulty: DifficultyLevel | None = None
    limit: int = Field(default=3, ge=1, le=5)

    @field_validator("competency_or_skill")
    @classmethod
    def _validate_skill(cls, value: str) -> str:
        return _clean_str(value)


class ResourceRecommendationItem(BaseModel):
    """Candidate-safe learning resource item."""

    model_config = ConfigDict(extra="forbid")

    resource_id: str
    title: str
    skill_or_domain: str
    resource_type: str
    url: str | None = None
    recommendation_reason: str


class RecommendResourcesOutput(BaseModel):
    """Output schema for recommend_resources MCP tool."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["completed", "empty"]
    resources: list[ResourceRecommendationItem] = Field(default_factory=list)
    returned_count: int = Field(..., ge=0)
