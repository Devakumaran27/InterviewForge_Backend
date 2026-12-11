"""Phase 8.2 Serializable LangGraph InterviewState and Final Assessment contracts."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field


class CompetencyScoreSummary(BaseModel):
    """Per-competency score summary in the final interview assessment."""

    model_config = ConfigDict(extra="forbid")

    competency_id: str
    skill: str
    rounds_assessed: int = Field(..., ge=0)
    average_score: float | None = Field(default=None, ge=0.0, le=100.0)
    assessed: bool


class FinalInterviewAssessment(BaseModel):
    """Structured final assessment produced at interview completion or exhaustion."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str
    overall_score: float = Field(..., ge=0.0, le=100.0)
    competency_scores: list[CompetencyScoreSummary] = Field(default_factory=list)
    unassessed_competencies: list[str] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    knowledge_gaps: list[dict[str, Any]] = Field(default_factory=list)
    recommended_resources: list[dict[str, Any]] = Field(default_factory=list)
    valid_scored_rounds: int = Field(..., ge=0)
    planned_rounds: int = Field(..., ge=8)
    completion_status: Literal["completed", "questions_exhausted"]


class InterviewState(TypedDict, total=False):
    """JSON-serializable LangGraph state for the adaptive interview workflow."""

    interview_id: str
    job_description: str
    target_role: str | None
    seniority: str
    jd_analysis: dict[str, Any] | None
    competency_profile: dict[str, Any] | None
    competencies: list[dict[str, Any]]
    current_competency_id: str
    current_skill: str
    current_difficulty: str
    current_question: dict[str, Any] | None
    candidate_question: dict[str, Any] | None
    current_rubric: dict[str, Any] | None
    candidate_answer: dict[str, Any] | None
    current_round: int
    total_rounds: int
    conversation_history: list[dict[str, Any]]
    asked_question_ids: list[str]
    previous_question_texts: list[str]
    competency_scores: dict[str, list[float]]
    competency_history: list[dict[str, Any]]
    answer_analysis: dict[str, Any] | None
    off_topic_result: dict[str, Any] | None
    rubric_evaluation: dict[str, Any] | None
    knowledge_gaps: dict[str, Any] | None
    all_knowledge_gaps: list[dict[str, Any]]
    adaptive_decision: dict[str, Any] | None
    next_action: str | None
    follow_up_reason: str | None
    decision_explanation: dict[str, Any] | None
    redirect_message: str | None
    is_completed: bool
    completion_status: str
    final_report: dict[str, Any] | None
