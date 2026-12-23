"""Phase 10 FastAPI request/response schemas with candidate-safe projections."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.core_ai import AnswerInputMode
from app.schemas.interview import InterviewStatus
from app.schemas.job_description import SeniorityLevel


class APIErrorResponse(BaseModel):
    """Consistent sanitized HTTP error response."""

    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    request_id: str
    retryable: bool = False


class CreateInterviewRequest(BaseModel):
    """Request payload for POST /interviews."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "job_description": "Seeking a Python and pgvector Generative AI Engineer.",
                "target_role": "Generative AI Engineer",
                "seniority": "mid",
                "planned_rounds": 8,
                "idempotency_key": "n8n-form-req-001",
            }
        },
    )

    job_description: str = Field(..., min_length=20, max_length=12000)
    target_role: str | None = Field(default=None, max_length=160)
    seniority: SeniorityLevel = "mid"
    planned_rounds: int = Field(default=8, ge=8, le=30)
    idempotency_key: str | None = Field(default=None, min_length=4, max_length=128)
    candidate_email: str | None = Field(default=None, min_length=3, max_length=320)
    manager_email: str | None = Field(default=None, min_length=3, max_length=320)

    @field_validator("job_description")
    @classmethod
    def validate_non_blank_jd(cls, value: str) -> str:
        stripped = value.strip()
        if len(stripped) < 20:
            raise ValueError("job_description must contain at least 20 non-whitespace characters.")
        return stripped


class CreateInterviewResponse(BaseModel):
    """Candidate-safe response for POST /interviews."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "interview_id": "int_1234567890abcdef",
                "interview_status": "created",
                "target_role": "Generative AI Engineer",
                "seniority": "mid",
                "planned_rounds": 8,
                "access_token": "<interview-bound-token>",
                "token_expires_in_seconds": 7200,
                "created_at": "2026-12-11T11:00:00Z",
            }
        },
    )

    interview_id: str
    interview_status: InterviewStatus
    target_role: str | None = None
    seniority: SeniorityLevel
    planned_rounds: int
    access_token: str | None = None
    token_expires_in_seconds: int | None = None
    ownership_managed: bool = False
    invitation_id: UUID | None = None
    invitation_token: str | None = None
    invitation_expires_at: datetime | None = None
    created_at: datetime


class CandidateQuestionPayload(BaseModel):
    """Candidate-safe question view (no reference answers or rubrics)."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question_text: str
    difficulty: str
    round_number: int


class StartInterviewResponse(BaseModel):
    """Response for POST /interviews/{interview_id}/start."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "interview_id": "int_1234567890abcdef",
                "interview_status": "in_progress",
                "current_question": {
                    "question_id": "q_demo_1",
                    "question_text": "Explain how cosine similarity works in pgvector.",
                    "difficulty": "medium",
                    "round_number": 1,
                },
                "current_round": 0,
                "planned_rounds": 8,
                "candidate_safe_explanation": None,
            }
        },
    )

    interview_id: str
    interview_status: InterviewStatus
    current_question: CandidateQuestionPayload | None = None
    current_round: int
    planned_rounds: int
    candidate_safe_explanation: str | None = None


class SubmitAnswerRequest(BaseModel):
    """Request payload for POST /interviews/{interview_id}/answer."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "question_id": "q_demo_1",
                "submission_id": "sub_round_1_attempt_1",
                "candidate_answer": "Cosine similarity measures the angle between normalized vectors.",
                "input_mode": "text_to_text",
                "is_finalized": True,
                "was_manual_completion": False,
            }
        },
    )

    question_id: str = Field(..., min_length=1, max_length=128)
    submission_id: str = Field(..., min_length=4, max_length=128)
    candidate_answer: str = Field(..., min_length=1, max_length=12000)
    input_mode: AnswerInputMode = AnswerInputMode.TEXT
    is_finalized: bool = True
    was_manual_completion: bool = False

    @field_validator("is_finalized")
    @classmethod
    def require_finalized_transcript(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Only finalized answers or transcripts may be submitted.")
        return value


class SubmitAnswerResponse(BaseModel):
    """Candidate-safe response for POST /interviews/{interview_id}/answer."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "interview_id": "int_1234567890abcdef",
                "submission_id": "sub_round_1_attempt_1",
                "interview_status": "in_progress",
                "consumed_scored_round": True,
                "completed_scored_rounds": 1,
                "planned_rounds": 8,
                "candidate_safe_feedback": "Clear explanation of core concepts.",
                "adaptive_decision_explanation": "Moving to a more advanced follow-up.",
                "next_question": {
                    "question_id": "q_demo_2",
                    "question_text": "Compare HNSW and IVFFlat indexes in pgvector.",
                    "difficulty": "hard",
                    "round_number": 2,
                },
                "is_completed": False,
            }
        },
    )

    interview_id: str
    submission_id: str
    interview_status: InterviewStatus
    consumed_scored_round: bool
    completed_scored_rounds: int
    planned_rounds: int
    candidate_safe_feedback: str
    adaptive_decision_explanation: str
    next_question: CandidateQuestionPayload | None = None
    is_completed: bool


class CandidateTurnProjection(BaseModel):
    """Candidate-safe turn history item."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    round_number: int
    difficulty: str
    consumed_scored_round: bool
    is_off_topic: bool
    candidate_safe_explanation: str


class InterviewStatusResponse(BaseModel):
    """Response for GET /interviews/{interview_id}."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str
    target_role: str | None = None
    interview_status: InterviewStatus
    current_question: CandidateQuestionPayload | None = None
    current_difficulty: str | None = None
    completed_scored_rounds: int
    planned_rounds: int
    conversation_history: list[CandidateTurnProjection] = Field(default_factory=list)
    is_completed: bool
    report_available: bool


class InterviewReportResponse(BaseModel):
    """Candidate-safe response for GET /interviews/{interview_id}/report."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str
    target_role: str | None = None
    overall_score: float
    competency_breakdown: list[dict[str, Any]] = Field(default_factory=list)
    strengths: list[dict[str, Any]] = Field(default_factory=list)
    knowledge_gaps: list[dict[str, Any]] = Field(default_factory=list)
    recommended_resources: list[dict[str, Any]] = Field(default_factory=list)
    completed_scored_rounds: int
    completion_status: str
