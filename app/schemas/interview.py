"""Phase 9 Pydantic schemas and typed exceptions for persistent interview memory."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class InterviewStatus(str, Enum):
    """Lifecycle states for a persisted interview session."""

    CREATED = "created"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    FAILED = "failed"
    QUESTIONS_EXHAUSTED = "questions_exhausted"


class SubmissionProcessingStatus(str, Enum):
    """Processing states for idempotent answer submissions."""

    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"


class SubmissionConflictError(ValueError):
    """Raised when a submission_id is reused with a different payload."""


class StaleQuestionError(ValueError):
    """Raised when a submitted answer targets an inactive or already-scored question."""


class InterviewCompletedError(ValueError):
    """Raised when an answer is submitted to an already-completed interview."""


class InterviewLockTimeoutError(TimeoutError):
    """Raised when a per-interview advisory lock cannot be acquired in time."""


class InterviewRecord(BaseModel):
    """Relational projection of an interview session."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str = Field(..., min_length=1, max_length=128)
    thread_id: str = Field(..., min_length=1, max_length=128)
    job_description: str = Field(..., min_length=1)
    target_role: str | None = None
    seniority: str = Field(..., min_length=1, max_length=64)
    interview_status: InterviewStatus
    planned_rounds: int = Field(..., ge=8)
    completed_scored_rounds: int = Field(default=0, ge=0)
    current_competency_id: str | None = None
    current_difficulty: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None


class InterviewTurnRecord(BaseModel):
    """Relational record of a single candidate answer attempt or scored turn."""

    model_config = ConfigDict(extra="forbid")

    turn_id: UUID
    interview_id: str = Field(..., min_length=1, max_length=128)
    question_id: str = Field(..., min_length=1, max_length=128)
    submission_id: str = Field(..., min_length=1, max_length=128)
    round_number: int = Field(..., ge=1)
    attempt_number: int = Field(default=1, ge=1)
    candidate_answer: str
    answer_input_mode: str = Field(..., min_length=1, max_length=32)
    difficulty: str = Field(..., min_length=1, max_length=16)
    evaluation_score: float | None = Field(default=None, ge=0.0, le=100.0)
    adaptive_decision: str = Field(..., min_length=1, max_length=64)
    candidate_safe_explanation: str
    consumed_scored_round: bool = False
    is_off_topic: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class CompetencyScoreRecord(BaseModel):
    """Aggregated competency score projection for an interview."""

    model_config = ConfigDict(extra="forbid")

    interview_id: str = Field(..., min_length=1, max_length=128)
    competency_id: str = Field(..., min_length=1, max_length=128)
    skill: str = Field(..., min_length=1, max_length=128)
    rounds_assessed: int = Field(default=0, ge=0)
    aggregated_score: float = Field(default=0.0, ge=0.0, le=100.0)
    assessment_evidence: list[dict[str, Any]] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AssessmentReportRecord(BaseModel):
    """Persisted final assessment report projection."""

    model_config = ConfigDict(extra="forbid")

    report_id: UUID
    interview_id: str = Field(..., min_length=1, max_length=128)
    overall_score: float = Field(..., ge=0.0, le=100.0)
    competency_breakdown: list[dict[str, Any]] = Field(default_factory=list)
    strengths: list[dict[str, Any]] = Field(default_factory=list)
    knowledge_gaps: list[dict[str, Any]] = Field(default_factory=list)
    recommended_resources: list[dict[str, Any]] = Field(default_factory=list)
    completion_status: str = Field(..., min_length=1, max_length=64)
    structured_payload: dict[str, Any]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class InterviewSubmissionRecord(BaseModel):
    """Durable idempotency and recovery record for an answer submission."""

    model_config = ConfigDict(extra="forbid")

    submission_id: str = Field(..., min_length=1, max_length=128)
    interview_id: str = Field(..., min_length=1, max_length=128)
    question_id: str = Field(..., min_length=1, max_length=128)
    payload_fingerprint: str = Field(..., min_length=16, max_length=128)
    processing_status: SubmissionProcessingStatus
    candidate_safe_result: dict[str, Any] | None = None
    recovery_metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
