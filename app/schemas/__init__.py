"""Pydantic dataset schemas for InterviewForge AI."""

from app.schemas.evaluation import EvaluationTestRecord, ScoreRange
from app.schemas.job_description import JobDescriptionRecord, SeniorityLevel
from app.schemas.question import (
    DifficultyLevel,
    QuestionRecord,
    SourceMetadata,
    SUPPORTED_DOMAINS,
    SUPPORTED_ROLES,
)
from app.schemas.resource import LearningResourceRecord
from app.schemas.rubric import RubricCriterion, RubricRecord

__all__ = [
    "DifficultyLevel",
    "EvaluationTestRecord",
    "JobDescriptionRecord",
    "LearningResourceRecord",
    "QuestionRecord",
    "RubricCriterion",
    "RubricRecord",
    "ScoreRange",
    "SeniorityLevel",
    "SourceMetadata",
    "SUPPORTED_DOMAINS",
    "SUPPORTED_ROLES",
]
