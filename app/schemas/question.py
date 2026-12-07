from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.taxonomy import (
    SUPPORTED_DOMAINS,
    SUPPORTED_ROLES,
    normalize_identifier,
    normalize_skill,
)

DifficultyLevel = Literal["easy", "medium", "hard"]


class SourceMetadata(BaseModel):
    """Provenance, licensing, and review metadata for a dataset record."""

    source_name: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=1)
    license: str = Field(..., min_length=1)
    attribution: str = Field(..., min_length=1)
    requires_human_review: bool = False
    review_status: Literal["verified_open_source", "requires_human_review", "reviewed"] = (
        "verified_open_source"
    )
    content_hash: str = Field(..., min_length=64, max_length=64)


class QuestionRecord(BaseModel):
    """Normalized technical interview question schema."""

    question_id: str = Field(..., min_length=3)
    domain: str = Field(..., min_length=1)
    skill: str = Field(..., min_length=1)
    role_tags: list[str] = Field(..., min_length=1)
    difficulty: DifficultyLevel
    question_type: str = Field(..., min_length=1)
    question_text: str = Field(..., min_length=5)
    reference_answer: str = Field(..., min_length=1)
    expected_concepts: list[str] = Field(default_factory=list)
    follow_up_hints: list[str] = Field(default_factory=list)
    source: SourceMetadata

    @field_validator("domain")
    @classmethod
    def validate_domain(cls, value: str) -> str:
        normalized = normalize_identifier(value)
        if normalized not in SUPPORTED_DOMAINS:
            raise ValueError(f"Unsupported domain '{value}'.")
        return normalized

    @field_validator("skill")
    @classmethod
    def normalize_skill_slug(cls, value: str) -> str:
        normalized = normalize_skill(value)
        if not normalized:
            raise ValueError("Identifier must not be empty.")
        return normalized

    @field_validator("question_type")
    @classmethod
    def normalize_type_slug(cls, value: str) -> str:
        normalized = normalize_identifier(value)
        if not normalized:
            raise ValueError("Identifier must not be empty.")
        return normalized

    @field_validator("question_text", "reference_answer", "question_id")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace.")
        return cleaned

    @field_validator("role_tags")
    @classmethod
    def validate_roles(cls, roles: list[str]) -> list[str]:
        cleaned = [r.strip() for r in roles if r.strip()]
        if not cleaned:
            raise ValueError("At least one role_tag is required.")
        for role in cleaned:
            if role not in SUPPORTED_ROLES:
                raise ValueError(f"Unsupported role '{role}'.")
        return cleaned
