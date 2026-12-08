from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.question import DifficultyLevel
from app.schemas.taxonomy import (
    SUPPORTED_DOMAINS,
    SUPPORTED_ROLES,
    normalize_identifier,
    normalize_skill,
)

DocumentType = Literal["question_document", "resource_document"]
DocumentVisibility = Literal["internal_assessment_only", "candidate_safe"]
ReviewStatus = Literal["verified_open_source", "requires_human_review", "reviewed"]


class DocumentSourceMetadata(BaseModel):
    """Provenance and licensing metadata preserved on every RAG document."""

    source_file: str = Field(..., min_length=1)
    source_name: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=1)
    license: str = Field(..., min_length=1)
    attribution: str = Field(..., min_length=1)


class DocumentRecord(BaseModel):
    """Structured RAG document schema for InterviewForge AI."""

    document_id: str = Field(..., min_length=5)
    document_type: DocumentType
    source_record_id: str = Field(..., min_length=3)
    title: str = Field(..., min_length=3)
    content: str = Field(..., min_length=20)
    domain: str = Field(..., min_length=1)
    skill: str = Field(..., min_length=1)
    difficulty: DifficultyLevel
    role_tags: list[str] = Field(..., min_length=1)
    source: DocumentSourceMetadata
    review_status: ReviewStatus
    visibility: DocumentVisibility
    contains_reference_answer: bool
    content_hash: str = Field(..., min_length=64, max_length=64)
    schema_version: str = Field(default="1.0.0", min_length=1)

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
            raise ValueError("Skill must not be empty.")
        return normalized

    @field_validator("document_id", "source_record_id", "title", "content")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty.")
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
