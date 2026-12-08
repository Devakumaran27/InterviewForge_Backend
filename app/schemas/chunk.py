from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.document import (
    DocumentSourceMetadata,
    DocumentType,
    DocumentVisibility,
    ReviewStatus,
)
from app.schemas.question import DifficultyLevel
from app.schemas.taxonomy import (
    SUPPORTED_DOMAINS,
    SUPPORTED_ROLES,
    normalize_identifier,
    normalize_skill,
)

ChunkingStrategy = Literal["atomic_record", "structure_aware_fallback"]


class ChunkRecord(BaseModel):
    """Structured RAG chunk schema with full traceability and visibility controls."""

    chunk_id: str = Field(..., min_length=5)
    document_id: str = Field(..., min_length=5)
    source_record_id: str = Field(..., min_length=3)
    document_type: DocumentType
    chunk_index: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=1)
    content: str = Field(..., min_length=1)
    embedding_text: str = Field(..., min_length=1)
    token_count: int = Field(..., ge=1)
    token_count_method: str = Field(..., min_length=1)
    char_start: int = Field(..., ge=0)
    char_end: int = Field(..., gt=0)
    injected_context_prefix: str = ""
    domain: str = Field(..., min_length=1)
    skill: str = Field(..., min_length=1)
    difficulty: DifficultyLevel
    role_tags: list[str] = Field(..., min_length=1)
    source: DocumentSourceMetadata
    review_status: ReviewStatus
    visibility: DocumentVisibility
    contains_reference_answer: bool
    content_hash: str = Field(..., min_length=64, max_length=64)
    embedding_text_hash: str = Field(..., min_length=64, max_length=64)
    parent_document_hash: str = Field(..., min_length=64, max_length=64)
    chunking_strategy: ChunkingStrategy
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

    @field_validator("chunk_id", "document_id", "source_record_id", "content", "embedding_text")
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

    @model_validator(mode="after")
    def validate_invariants(self) -> "ChunkRecord":
        if self.char_end <= self.char_start:
            raise ValueError(f"char_end ({self.char_end}) must be greater than char_start ({self.char_start}).")
        if self.chunk_index >= self.total_chunks:
            raise ValueError(f"chunk_index ({self.chunk_index}) must be < total_chunks ({self.total_chunks}).")
        if self.document_type == "question_document" and self.contains_reference_answer:
            if self.visibility == "candidate_safe":
                raise ValueError("Question chunks containing reference answers cannot be candidate_safe.")
        return self
