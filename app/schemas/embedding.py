import math
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.document import DocumentVisibility, ReviewStatus

EmbeddingTaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
EmbeddingProviderName = Literal["gemini", "local"]


def validate_embedding_vector(vector: list[float], expected_dimensions: int) -> list[float]:
    """Validate vector length, finiteness, and non-zero L2 norm."""
    if len(vector) != expected_dimensions:
        raise ValueError(
            f"Expected {expected_dimensions} embedding dimensions, got {len(vector)}."
        )
    if any(not math.isfinite(val) for val in vector):
        raise ValueError("Embedding vector contains NaN or infinite values.")
    norm_sq = sum(val * val for val in vector)
    if norm_sq <= 0.0:
        raise ValueError("Embedding vector must have a non-zero L2 norm.")
    return vector


class EmbeddingRequest(BaseModel):
    """Input request for generating an embedding vector."""

    text: str = Field(..., min_length=1)
    task_type: EmbeddingTaskType
    dimensions: int = Field(default=768, ge=128, le=3072)

    @field_validator("text")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Embedding input text must not be empty.")
        return cleaned


class EmbeddingResponse(BaseModel):
    """Validated response returned by an embedding provider."""

    embedding: list[float]
    embedding_provider: EmbeddingProviderName
    embedding_model: str = Field(..., min_length=1)
    embedding_dimensions: int = Field(..., ge=128, le=3072)
    task_type: EmbeddingTaskType
    token_count: int = Field(..., ge=1)
    token_count_method: str = Field(..., min_length=1)
    is_normalized: bool = True
    schema_version: str = Field(default="1.0.0", min_length=1)

    @model_validator(mode="after")
    def check_vector(self) -> "EmbeddingResponse":
        validate_embedding_vector(self.embedding, self.embedding_dimensions)
        return self


class EmbeddingRecord(BaseModel):
    """Persisted embedding record linked to a ChunkRecord."""

    chunk_id: str = Field(..., min_length=5)
    document_id: str = Field(..., min_length=5)
    source_record_id: str = Field(..., min_length=3)
    embedding_text_hash: str = Field(..., min_length=64, max_length=64)
    embedding: list[float]
    embedding_provider: EmbeddingProviderName
    embedding_model: str = Field(..., min_length=1)
    embedding_dimensions: int = Field(..., ge=128, le=3072)
    task_type: EmbeddingTaskType
    token_count: int = Field(..., ge=1)
    token_count_method: str = Field(..., min_length=1)
    review_status: ReviewStatus
    visibility: DocumentVisibility
    schema_version: str = Field(default="1.0.0", min_length=1)

    @model_validator(mode="after")
    def check_vector(self) -> "EmbeddingRecord":
        validate_embedding_vector(self.embedding, self.embedding_dimensions)
        return self
