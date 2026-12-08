from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.document import DocumentVisibility, ReviewStatus
from app.schemas.embedding import (
    EmbeddingProviderName,
    EmbeddingTaskType,
    validate_embedding_vector,
)

CheckpointStatus = Literal[
    "pending",
    "processing",
    "completed",
    "retryable_failed",
    "permanently_failed",
    "deferred",
]


class CheckpointEntry(BaseModel):
    """Per-chunk persistent checkpoint state (distinct from Supabase ingestion)."""

    chunk_id: str = Field(..., min_length=5)
    document_id: str = Field(..., min_length=5)
    source_record_id: str = Field(..., min_length=3)
    embedding_text_hash: str = Field(..., min_length=64, max_length=64)
    parent_document_hash: str = Field(..., min_length=64, max_length=64)
    embedding_provider: EmbeddingProviderName
    embedding_model: str = Field(..., min_length=1)
    embedding_dimensions: int = Field(..., ge=128, le=3072)
    task_type: EmbeddingTaskType
    normalization_strategy: str = Field(default="l2_unit_norm", min_length=1)
    processing_status: CheckpointStatus = "pending"
    db_ingested: bool = False
    attempt_count: int = Field(default=0, ge=0)
    cache_key: str | None = None
    last_updated_at: str = Field(..., min_length=1)
    sanitized_failure_classification: str | None = None
    review_status: ReviewStatus
    visibility: DocumentVisibility
    schema_version: str = Field(default="1.0.0", min_length=1)


class EmbeddingCheckpoint(BaseModel):
    """Persistent checkpoint file schema."""

    checkpoint_id: str = Field(..., min_length=3)
    schema_version: str = Field(default="1.0.0", min_length=1)
    embedding_provider: EmbeddingProviderName
    embedding_model: str = Field(..., min_length=1)
    embedding_dimensions: int = Field(..., ge=128, le=3072)
    task_type: EmbeddingTaskType
    normalization_strategy: str = Field(default="l2_unit_norm", min_length=1)
    created_at: str = Field(..., min_length=1)
    last_updated_at: str = Field(..., min_length=1)
    entries: dict[str, CheckpointEntry] = Field(default_factory=dict)


class EmbeddingCacheEntry(BaseModel):
    """Model-aware persistent local embedding cache entry."""

    cache_key: str = Field(..., min_length=16)
    embedding_provider: EmbeddingProviderName
    embedding_model: str = Field(..., min_length=1)
    embedding_dimensions: int = Field(..., ge=128, le=3072)
    task_type: EmbeddingTaskType
    normalization_strategy: str = Field(default="l2_unit_norm", min_length=1)
    embedding_text_hash: str = Field(..., min_length=64, max_length=64)
    schema_version: str = Field(default="1.0.0", min_length=1)
    embedding: list[float]
    token_count: int = Field(..., ge=1)
    token_count_method: str = Field(..., min_length=1)
    created_at: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def check_cached_vector(self) -> "EmbeddingCacheEntry":
        validate_embedding_vector(self.embedding, self.embedding_dimensions)
        return self


class QuarantineRecord(BaseModel):
    """Quarantined permanently failed chunk record."""

    quarantine_id: str = Field(..., min_length=3)
    chunk_id: str = Field(..., min_length=5)
    document_id: str = Field(..., min_length=5)
    embedding_text_hash: str = Field(..., min_length=64, max_length=64)
    processing_status: CheckpointStatus
    attempt_count: int = Field(..., ge=1)
    error_type: str = Field(..., min_length=1)
    sanitized_error: str = Field(..., min_length=1)
    quarantined_at: str = Field(..., min_length=1)
    review_status: ReviewStatus
    visibility: DocumentVisibility


class CheckpointManifest(BaseModel):
    """Summary manifest of local checkpoint, cache, and quarantine state."""

    checkpoint_id: str
    total_entries: int = Field(..., ge=0)
    status_counts: dict[str, int] = Field(default_factory=dict)
    cache_entries_count: int = Field(..., ge=0)
    quarantined_count: int = Field(..., ge=0)
    last_updated_at: str
    db_ingested: bool = False


class RecoveryReport(BaseModel):
    """Crash recovery and resume execution report."""

    total_input_chunks: int = Field(..., ge=0)
    initially_completed: int = Field(..., ge=0)
    recovered_interrupted: int = Field(..., ge=0)
    cache_hits: int = Field(..., ge=0)
    cache_misses: int = Field(..., ge=0)
    corrupted_cache_detected: int = Field(..., ge=0)
    corrupted_checkpoint_recovered: int = Field(..., ge=0)
    newly_generated: int = Field(..., ge=0)
    avoided_provider_invocations: int = Field(..., ge=0)
    deferred_records: int = Field(..., ge=0)
    quarantined_records: int = Field(..., ge=0)
    final_completed: int = Field(..., ge=0)
    checkpoint_integrity_status: str = Field(..., min_length=1)
