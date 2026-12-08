from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.document import DocumentVisibility, ReviewStatus
from app.schemas.embedding import (
    EmbeddingProviderName,
    EmbeddingRecord,
    EmbeddingTaskType,
)

BatchProcessingStatus = Literal[
    "pending",
    "processing",
    "completed",
    "retryable_failed",
    "permanently_failed",
    "skipped",
]


class BatchConfiguration(BaseModel):
    """Validated configuration for asynchronous batch embedding processing."""

    batch_size: int = Field(default=16, ge=1, le=100)
    max_concurrency: int = Field(default=2, ge=1, le=10)
    max_retries: int = Field(default=3, ge=0, le=10)
    initial_retry_delay: float = Field(default=2.0, gt=0.0, le=60.0)
    max_retry_delay: float = Field(default=30.0, gt=0.0, le=300.0)
    embedding_provider: EmbeddingProviderName = "gemini"
    embedding_model: str = Field(default="gemini-embedding-001", min_length=1)
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)
    task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT"
    max_api_requests: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_delays(self) -> "BatchConfiguration":
        if self.max_retry_delay < self.initial_retry_delay:
            raise ValueError("max_retry_delay must be >= initial_retry_delay.")
        return self


class BatchItem(BaseModel):
    """Single validated chunk item queued for batch embedding."""

    chunk_id: str = Field(..., min_length=5)
    document_id: str = Field(..., min_length=5)
    source_record_id: str = Field(..., min_length=3)
    embedding_text: str = Field(..., min_length=1)
    embedding_text_hash: str = Field(..., min_length=64, max_length=64)
    estimated_token_count: int = Field(..., ge=1)
    review_status: ReviewStatus
    visibility: DocumentVisibility
    status: BatchProcessingStatus = "pending"


class BatchRequest(BaseModel):
    """Planned deterministic batch of items."""

    batch_id: str = Field(..., min_length=3)
    items: list[BatchItem] = Field(..., min_length=1)
    embedding_model: str = Field(..., min_length=1)
    embedding_dimensions: int = Field(..., ge=128, le=3072)
    task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT"


class BatchFailure(BaseModel):
    """Sanitized failure record for a chunk or batch."""

    batch_id: str = Field(..., min_length=3)
    chunk_id: str = Field(..., min_length=5)
    document_id: str = Field(..., min_length=5)
    status: BatchProcessingStatus
    attempt_count: int = Field(..., ge=1)
    error_type: str = Field(..., min_length=1)
    retryable: bool
    sanitized_error: str = Field(..., min_length=1)


class BatchResult(BaseModel):
    """Execution outcome for one planned batch."""

    batch_id: str = Field(..., min_length=3)
    status: BatchProcessingStatus
    attempt_count: int = Field(..., ge=1)
    api_requests_made: int = Field(..., ge=0)
    latency_ms: float = Field(..., ge=0.0)
    records: list[EmbeddingRecord] = Field(default_factory=list)
    failures: list[BatchFailure] = Field(default_factory=list)


class BatchProcessingReport(BaseModel):
    """Structured summary report for a batch embedding run."""

    execution_mode: Literal["offline_mocked", "live"]
    is_valid: bool
    total_input_chunks: int = Field(..., ge=0)
    unique_embedding_inputs: int = Field(..., ge=0)
    reused_embedding_inputs: int = Field(..., ge=0)
    total_planned_batches: int = Field(..., ge=0)
    completed_batches: int = Field(..., ge=0)
    failed_batches: int = Field(..., ge=0)
    successful_embeddings: int = Field(..., ge=0)
    failed_embeddings: int = Field(..., ge=0)
    skipped_records: int = Field(..., ge=0)
    retry_attempts: int = Field(..., ge=0)
    actual_api_request_count: int = Field(..., ge=0)
    mock_provider_request_count: int = Field(..., ge=0)
    total_provider_invocation_count: int = Field(..., ge=0)
    estimated_input_tokens: int = Field(..., ge=0)
    provider_reported_tokens: int | None = None
    total_processing_time_ms: float = Field(..., ge=0.0)
    individual_batch_latencies_ms: list[float] = Field(default_factory=list)
    average_request_latency_ms: float = Field(..., ge=0.0)
    embeddings_per_second: float = Field(default=0.0, ge=0.0)
    max_observed_concurrency: int = Field(..., ge=0)
    embedding_model: str = Field(..., min_length=1)
    embedding_dimensions: int = Field(..., ge=128, le=3072)
    aborted_due_to_quota_or_billing: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
