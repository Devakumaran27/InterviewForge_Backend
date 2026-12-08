from typing import Literal

from pydantic import BaseModel, Field

IngestionMode = Literal["dry_run", "offline_mocked", "live", "verify"]
IngestionStatus = Literal[
    "pending",
    "running",
    "completed",
    "partially_completed",
    "failed",
    "deferred",
]


class IngestionConfiguration(BaseModel):
    """Validated configuration for RAG & catalog ingestion runs."""

    mode: IngestionMode = "dry_run"
    processed_dir: str = "data/processed"
    documents_dir: str = "data/documents"
    chunks_dir: str = "data/chunks"
    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)
    task_type: str = "RETRIEVAL_DOCUMENT"
    batch_size: int = Field(default=16, ge=1, le=100)
    max_concurrency: int = Field(default=2, ge=1, le=10)
    max_retries: int = Field(default=3, ge=0, le=10)
    max_external_api_requests: int | None = Field(default=None, ge=0)
    resume: bool = False


class DatasetFingerprint(BaseModel):
    """Deterministic SHA-256 fingerprint across curated inputs, schemas, and embedding config."""

    fingerprint_sha256: str = Field(..., min_length=64, max_length=64)
    file_hashes: dict[str, str]
    schema_versions: dict[str, str]
    embedding_config_hash: str = Field(..., min_length=64, max_length=64)


class IngestionPlan(BaseModel):
    """Pre-execution ingestion plan separating DB, cache, and new embedding work."""

    dataset_fingerprint: str = Field(..., min_length=64, max_length=64)
    total_job_descriptions: int = Field(..., ge=0)
    total_questions: int = Field(..., ge=0)
    total_rubrics: int = Field(..., ge=0)
    total_learning_resources: int = Field(..., ge=0)
    total_documents: int = Field(..., ge=0)
    total_chunks: int = Field(..., ge=0)
    existing_db_embeddings: int = Field(..., ge=0)
    reusable_cached_embeddings: int = Field(..., ge=0)
    chunks_requiring_generation: int = Field(..., ge=0)
    planned_initial_batch_requests: int = Field(..., ge=0)
    max_permitted_retry_requests: int = Field(..., ge=0)
    estimated_tokens_to_embed: int = Field(..., ge=0)


class IngestionStageResult(BaseModel):
    """Outcome for an individual pipeline stage (catalog, documents, chunks, embeddings, db)."""

    stage_name: str
    status: IngestionStatus
    expected_count: int = Field(..., ge=0)
    processed_count: int = Field(..., ge=0)
    failed_count: int = Field(default=0, ge=0)
    skipped_count: int = Field(default=0, ge=0)
    duration_ms: float = Field(default=0.0, ge=0.0)


class IngestionFailure(BaseModel):
    """Sanitized failure record for ingestion diagnostics."""

    stage: str
    record_id: str
    error_type: str
    sanitized_error: str


class IngestionProgress(BaseModel):
    """Lightweight progress snapshot during ingestion."""

    current_stage: str
    completed_records: int = Field(..., ge=0)
    total_records: int = Field(..., ge=0)
    status: IngestionStatus


class IngestionVerificationReport(BaseModel):
    """Read-only database integrity verification report."""

    is_valid: bool
    table_counts: dict[str, int]
    expected_counts: dict[str, int]
    total_knowledge_records: int = Field(..., ge=0)
    expected_total_knowledge_records: int = Field(default=630, ge=0)
    orphaned_documents: int = Field(default=0, ge=0)
    orphaned_chunks: int = Field(default=0, ge=0)
    orphaned_embeddings: int = Field(default=0, ge=0)
    stale_embeddings: int = Field(default=0, ge=0)
    invalid_visibility_count: int = Field(default=0, ge=0)
    evaluation_leak_count: int = Field(default=0, ge=0)
    schema_migrations_count: int = Field(default=0, ge=0)
    ingestion_runs_count: int = Field(default=0, ge=0)
    invalid_vector_dims_count: int = Field(default=0, ge=0)
    non_unit_norm_count: int = Field(default=0, ge=0)
    missing_source_ids_count: int = Field(default=0, ge=0)
    unexpected_source_ids_count: int = Field(default=0, ge=0)
    model_metadata_mismatch_count: int = Field(default=0, ge=0)
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class IngestionResult(BaseModel):
    """End-to-end ingestion execution report."""

    execution_mode: IngestionMode
    status: IngestionStatus
    ingestion_run_id: str | None = None
    dataset_fingerprint: DatasetFingerprint
    plan: IngestionPlan
    stages: list[IngestionStageResult] = Field(default_factory=list)
    failures: list[IngestionFailure] = Field(default_factory=list)
    verification: IngestionVerificationReport | None = None
    actual_external_api_requests: int = Field(default=0, ge=0)
    mock_provider_requests: int = Field(default=0, ge=0)
    successful_batch_requests: int = Field(default=0, ge=0)
    failed_batch_requests: int = Field(default=0, ge=0)
    retry_attempts: int = Field(default=0, ge=0)
    reused_cached_vectors: int = Field(default=0, ge=0)
    newly_generated_vectors: int = Field(default=0, ge=0)
    estimated_input_tokens: int = Field(default=0, ge=0)
    provider_reported_tokens: int = Field(default=0, ge=0)
    max_observed_concurrency: int = Field(default=0, ge=0)
    quota_wait_duration_ms: float = Field(default=0.0, ge=0.0)
    embedding_generation_duration_ms: float = Field(default=0.0, ge=0.0)
    database_ingestion_duration_ms: float = Field(default=0.0, ge=0.0)
    total_wall_clock_duration_ms: float = Field(default=0.0, ge=0.0)
    db_committed: bool = False
    checkpoint_reconciled: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
