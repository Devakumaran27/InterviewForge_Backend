"""Pydantic dataset schemas for InterviewForge AI."""

from app.schemas.batch import (
    BatchConfiguration,
    BatchFailure,
    BatchItem,
    BatchProcessingReport,
    BatchProcessingStatus,
    BatchRequest,
    BatchResult,
)
from app.schemas.checkpoint import (
    CheckpointEntry,
    CheckpointManifest,
    CheckpointStatus,
    EmbeddingCacheEntry,
    EmbeddingCheckpoint,
    QuarantineRecord,
    RecoveryReport,
)
from app.schemas.quota import (
    QuotaConfiguration,
    QuotaDecision,
    QuotaReservation,
    QuotaSnapshot,
    QuotaStatus,
    QuotaUsage,
)
from app.schemas.chunk import ChunkRecord, ChunkingStrategy
from app.schemas.document import (
    DocumentRecord,
    DocumentSourceMetadata,
    DocumentType,
    DocumentVisibility,
)
from app.schemas.embedding import (
    EmbeddingProviderName,
    EmbeddingRecord,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingTaskType,
)
from app.schemas.evaluation import EvaluationTestRecord, ScoreRange
from app.schemas.ingestion import (
    DatasetFingerprint,
    IngestionConfiguration,
    IngestionFailure,
    IngestionMode,
    IngestionPlan,
    IngestionProgress,
    IngestionResult,
    IngestionStageResult,
    IngestionStatus,
    IngestionVerificationReport,
)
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
    "BatchConfiguration",
    "BatchFailure",
    "BatchItem",
    "BatchProcessingReport",
    "BatchProcessingStatus",
    "BatchRequest",
    "BatchResult",
    "CheckpointEntry",
    "CheckpointManifest",
    "CheckpointStatus",
    "ChunkRecord",
    "EmbeddingCacheEntry",
    "EmbeddingCheckpoint",
    "QuarantineRecord",
    "QuotaConfiguration",
    "QuotaDecision",
    "QuotaReservation",
    "QuotaSnapshot",
    "QuotaStatus",
    "QuotaUsage",
    "RecoveryReport",
    "ChunkingStrategy",
    "DatasetFingerprint",
    "DifficultyLevel",
    "IngestionConfiguration",
    "IngestionFailure",
    "IngestionMode",
    "IngestionPlan",
    "IngestionProgress",
    "IngestionResult",
    "IngestionStageResult",
    "IngestionStatus",
    "IngestionVerificationReport",
    "DocumentRecord",
    "DocumentSourceMetadata",
    "DocumentType",
    "DocumentVisibility",
    "EmbeddingProviderName",
    "EmbeddingRecord",
    "EmbeddingRequest",
    "EmbeddingResponse",
    "EmbeddingTaskType",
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
