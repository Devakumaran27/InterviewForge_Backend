"""Embedding provider abstraction and Gemini integration."""

from app.ai.rag.embeddings.batch_processor import BatchProcessor
from app.ai.rag.embeddings.checkpoint_manager import (
    CheckpointManager,
    SingleWriterLockError,
)
from app.ai.rag.embeddings.embedding_service import (
    EmbeddingProvider,
    GeminiEmbeddingService,
    embed_chunk_record,
    l2_normalize,
)
from app.ai.rag.embeddings.models import (
    AuthenticationError,
    DailyQuotaExhaustedError,
    EmbeddingServiceError,
    InvalidRequestError,
    RateLimitError,
    TransientServerError,
    sanitize_sensitive_data,
)
from app.ai.rag.embeddings.quota_manager import QuotaManager, QuotaWaitExceededError

__all__ = [
    "AuthenticationError",
    "BatchProcessor",
    "CheckpointManager",
    "DailyQuotaExhaustedError",
    "EmbeddingProvider",
    "EmbeddingServiceError",
    "GeminiEmbeddingService",
    "InvalidRequestError",
    "QuotaManager",
    "QuotaWaitExceededError",
    "RateLimitError",
    "SingleWriterLockError",
    "TransientServerError",
    "embed_chunk_record",
    "l2_normalize",
    "sanitize_sensitive_data",
]
