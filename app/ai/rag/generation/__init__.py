"""RAG-grounded generation support package."""

from app.ai.rag.generation.access_policy import (
    ContextAccessPolicy,
    TrustedPurposeAuthorization,
)
from app.ai.rag.generation.context_projector import (
    GroundedContextProjector,
    ProjectedBlock,
)
from app.ai.rag.generation.exceptions import (
    RAGAccessPolicyError,
    RAGContextValidationError,
    RAGGenerationError,
    RAGGroundingValidationError,
    RAGInsufficientContextError,
    RAGOutputProjectionError,
    RAGPromptResolutionError,
    RAGTokenBudgetError,
)
from app.ai.rag.generation.grounding_validator import GroundingValidator
from app.ai.rag.generation.source_registry import GroundingSourceRegistry

__all__ = [
    "ContextAccessPolicy",
    "GroundedContextProjector",
    "GroundingSourceRegistry",
    "GroundingValidator",
    "ProjectedBlock",
    "RAGAccessPolicyError",
    "RAGContextValidationError",
    "RAGGenerationError",
    "RAGGroundingValidationError",
    "RAGInsufficientContextError",
    "RAGOutputProjectionError",
    "RAGPromptResolutionError",
    "RAGTokenBudgetError",
    "TrustedPurposeAuthorization",
]
