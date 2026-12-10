"""Centralized purpose-to-data access policy for RAG-grounded generation."""

from __future__ import annotations

from dataclasses import dataclass

from app.ai.rag.generation.exceptions import RAGAccessPolicyError
from app.schemas.document import DocumentVisibility
from app.schemas.rag_generation import RAGGenerationPurpose
from app.schemas.retrieval import RetrievalDocumentType

_RESTRICTED_SOURCE_PREFIXES = ("eval_", "held_out_", "evaluation_case_")


@dataclass(frozen=True)
class TrustedPurposeAuthorization:
    """Server-side authorization token; never constructed from client request fields."""

    caller_id: str
    allow_internal_assessment: bool = False


class ContextAccessPolicy:
    """Enforces fail-closed purpose authorization and record-level visibility rules."""

    @staticmethod
    def authorize_purpose(
        purpose: RAGGenerationPurpose,
        authorization: TrustedPurposeAuthorization | None = None,
    ) -> None:
        if not isinstance(purpose, RAGGenerationPurpose):
            raise RAGAccessPolicyError("Unknown or unsupported RAG generation purpose.")

        if purpose == RAGGenerationPurpose.INTERNAL_ASSESSMENT:
            if authorization is None or not authorization.allow_internal_assessment:
                raise RAGAccessPolicyError(
                    "Internal assessment generation requires explicit trusted server-side authorization."
                )

    @staticmethod
    def is_evaluation_or_heldout_id(source_record_id: str) -> bool:
        lowered = source_record_id.strip().lower()
        return lowered.startswith(_RESTRICTED_SOURCE_PREFIXES)

    @classmethod
    def validate_record_access(
        cls,
        *,
        purpose: RAGGenerationPurpose,
        source_record_id: str,
        document_type: RetrievalDocumentType,
        visibility: DocumentVisibility,
    ) -> None:
        if cls.is_evaluation_or_heldout_id(source_record_id):
            raise RAGAccessPolicyError(
                f"Evaluation or held-out record '{source_record_id}' is forbidden in RAG generation."
            )

        if purpose == RAGGenerationPurpose.INTERNAL_ASSESSMENT:
            if (
                document_type != "question_document"
                or visibility != "internal_assessment_only"
            ):
                raise RAGAccessPolicyError(
                    "Internal assessment requires authorized internal_assessment_only question records."
                )
        elif purpose == RAGGenerationPurpose.CANDIDATE_QUESTION:
            if document_type != "question_document":
                raise RAGAccessPolicyError(
                    "Candidate question generation only permits question_document records."
                )
        elif purpose == RAGGenerationPurpose.CANDIDATE_RESOURCE:
            if document_type != "resource_document" or visibility != "candidate_safe":
                raise RAGAccessPolicyError(
                    "Candidate resource generation requires candidate_safe resource_document records."
                )
        else:  # pragma: no cover - defensive fail-closed
            raise RAGAccessPolicyError("Unsupported generation purpose.")
