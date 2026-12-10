"""Unit tests for ContextAccessPolicy and TrustedPurposeAuthorization."""

import pytest

from app.ai.rag.generation import (
    ContextAccessPolicy,
    RAGAccessPolicyError,
    TrustedPurposeAuthorization,
)
from app.schemas.rag_generation import RAGGenerationPurpose


def test_purpose_authorization_fail_closed() -> None:
    # Candidate purposes do not require internal authorization
    ContextAccessPolicy.authorize_purpose(RAGGenerationPurpose.CANDIDATE_QUESTION, None)
    ContextAccessPolicy.authorize_purpose(RAGGenerationPurpose.CANDIDATE_RESOURCE, None)

    # Internal assessment requires explicit TrustedPurposeAuthorization
    with pytest.raises(RAGAccessPolicyError):
        ContextAccessPolicy.authorize_purpose(RAGGenerationPurpose.INTERNAL_ASSESSMENT, None)

    with pytest.raises(RAGAccessPolicyError):
        ContextAccessPolicy.authorize_purpose(
            RAGGenerationPurpose.INTERNAL_ASSESSMENT,
            TrustedPurposeAuthorization(caller_id="candidate", allow_internal_assessment=False),
        )

    ContextAccessPolicy.authorize_purpose(
        RAGGenerationPurpose.INTERNAL_ASSESSMENT,
        TrustedPurposeAuthorization(caller_id="evaluator", allow_internal_assessment=True),
    )

    with pytest.raises(RAGAccessPolicyError):
        ContextAccessPolicy.authorize_purpose("unknown_purpose", None)  # type: ignore[arg-type]


def test_record_access_rejects_eval_heldout_and_visibility_mismatches() -> None:
    for restricted_id in ("eval_001", "held_out_05", "evaluation_case_12"):
        with pytest.raises(RAGAccessPolicyError):
            ContextAccessPolicy.validate_record_access(
                purpose=RAGGenerationPurpose.INTERNAL_ASSESSMENT,
                source_record_id=restricted_id,
                document_type="question_document",
                visibility="internal_assessment_only",
            )

    with pytest.raises(RAGAccessPolicyError):
        ContextAccessPolicy.validate_record_access(
            purpose=RAGGenerationPurpose.CANDIDATE_RESOURCE,
            source_record_id="qb_001",
            document_type="question_document",
            visibility="internal_assessment_only",
        )
